"""Escuta do JARVIS: microfone, detecção de fala e transcrição, tudo no computador.

O áudio do microfone chega em quadros de 32 ms. O Silero VAD (que vem com o faster-whisper)
diz, quadro a quadro, se há alguém falando; uma fala termina depois de um silêncio curto.
A fala inteira é então transcrita pelo Whisper, no processador.

O áudio e o texto ouvidos nunca vão para o log nem são guardados.
"""

import logging
import math
import os
import queue
import threading
import time
from collections import deque
from collections.abc import Callable, Iterator
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

from voice.audio import find_device
from voice.models import ModelDownloadError

log = logging.getLogger(__name__)

SAMPLE_RATE = 16_000
FRAME_SAMPLES = 512  # 32 ms, o tamanho de quadro do Silero VAD
FRAME_MS = FRAME_SAMPLES * 1000 // SAMPLE_RATE

# Frases que o Whisper costuma "ouvir" em ruído ou silêncio, herdadas das legendas de treino.
_HALLUCINATIONS = {
    "legendas pela comunidade amara.org",
    "obrigado por assistir",
    "obrigada por assistir",
    "inscreva-se no canal",
    "tchau, tchau",
}


class Transcriber(Protocol):
    def transcribe(self, audio: np.ndarray) -> str: ...


class FrameSource(Protocol):
    def __enter__(self) -> "FrameSource": ...

    def __exit__(self, *exc) -> None: ...

    def frames(self) -> Iterator[np.ndarray]: ...


class VoiceActivityDetector:
    """Silero VAD quadro a quadro, levando o estado de um quadro para o outro."""

    CONTEXT_SAMPLES = 64

    def __init__(self):
        import onnxruntime
        from faster_whisper.vad import get_assets_path

        options = onnxruntime.SessionOptions()
        options.inter_op_num_threads = 1
        options.intra_op_num_threads = 1
        options.log_severity_level = 4
        self._session = onnxruntime.InferenceSession(
            os.path.join(get_assets_path(), "silero_vad_v6.onnx"),
            providers=["CPUExecutionProvider"],
            sess_options=options,
        )
        self.reset()

    def reset(self) -> None:
        self._h = np.zeros((1, 1, 128), dtype=np.float32)
        self._c = np.zeros((1, 1, 128), dtype=np.float32)
        self._context = np.zeros(self.CONTEXT_SAMPLES, dtype=np.float32)

    def __call__(self, frame: np.ndarray) -> float:
        """Probabilidade (0 a 1) de haver fala neste quadro de 512 amostras."""
        batch = np.concatenate([self._context, frame]).astype(np.float32).reshape(1, -1)
        probability, self._h, self._c = self._session.run(None, {"input": batch, "h": self._h, "c": self._c})
        self._context = frame[-self.CONTEXT_SAMPLES :]
        return float(np.ravel(probability)[0])


class UtteranceSegmenter:
    """Junta os quadros de uma fala, do primeiro som até um silêncio curto.

    Guarda um pouco do áudio de antes do início, para não cortar a primeira sílaba, e
    descarta ruídos curtos demais para serem fala (um clique, uma tosse).
    """

    def __init__(
        self,
        threshold: float = 0.5,
        silence_ms: int = 800,
        min_speech_ms: int = 250,
        max_seconds: float = 30.0,
        preroll_ms: int = 300,
    ):
        self.threshold = threshold
        self._release = max(threshold - 0.15, 0.05)  # histerese, como recomenda o Silero
        self._silence_frames = math.ceil(silence_ms / FRAME_MS)
        self._min_speech_frames = math.ceil(min_speech_ms / FRAME_MS)
        self._max_frames = int(max_seconds * 1000 / FRAME_MS)
        self._preroll: deque[np.ndarray] = deque(maxlen=math.ceil(preroll_ms / FRAME_MS))
        self._frames: list[np.ndarray] = []
        self._speech = 0
        self._silent = 0

    @property
    def active(self) -> bool:
        """Se há uma fala em andamento."""
        return bool(self._frames)

    def push(self, frame: np.ndarray, probability: float) -> np.ndarray | None:
        """Recebe um quadro. Quando uma fala termina, devolve o áudio dela."""
        if not self._frames:
            if probability >= self.threshold:
                self._frames = [*self._preroll, frame]
                self._preroll.clear()
                self._speech, self._silent = 1, 0
            else:
                self._preroll.append(frame)
            return None

        self._frames.append(frame)
        if probability >= self._release:
            self._silent = 0
            if probability >= self.threshold:
                self._speech += 1
        else:
            self._silent += 1

        if self._silent >= self._silence_frames or len(self._frames) >= self._max_frames:
            return self._finish()
        return None

    def _finish(self) -> np.ndarray | None:
        frames, speech, silent = self._frames, self._speech, self._silent
        self._frames, self._speech, self._silent = [], 0, 0
        if speech < self._min_speech_frames:
            return None
        keep = len(frames) - max(silent - 3, 0)  # tira o silêncio do fim, deixando uma folga
        return np.concatenate(frames[:keep])


class Microphone:
    """Lê o microfone a 16 kHz, mono, em quadros de 512 amostras."""

    MAX_SILENT_WAITS = 10  # de 0,5 s cada

    def __init__(self, device: str | None = None):
        import sounddevice

        self._sd = sounddevice
        self._device = find_device(sounddevice, device, "input")
        # Falha já na partida se não houver microfone utilizável.
        sounddevice.check_input_settings(device=self._device, samplerate=SAMPLE_RATE, channels=1, dtype="float32")
        self._queue: queue.Queue = queue.Queue(maxsize=500)  # cerca de 16 s de áudio
        self._stream = None
        self._overflowed = False

    def __enter__(self) -> "Microphone":
        while not self._queue.empty():
            self._queue.get_nowait()
        self._stream = self._sd.InputStream(
            samplerate=SAMPLE_RATE,
            blocksize=FRAME_SAMPLES,
            channels=1,
            dtype="float32",
            device=self._device,
            callback=self._callback,
        )
        self._stream.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stream.close()
        self._stream = None

    def frames(self) -> Iterator[np.ndarray]:
        silent_waits = 0
        while self._stream is not None:
            try:
                frame = self._queue.get(timeout=0.5)
            except queue.Empty:
                # Mesmo em silêncio os quadros chegam: sem nenhum, o microfone foi desconectado.
                silent_waits += 1
                if silent_waits >= self.MAX_SILENT_WAITS:
                    raise OSError("o microfone parou de enviar áudio") from None
                continue
            silent_waits = 0
            yield frame

    def _callback(self, indata, frames, time_info, status) -> None:
        try:
            self._queue.put_nowait(indata[:, 0].copy())
        except queue.Full:
            if not self._overflowed:
                self._overflowed = True
                log.warning("Áudio do microfone descartado: o processamento não acompanhou")


class WhisperTranscriber:
    """Whisper no processador (int8), em português. O modelo é baixado na primeira vez."""

    def __init__(self, model: str, models_dir: Path, on_download: Callable[[str], None] = lambda name: None):
        # Sem telemetria e sem o aviso de links simbólicos do Hugging Face no Windows.
        os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
        os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
        from faster_whisper import WhisperModel

        path = _local_model_path(model, models_dir / "whisper", on_download)
        # Carregado pela pasta: sem isso, o faster-whisper consulta a internet a cada início.
        self._model = WhisperModel(path, device="cpu", compute_type="int8")

    def transcribe(self, audio: np.ndarray) -> str:
        segments, _ = self._model.transcribe(
            audio,
            language="pt",
            beam_size=5,
            hotwords="Jarvis",
            condition_on_previous_text=False,
        )
        texts = [s.text.strip() for s in segments if not (s.no_speech_prob > 0.6 and s.avg_logprob < -1.0)]
        text = " ".join(t for t in texts if t)
        return "" if text.lower().strip(" .!") in _HALLUCINATIONS else text


def _local_model_path(model: str, root: Path, on_download: Callable[[str], None]) -> str:
    """Pasta do modelo do Whisper. Só acessa a internet se ele ainda não foi baixado."""
    from faster_whisper.utils import download_model

    try:
        return download_model(model, cache_dir=str(root), local_files_only=True)
    except Exception:
        pass  # ainda não baixado
    on_download(model)
    try:
        return download_model(model, cache_dir=str(root))
    except Exception as error:
        log.error("Falha ao baixar o modelo do Whisper '%s': %s", model, type(error).__name__)
        raise ModelDownloadError(
            "Não consegui baixar o modelo de reconhecimento de voz. Verifique a internet."
        ) from error


@dataclass(frozen=True)
class Heard:
    """Uma fala transcrita. O registro no log fica a cargo de quem a usa, e nunca inclui o texto."""

    text: str
    audio_seconds: float
    transcription_seconds: float

    def log(self) -> None:
        log.info(
            "Fala transcrita: segundos_audio=%.1f segundos_transcricao=%.2f caracteres=%d",
            self.audio_seconds,
            self.transcription_seconds,
            len(self.text),
        )


class SpeechInput:
    """Ouve falas pelo microfone e devolve o texto delas."""

    def __init__(
        self,
        microphone: FrameSource,
        vad: Callable[[np.ndarray], float],
        transcriber: Transcriber,
        threshold: float = 0.5,
    ):
        self._microphone = microphone
        self._vad = vad
        self._transcriber = transcriber
        self._threshold = threshold
        self._lock = threading.Lock()

    def listen_once(self, timeout: float = 8.0) -> str:
        """Espera alguém começar a falar (até `timeout` segundos) e transcreve a fala.

        Devolve "" se ninguém falou ou se não deu para entender.
        """
        with closing(self.utterances(timeout)) as utterances:
            for heard in utterances:
                heard.log()
                return heard.text
        return ""

    def utterances(self, timeout: float | None = None) -> Iterator[Heard]:
        """Transcreve uma fala após a outra, com o microfone aberto.

        Termina depois de `timeout` segundos sem ninguém falando (None espera para sempre).
        O que for dito durante uma transcrição fica na fila do microfone e não se perde.
        """
        with self._lock, self._microphone as microphone:
            if hasattr(self._vad, "reset"):
                self._vad.reset()
            segmenter = UtteranceSegmenter(self._threshold)
            waited = 0.0
            for frame in microphone.frames():
                utterance = segmenter.push(frame, self._vad(frame))
                if utterance is not None:
                    yield self._transcribe(utterance)
                elif not segmenter.active and timeout is not None:
                    waited += FRAME_MS / 1000
                    if waited >= timeout:
                        return

    def _transcribe(self, audio: np.ndarray) -> Heard:
        started = time.monotonic()
        text = self._transcriber.transcribe(audio)
        return Heard(text, len(audio) / SAMPLE_RATE, time.monotonic() - started)


def start_speech_input(config) -> SpeechInput | None:
    """Prepara o microfone e o Whisper. Se algo falhar, avisa e devolve None."""

    def announce(model: str) -> None:
        print(f"Baixando o modelo de reconhecimento de voz '{model}', só desta vez...", flush=True)

    try:
        microphone = Microphone(config.microphone)
        transcriber = WhisperTranscriber(config.stt_model, config.models_dir, on_download=announce)
        vad = VoiceActivityDetector()
    except ModelDownloadError as error:
        print(error)
        return None
    except KeyboardInterrupt:
        print("\nPreparação da escuta cancelada.")
        return None
    except Exception:
        log.exception("Não foi possível iniciar a escuta")
        print("Não consegui preparar o microfone ou o reconhecimento de voz. Os detalhes estão no log.")
        return None
    log.info("Escuta iniciada: modelo %s", config.stt_model)
    return SpeechInput(microphone, vad, transcriber, config.vad_threshold)
