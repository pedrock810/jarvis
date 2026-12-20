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
from contextlib import AbstractContextManager, closing, contextmanager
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

# Meio segundo de fala já basta para reconhecer o nome.
EARLY_FRAMES = 500 // FRAME_MS

# Exemplos de conversa: ajudam o Whisper no nome e nas falas rápidas ou baixas. As frases sem o
# nome são tão importantes quanto as outras: sem elas, "já vi isso" e "já vou" viravam "Jarvis".
CONTEXT = (
    "Vou sair agora. Já vi isso. Jarvis, que horas são? Já vou! Está bem, obrigado. Jarvis, me ajuda."
)
# Confiança média mínima (log-probabilidade) para aceitar uma transcrição.
MIN_CONFIDENCE = -0.6
# Acima disso o texto é a mesma palavra repetida, que o Whisper às vezes escreve para o silêncio.
MAX_COMPRESSION = 2.4

# Frases que o Whisper costuma "ouvir" em ruído ou silêncio, herdadas das legendas de treino.
_HALLUCINATIONS = {
    "legendas pela comunidade amara.org",
    "obrigado por assistir",
    "obrigada por assistir",
    "inscreva-se no canal",
    "tchau, tchau",
}


@dataclass(frozen=True)
class Transcription:
    text: str
    clear: bool = True  # False se o reconhecimento não teve confiança no que escreveu


class Transcriber(Protocol):
    def transcribe(self, audio: np.ndarray) -> Transcription: ...


class FrameSource(Protocol):
    def __enter__(self) -> "FrameSource": ...

    def __exit__(self, *exc) -> None: ...

    def kept_open(self) -> AbstractContextManager[None]: ...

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
        preroll_ms: int = 800,  # o detector às vezes só percebe a fala depois do "Jarvis"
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
        self.length = 0  # quadros desde o início da fala, sem contar o áudio de antes

    def so_far(self) -> np.ndarray:
        """O áudio da fala em andamento."""
        return np.concatenate(self._frames)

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
                self._speech, self._silent, self.length = 1, 0, 1
            else:
                self._preroll.append(frame)
            return None

        self._frames.append(frame)
        self.length += 1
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
    """Lê o microfone a 16 kHz, mono, em quadros de 512 amostras.

    `with microphone` escuta. Dentro de `with microphone.kept_open()`, o dispositivo continua
    aberto entre uma escuta e outra, e o áudio do intervalo é descartado: um headset sem fio
    leva cerca de 0,7 s para acordar a cada abertura, e o começo da fala se perderia.
    """

    MAX_SILENT_WAITS = 10  # de 0,5 s cada
    # Um microfone dormindo entrega silêncio digital, bem abaixo do ruído de qualquer ambiente.
    AWAKE_LEVEL = 1e-4  # -80 dB
    WAKE_MIN_FRAMES = math.ceil(300 / FRAME_MS)  # ao abrir, um estalo pode parecer som
    WAKE_MAX_FRAMES = math.ceil(1500 / FRAME_MS)

    def __init__(self, device: str | None = None):
        import sounddevice

        self._sd = sounddevice
        self._device = find_device(sounddevice, device, "input")
        # Falha já na partida se não houver microfone utilizável.
        sounddevice.check_input_settings(device=self._device, samplerate=SAMPLE_RATE, channels=1, dtype="float32")
        self._queue: queue.Queue = queue.Queue(maxsize=500)  # cerca de 16 s de áudio
        self._stream = None
        self._kept_open = False
        self._listening = False
        self._overflowed = False

    @contextmanager
    def kept_open(self) -> Iterator[None]:
        self._open()
        self._kept_open = True
        try:
            yield
        finally:
            self._kept_open = False
            self._close()

    def __enter__(self) -> "Microphone":
        if self._stream is None:
            self._open()
        self._clear()
        self._listening = True
        return self

    def __exit__(self, *exc) -> None:
        self._listening = False
        if not self._kept_open:
            self._close()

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

    def _open(self) -> None:
        self._clear()
        self._stream = self._sd.InputStream(
            samplerate=SAMPLE_RATE,
            blocksize=FRAME_SAMPLES,
            channels=1,
            dtype="float32",
            device=self._device,
            callback=self._callback,
        )
        try:
            self._listening = True
            self._stream.start()
            self._wait_until_awake()
        except BaseException:
            self._close()
            raise
        finally:
            self._listening = False

    def _wait_until_awake(self) -> None:
        for count, frame in enumerate(self.frames(), start=1):
            awake = np.sqrt(np.mean(np.square(frame))) > self.AWAKE_LEVEL
            if (awake and count >= self.WAKE_MIN_FRAMES) or count >= self.WAKE_MAX_FRAMES:
                return

    def _close(self) -> None:
        stream, self._stream = self._stream, None
        if stream is not None:
            stream.close()

    def _clear(self) -> None:
        while not self._queue.empty():
            self._queue.get_nowait()

    def _callback(self, indata, frames, time_info, status) -> None:
        if not self._listening:
            return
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

    def transcribe(self, audio: np.ndarray) -> Transcription:
        segments, _ = self._model.transcribe(
            audio,
            language="pt",
            beam_size=5,
            initial_prompt=CONTEXT,
            condition_on_previous_text=False,
            # Sem novas tentativas: com pouca confiança, o Whisper sorteia palavras até "ouvir" algo.
            temperature=0.0,
        )
        kept = [s for s in segments if s.text.strip() and not (s.no_speech_prob > 0.6 and s.avg_logprob < -1.0)]
        text = " ".join(s.text.strip() for s in kept)
        if text.lower().strip(" .!") in _HALLUCINATIONS:
            return Transcription("")
        return Transcription(text, clear=all(map(_is_clear, kept)))


def _is_clear(segment) -> bool:
    return segment.avg_logprob >= MIN_CONFIDENCE and segment.compression_ratio <= MAX_COMPRESSION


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
    clear: bool
    audio_seconds: float
    transcription_seconds: float
    started_at: float = 0.0  # em time.monotonic(), quando a pessoa começou a falar
    partial: bool = False  # True se é só o começo de uma fala que ainda não terminou

    def log(self) -> None:
        log.info(
            "Fala transcrita: segundos_audio=%.1f segundos_transcricao=%.2f caracteres=%d clara=%s",
            self.audio_seconds,
            self.transcription_seconds,
            len(self.text),
            "sim" if self.clear else "não",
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

    def microphone_open(self) -> AbstractContextManager[None]:
        """Mantém o microfone aberto entre uma escuta e outra."""
        return self._microphone.kept_open()

    def listen_once(self, timeout: float = 8.0, on_ready: Callable[[], None] = lambda: None) -> str:
        """Espera alguém começar a falar (até `timeout` segundos) e transcreve a fala.

        Chama `on_ready` quando o microfone já está captando. Devolve "" se ninguém falou ou
        se não deu para entender.
        """
        with closing(self.utterances(timeout, on_ready)) as utterances:
            for heard in utterances:
                heard.log()
                return heard.text if heard.clear else ""
        return ""

    def utterances(
        self,
        timeout: float | None = None,
        on_ready: Callable[[], None] = lambda: None,
        early: Callable[[], bool] = lambda: False,
    ) -> Iterator[Heard]:
        """Transcreve uma fala após a outra, com o microfone aberto.

        Termina depois de `timeout` segundos sem ninguém falando (None espera para sempre).
        O que for dito durante uma transcrição fica na fila do microfone e não se perde.
        Enquanto `early` disser sim, o começo de cada fala também é entregue antes, sozinho.
        """
        with self._lock, self._microphone as microphone:
            if hasattr(self._vad, "reset"):
                self._vad.reset()
            segmenter = UtteranceSegmenter(self._threshold)
            waited = started_at = 0.0
            on_ready()
            for frame in microphone.frames():
                utterance = segmenter.push(frame, self._vad(frame))
                if segmenter.active and segmenter.length == 1:
                    started_at = time.monotonic()
                if utterance is not None:
                    yield self._transcribe(utterance, started_at)
                elif segmenter.active and segmenter.length == EARLY_FRAMES and early():
                    yield self._transcribe(segmenter.so_far(), started_at, partial=True)
                elif not segmenter.active and timeout is not None:
                    waited += FRAME_MS / 1000
                    if waited >= timeout:
                        return

    def _transcribe(self, audio: np.ndarray, started_at: float, partial: bool = False) -> Heard:
        started = time.monotonic()
        result = self._transcriber.transcribe(audio)
        seconds = time.monotonic() - started
        return Heard(result.text, result.clear, len(audio) / SAMPLE_RATE, seconds, started_at, partial)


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
