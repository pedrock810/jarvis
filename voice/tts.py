"""Fala do JARVIS: transforma o texto das respostas em voz, localmente.

O texto chega em partes, enquanto o modelo escreve. Cada frase completa é sintetizada
e tocada em segundo plano, então o JARVIS começa a falar antes de terminar de escrever.

`SpeechEngine` é a interface do motor de voz: o PC usa o Kokoro, e outro dispositivo
(como o celular, no futuro) pode usar outra voz sem mudar o resto.
"""

import logging
import queue
import re
import threading
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import NamedTuple, Protocol

import numpy as np

from core.dates import MONTHS
from voice.audio import find_device

log = logging.getLogger(__name__)


class SpeechEngine(Protocol):
    sample_rate: int

    def synthesize(self, text: str) -> np.ndarray:
        """Devolve o áudio (float32, mono) da frase."""
        ...


class AudioPlayer(Protocol):
    def play(self, audio: np.ndarray, sample_rate: int, keep_playing: Callable[[], bool]) -> None:
        """Toca o áudio e só volta quando terminar, ou logo depois de `keep_playing` dizer não."""
        ...


class KokoroEngine:
    """Voz Kokoro, no processador. Não usa a placa de vídeo, que fica para o modelo de texto."""

    sample_rate = 24_000

    def __init__(self, model_path: Path, voices_path: Path, voice: str, speed: float):
        from kokoro_onnx import Kokoro

        self._kokoro = Kokoro(str(model_path), str(voices_path))
        if voice not in self._kokoro.get_voices():
            raise UnknownVoiceError(f"a voz '{voice}' não existe; as masculinas em português são pm_alex e pm_santa")
        self._voice = voice
        self._speed = speed

    def synthesize(self, text: str) -> np.ndarray:
        audio, _ = self._kokoro.create(text, voice=self._voice, speed=self._speed, lang="pt-br")
        return audio


class SoundDevicePlayer:
    """Toca o áudio em blocos pequenos, para que uma interrupção valha quase na hora."""

    BLOCK_FRAMES = 2048

    def __init__(self, device: str | None = None, sample_rate: int = 24_000):
        import sounddevice

        self._sd = sounddevice
        self._device = find_device(sounddevice, device, "output")
        # Falha já na partida, e não na primeira frase, se não houver saída de áudio.
        sounddevice.check_output_settings(device=self._device, samplerate=sample_rate, channels=1, dtype="float32")

    def play(self, audio: np.ndarray, sample_rate: int, keep_playing: Callable[[], bool]) -> None:
        data = np.ascontiguousarray(audio, dtype=np.float32).reshape(-1, 1)
        with self._sd.OutputStream(samplerate=sample_rate, channels=1, dtype="float32", device=self._device) as stream:
            for start in range(0, len(data), self.BLOCK_FRAMES):
                if not keep_playing():
                    stream.abort()  # descarta o que já estava no buffer da placa de som
                    return
                stream.write(data[start : start + self.BLOCK_FRAMES])


def start_speaker(config) -> "Speaker | None":
    """Prepara a voz do PC. Se algo falhar, avisa e devolve None: o JARVIS segue só por texto."""
    from voice.models import KOKORO_FILES, ModelDownloadError, ensure_files

    def announce(file) -> None:
        print(f"Baixando o modelo de voz {file.name} ({file.size / 1e6:.0f} MB), só desta vez...", flush=True)

    try:
        model, voices = ensure_files(KOKORO_FILES, config.models_dir, on_download=announce)
        engine = KokoroEngine(model, voices, config.tts_voice, config.tts_speed)
        player = SoundDevicePlayer(config.audio_output, engine.sample_rate)
    except ModelDownloadError as error:
        print(f"{error} O JARVIS seguirá só por texto.")
        return None
    except KeyboardInterrupt:
        print("\nDownload da voz cancelado. O JARVIS seguirá só por texto.")
        return None
    except Exception as error:
        log.exception("Não foi possível iniciar a voz")
        detail = f" ({error})" if isinstance(error, UnknownVoiceError) else ""
        print(f"Não consegui iniciar a voz{detail}. O JARVIS seguirá só por texto; os detalhes estão no log.")
        return None
    log.info("Voz iniciada: %s, velocidade %.2f", config.tts_voice, config.tts_speed)
    return Speaker(engine, player)


class UnknownVoiceError(ValueError):
    """O nome em JARVIS_TTS_VOICE não existe no modelo de voz."""


class Spoken(NamedTuple):
    """Até onde a fala chegou, em caracteres do texto recebido desde o último `stop()`."""

    start: int  # começo da frase que estava sendo falada, ou fim da última que terminou
    end: int  # fim dessa mesma frase


class Speaker:
    """Fila de fala em segundo plano: uma linha sintetiza a próxima frase enquanto outra toca.

    `stop()` descarta tudo o que estava na fila e interrompe a frase em andamento.
    """

    def __init__(self, engine: SpeechEngine, player: AudioPlayer):
        self._engine = engine
        self._player = player
        self._splitter = SentenceSplitter()
        self._texts: queue.Queue = queue.Queue()
        self._audios: queue.Queue = queue.Queue(maxsize=2)
        self._generation = 0
        self._spoken = Spoken(0, 0)
        self._pending = 0
        self._idle = threading.Condition()
        self._closed = False
        for target in (self._synthesis_loop, self._playback_loop):
            threading.Thread(target=target, daemon=True).start()

    @property
    def busy(self) -> bool:
        with self._idle:
            return self._pending > 0

    def feed(self, text: str) -> None:
        """Recebe uma parte da resposta. Frases completas entram na fila de fala."""
        splitter = self._splitter
        for sentence in splitter.push(text):
            self._enqueue(sentence, splitter.span)

    def flush(self) -> None:
        """Fala o que sobrou, ao fim da resposta."""
        splitter = self._splitter
        for sentence in splitter.flush():
            self._enqueue(sentence, splitter.span)

    def say(self, text: str) -> None:
        self.feed(text)
        self.flush()

    def stop(self) -> Spoken:
        """Cala a voz e devolve até onde ela chegou."""
        with self._idle:
            self._generation += 1
            self._splitter = SentenceSplitter()
            spoken, self._spoken = self._spoken, Spoken(0, 0)
        return spoken

    def wait(self, timeout: float | None = None) -> bool:
        """Espera terminar de falar. Devolve False se o tempo acabar antes."""
        with self._idle:
            return self._idle.wait_for(lambda: self._pending == 0, timeout)

    def close(self) -> None:
        self.stop()
        self._closed = True
        self._texts.put(None)

    def _enqueue(self, sentence: str, span: Spoken) -> None:
        with self._idle:
            self._pending += 1
            generation = self._generation
        self._texts.put((generation, sentence, span))

    def _done(self) -> None:
        with self._idle:
            self._pending -= 1
            self._idle.notify_all()

    def _current(self, generation: int) -> bool:
        with self._idle:
            return generation == self._generation and not self._closed

    def _mark_spoken(self, generation: int, span: Spoken) -> bool:
        with self._idle:
            if generation != self._generation or self._closed:
                return False
            self._spoken = span
            return True

    def _synthesis_loop(self) -> None:
        while (item := self._texts.get()) is not None:
            generation, sentence, span = item
            if not self._current(generation):
                self._done()
                continue
            try:
                audio = self._engine.synthesize(sentence)
            except Exception:
                log.exception("Falha ao sintetizar uma frase")
                self._done()
                continue
            self._audios.put((generation, audio, self._engine.sample_rate, span))
        self._audios.put(None)

    def _playback_loop(self) -> None:
        while (item := self._audios.get()) is not None:
            generation, audio, sample_rate, span = item
            try:
                if self._mark_spoken(generation, span):
                    # Cada frase pergunta se ainda vale: um stop() nunca se perde, nem se chegar
                    # no instante em que ela começa a tocar.
                    self._player.play(audio, sample_rate, lambda: self._current(generation))
                    self._mark_spoken(generation, Spoken(span.end, span.end))
            except Exception:
                log.exception("Falha ao tocar o áudio")
            finally:
                self._done()


class SentenceSplitter:
    """Junta as partes que chegam do modelo e separa frases completas, já limpas para fala.

    Uma frase termina em . ! ? … seguido de espaço, ou numa quebra de linha. Pontos dentro
    de números ("385.270.083") não quebram a frase, porque não vêm seguidos de espaço.
    """

    _BOUNDARY = re.compile(r"[.!?…]+[\"'”)]*\s+|\n+")
    # Uma frase muito longa demora para ser sintetizada e atrasa o primeiro som: passando
    # deste tamanho sem terminar, ela é falada em partes, cortada depois de uma vírgula.
    LONG_SENTENCE = 100
    _CLAUSE = re.compile(r"[,;:]\s+")

    def __init__(self):
        self._buffer = ""
        self.span = Spoken(0, 0)  # onde a última frase entregue começa e termina no texto

    def push(self, text: str) -> Iterator[str]:
        # Palavra por palavra: um texto que chega inteiro é dividido como se o modelo o escrevesse,
        # e uma frase longa também sai em partes.
        for word in re.findall(r"\S+\s*|\s+", text):
            self._buffer += word
            while (match := self._BOUNDARY.search(self._buffer)) or (match := self._long_clause()):
                sentence, self._buffer = self._buffer[: match.end()], self._buffer[match.end() :]
                self.span = Spoken(self.span.end, self.span.end + len(sentence))
                if cleaned := clean_for_speech(sentence):
                    yield cleaned

    def _long_clause(self) -> re.Match | None:
        if len(self._buffer) < self.LONG_SENTENCE:
            return None
        clauses = [m for m in self._CLAUSE.finditer(self._buffer) if m.start() >= 30]
        return clauses[-1] if clauses else None

    def flush(self) -> Iterator[str]:
        sentence, self._buffer = self._buffer, ""
        self.span = Spoken(self.span.end, self.span.end + len(sentence))
        if cleaned := clean_for_speech(sentence):
            yield cleaned


_EMOJI = re.compile(
    "[\U0001f000-\U0001faff\U00002600-\U000027bf\U0000fe0f\U0000200d\U00002b00-\U00002bff]+"
)
_URL = re.compile(r"https?://\S+?(?=[.,;:!?)]*(?:\s|$))")  # sem a pontuação que vem depois


def clean_for_speech(text: str) -> str:
    """Tira do texto o que não deve ser lido em voz alta: markdown, emojis, marcadores e links."""
    text = re.sub(r"```.*?```", " ", text, flags=re.S)
    text = _URL.sub("o link", text)
    text = _EMOJI.sub("", text)
    text = re.sub(r"^\s*#+\s*", "", text, flags=re.M)  # títulos
    text = re.sub(r"^\s*[-*•]\s+", "", text, flags=re.M)  # marcadores de lista
    text = re.sub(r"^\s*(\d+)[.)]\s+", r"\1, ", text, flags=re.M)  # listas numeradas
    text = re.sub(r"[*_`]+", "", text)  # negrito, itálico e código
    text = _spoken_formats(text)
    text = re.sub(r"\s+", " ", text).strip()
    return text if re.search(r"\w", text) else ""


def _spoken_formats(text: str) -> str:
    """Escreve horas, datas e valores em reais do jeito que se falam, para a voz não errar."""

    def money(match: re.Match) -> str:
        whole, cents = match.group(1), match.group(2)
        spoken = f"{whole} {'real' if whole == '1' else 'reais'}"
        if cents and cents != "00":
            spoken += f" e {int(cents)} {'centavo' if cents == '01' else 'centavos'}"
        return spoken

    def date(match: re.Match) -> str:
        day, month, year = match.group(1, 2, 3) if match.group(1) else (*match.group(4, 5), None)
        day, month = int(day), int(month)
        if not (1 <= day <= 31 and 1 <= month <= 12):
            return match.group(0)
        spoken = f"{'primeiro' if day == 1 else day} de {MONTHS[month - 1]}"
        return f"{spoken} de {year}" if year else spoken

    def time(match: re.Match) -> str:
        hours, minutes = int(match.group(1)), int(match.group(2))
        if minutes == 0:
            return f"{hours} {'hora' if hours == 1 else 'horas'}"
        return f"{hours} e {minutes}"

    text = re.sub(r"R\$\s?(\d{1,3}(?:\.\d{3})*|\d+)(?:,(\d{2}))?\b", money, text)
    # Com ano, ou dia e mês com dois dígitos: "1/2" continua sendo uma fração.
    text = re.sub(r"\b(\d{1,2})/(\d{1,2})/(\d{4})\b|\b(\d{2})/(\d{2})\b", date, text)
    return re.sub(r"\b([01]?\d|2[0-3])[:h]([0-5]\d)\b", time, text)
