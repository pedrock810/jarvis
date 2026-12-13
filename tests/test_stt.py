"""Escuta: corte das falas, fluxo até o texto e filtro de alucinações, com áudio simulado."""

import logging
from types import SimpleNamespace

import numpy as np
import pytest

from core.main import hear
from voice.stt import FRAME_SAMPLES, SpeechInput, UtteranceSegmenter, WhisperTranscriber

SPEECH, QUIET, BETWEEN = 0.9, 0.0, 0.4  # BETWEEN: abaixo do limiar, mas acima da histerese


def frame(marker: float) -> np.ndarray:
    return np.full(FRAME_SAMPLES, marker, dtype=np.float32)


def run(segmenter, probabilities):
    """Passa quadros numerados pelo segmentador e devolve as falas, como listas de números."""
    utterances = []
    for index, probability in enumerate(probabilities):
        if (audio := segmenter.push(frame(index), probability)) is not None:
            utterances.append(audio[::FRAME_SAMPLES].astype(int).tolist())
    return utterances


def test_utterance_ends_after_silence_and_keeps_a_little_audio_from_before():
    probabilities = [QUIET] * 20 + [SPEECH] * 30 + [QUIET] * 40

    (utterance,) = run(UtteranceSegmenter(silence_ms=800, preroll_ms=300), probabilities)

    assert utterance[0] == 20 - 10  # 300 ms antes do início: 10 quadros de 32 ms
    assert 49 in utterance  # a fala inteira
    assert utterance[-1] < 49 + 25  # termina logo depois do silêncio, sem o silêncio inteiro


def test_short_noises_are_ignored():
    assert run(UtteranceSegmenter(min_speech_ms=250), [QUIET] * 5 + [SPEECH] * 3 + [QUIET] * 40) == []


def test_brief_dips_do_not_end_the_utterance():
    probabilities = [SPEECH] * 20 + [BETWEEN] * 40 + [SPEECH] * 20 + [QUIET] * 40

    assert len(run(UtteranceSegmenter(silence_ms=800), probabilities)) == 1


def test_two_utterances_separated_by_silence():
    probabilities = ([SPEECH] * 20 + [QUIET] * 40) * 2

    assert len(run(UtteranceSegmenter(silence_ms=800), probabilities)) == 2


def test_very_long_speech_is_cut():
    (utterance,) = run(UtteranceSegmenter(max_seconds=2.0), [SPEECH] * 100)

    assert len(utterance) == int(2000 / 32)


class FakeMicrophone:
    def __init__(self, probabilities):
        self.probabilities = probabilities
        self.open = False

    def __enter__(self):
        self.open = True
        return self

    def __exit__(self, *exc):
        self.open = False

    def frames(self):
        for probability in self.probabilities:
            yield frame(probability)


class FakeTranscriber:
    def __init__(self, text):
        self.text = text
        self.heard = []

    def transcribe(self, audio):
        self.heard.append(len(audio))
        return self.text


def speech_input(probabilities, text="Que horas são, Jarvis?"):
    microphone = FakeMicrophone(probabilities)
    transcriber = FakeTranscriber(text)
    # O "VAD" simulado lê a probabilidade gravada no próprio quadro.
    return SpeechInput(microphone, lambda f: float(f[0]), transcriber), microphone, transcriber


def test_listen_once_transcribes_the_first_utterance():
    listener, microphone, transcriber = speech_input([QUIET] * 5 + [SPEECH] * 20 + [QUIET] * 40)

    assert listener.listen_once() == "Que horas são, Jarvis?"
    assert len(transcriber.heard) == 1
    assert not microphone.open


def test_listen_once_gives_up_when_nobody_speaks():
    listener, _, transcriber = speech_input([QUIET] * 400)

    assert listener.listen_once(timeout=2.0) == ""
    assert transcriber.heard == []


def test_what_was_heard_never_goes_to_the_log(caplog):
    caplog.set_level(logging.DEBUG)
    listener, _, _ = speech_input([SPEECH] * 20 + [QUIET] * 40, text="minha senha secreta")

    listener.listen_once()

    assert "Fala transcrita" in caplog.text
    assert "secreta" not in caplog.text


def whisper_returning(*segments):
    transcriber = WhisperTranscriber.__new__(WhisperTranscriber)
    fake = [SimpleNamespace(text=t, no_speech_prob=p, avg_logprob=lp) for t, p, lp in segments]
    transcriber._model = SimpleNamespace(transcribe=lambda audio, **options: (iter(fake), None))
    return transcriber


@pytest.mark.parametrize(
    ("segments", "expected"),
    [
        ([(" Jarvis, que horas são?", 0.01, -0.2)], "Jarvis, que horas são?"),
        ([(" Jarvis,", 0.01, -0.2), (" apaga a luz.", 0.02, -0.3)], "Jarvis, apaga a luz."),
        ([(" Obrigado por assistir!", 0.9, -1.5)], ""),
        ([(" Legendas pela comunidade Amara.org", 0.2, -0.5)], ""),
        ([(" Jarvis.", 0.01, -0.2), (" hmm", 0.95, -1.8)], "Jarvis."),
    ],
)
def test_whisper_hallucinations_are_dropped(segments, expected):
    assert whisper_returning(*segments).transcribe(np.zeros(16_000, dtype=np.float32)) == expected


class ScriptedSpeechInput:
    def __init__(self, result):
        self.result = result

    def listen_once(self):
        if isinstance(self.result, BaseException):
            raise self.result
        return self.result


def test_hear_shows_and_returns_what_was_understood(capsys):
    assert hear(ScriptedSpeechInput("Jarvis, que horas são?")) == "Jarvis, que horas são?"
    assert "Você (voz): Jarvis, que horas são?" in capsys.readouterr().out


def test_hear_handles_silence_and_ctrl_c(capsys):
    assert hear(ScriptedSpeechInput("")) is None
    assert "Não ouvi nada" in capsys.readouterr().out

    assert hear(ScriptedSpeechInput(KeyboardInterrupt())) is None
    assert "(escuta cancelada)" in capsys.readouterr().out


def test_hear_reports_microphone_errors(capsys, caplog):
    assert hear(ScriptedSpeechInput(OSError("microfone sumiu"))) is None
    assert "Não consegui ouvir" in capsys.readouterr().err
    assert any(r.exc_info for r in caplog.records)


class FakeDownloads:
    """Simula o download_model do faster-whisper: `cached` diz se o modelo já está no disco."""

    def __init__(self, cached, network_error=None):
        self.cached = cached
        self.network_error = network_error
        self.calls = []

    def __call__(self, model, cache_dir=None, local_files_only=False):
        self.calls.append("local" if local_files_only else "online")
        if local_files_only and not self.cached:
            raise FileNotFoundError(model)
        if not local_files_only and self.network_error:
            raise self.network_error
        return f"{cache_dir}/{model}"


@pytest.fixture
def whisper_setup(monkeypatch):
    import faster_whisper
    import faster_whisper.utils

    loaded = []
    monkeypatch.setattr(faster_whisper, "WhisperModel", lambda path, **options: loaded.append(path) or object())

    def setup(downloads):
        monkeypatch.setattr(faster_whisper.utils, "download_model", downloads)
        return loaded

    return setup


def test_downloaded_model_loads_without_internet(whisper_setup, tmp_path):
    downloads = FakeDownloads(cached=True)
    loaded = whisper_setup(downloads)
    announced = []

    WhisperTranscriber("small", tmp_path, on_download=announced.append)

    assert downloads.calls == ["local"]
    assert loaded == [f"{tmp_path / 'whisper'}/small"]  # carregado pela pasta, não pelo nome
    assert announced == []


def test_missing_model_is_announced_and_downloaded_once(whisper_setup, tmp_path):
    downloads = FakeDownloads(cached=False)
    whisper_setup(downloads)
    announced = []

    WhisperTranscriber("small", tmp_path, on_download=announced.append)

    assert downloads.calls == ["local", "online"]
    assert announced == ["small"]


def test_network_failure_while_downloading_is_explained(whisper_setup, tmp_path, monkeypatch, capsys):
    whisper_setup(FakeDownloads(cached=False, network_error=ConnectionResetError(10054, "conexão derrubada")))
    monkeypatch.setattr("voice.stt.Microphone", lambda device: object())
    config = SimpleNamespace(microphone=None, stt_model="small", models_dir=tmp_path, vad_threshold=0.5)

    from voice.stt import start_speech_input

    assert start_speech_input(config) is None
    out = capsys.readouterr().out
    assert "Não consegui baixar o modelo de reconhecimento de voz. Verifique a internet." in out
    assert out.count("Não consegui") == 1
