"""Modo mãos-livres: quem é chamado, o que é ignorado e a espera depois de só "JARVIS"."""

import logging
from contextlib import contextmanager, nullcontext

import numpy as np
import pytest

from core.main import hands_free, wait_until_warm
from voice.listener import Request, WakeListener, addressed
from voice.stt import FRAME_SAMPLES, Microphone, SpeechInput, Transcription


@pytest.mark.parametrize(
    ("text", "request_"),
    [
        ("Jarvis, que horas são?", "que horas são?"),
        ("Jarvis estou com fome.", "estou com fome."),
        ("JARVIS! Apague a luz.", "Apague a luz."),
        ("Ai, Jarvis, quanto é 12 vezes 8?", "quanto é 12 vezes 8?"),
        ("Aí Jarvis, que dia é hoje?", "que dia é hoje?"),
        ("Ei Jarvis, boa noite!", "boa noite!"),
        ("Hey, Jarvis. Oi", "Oi"),
        ("Às Jarvis, quanto é 12 vezes 8?", "quanto é 12 vezes 8?"),
        ("As Jarvis que horas são?", "que horas são?"),
        ("Ais Jarvis, que horas são?", "que horas são?"),
        ("Em Jarvis, boa noite!", "boa noite!"),
        ("E Jarvis, que dia é hoje?", "que dia é hoje?"),
        ("Jarvis", ""),
        ("Ai, Jarvis!", ""),
    ],
)
def test_calls_by_name_become_requests(text, request_):
    assert addressed(text) == request_


@pytest.mark.parametrize(
    "text",
    ["", "Que horas são?", "Ontem eu falei com o Jarvis.", "O Jarvis é muito útil.", "E o Jarvis, funciona?", "Javissim", "Jarvisim", "Já vi isso."],
)
def test_other_speech_is_not_for_him(text):
    assert addressed(text) is None


SPEECH, QUIET = [0.9] * 20, [0.0] * 40


class FakeMicrophone:
    """Cada escuta toca o próximo trecho do roteiro. `open` diz se ele está escutando."""

    def __init__(self, *sessions):
        self.sessions = list(sessions)
        self.open = False
        self.kept = []

    @contextmanager
    def kept_open(self):
        self.kept.append("aberto")
        yield
        self.kept.append("fechado")

    def __enter__(self):
        self.open = True
        return self

    def __exit__(self, *exc):
        self.open = False

    def frames(self):
        if not self.sessions:
            raise KeyboardInterrupt  # fim do roteiro: o usuário aperta Ctrl+C
        for probability in self.sessions.pop(0):
            yield np.full(FRAME_SAMPLES, probability, dtype=np.float32)


class FakeTranscriber:
    """Um "?" no começo do texto marca uma transcrição sem confiança."""

    def __init__(self, *texts):
        self.texts = list(texts)

    def transcribe(self, audio):
        text = self.texts.pop(0)
        return Transcription(text.removeprefix("?"), clear=not text.startswith("?"))


def make_listener(sessions, texts):
    microphone = FakeMicrophone(*sessions)
    return WakeListener(SpeechInput(microphone, lambda f: float(f[0]), FakeTranscriber(*texts))), microphone


def test_ignores_everything_until_the_name_and_leaves_no_trace(caplog, capsys):
    caplog.set_level(logging.DEBUG)
    listener, microphone = make_listener([(SPEECH + QUIET) * 3], ["minha senha", "", "Jarvis, segredo"])

    assert listener.wait_for_request() == Request("segredo")

    assert not microphone.open
    assert len([r for r in caplog.records if "Fala transcrita" in r.message]) == 1  # só a que era para ele
    assert "senha" not in caplog.text and "segredo" not in caplog.text
    captured = capsys.readouterr()
    assert captured.out == captured.err == ""


def test_waits_for_the_name_without_a_time_limit():
    listener, _ = make_listener([[0.0] * 5000 + SPEECH + QUIET], ["Jarvis, oi"])

    assert listener.wait_for_request() == Request("oi")


def test_follow_up_does_not_need_the_name():
    for text in ("que horas são?", "Jarvis, que horas são?"):
        listener, _ = make_listener([SPEECH + QUIET], [text])
        assert listener.wait_for_follow_up() == Request("que horas são?")


def test_follow_up_gives_up_after_the_time_limit():
    listener, _ = make_listener([[0.0] * 260 + SPEECH + QUIET], ["tarde demais"])

    assert listener.wait_for_follow_up(timeout=8.0) is None  # 260 quadros de 32 ms: 8,3 s


class Assistant:
    def __init__(self):
        self.asked = []

    def ask(self, text):
        self.asked.append(text)
        yield "Pronto, Senhor."


class FakeSpeaker:
    """Confere que ninguém está escutando enquanto o JARVIS fala."""

    def __init__(self, microphone):
        self.microphone = microphone
        self.said = []

    def feed(self, text):
        assert not self.microphone.open
        self.said.append(text)

    say = feed

    def flush(self):
        pass

    def stop(self):
        pass

    def wait(self, timeout=None):
        assert not self.microphone.open
        return True


def converse(sessions, texts, tmp_path):
    listener, microphone = make_listener(sessions, texts)
    assistant, speaker = Assistant(), FakeSpeaker(microphone)
    hands_free(assistant, listener, tmp_path / "jarvis.log", speaker)
    return assistant.asked, speaker.said


def test_conversation_by_voice_until_ctrl_c(tmp_path, capsys):
    asked, said = converse([SPEECH + QUIET] * 2, ["Jarvis, oi", "Jarvis, que horas são?"], tmp_path)

    assert asked == ["oi", "que horas são?"]
    assert said == ["Pronto, Senhor."] * 2
    assert "Você (voz): que horas são?" in capsys.readouterr().out


def test_only_the_name_is_acknowledged_and_the_next_speech_is_the_request(tmp_path):
    asked, said = converse([SPEECH + QUIET] * 2, ["Jarvis", "que horas são?"], tmp_path)

    assert asked == ["que horas são?"]
    assert said == ["Pois não, Senhor?", "Pronto, Senhor."]


def test_what_was_not_understood_is_asked_again_and_never_reaches_the_model(tmp_path, capsys):
    asked, said = converse([SPEECH + QUIET] * 3, ["?Jarvis, clavissão", "?Tchau, pessoal!", "que horas são?"], tmp_path)

    assert asked == ["que horas são?"]
    assert said == ["Não entendi, Senhor. Pode repetir?"] * 2 + ["Pronto, Senhor."]
    assert "clavissão" not in capsys.readouterr().out


def test_the_name_alone_is_a_call_even_when_barely_heard(tmp_path):
    asked, said = converse([SPEECH + QUIET] * 2, ["?Jarvis", "oi"], tmp_path)

    assert asked == ["oi"]
    assert said[0] == "Pois não, Senhor?"


def test_stops_asking_after_a_few_tries_and_needs_the_name_again(tmp_path):
    sessions = [SPEECH + QUIET] * 3 + [(SPEECH + QUIET) * 2]

    asked, said = converse(sessions, ["?Jarvis, a", "?b", "?c", "sem o nome", "Jarvis, oi"], tmp_path)

    assert asked == ["oi"]
    assert len(said) == 3  # dois pedidos para repetir e a resposta


def test_unclear_speech_without_the_name_is_ignored(tmp_path):
    asked, said = converse([(SPEECH + QUIET) * 2], ["?vozes ao longe", "Jarvis, oi"], tmp_path)

    assert asked == ["oi"]
    assert said == ["Pronto, Senhor."]


def test_after_the_time_limit_the_name_is_needed_again(tmp_path):
    sessions = [SPEECH + QUIET, [0.0] * 260, (SPEECH + QUIET) * 2]

    asked, _ = converse(sessions, ["Jarvis", "conversa na sala", "Jarvis, oi"], tmp_path)

    assert asked == ["oi"]


def test_microphone_errors_end_the_mode_with_a_message(tmp_path, capsys, caplog):
    class BrokenListener:
        microphone_open = nullcontext

        def wait_for_request(self):
            raise OSError("microfone sumiu")

    hands_free(Assistant(), BrokenListener(), tmp_path / "jarvis.log")

    assert "Não consegui ouvir" in capsys.readouterr().err
    assert any(r.exc_info for r in caplog.records)


def test_ctrl_c_while_speaking_only_silences(tmp_path):
    class InterruptedSpeaker(FakeSpeaker):
        stops = 0

        def wait(self, timeout=None):
            raise KeyboardInterrupt

        def stop(self):
            self.stops += 1

    listener, microphone = make_listener([SPEECH + QUIET] * 2, ["Jarvis, oi", "Jarvis, e aí?"])
    assistant, speaker = Assistant(), InterruptedSpeaker(microphone)

    hands_free(assistant, listener, tmp_path / "jarvis.log", speaker)

    assert assistant.asked == ["oi", "e aí?"]
    assert speaker.stops == 4  # em cada pedido: antes de responder e no Ctrl+C


def test_unplugged_microphone_is_reported_instead_of_waiting_forever(monkeypatch):
    import queue

    class SilentQueue:
        def get(self, timeout):
            raise queue.Empty

    microphone = Microphone.__new__(Microphone)
    microphone._stream, microphone._queue = object(), SilentQueue()

    with pytest.raises(OSError):
        next(microphone.frames())


def test_waits_for_the_model_before_saying_it_is_ready(capsys):
    class Warming:
        checks = 3

        def is_alive(self):
            self.checks -= 1
            return self.checks > 0

        def join(self, timeout):
            assert timeout < 1

    assert wait_until_warm(Warming())
    assert "Preparando o modelo" in capsys.readouterr().out

    class GivesUp(Warming):
        def join(self, timeout):
            raise KeyboardInterrupt

    assert not wait_until_warm(GivesUp())
