"""Escuta do modo mãos-livres: o que é para o JARVIS, o que é descartado e o aviso antecipado."""

import logging
from contextlib import nullcontext

import numpy as np
import pytest

from voice.listener import Request, WakeListener, addressed, is_stop_order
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


@pytest.mark.parametrize(
    "text",
    ["pare", "pare!", "Para.", "pode parar.", "para de falar, por favor", "chega", "já chega.", "Silêncio.",
     "fica quieto.", "cala a boca.", "party!", "parã."],
)
def test_orders_that_only_silence_him(text):
    assert is_stop_order(text)


@pytest.mark.parametrize("text", ["", "pare o carro onde?", "para onde vai o rio?", "Paris fica onde?", "chega de saudade é de quem?"])
def test_requests_that_look_like_stop_orders(text):
    assert not is_stop_order(text)


SPEECH, QUIET = [0.9] * 20, [0.0] * 40


class FakeMicrophone:
    def __init__(self, probabilities):
        self.probabilities = probabilities

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        pass

    kept_open = nullcontext

    def frames(self):
        for probability in self.probabilities:
            yield np.full(FRAME_SAMPLES, probability, dtype=np.float32)


class FakeTranscriber:
    """Um "?" no começo do texto marca uma transcrição sem confiança."""

    def __init__(self, *texts):
        self.texts = list(texts)

    def transcribe(self, audio):
        text = self.texts.pop(0)
        return Transcription(text.removeprefix("?"), clear=not text.startswith("?"))


def make_listener(probabilities, *texts):
    return WakeListener(SpeechInput(FakeMicrophone(probabilities), lambda f: float(f[0]), FakeTranscriber(*texts)))


def test_ignores_everything_without_the_name_and_leaves_no_trace(caplog, capsys):
    caplog.set_level(logging.DEBUG)
    listener = make_listener((SPEECH + QUIET) * 4, "minha senha", "", "?vozes ao longe", "Jarvis, segredo")

    assert list(listener.requests()) == [Request("segredo")]

    assert len([r for r in caplog.records if "Fala transcrita" in r.message]) == 1  # só a que era para ele
    assert "senha" not in caplog.text and "segredo" not in caplog.text
    captured = capsys.readouterr()
    assert captured.out == captured.err == ""


def test_follow_up_does_not_need_the_name_but_only_once():
    listener = make_listener((SPEECH + QUIET) * 3, "que horas são?", "conversa na sala", "Jarvis, oi")
    listener.expect_follow_up(8)
    requests = listener.requests()

    assert next(requests) == Request("que horas são?")
    listener.expect_follow_up(0)
    assert next(requests) == Request("oi")


def test_follow_up_expires(monkeypatch):
    now = [100.0]
    monkeypatch.setattr("voice.listener.time.monotonic", lambda: now[0])
    listener = make_listener((SPEECH + QUIET) * 2, "tarde demais", "Jarvis, oi")
    listener.expect_follow_up(8)
    now[0] += 8.1

    assert list(listener.requests()) == [Request("oi")]


def test_unclear_speech_is_marked_but_the_name_alone_is_always_a_call():
    listener = make_listener((SPEECH + QUIET) * 2, "?Jarvis, clavissão", "?Jarvis")

    assert list(listener.requests()) == [Request("clavissão", clear=False), Request("")]


def test_call_is_announced_early_only_while_he_answers():
    texts = ["Jarvis", "Jarvis, que horas são?"]

    assert list(make_listener(SPEECH + QUIET, *texts).requests(answering=lambda: True)) == [
        Request("", final=False),
        Request("que horas são?"),
    ]
    assert list(make_listener(SPEECH + QUIET, texts[1]).requests()) == [Request("que horas são?")]


def test_early_check_ignores_other_speech():
    listener = make_listener(SPEECH + QUIET, "Vamos jan", "Vamos jantar?")

    assert list(listener.requests(answering=lambda: True)) == []


def test_he_asks_what_it_was_if_the_call_is_not_confirmed_at_the_end():
    listener = make_listener((SPEECH + QUIET) * 2, "Jarvis", "já vi isso", "outra", "outra conversa")

    assert list(listener.requests(answering=lambda: True)) == [Request("", final=False), Request("")]


def test_unplugged_microphone_is_reported_instead_of_waiting_forever(monkeypatch):
    import queue

    class SilentQueue:
        def get(self, timeout):
            raise queue.Empty

    microphone = Microphone.__new__(Microphone)
    microphone._stream, microphone._queue = object(), SilentQueue()

    with pytest.raises(OSError):
        next(microphone.frames())
