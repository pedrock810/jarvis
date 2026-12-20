"""Conversa só por voz: pedidos, perguntas de volta e interrupção, com escuta e voz simuladas."""

import logging
import threading
import time
from contextlib import nullcontext

import pytest

from core.hands_free import ACKNOWLEDGEMENT, NOT_UNDERSTOOD, HandsFree
from core.main import wait_until_warm
from voice.listener import Request
from voice.tts import Spoken


def wait_for(condition):
    deadline = time.monotonic() + 5
    while not condition():
        assert time.monotonic() < deadline, "a condição esperada não aconteceu"
        time.sleep(0.001)


class ScriptedListener:
    """Entrega os pedidos do roteiro. Uma função no roteiro roda naquele ponto. No fim, Ctrl+C."""

    microphone_open = nullcontext

    def __init__(self, *script):
        self.script = list(script)
        self.follow_ups = []

    def requests(self, answering):
        while self.script:
            step = self.script.pop(0)
            if callable(step):
                step()
            else:
                yield step
        raise KeyboardInterrupt

    def expect_follow_up(self, seconds=8.0):
        self.follow_ups.append(seconds)


class FakeSpeaker:
    """Com `hold`, continua falando até ser interrompido."""

    def __init__(self, hold=False, spoken=Spoken(5, 12)):
        self.hold = hold
        self.spoken = spoken
        self.said = []
        self.stops = 0

    def say(self, text):
        self.said.append(text)

    def stop(self):
        self.stops += 1
        self.hold = False
        spoken, self.spoken = self.spoken, Spoken(0, 0)
        return spoken

    def wait(self, timeout):
        if self.hold:
            time.sleep(0.001)
        return not self.hold


class FakeAssistant:
    def __init__(self):
        self.cuts = []

    def pause_reply(self, resume_at, heard):
        self.cuts.append((resume_at, heard))


class Conversation:
    """Um HandsFree com tudo simulado. `asked` são os pedidos que chegaram ao modelo."""

    def __init__(self, *script, speaker=None, respond=None):
        self.assistant = FakeAssistant()
        self.listener = ScriptedListener(*script)
        self.speaker = speaker
        self.asked = []
        self.respond = respond
        self.hands_free = HandsFree(self.assistant, self.listener, self._respond, speaker)

    def _respond(self, text, cancelled):
        self.asked.append(text)
        if self.respond:
            self.respond(text, cancelled)

    def idle(self):
        wait_for(lambda: not self.hands_free._busy())

    def run(self):
        self.hands_free.run()
        assert not self.hands_free._busy()
        return self


def test_answers_requests_until_ctrl_c(capsys):
    talk = Conversation(speaker=FakeSpeaker())
    talk.listener.script = [Request("oi"), talk.idle, Request("que horas são?"), talk.idle]

    assert talk.run().asked == ["oi", "que horas são?"]
    assert talk.assistant.cuts == []  # nada foi interrompido
    assert "Você (voz): que horas são?" in capsys.readouterr().out


def test_only_the_name_is_acknowledged_and_opens_the_follow_up():
    talk = Conversation(speaker=FakeSpeaker())
    talk.listener.script = [Request(""), talk.idle, Request("que horas são?"), talk.idle]
    talk.run()

    assert talk.speaker.said == [ACKNOWLEDGEMENT]
    assert talk.asked == ["que horas são?"]
    assert talk.listener.follow_ups == [0, 60, 8.0, 0]  # aberta enquanto pergunta, e 8 s depois


def test_what_was_not_understood_is_asked_again_a_few_times_and_never_reaches_the_model(capsys):
    talk = Conversation(speaker=FakeSpeaker())
    talk.listener.script = [Request("clavissão", clear=False), talk.idle] * 3
    talk.run()

    assert talk.speaker.said == [NOT_UNDERSTOOD] * 2
    assert talk.asked == []
    assert talk.listener.follow_ups[-1] == 0  # desistiu: o nome volta a ser necessário
    assert "clavissão" not in capsys.readouterr().out


@pytest.mark.parametrize(
    ("after_the_call", "asked", "said"),
    [
        (Request("pare"), ["conte uma história"], []),
        (Request("party!", clear=False), ["conte uma história"], []),
        (Request("que horas são?"), ["conte uma história", "que horas são?"], []),
        (Request(""), ["conte uma história"], [ACKNOWLEDGEMENT]),
    ],
)
def test_calling_him_stops_the_answer_at_once(after_the_call, asked, said, caplog):
    caplog.set_level(logging.INFO)
    talk = Conversation(speaker=FakeSpeaker(hold=True))

    def silent_before_the_sentence_ends():
        assert not talk.hands_free._busy()
        assert talk.speaker.stops

    talk.listener.script = [
        Request("conte uma história"),
        lambda: wait_for(lambda: talk.asked),
        Request("", final=False),
        silent_before_the_sentence_ends,
        after_the_call,
        talk.idle,
    ]
    talk.run()

    assert talk.asked == asked
    assert talk.speaker.said == said
    assert talk.assistant.cuts == [(5, 12)]  # retoma a frase cortada; no histórico, só o que falou
    assert "Resposta interrompida" in caplog.text
    assert "história" not in caplog.text


def test_interruption_also_stops_the_text_generation():
    stopped = threading.Event()

    def endless(text, cancelled):
        wait_for(cancelled)
        stopped.set()

    talk = Conversation(speaker=FakeSpeaker(), respond=endless)
    talk.listener.script = [Request("conte uma história"), lambda: wait_for(lambda: talk.asked), Request("pare")]
    talk.run()

    assert stopped.is_set()


def test_interrupting_the_acknowledgement_does_not_touch_the_history():
    talk = Conversation(speaker=FakeSpeaker(hold=True))
    talk.listener.script = [Request(""), lambda: wait_for(lambda: talk.speaker.said), Request("que horas são?"), talk.idle]
    talk.run()

    assert talk.asked == ["que horas são?"]
    assert talk.assistant.cuts == []


def test_without_a_voice_the_written_answer_stays_in_the_history():
    talk = Conversation(respond=lambda text, cancelled: wait_for(cancelled))
    talk.listener.script = [Request("conte uma história"), lambda: wait_for(lambda: talk.asked), Request("pare")]
    talk.run()

    assert talk.assistant.cuts == []


def test_first_ctrl_c_only_interrupts_the_answer():
    talk = Conversation(speaker=FakeSpeaker(hold=True))

    def ctrl_c():
        wait_for(lambda: talk.asked)
        raise KeyboardInterrupt

    talk.listener.script = [Request("conte uma história"), ctrl_c, Request("oi"), talk.idle]
    talk.run()

    assert talk.asked == ["conte uma história", "oi"]
    assert talk.assistant.cuts == [(5, 12)]


def test_microphone_errors_end_the_mode_with_a_message(capsys, caplog):
    def unplugged():
        raise OSError("microfone sumiu")

    Conversation(unplugged).run()

    assert "Não consegui ouvir" in capsys.readouterr().err
    assert any(r.exc_info for r in caplog.records)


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
