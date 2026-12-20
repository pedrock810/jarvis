import logging
from pathlib import Path

from ai.ollama_client import OllamaError
from core.main import reply
from voice.tts import Spoken

LOG_FILE = Path("data/logs/jarvis.log")


class FailingAssistant:
    def __init__(self, error):
        self.error = error
        self.paused_at = []

    def ask(self, text):
        yield "Um mo"
        raise self.error

    def pause_reply(self, resume_at):
        self.paused_at.append(resume_at)


def test_unexpected_error_is_logged_and_does_not_crash(capsys, caplog):
    reply(FailingAssistant(RuntimeError("falha interna")), "Olá", LOG_FILE)

    assert "Ocorreu um erro inesperado" in capsys.readouterr().err
    record = next(r for r in caplog.records if r.levelno == logging.ERROR)
    assert record.exc_info and "falha interna" in caplog.text


def test_ollama_error_is_shown_to_the_user(capsys):
    reply(FailingAssistant(OllamaError("Não consegui falar com o Ollama")), "Olá", LOG_FILE)

    assert "Não consegui falar com o Ollama" in capsys.readouterr().err


def test_ctrl_c_interrupts_only_the_reply(capsys):
    reply(FailingAssistant(KeyboardInterrupt()), "Olá", LOG_FILE)

    assert "(resposta interrompida)" in capsys.readouterr().out


class RecordingSpeaker:
    def __init__(self):
        self.events = []

    def feed(self, text):
        self.events.append(("feed", text))

    def flush(self):
        self.events.append(("flush",))

    def stop(self):
        self.events.append(("stop",))
        return Spoken(5, 12)


class ScriptedAssistant:
    def ask(self, text):
        yield "Boa tarde, "
        yield "Senhor."


def test_reply_is_spoken_while_it_is_written(capsys):
    speaker = RecordingSpeaker()

    reply(ScriptedAssistant(), "Olá", LOG_FILE, speaker)

    assert speaker.events == [("stop",), ("feed", "Boa tarde, "), ("feed", "Senhor."), ("flush",)]
    assert "Boa tarde, Senhor." in capsys.readouterr().out


def test_cancelled_reply_stops_writing_and_speaking(capsys):
    speaker = RecordingSpeaker()
    answers = iter([False, True])

    reply(ScriptedAssistant(), "Olá", LOG_FILE, speaker, cancelled=lambda: next(answers))

    assert speaker.events == [("stop",), ("feed", "Boa tarde, ")]
    out = capsys.readouterr().out
    assert "Senhor." not in out and "(resposta interrompida)" in out


def test_interrupted_reply_also_stops_speaking():
    speaker = RecordingSpeaker()

    assistant = FailingAssistant(KeyboardInterrupt())
    reply(assistant, "Olá", LOG_FILE, speaker)

    assert speaker.events[:3] == [("stop",), ("feed", "Um mo"), ("stop",)]
    assert assistant.paused_at == [5]  # um "continue" retoma daí


def test_warm_up_errors_never_reach_the_user(capsys, caplog):
    from core.main import warm_up

    class BrokenAssistant:
        def warm_up(self):
            raise RuntimeError("falha interna")

    warm_up(BrokenAssistant())

    captured = capsys.readouterr()
    assert captured.out == captured.err == ""
    assert any(r.exc_info for r in caplog.records)
