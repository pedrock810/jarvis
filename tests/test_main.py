import logging
from pathlib import Path

from ai.ollama_client import OllamaError
from core.main import reply

LOG_FILE = Path("data/logs/jarvis.log")


class FailingAssistant:
    def __init__(self, error):
        self.error = error

    def ask(self, text):
        yield "Um mo"
        raise self.error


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
