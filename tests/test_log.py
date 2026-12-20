import logging

import pytest

from core.config import Config
from core.log import setup_logging


@pytest.fixture
def restore_logging():
    root = logging.getLogger()
    handlers, level = root.handlers[:], root.level
    yield
    for handler in root.handlers[:]:
        root.removeHandler(handler)
        handler.close()
    for handler in handlers:
        root.addHandler(handler)
    root.setLevel(level)


def test_writes_to_log_file_at_configured_level(tmp_path, restore_logging):
    log_file = tmp_path / "logs" / "jarvis.log"
    setup_logging(Config(log_file=log_file, log_level="WARNING"))

    logging.getLogger("jarvis.test").info("não deve aparecer")
    logging.getLogger("jarvis.test").warning("aviso registrado")

    content = log_file.read_text(encoding="utf-8")
    assert "aviso registrado" in content
    assert "não deve aparecer" not in content


def test_noisy_libraries_only_log_warnings(tmp_path, restore_logging):
    setup_logging(Config(log_file=tmp_path / "jarvis.log", log_level="DEBUG"))

    assert logging.getLogger("httpx").getEffectiveLevel() == logging.WARNING
    assert logging.getLogger("httpcore").getEffectiveLevel() == logging.WARNING
    # Registrava cada fala ouvida, mesmo as que não eram para o JARVIS.
    assert logging.getLogger("faster_whisper").getEffectiveLevel() == logging.WARNING
