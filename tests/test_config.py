import pytest

from core.config import ConfigError, load_config


@pytest.mark.parametrize(
    ("name", "value", "field", "expected"),
    [
        ("JARVIS_TIMEOUT", "45", "timeout_seconds", 45.0),
        ("JARVIS_TIMEOUT", "2.5", "timeout_seconds", 2.5),
        ("JARVIS_LOG_LEVEL", "debug", "log_level", "DEBUG"),
        ("JARVIS_THINK", "sim", "think", True),
        ("JARVIS_CONTEXT_TOKENS", "8192", "context_tokens", 8192),
    ],
)
def test_valid_values(monkeypatch, name, value, field, expected):
    monkeypatch.setenv(name, value)

    assert getattr(load_config(), field) == expected


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("JARVIS_TIMEOUT", "0"),
        ("JARVIS_TIMEOUT", "-5"),
        ("JARVIS_TIMEOUT", "rápido"),
        ("JARVIS_LOG_LEVEL", "verbose"),
        ("JARVIS_THINK", "talvez"),
        ("JARVIS_CONTEXT_TOKENS", "muito"),
    ],
)
def test_invalid_values_are_reported(monkeypatch, name, value):
    monkeypatch.setenv(name, value)

    with pytest.raises(ConfigError, match=f"Valor inválido para {name}"):
        load_config()
