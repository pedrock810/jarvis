from dataclasses import FrozenInstanceError
from datetime import datetime

import pytest

from core.messages import Message, Role


def test_to_ollama_uses_plain_role_and_content():
    message = Message(Role.USER, "Olá, JARVIS")

    assert message.to_ollama() == {"role": "user", "content": "Olá, JARVIS"}


def test_created_at_is_local_and_timezone_aware():
    before = datetime.now().astimezone()
    message = Message(Role.ASSISTANT, "Pois não, Senhor.")
    after = datetime.now().astimezone()

    assert message.created_at.tzinfo is not None
    assert before <= message.created_at <= after


def test_role_given_as_text_is_converted():
    message = Message("assistant", "texto")

    assert message.role is Role.ASSISTANT
    assert message.to_ollama()["role"] == "assistant"


def test_unknown_role_is_rejected():
    with pytest.raises(ValueError):
        Message("robot", "texto")


def test_message_is_immutable():
    message = Message(Role.USER, "texto")

    with pytest.raises(FrozenInstanceError):
        message.content = "outro"
