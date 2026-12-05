"""Formato único de mensagem, usado pelo terminal, pela voz e pela interface."""

from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum


class Role(StrEnum):
    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"


@dataclass(frozen=True)
class Message:
    role: Role
    content: str
    created_at: datetime = field(default_factory=lambda: datetime.now().astimezone())

    def to_ollama(self) -> dict[str, str]:
        return {"role": self.role.value, "content": self.content}


# Uma troca completa da conversa: a pergunta do usuário e tudo o que veio em resposta.
Turn = tuple[Message, ...]
