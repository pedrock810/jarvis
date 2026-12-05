"""Formato único de mensagem, usado pelo terminal, pela voz e pela interface."""

from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum
from typing import Any


class Role(StrEnum):
    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"
    TOOL = "tool"


@dataclass(frozen=True)
class ToolCall:
    """Pedido do modelo para executar uma ferramenta."""

    name: str
    arguments: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        # O modelo às vezes manda argumentos malformados; trata como "sem argumentos válidos".
        if not isinstance(self.arguments, dict):
            object.__setattr__(self, "arguments", {})

    def to_ollama(self) -> dict[str, Any]:
        return {"function": {"name": self.name, "arguments": self.arguments}}


@dataclass(frozen=True)
class Message:
    role: Role
    content: str
    created_at: datetime = field(default_factory=lambda: datetime.now().astimezone())
    # Só em respostas do assistente que pedem ferramentas.
    tool_calls: tuple[ToolCall, ...] = ()
    # Só em resultados de ferramenta: qual ferramenta produziu este conteúdo.
    tool_name: str | None = None

    def __post_init__(self):
        # Aceita o papel como texto (por exemplo, ao ler mensagens guardadas) e rejeita papéis inválidos.
        object.__setattr__(self, "role", Role(self.role))
        object.__setattr__(self, "tool_calls", tuple(self.tool_calls))

    def to_ollama(self) -> dict[str, Any]:
        message: dict[str, Any] = {"role": self.role.value, "content": self.content}
        if self.tool_calls:
            message["tool_calls"] = [call.to_ollama() for call in self.tool_calls]
        if self.tool_name:
            message["tool_name"] = self.tool_name
        return message


# Uma troca completa da conversa: a pergunta do usuário e tudo o que veio em resposta.
Turn = tuple[Message, ...]
