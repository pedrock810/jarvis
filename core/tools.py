"""Ferramentas que o modelo pode pedir ao JARVIS para executar.

Cada ferramenta tem nome, descrição e parâmetros (em JSON Schema), que o modelo recebe,
e uma função, que o JARVIS executa quando o modelo pede.
"""

import inspect
import logging
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import Any

from core.messages import ToolCall

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    handler: Callable[..., str]
    parameters: dict[str, Any] = field(
        default_factory=lambda: {"type": "object", "properties": {}, "required": []}
    )

    def schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


class ToolError(Exception):
    """Erro esperado de uma ferramenta, com uma mensagem que o modelo pode repassar."""


class ToolRegistry:
    def __init__(self, tools: Iterable[Tool] = ()):
        self._tools: dict[str, Tool] = {}
        for tool in tools:
            self.register(tool)

    def register(self, tool: Tool) -> None:
        if tool.name in self._tools:
            raise ValueError(f"Ferramenta duplicada: {tool.name}")
        self._tools[tool.name] = tool

    def __bool__(self) -> bool:
        return bool(self._tools)

    def schemas(self) -> list[dict[str, Any]]:
        return [tool.schema() for tool in self._tools.values()]

    def run(self, call: ToolCall) -> str:
        """Executa um pedido do modelo. Nunca levanta exceção: erros viram texto para o modelo.

        Por privacidade, o log registra o nome da ferramenta e o tempo, nunca os argumentos.
        """
        tool = self._tools.get(call.name)
        if tool is None:
            log.warning("O modelo pediu uma ferramenta desconhecida: %s", call.name)
            return f"Erro: a ferramenta '{call.name}' não existe."

        try:
            inspect.signature(tool.handler).bind(**call.arguments)
        except TypeError:
            log.warning("Argumentos inválidos para a ferramenta %s", call.name)
            return f"Erro: argumentos inválidos para a ferramenta '{call.name}'."

        started = time.monotonic()
        try:
            result = tool.handler(**call.arguments)
        except ToolError as error:
            log.info("Ferramenta %s recusou o pedido", call.name)
            return f"Erro: {error}"
        except Exception:
            log.exception("Falha ao executar a ferramenta %s", call.name)
            return f"Erro: a ferramenta '{call.name}' falhou."
        log.info("Ferramenta %s executada em %.3f s", call.name, time.monotonic() - started)
        return str(result)
