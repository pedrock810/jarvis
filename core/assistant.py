"""O assistente: personalidade e contexto da conversa."""

from collections.abc import Iterator
from datetime import date

from ai.ollama_client import OllamaClient
from core.config import Config

# Parte do contexto reservada para a resposta do modelo.
REPLY_SHARE = 0.25

WEEKDAYS = (
    "segunda-feira",
    "terça-feira",
    "quarta-feira",
    "quinta-feira",
    "sexta-feira",
    "sábado",
    "domingo",
)


class Assistant:
    def __init__(self, config: Config, client: OllamaClient):
        self._config = config
        self._client = client
        self._history: list[dict[str, str]] = []

    def ask(self, text: str) -> Iterator[str]:
        """Envia uma mensagem e devolve a resposta em partes, conforme é gerada.

        A troca só entra no histórico quando a resposta termina.
        """
        question = {"role": "user", "content": text}
        parts = []
        for part in self._client.chat(self._build_messages(question)):
            parts.append(part)
            yield part
        self._history += [question, {"role": "assistant", "content": "".join(parts)}]

    def reset(self) -> None:
        self._history.clear()

    def _build_messages(self, question: dict[str, str]) -> list[dict[str, str]]:
        today = date.today()
        system = {
            "role": "system",
            "content": f"{self._config.system_prompt}\n\n"
            f"Hoje é {WEEKDAYS[today.weekday()]}, {today:%d/%m/%Y}.",
        }
        budget = int(self._config.context_tokens * (1 - REPLY_SHARE))
        budget -= _estimate_tokens(system) + _estimate_tokens(question)

        # O histórico é uma sequência de pares (pergunta, resposta): descarta os mais antigos.
        while self._history and sum(map(_estimate_tokens, self._history)) > budget:
            del self._history[:2]
        return [system, *self._history, question]


def _estimate_tokens(message: dict[str, str]) -> int:
    """Estimativa folgada: cerca de 3 caracteres por token em português."""
    return len(message["content"]) // 3 + 5
