"""O assistente: personalidade e contexto da conversa."""

from collections.abc import Iterator
from datetime import date

from ai.ollama_client import OllamaClient
from core.config import Config
from core.messages import Message, Role, Turn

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
        self._turns: list[Turn] = []

    @property
    def history(self) -> tuple[Message, ...]:
        """As mensagens da conversa atual, da mais antiga à mais recente."""
        return tuple(message for turn in self._turns for message in turn)

    def ask(self, text: str) -> Iterator[str]:
        """Envia uma mensagem e devolve a resposta em partes, conforme é gerada.

        A troca só entra no histórico quando a resposta termina.
        """
        question = Message(Role.USER, text)
        parts = []
        for part in self._client.chat(self._build_messages(question)):
            parts.append(part)
            yield part
        self._turns.append((question, Message(Role.ASSISTANT, "".join(parts))))

    def reset(self) -> None:
        self._turns.clear()

    def _build_messages(self, question: Message) -> list[Message]:
        today = date.today()
        system = Message(
            Role.SYSTEM,
            f"{self._config.system_prompt}\n\n"
            f"Hoje é {WEEKDAYS[today.weekday()]}, {today:%d/%m/%Y}.",
        )
        budget = int(self._config.context_tokens * (1 - REPLY_SHARE))
        budget -= _estimate_tokens(system) + _estimate_tokens(question)

        # Descarta as trocas mais antigas até a conversa caber no contexto.
        used = sum(map(_estimate_tokens, self.history))
        while self._turns and used > budget:
            used -= sum(map(_estimate_tokens, self._turns.pop(0)))
        return [system, *self.history, question]


def _estimate_tokens(message: Message) -> int:
    """Estimativa folgada: cerca de 3 caracteres por token em português."""
    return len(message.content) // 3 + 5
