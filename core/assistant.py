"""O assistente: personalidade, contexto da conversa e uso de ferramentas."""

import json
import re
from collections.abc import Iterator
from datetime import datetime, timedelta

from ai.ollama_client import OllamaClient
from core.config import Config
from core.dates import calendar_notes, spoken_date
from core.messages import Message, Role, ToolCall, Turn
from core.tools import ToolRegistry

# Quantas vezes o modelo é chamado numa mesma pergunta. Na última, ele não recebe
# ferramentas e precisa responder com o que já tem.
MAX_MODEL_ROUNDS = 3

# Cumprimento no começo da mensagem, com ou sem "JARVIS" antes: "Boa noite", "JARVIS, oi!".
_GREETING = re.compile(
    r"^\W*(?:(?:ai|aí|ei|hey|ok)\W+)?(?:jarvis\W+)?"
    r"(?:bom dia|boa tarde|boa noite|boa madrugada|olá|ola|oi|oie|e aí|e ai|opa|saudações|salve|alô|alo)"
    r"(?!\w)",
    re.IGNORECASE,
)


class Assistant:
    def __init__(self, config: Config, client: OllamaClient, tools: ToolRegistry | None = None):
        self._config = config
        self._client = client
        self._tools = tools or ToolRegistry()
        self._turns: list[Turn] = []
        self._last_reply: str | None = None

    @property
    def history(self) -> tuple[Message, ...]:
        """As mensagens da conversa atual, da mais antiga à mais recente."""
        return tuple(message for turn in self._turns for message in turn)

    def warm_up(self) -> bool:
        """Prepara o modelo com o mesmo início de prompt das perguntas reais. Não mexe no histórico."""
        messages = self._build_messages(Message(Role.USER, "Olá."))
        return self._client.warm_up(messages, self._tools.schemas() if self._tools else ())

    def ask(self, text: str) -> Iterator[str]:
        """Envia uma mensagem e devolve a resposta em partes, conforme é gerada.

        Se o modelo pedir ferramentas, o JARVIS as executa e devolve os resultados ao
        modelo, que continua a resposta. A troca só entra no histórico quando termina. Se for
        interrompida, entra a parte que já tinha sido escrita, para a conversa poder continuar;
        se falhar, não entra nada.
        """
        self._last_reply = None
        said: list[str] = []
        try:
            for part in self._ask(text):
                said.append(part)
                yield part
        except (GeneratorExit, KeyboardInterrupt):
            if "".join(said).strip():
                self._turns.append((Message(Role.USER, text), Message(Role.ASSISTANT, "".join(said).strip())))
                self._last_reply = "".join(said)
            raise
        self._last_reply = "".join(said)

    def cut_last_reply(self, length: int) -> None:
        """Deixa no histórico só o começo da última resposta: o que o usuário chegou a ouvir."""
        if self._last_reply is None or length >= len(self._last_reply.rstrip()):
            return
        question = self._turns.pop()[0]
        if heard := self._last_reply[:length].strip():
            self._turns.append((question, Message(Role.ASSISTANT, heard)))
        self._last_reply = None

    def _ask(self, text: str) -> Iterator[str]:
        question = Message(Role.USER, text)
        messages = self._build_messages(question)
        exchange: list[Message] = [question]
        last_text = ""

        for round_number in range(1, MAX_MODEL_ROUNDS + 1):
            offer_tools = bool(self._tools) and round_number < MAX_MODEL_ROUNDS
            parts: list[str] = []
            calls: list[ToolCall] = []
            for part in self._client.chat(messages, self._tools.schemas() if offer_tools else ()):
                if isinstance(part, ToolCall):
                    if offer_tools:
                        calls.append(part)
                    continue
                if not parts and last_text and not last_text.endswith("\n"):
                    yield "\n"  # separa o texto de antes e de depois das ferramentas
                parts.append(part)
                last_text = part
                yield part

            reply = Message(Role.ASSISTANT, "".join(parts), tool_calls=tuple(calls))
            results = [
                Message(Role.TOOL, self._tools.run(call), tool_name=call.name) for call in calls
            ]
            exchange += [reply, *results]
            messages += [reply, *results]
            if not calls:
                break

        self._turns.append(tuple(exchange))

    def reset(self) -> None:
        self._turns.clear()
        self._last_reply = None

    def _build_messages(self, question: Message) -> list[Message]:
        now = datetime.now()
        system = Message(
            Role.SYSTEM,
            f"{self._config.system_prompt}\n\n"
            f"{calendar_notes(now.date())}\n"
            f"Data e hora atuais, pelo relógio do computador: {spoken_date(now)}, {now:%H:%M}. "
            f"Amanhã: {spoken_date(now + timedelta(days=1))}. Ontem: {spoken_date(now - timedelta(days=1))}."
            # Só quando o usuário cumprimenta: sempre presente, a linha puxava um "Boa noite"
            # para perguntas como "Que horas são?" (#28).
            + (f"\nCumprimento certo para esta hora: {greeting_for(now.hour)}." if is_greeting(question.content) else ""),
        )
        # Repetida perto da pergunta: só no começo, com uma conversa confusa no meio (uma fala mal
        # transcrita, por exemplo), o modelo respondia "qual horário?" a "que horas são?".
        clock = Message(Role.SYSTEM, f"Agora são {now:%H:%M}.")
        budget = self._config.context_tokens - self._config.reply_tokens
        budget -= sum(map(_estimate_tokens, (system, clock, question)))
        if self._tools:
            budget -= len(json.dumps(self._tools.schemas(), ensure_ascii=False)) // 3

        # Descarta as trocas mais antigas até a conversa caber no contexto.
        used = sum(map(_estimate_tokens, self.history))
        while self._turns and used > budget:
            used -= sum(map(_estimate_tokens, self._turns.pop(0)))
        history = self.history
        return [system, *history, clock, question] if history else [system, question]


def is_greeting(text: str) -> bool:
    return _GREETING.match(text) is not None


def greeting_for(hour: int) -> str:
    if 5 <= hour < 12:
        return "bom dia"
    if 12 <= hour < 18:
        return "boa tarde"
    return "boa noite"


def _estimate_tokens(message: Message) -> int:
    """Estimativa folgada: cerca de 3 caracteres por token em português."""
    size = len(message.content)
    if message.tool_calls:
        size += len(json.dumps([call.to_ollama() for call in message.tool_calls], ensure_ascii=False))
    return size // 3 + 5
