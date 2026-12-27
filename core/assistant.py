"""O assistente: personalidade, contexto da conversa e uso de ferramentas."""

import json
import logging
import re
import sqlite3
from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import datetime, timedelta

from ai.ollama_client import OllamaClient
from core.config import Config
from core.dates import calendar_notes, spoken_date
from core.messages import Message, Role, ToolCall, Turn
from core.tools import ToolRegistry
from memory.keeper import MemoryChanges, MemoryKeeper
from memory.store import Conversation, MemoryStore

log = logging.getLogger(__name__)

# Quantas vezes o modelo é chamado numa mesma pergunta. Na última, ele não recebe
# ferramentas e precisa responder com o que já tem.
MAX_MODEL_ROUNDS = 3
# Quantas perguntas seguidas podem vir antes do "continue" sem que a resposta interrompida se perca.
MAX_SKIPPED = 1
MIN_REPLY_TOKENS = 256  # para terminar uma resposta interrompida quando já estava perto do limite
MEMORY_CHARS = 1800  # cerca de 600 tokens de memórias no prompt

MEMORY_INTRO = "O que você sabe sobre o Senhor, de conversas anteriores. Use quando ajudar a responder."

# Cumprimento no começo da mensagem, com ou sem "JARVIS" antes: "Boa noite", "JARVIS, oi!".
_GREETING = re.compile(
    r"^\W*(?:(?:ai|aí|ei|hey|ok)\W+)?(?:jarvis\W+)?"
    r"(?:bom dia|boa tarde|boa noite|boa madrugada|olá|ola|oi|oie|e aí|e ai|opa|saudações|salve|alô|alo)"
    r"(?!\w)",
    re.IGNORECASE,
)

# O fim da frase anterior: depois dele começa a última frase do texto.
_SENTENCE_END = re.compile(r"[.!?…]+[\"'”)]*\s+|\n+")

# Só um pedido para seguir: "continue, mas mais resumido" já é uma pergunta nova.
_CONTINUE = re.compile(
    r"^\W*(?:(?:ai|aí|ei|hey|ok|jarvis|certo|agora|então|por favor)\W+)*(?:(?:você )?(?:pode|poderia)\W+)?"
    r"(?:continu(?:e|a|ar)|pros(?:s|\s?s)?iga|prossegue|prosseguir|siga|segue|seguir|retome|retoma|retomar)"
    r"(?:\W+(?:por favor|então|agora|aí|senhor|explicando|falando|contando|a falar"
    r"|(?:com )?a (?:explicação|resposta|história)|(?:a partir )?de onde (?:você |tinha |havia )*(?:parou|parado|estava)"
    r"|do ponto (?:em que|onde|que) (?:você )?(?:parou|estava)"
    r"|o que (?:você )?estava (?:dizendo|falando|explicando|contando)))*\W*$",
    re.IGNORECASE,
)


@dataclass
class _Reply:
    """Uma resposta, com o bastante para ser retomada do ponto em que foi interrompida."""

    messages: list[Message]  # a conversa enviada ao modelo, até a pergunta
    written: list[Message] = field(default_factory=list)  # rodadas terminadas e resultados de ferramentas
    round: int = 1
    round_text: str = ""  # texto da rodada em andamento
    text: str = ""  # tudo o que já foi escrito, de todas as rodadas
    complete: bool = False  # o modelo terminou de escrever
    resume_at: int = 0  # de onde, em `text`, um "continue" retoma
    skipped: int = 0  # perguntas feitas desde a interrupção


@dataclass(frozen=True)
class _Asked:
    """O último `ask()`: o trecho de `reply` que ele devolveu começa em `start`."""

    question: Message
    reply: _Reply
    start: int
    in_history: bool


class Assistant:
    def __init__(
        self,
        config: Config,
        client: OllamaClient,
        tools: ToolRegistry | None = None,
        conversation: Conversation | None = None,
        memories: MemoryStore | None = None,
        keeper: MemoryKeeper | None = None,
    ):
        self._config = config
        self._client = client
        self._tools = tools or ToolRegistry()
        self._conversation = conversation  # onde as trocas são guardadas; None não guarda
        self._memories = memories  # fatos e preferências do usuário; None não usa memória
        self._keeper = keeper  # decide o que guardar ou apagar a cada mensagem; None não muda nada
        self._turns: list[Turn] = list(conversation.turns) if conversation else []
        self._last_turn_id: int | None = None
        self._last: _Asked | None = None
        self._paused: _Reply | None = None  # resposta interrompida, à espera de um "continue"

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
        interrompida, entra a parte que já tinha sido escrita; se falhar, não entra nada.

        Um "continue" depois de uma interrupção retoma aquela resposta, em vez de pedir outra.
        """
        question = Message(Role.USER, text)
        resuming = self._paused is not None and is_continue_order(text)
        if resuming:
            reply = self._paused
        else:
            if self._paused:
                self._paused.skipped += 1
                if self._paused.skipped > MAX_SKIPPED:
                    self._paused = None
            changes = self._keeper.update(text) if self._keeper else MemoryChanges()
            reply = _Reply(self._build_messages(question, changes))
        start = reply.resume_at
        self._last = None
        try:
            if rest := reply.text[start:]:
                yield rest  # já estava escrito: sai igual, sem passar pelo modelo
            if not reply.complete:
                yield from self._write(reply)
        except (GeneratorExit, KeyboardInterrupt):
            said = reply.text[start:].strip()
            if said:
                self._record((question, Message(Role.ASSISTANT, said)))
            self._last = _Asked(question, reply, start, in_history=bool(said))
            self._pause(reply, len(reply.text) if reply.complete else _last_sentence_start(reply.text))
            raise
        if resuming:
            self._record((question, Message(Role.ASSISTANT, reply.text[start:].strip())))
            self._paused = None
        else:
            self._record((question, *reply.written))
        self._last = _Asked(question, reply, start, in_history=True)

    def pause_reply(self, resume_at: int, heard: int | None = None) -> None:
        """A fala da última resposta parou no meio: um "continue" a retoma a partir de `resume_at`.

        Com `heard`, o histórico fica só com o que o usuário chegou a ouvir. As duas posições
        contam a partir do começo do texto que o último `ask()` devolveu.
        """
        last = self._last
        if last is None:
            return
        self._last = None
        said = last.reply.text[last.start :]
        if heard is not None and last.in_history and heard < len(said.rstrip()):
            self._forget_last()
            if kept := said[:heard].strip():
                self._record((last.question, Message(Role.ASSISTANT, kept)))
        self._pause(last.reply, last.start + resume_at)

    def _pause(self, reply: "_Reply", resume_at: int) -> None:
        reply.resume_at = min(resume_at, len(reply.text))
        reply.skipped = 0
        if not reply.complete or reply.text[reply.resume_at :].strip():
            self._paused = reply
        elif self._paused is reply:
            self._paused = None  # não sobrou nada, e completar uma resposta terminada é inventar

    def _write(self, reply: "_Reply") -> Iterator[str]:
        """Gera a resposta, ou o que falta dela, guardando em `reply` cada passo já dado."""
        while True:
            offer_tools = bool(self._tools) and reply.round < MAX_MODEL_ROUNDS
            messages, options = reply.messages + reply.written, {}
            if reply.round_text:
                messages.append(Message(Role.ASSISTANT, reply.round_text))
                # O limite de tamanho vale para a resposta inteira, para ela caber no contexto.
                left = self._config.reply_tokens - _estimate_tokens(messages[-1])
                options = {"max_tokens": max(left, MIN_REPLY_TOKENS)}
            calls: list[ToolCall] = []
            for part in self._client.chat(messages, self._tools.schemas() if offer_tools else (), **options):
                if isinstance(part, ToolCall):
                    if offer_tools:
                        calls.append(part)
                    continue
                if not reply.round_text and reply.text and not reply.text.endswith("\n"):
                    reply.text += "\n"  # separa o texto de antes e de depois das ferramentas
                    yield "\n"
                reply.text += part
                reply.round_text += part
                yield part

            # Primeiro os resultados: interrompida aqui, a rodada recomeça inteira, e não pela metade.
            results = [Message(Role.TOOL, self._tools.run(call), tool_name=call.name) for call in calls]
            reply.written += [Message(Role.ASSISTANT, reply.round_text, tool_calls=tuple(calls)), *results]
            reply.round_text = ""
            reply.round += 1
            if not calls:
                reply.complete = True
                return

    def reset(self) -> None:
        """Esquece a conversa atual, também no disco."""
        self._turns.clear()
        self._last = self._paused = None
        self._last_turn_id = None
        if self._conversation:
            self._conversation.delete()

    def _memory_block(self, question: str, changes: MemoryChanges) -> str:
        """As memórias que entram no prompt, e o que acabou de mudar nelas. Vazio sem memória."""
        if self._memories is None:
            return ""
        try:
            memories = self._memories.relevant_memories(question, MEMORY_CHARS)
        except sqlite3.Error:
            log.exception("Não foi possível ler as memórias")
            return ""
        return f"{_memory_lines(memories)}\n{_changes_line(changes)}\n\n"

    def _record(self, turn: Turn) -> None:
        self._turns.append(turn)
        if self._conversation:
            self._last_turn_id = self._conversation.add(turn)

    def _forget_last(self) -> None:
        self._turns.pop()
        if self._conversation and self._last_turn_id is not None:
            self._conversation.remove(self._last_turn_id)
        self._last_turn_id = None

    def _build_messages(self, question: Message, changes: MemoryChanges = MemoryChanges()) -> list[Message]:
        now = datetime.now()
        system = Message(
            Role.SYSTEM,
            f"{self._config.system_prompt}\n\n"
            + self._memory_block(question.content, changes)
            + f"{calendar_notes(now.date())}\n"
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


def _memory_lines(memories) -> str:
    if not memories:
        return "Você ainda não sabe nada sobre o Senhor de conversas anteriores."
    return MEMORY_INTRO + "\n" + "\n".join(f"- {m.text}" for m in memories)


def _changes_line(changes: MemoryChanges) -> str:
    """Para ele confirmar o que foi feito, e nunca dizer que anotou algo que não foi anotado."""
    if not changes:
        return "Nada foi guardado nem apagado da memória agora."
    done = [f'guardado "{text}"' for text in changes.saved] + [f'apagado "{text}"' for text in changes.forgotten]
    return f"Memória atualizada agora: {'; '.join(done)}. Confirme isso ao Senhor numa frase curta."


def is_continue_order(text: str) -> bool:
    return _CONTINUE.match(text) is not None


def _last_sentence_start(text: str) -> int:
    ends = [match.end() for match in _SENTENCE_END.finditer(text.rstrip())]
    return ends[-1] if ends else 0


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
