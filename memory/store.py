"""Memória em disco: as conversas e o que o JARVIS sabe sobre o usuário, num banco SQLite em data/.

O banco fica só no computador do usuário, sem criptografia: quem usar a mesma conta do
Windows consegue lê-lo. O que é apagado é sobrescrito no arquivo (secure_delete), e não
só marcado como espaço livre.
"""

import json
import logging
import sqlite3
import re
import threading
from collections.abc import Callable, Iterator
from contextlib import closing, contextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

from core.messages import Message, ToolCall, Turn

log = logging.getLogger(__name__)

MAX_MEMORY_CHARS = 300

# Palavras que aparecem em quase toda frase e não dizem do que a pergunta trata.
_COMMON_WORDS = frozenset(
    "que não nao meu minha meus minhas seu sua seus suas para com uma uns umas por pelo pela "
    "dos das nos nas num numa como mais mas foi ser ter tem está esta isso isto esse essa você "
    "voce senhor jarvis qual quais quando onde quem sobre ele ela eles elas lhe aqui agora hoje "
    "pode posso sabe sei favor".split()
)

# Cada versão do banco, na ordem. Um banco antigo recebe só as que faltam.
_MIGRATIONS = (
    """
CREATE TABLE conversations (
    id INTEGER PRIMARY KEY,
    started_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE TABLE turns (
    id INTEGER PRIMARY KEY,
    conversation_id INTEGER NOT NULL REFERENCES conversations(id) ON DELETE CASCADE
);
CREATE INDEX turns_by_conversation ON turns(conversation_id);
CREATE TABLE messages (
    id INTEGER PRIMARY KEY,
    turn_id INTEGER NOT NULL REFERENCES turns(id) ON DELETE CASCADE,
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    created_at TEXT NOT NULL,
    tool_calls TEXT,
    tool_name TEXT
);
CREATE INDEX messages_by_turn ON messages(turn_id);
""",
    # Fatos e preferências, com busca de texto que ignora acentos. O secure-delete do FTS5
    # sobrescreve também o índice de busca quando uma memória é apagada.
    """
CREATE VIRTUAL TABLE memories USING fts5(
    text, created_at UNINDEXED, updated_at UNINDEXED, tokenize = 'unicode61 remove_diacritics 2'
);
INSERT INTO memories (memories, rank) VALUES ('secure-delete', 1);
""",
)
SCHEMA_VERSION = len(_MIGRATIONS)


@dataclass(frozen=True)
class Memory:
    id: int
    text: str
    created_at: datetime


class MemoryStore:
    """O banco de dados. Cada operação abre e fecha a própria conexão, então pode ser
    usado de qualquer linha de execução (a resposta por voz roda numa linha própria)."""

    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        with self._connect() as db:
            version = db.execute("PRAGMA user_version").fetchone()[0]
            if version > SCHEMA_VERSION:
                raise sqlite3.DatabaseError(f"banco de uma versão mais nova do JARVIS ({version})")
            for number, script in enumerate(_MIGRATIONS[version:], start=version + 1):
                for statement in filter(str.strip, script.split(";\n")):
                    db.execute(statement)
                db.execute(f"PRAGMA user_version = {number}")

    def latest_conversation(self, within: timedelta, on_error: Callable[[], None] = lambda: None) -> "Conversation":
        """A última conversa, se ela teve alguma troca há menos de `within`; se não, uma nova."""
        with self._connect() as db:
            row = db.execute("SELECT id, updated_at FROM conversations ORDER BY updated_at DESC, id DESC LIMIT 1").fetchone()
            if row is None or _now() - datetime.fromisoformat(row[1]) >= within:
                return Conversation(self, on_error=on_error)
            turns = _load_turns(db, row[0])
        return Conversation(self, row[0], turns, datetime.fromisoformat(row[1]), on_error)

    # --- fatos e preferências

    def remember(self, text: str, replaces: int | None = None) -> int:
        """Guarda uma memória, ou reescreve a de número `replaces`. Devolve o número dela."""
        text = _clean(text)
        now = _now().isoformat()
        with self._connect() as db:
            if replaces is not None:
                if not _exists(db, replaces):
                    raise KeyError(replaces)
                db.execute("UPDATE memories SET text = ?, updated_at = ? WHERE rowid = ?", (text, now, replaces))
                return replaces
            same = db.execute("SELECT rowid FROM memories WHERE text = ?", (text,)).fetchone()
            if same:
                return same[0]
            return db.execute("INSERT INTO memories (text, created_at, updated_at) VALUES (?, ?, ?)", (text, now, now)).lastrowid

    def forget(self, memory_id: int) -> bool:
        with self._connect() as db:
            return db.execute("DELETE FROM memories WHERE rowid = ?", (memory_id,)).rowcount > 0

    def memories(self) -> list[Memory]:
        with self._connect() as db:
            return [_memory(row) for row in db.execute("SELECT rowid, text, created_at FROM memories ORDER BY rowid")]

    def relevant_memories(self, question: str, max_chars: int) -> list[Memory]:
        """As memórias que cabem em `max_chars`: todas, se couberem. Se não, primeiro as que têm
        palavras da pergunta (até metade do espaço), depois as mais recentes. Saem na ordem em
        que foram guardadas."""
        everything = self.memories()
        if sum(len(m.text) for m in everything) <= max_chars:
            return everything
        words = {w for w in re.findall(r"\w{3,}", question.lower())} - _COMMON_WORDS
        related: list[int] = []
        if words:
            query = " OR ".join(f'"{word}"' for word in words)
            with self._connect() as db:
                related = [row[0] for row in db.execute("SELECT rowid FROM memories WHERE memories MATCH ? ORDER BY rank", (query,))]
        by_id = {m.id: m for m in everything}
        chosen, used = [], 0
        for limit, candidates in ((max_chars // 2, related), (max_chars, sorted(by_id, reverse=True))):
            for memory_id in candidates:
                memory = by_id.get(memory_id)
                if memory and used + len(memory.text) <= limit:
                    chosen.append(by_id.pop(memory_id))
                    used += len(memory.text)
        return sorted(chosen, key=lambda m: m.id)

    def wipe(self) -> None:
        """Apaga tudo o que foi guardado e compacta o arquivo."""
        with self._connect() as db:
            db.execute("DELETE FROM conversations")
            db.execute("DELETE FROM memories")
        with self._lock, closing(sqlite3.connect(self.path)) as db:
            db.execute("VACUUM")

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        """Uma conexão dentro de uma transação: ou tudo é gravado, ou nada."""
        with self._lock, closing(sqlite3.connect(self.path, timeout=5)) as db:
            db.execute("PRAGMA foreign_keys = ON")
            db.execute("PRAGMA secure_delete = ON")
            with db:
                yield db


class Conversation:
    """Uma conversa guardada. Ela só entra no banco na primeira troca.

    Uma falha do banco nunca interrompe a conversa: fica registrada no log, `on_error` é
    chamada uma vez, e a conversa segue sem ser salva.
    """

    def __init__(
        self,
        store: MemoryStore,
        id: int | None = None,  # noqa: A002
        turns: list[Turn] | None = None,
        updated_at: datetime | None = None,
        on_error: Callable[[], None] = lambda: None,
    ):
        self._store = store
        self._id = id
        self.turns: list[Turn] = turns or []  # as trocas já guardadas, ao abrir
        self.updated_at = updated_at
        self._on_error = on_error
        self.broken = False

    def add(self, turn: Turn) -> int | None:
        """Guarda uma troca. Devolve o número dela no banco, ou None se não deu para salvar."""

        def add(db: sqlite3.Connection) -> int:
            now = _now().isoformat()
            if self._id is None:
                self._id = db.execute(
                    "INSERT INTO conversations (started_at, updated_at) VALUES (?, ?)", (now, now)
                ).lastrowid
            else:
                db.execute("UPDATE conversations SET updated_at = ? WHERE id = ?", (now, self._id))
            turn_id = db.execute("INSERT INTO turns (conversation_id) VALUES (?)", (self._id,)).lastrowid
            db.executemany(
                "INSERT INTO messages (turn_id, role, content, created_at, tool_calls, tool_name) VALUES (?, ?, ?, ?, ?, ?)",
                [_message_row(turn_id, message) for message in turn],
            )
            return turn_id

        return self._run(add)

    def remove(self, turn_id: int) -> None:
        self._run(lambda db: db.execute("DELETE FROM turns WHERE id = ?", (turn_id,)))

    def delete(self) -> None:
        """Apaga esta conversa do disco. A próxima troca começa uma conversa nova."""
        if self._id is not None:
            conversation_id, self._id = self._id, None
            self._run(lambda db: db.execute("DELETE FROM conversations WHERE id = ?", (conversation_id,)))
        self.turns = []

    def _run(self, operation):
        if self.broken:
            return None
        try:
            with self._store._connect() as db:
                return operation(db)
        except sqlite3.Error:
            log.exception("Não foi possível salvar a conversa; ela segue sem ser salva")
            self.broken = True
            self._on_error()
            return None


def _clean(text: str) -> str:
    text = " ".join(str(text).split())
    if not text:
        raise ValueError("memória vazia")
    return text[:MAX_MEMORY_CHARS]


def _exists(db: sqlite3.Connection, memory_id: int) -> bool:
    return db.execute("SELECT 1 FROM memories WHERE rowid = ?", (memory_id,)).fetchone() is not None


def _memory(row: tuple) -> Memory:
    return Memory(row[0], row[1], datetime.fromisoformat(row[2]))


def _now() -> datetime:
    return datetime.now().astimezone()


def _message_row(turn_id: int, message: Message) -> tuple:
    calls = json.dumps([call.to_ollama() for call in message.tool_calls], ensure_ascii=False) if message.tool_calls else None
    return (turn_id, message.role.value, message.content, message.created_at.isoformat(), calls, message.tool_name)


def _load_turns(db: sqlite3.Connection, conversation_id: int) -> list[Turn]:
    rows = db.execute(
        "SELECT t.id, m.role, m.content, m.created_at, m.tool_calls, m.tool_name"
        " FROM turns t JOIN messages m ON m.turn_id = t.id WHERE t.conversation_id = ? ORDER BY t.id, m.id",
        (conversation_id,),
    )
    turns: dict[int, list[Message]] = {}
    for turn_id, role, content, created_at, calls, tool_name in rows:
        tool_calls = tuple(
            ToolCall(call["function"]["name"], call["function"].get("arguments", {})) for call in json.loads(calls or "[]")
        )
        turns.setdefault(turn_id, []).append(Message(role, content, datetime.fromisoformat(created_at), tool_calls, tool_name))
    return [tuple(messages) for messages in turns.values()]
