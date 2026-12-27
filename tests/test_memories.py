"""Fatos e preferências: guardar, escolher para o prompt, esquecer e corrigir, num banco temporário."""

import logging
import sqlite3

import pytest

from core.assistant import MEMORY_CHARS, Assistant
from core.config import Config
from core.main import build_assistant, manage_memories, wipe_memory
from memory.keeper import MemoryKeeper
from core.messages import Message, Role
from memory.store import MemoryStore


@pytest.fixture
def store(tmp_path):
    return MemoryStore(tmp_path / "jarvis.db")


class RecordingClient:
    """Responde "Pois não, Senhor." e devolve as decisões de memória do roteiro, uma por mensagem."""

    def __init__(self, *decisions):
        self.decisions = list(decisions)
        self.received = []
        self.asked = []  # o que a etapa de memória recebeu

    def chat(self, messages, tools=(), max_tokens=None):
        self.received.append(list(messages))
        yield "Pois não, Senhor."

    def decide(self, messages, schema, max_tokens=200):
        self.asked.append(list(messages))
        decision = self.decisions.pop(0) if self.decisions else {"lembrar": [], "esquecer": []}
        if isinstance(decision, Exception):
            raise decision
        return decision


def remember(*facts, forget=()):
    return {"lembrar": [{"fato": f} if isinstance(f, str) else {"fato": f[0], "substitui": f[1]} for f in facts], "esquecer": list(forget)}


def system_prompt(client):
    return client.received[-1][0].content


def test_memories_are_kept_numbered_and_without_duplicates(store):
    first = store.remember("  O Senhor tem um cachorro\n chamado Feijão. ")
    second = store.remember("O Senhor mora em Lisboa.")

    assert store.remember("O Senhor mora em Lisboa.") == second
    assert [(m.id, m.text) for m in store.memories()] == [
        (first, "O Senhor tem um cachorro chamado Feijão."),
        (second, "O Senhor mora em Lisboa."),
    ]


def test_correcting_keeps_the_number(store):
    number = store.remember("O Senhor mora em Lisboa.")

    assert store.remember("O Senhor mora no Porto.", replaces=number) == number
    assert [m.text for m in store.memories()] == ["O Senhor mora no Porto."]
    with pytest.raises(KeyError):
        store.remember("Outra coisa.", replaces=99)


def test_forgotten_memories_leave_no_trace_in_the_file(store):
    number = store.remember("A senha do Wi-Fi do Senhor é girassol.")
    store.remember("O Senhor gosta de café.")

    assert store.forget(number) and not store.forget(number)

    assert [m.text for m in store.memories()] == ["O Senhor gosta de café."]
    assert b"girassol" not in store.path.read_bytes()  # nem no texto, nem no índice de busca


def test_wipe_also_deletes_the_memories(store, capsys):
    store.remember("O Senhor gosta de jazz.")

    wipe_memory(store, Assistant(Config(), RecordingClient()), ask=lambda prompt: "sim")

    assert store.memories() == []
    assert b"jazz" not in store.path.read_bytes()


def test_all_memories_go_to_the_prompt_when_they_fit(store):
    for fact in ("O Senhor tem um cachorro chamado Feijão.", "O Senhor mora em Lisboa."):
        store.remember(fact)

    assert [m.text for m in store.relevant_memories("Que horas são?", MEMORY_CHARS)] == [
        "O Senhor tem um cachorro chamado Feijão.",
        "O Senhor mora em Lisboa.",
    ]


def test_when_there_are_too_many_the_related_and_the_recent_ones_are_chosen(store):
    dog = store.remember("O Senhor tem um cachorro chamado Feijão, que é alérgico a frango.")
    for number in range(100):
        store.remember(f"Fato número {number} sobre o Senhor, que não tem nada a ver com a pergunta de agora.")

    chosen = store.relevant_memories("O que o meu CACHORRO não pode comer?", 600)

    ids = [m.id for m in chosen]
    assert ids[0] == dog  # ligada à pergunta, mesmo sendo a mais antiga
    assert ids[-1] == store.memories()[-1].id  # e as mais recentes
    assert ids == sorted(ids) and sum(len(m.text) for m in chosen) <= 600


def test_search_ignores_accents_and_symbols(store):
    for number in range(40):
        store.remember(f"Fato {number} sem relação com nada, só para ocupar espaço na memória.")
    coffee = store.remember("O Senhor prefere café sem açúcar.")
    store.remember("Mais um fato recente, sem relação com nada, só para ocupar espaço.")

    assert coffee in [m.id for m in store.relevant_memories('acucar "e" cafe?', 150)]
    assert store.relevant_memories("?!", 150)  # sem palavras: só as recentes, sem erro


def test_memories_and_their_rules_are_in_the_system_prompt(store):
    store.remember("O Senhor tem um cachorro chamado Feijão.")
    client = RecordingClient()

    "".join(build_assistant(Config(), client, store, None).ask("Como se chama o meu cachorro?"))

    system = system_prompt(client)
    assert "- O Senhor tem um cachorro chamado Feijão." in system
    assert "Nada foi guardado nem apagado" in system
    assert system.index("conversas anteriores") < system.index("Data e hora atuais")
    assert system.rstrip().endswith("."), "a última linha continua sendo a da data"


def test_without_memories_the_prompt_says_so(store):
    client = RecordingClient()
    "".join(build_assistant(Config(), client, store, None).ask("O que você sabe sobre mim?"))

    assert "ainda não sabe nada sobre o Senhor" in system_prompt(client)


def test_without_a_store_there_is_no_memory_in_the_prompt():
    client = RecordingClient()
    "".join(build_assistant(Config(), client, None, None).ask("Oi"))

    assert "conversas anteriores" not in system_prompt(client)
    assert client.asked == []  # sem memória, nenhuma etapa extra


def test_commands_list_correct_and_forget(store, capsys):
    manage_memories(store, "/memoria")
    assert "Ainda não guardei nada" in capsys.readouterr().out

    store.remember("O Senhor mora em Lisboa.")
    store.remember("O Senhor gosta de jazz.")
    manage_memories(store, "/memoria")
    assert capsys.readouterr().out == "1. O Senhor mora em Lisboa.\n2. O Senhor gosta de jazz.\n"

    manage_memories(store, "/corrigir 1 O Senhor mora no Porto.")
    manage_memories(store, "/esquecer 2")
    manage_memories(store, "/esquecer 2")
    out = capsys.readouterr().out
    assert "Memória corrigida." in out and "Memória apagada." in out and "Não existe a memória 2." in out
    assert [m.text for m in store.memories()] == ["O Senhor mora no Porto."]


@pytest.mark.parametrize("text", ["/esquecer", "/esquecer um", "/corrigir 1", "/esquecer 1 texto a mais"])
def test_commands_explain_their_use(store, text, capsys):
    store.remember("O Senhor gosta de jazz.")

    manage_memories(store, text)

    assert "Uso:" in capsys.readouterr().out
    assert len(store.memories()) == 1


def test_a_database_from_the_first_version_gets_the_memories(tmp_path):
    from memory.store import _MIGRATIONS

    path = tmp_path / "jarvis.db"
    with sqlite3.connect(path) as db:
        db.executescript(_MIGRATIONS[0])
        db.execute("INSERT INTO conversations (started_at, updated_at) VALUES ('2026-12-01T10:00:00+00:00', '2026-12-01T10:00:00+00:00')")
        db.execute("PRAGMA user_version = 1")

    store = MemoryStore(path)
    store.remember("O Senhor gosta de jazz.")

    with sqlite3.connect(path) as db:
        assert db.execute("PRAGMA user_version").fetchone()[0] == 2
        assert db.execute("SELECT count(*) FROM conversations").fetchone()[0] == 1


def test_unreadable_memories_leave_them_out_of_the_prompt(store, caplog):
    client = RecordingClient()
    assistant = build_assistant(Config(), client, store, None)
    store.path.unlink()
    store.path.mkdir()

    assert "".join(assistant.ask("Oi")) == "Pois não, Senhor."

    assert "conversas anteriores" not in system_prompt(client)
    assert client.asked == []  # sem memória, nenhuma etapa extra
    assert any(r.exc_info for r in caplog.records)
