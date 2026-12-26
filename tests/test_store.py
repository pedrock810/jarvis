"""Memória em disco: conversas guardadas, retomadas e apagadas, num banco temporário."""

import logging
import sqlite3
from datetime import datetime, timedelta

import pytest

import memory.store
from ai.ollama_client import OllamaError
from core.assistant import Assistant
from core.config import Config
from core.main import open_memory, wipe_memory
from core.messages import Message, Role, ToolCall
from memory.store import MemoryStore

HOUR = timedelta(hours=1)


class FakeClient:
    def __init__(self, reply="Pois não, Senhor."):
        self.reply = reply

    def chat(self, messages, tools=(), max_tokens=None):
        first, _, rest = self.reply.partition(" ")
        yield first + " "
        yield rest


@pytest.fixture
def store(tmp_path):
    return MemoryStore(tmp_path / "data" / "jarvis.db")


def session(store, within=HOUR, reply="Pois não, Senhor.", **options):
    """Um JARVIS recém-aberto, com a conversa que ele retomaria."""
    return Assistant(Config(), FakeClient(reply), conversation=store.latest_conversation(within, **options))


def contents(assistant):
    return [m.content for m in assistant.history]


def later(monkeypatch, hours):
    now = datetime.now().astimezone() + timedelta(hours=hours)
    monkeypatch.setattr(memory.store, "_now", lambda: now)


def test_conversation_continues_after_a_restart(store):
    first = session(store)
    "".join(first.ask("Meu cachorro se chama Feijão"))
    "".join(first.ask("Como ele se chama?"))

    second = session(store)

    assert contents(second) == ["Meu cachorro se chama Feijão", "Pois não, Senhor.", "Como ele se chama?", "Pois não, Senhor."]
    assert second.history[0].created_at == first.history[0].created_at
    "".join(second.ask("E agora?"))
    assert len(session(store).history) == 6


def test_an_old_conversation_is_kept_but_not_continued(store, monkeypatch):
    "".join(session(store).ask("Antiga"))
    later(monkeypatch, 3)

    fresh = session(store, within=2 * HOUR)
    assert fresh.history == ()
    "".join(fresh.ask("Nova"))

    with sqlite3.connect(store.path) as db:
        assert db.execute("SELECT count(*) FROM conversations").fetchone()[0] == 2
    assert contents(session(store, within=2 * HOUR)) == ["Nova", "Pois não, Senhor."]


def test_zero_hours_always_starts_a_new_conversation(store):
    "".join(session(store).ask("Oi"))

    assert session(store, within=timedelta(0)).history == ()


def test_opening_without_talking_saves_nothing(store):
    session(store)

    with sqlite3.connect(store.path) as db:
        assert db.execute("SELECT count(*) FROM conversations").fetchone()[0] == 0


def test_tool_use_is_saved_and_restored(store):
    from tests.test_tool_loop import TOOLS, ScriptedClient

    client = ScriptedClient([ToolCall("add", {"a": 2, "b": 3})], ["Dá 5, Senhor."])
    "".join(Assistant(Config(), client, TOOLS, store.latest_conversation(HOUR)).ask("2 + 3?"))

    restored = session(store).history

    assert [(m.role, m.content, m.tool_calls, m.tool_name) for m in restored] == [
        (Role.USER, "2 + 3?", (), None),
        (Role.ASSISTANT, "", (ToolCall("add", {"a": 2, "b": 3}),), None),
        (Role.TOOL, "5", (), "add"),
        (Role.ASSISTANT, "Dá 5, Senhor.", (), None),
    ]


def test_an_interrupted_reply_is_saved_as_far_as_it_was_heard(store):
    assistant = session(store, reply="Uma frase. Outra frase.")
    "".join(assistant.ask("Conte"))
    assistant.pause_reply(0, heard=11)

    assert contents(session(store)) == ["Conte", "Uma frase."]


def test_reply_stopped_while_written_is_saved_as_far_as_it_was_written(store):
    parts = session(store, reply="Uma frase. Outra frase.").ask("Conte")
    next(parts)
    parts.close()

    assert contents(session(store)) == ["Conte", "Uma"]


def test_continue_after_a_restart_is_a_new_request(store):
    assistant = session(store, reply="Uma frase. Outra frase.")
    "".join(assistant.ask("Conte"))
    assistant.pause_reply(0, heard=11)

    reopened = session(store, reply="Retomando, Senhor.")
    assert "".join(reopened.ask("continue")) == "Retomando, Senhor."


def test_a_failed_reply_is_not_saved(store):
    class Broken:
        def chat(self, messages, tools=()):
            yield "Um"
            raise OllamaError("caiu")

    with pytest.raises(OllamaError):
        "".join(Assistant(Config(), Broken(), conversation=store.latest_conversation(HOUR)).ask("Oi"))

    assert session(store).history == ()


def test_clearing_deletes_the_conversation_from_disk_and_starts_another(store):
    assistant = session(store)
    "".join(assistant.ask("Segredo"))
    assistant.reset()
    "".join(assistant.ask("Depois"))

    assert contents(session(store)) == ["Depois", "Pois não, Senhor."]
    with sqlite3.connect(store.path) as db:
        assert db.execute("SELECT count(*) FROM messages WHERE content = 'Segredo'").fetchone()[0] == 0
    assert b"Segredo" not in store.path.read_bytes()  # sobrescrito, e não só marcado como livre


def test_wipe_asks_first_and_then_deletes_everything(store, monkeypatch, capsys):
    "".join(session(store).ask("Antiga, com segredo"))
    later(monkeypatch, 5)
    assistant = session(store)
    "".join(assistant.ask("Atual"))

    wipe_memory(store, assistant, ask=lambda prompt: "não")
    assert "Nada foi apagado" in capsys.readouterr().out
    assert len(session(store, within=10 * HOUR).history) == 2

    wipe_memory(store, assistant, ask=lambda prompt: " Sim ")

    assert "Tudo apagado" in capsys.readouterr().out
    assert assistant.history == ()
    assert session(store, within=10 * HOUR).history == ()
    assert b"segredo" not in store.path.read_bytes()


@pytest.mark.parametrize("error", [KeyboardInterrupt, EOFError])
def test_wipe_is_cancelled_by_ctrl_c(store, error, capsys):
    "".join(session(store).ask("Oi"))

    def ask(prompt):
        raise error

    wipe_memory(store, session(store), ask=ask)

    assert session(store).history != ()


def test_a_database_failure_never_stops_the_conversation(store, caplog):
    errors = []
    assistant = session(store, on_error=lambda: errors.append(1))
    store.path.unlink()
    store.path.mkdir()  # o arquivo virou uma pasta: nenhuma gravação funciona

    assert "".join(assistant.ask("Primeira")) == "Pois não, Senhor."
    assert "".join(assistant.ask("Segunda")) == "Pois não, Senhor."

    assert errors == [1]  # avisa uma vez só
    assert len(assistant.history) == 4  # a conversa segue na memória do programa
    assert any(r.exc_info for r in caplog.records)
    assert "Primeira" not in caplog.text


def test_unreadable_database_starts_without_memory(tmp_path, capsys, caplog):
    path = tmp_path / "jarvis.db"
    path.write_bytes(b"isto nao e um banco de dados" * 100)

    store, conversation = open_memory(Config(memory_file=path))

    assert store is conversation is None
    assert "Sigo sem guardar" in capsys.readouterr().out
    assert any(r.exc_info for r in caplog.records)


def test_database_from_a_newer_version_is_not_touched(tmp_path):
    path = tmp_path / "jarvis.db"
    with sqlite3.connect(path) as db:
        db.execute("PRAGMA user_version = 99")

    with pytest.raises(sqlite3.DatabaseError):
        MemoryStore(path)


def test_conversation_text_never_goes_to_the_log(store, caplog):
    caplog.set_level(logging.DEBUG)
    "".join(session(store).ask("Minha senha é 1234"))
    open_memory(Config(memory_file=store.path))

    assert "1234" not in caplog.text and "senha" not in caplog.text
    assert "Conversa retomada: trocas=1" in caplog.text


def test_resumed_conversation_is_announced(store, capsys):
    from core.main import announce_resumed

    "".join(session(store).ask("Oi"))
    _, conversation = open_memory(Config(memory_file=store.path))

    announce_resumed(conversation)
    assert "Continuando a conversa das" in capsys.readouterr().out
    announce_resumed(store.latest_conversation(timedelta(0)))
    assert capsys.readouterr().out == ""
