"""Simula o Ollama com um transporte de teste do httpx, sem precisar dele rodando."""

import json
import logging

import httpx
import pytest

from ai.ollama_client import TRUNCATED_NOTICE, OllamaClient, OllamaError
from core.config import Config
from core.messages import Message, Role

QUESTION = [Message(Role.USER, "Qual é o meu segredo?")]


def chunk(content="", done=False, **extra):
    return {
        "model": "qwen3:8b",
        "created_at": "2026-12-05T12:00:00Z",
        "message": {"role": "assistant", "content": content},
        "done": done,
        **extra,
    }


def ndjson(*parts):
    return "\n".join(json.dumps(part) for part in parts).encode()


def client_for(handler, **config):
    return OllamaClient(Config(**config), transport=httpx.MockTransport(handler))


def raising(error):
    def handler(request):
        raise error

    return handler


def test_streams_reply_and_logs_metadata_but_not_text(caplog):
    caplog.set_level(logging.INFO)
    stream = ndjson(
        chunk("Seu segredo, "),
        chunk("Senhor, é bem guardado."),
        chunk(done=True, done_reason="stop", prompt_eval_count=42),
    )
    client = client_for(lambda request: httpx.Response(200, content=stream))

    parts = list(client.chat(QUESTION))

    assert parts == ["Seu segredo, ", "Senhor, é bem guardado."]
    assert "mensagens=1 tokens_entrada=42 caracteres_resposta=36 pedidos_ferramenta=0" in caplog.text
    assert "segredo" not in caplog.text


def test_reply_cut_at_the_size_limit_is_flagged(caplog):
    stream = ndjson(chunk("Uma resposta muito"), chunk(done=True, done_reason="length"))
    client = client_for(lambda request: httpx.Response(200, content=stream))

    parts = list(client.chat(QUESTION))

    assert parts == ["Uma resposta muito", TRUNCATED_NOTICE]
    assert "Resposta cortada no limite de 2048 tokens" in caplog.text


def test_sends_model_options_and_messages():
    sent = {}

    def handler(request):
        sent.update(json.loads(request.content))
        return httpx.Response(200, content=ndjson(chunk("ok", done=True)))

    list(client_for(handler, context_tokens=2048, temperature=0.3).chat(QUESTION))

    assert sent["model"] == "qwen3:8b"
    assert sent["messages"] == [{"role": "user", "content": "Qual é o meu segredo?"}]
    assert sent["options"] == {"num_ctx": 2048, "num_predict": 512, "temperature": 0.3}

    list(client_for(handler, context_tokens=2048).chat(QUESTION, max_tokens=300))

    assert sent["options"]["num_predict"] == 300


def test_reply_written_so_far_is_continued_as_an_answer_and_not_as_thinking():
    sent = {}

    def handler(request):
        sent.update(json.loads(request.content))
        return httpx.Response(200, content=ndjson(chunk(" e fim.", done=True)))

    so_far = Message(Role.ASSISTANT, "Era uma vez")
    list(client_for(handler).chat([*QUESTION, so_far]))
    assert sent["messages"][-1]["content"] == "<think>\n\n</think>\n\nEra uma vez"

    list(client_for(handler).chat(QUESTION))
    assert sent["messages"] == [{"role": "user", "content": "Qual é o meu segredo?"}]
    assert sent["think"] is False


@pytest.mark.parametrize("call", ["check", "chat"])
def test_ollama_not_running(call, caplog):
    client = client_for(raising(httpx.ConnectError("connection refused")))

    with pytest.raises(OllamaError, match="Não consegui falar com o Ollama em http://127.0.0.1:11434"):
        client.check() if call == "check" else list(client.chat(QUESTION))
    assert "Sem conexão com o Ollama" in caplog.text


@pytest.mark.parametrize("call", ["check", "chat"])
def test_model_not_installed(call):
    client = client_for(
        lambda request: httpx.Response(404, json={"error": "model 'qwen3:8b' not found"})
    )

    with pytest.raises(OllamaError, match="não está instalado. Para instalar: ollama pull qwen3:8b"):
        client.check() if call == "check" else list(client.chat(QUESTION))


def test_timeout_has_its_own_message(caplog):
    client = client_for(raising(httpx.ReadTimeout("timed out")), timeout_seconds=30)

    with pytest.raises(OllamaError, match="demorou mais de 30 segundos.*JARVIS_TIMEOUT"):
        list(client.chat(QUESTION))
    assert "Tempo esgotado" in caplog.text


def test_timeout_message_uses_singular_for_one_second():
    client = client_for(raising(httpx.ReadTimeout("timed out")), timeout_seconds=1)

    with pytest.raises(OllamaError, match="demorou mais de 1 segundo para"):
        list(client.chat(QUESTION))


def test_error_in_the_middle_of_a_reply():
    stream = ndjson(chunk("Começando a"), {"error": "llama runner process has terminated"})
    client = client_for(lambda request: httpx.Response(200, content=stream))

    reply = client.chat(QUESTION)
    assert next(reply) == "Começando a"
    with pytest.raises(OllamaError, match="O Ollama devolveu um erro: llama runner process has terminated"):
        next(reply)


def test_server_error(caplog):
    client = client_for(
        lambda request: httpx.Response(500, json={"error": "model requires more system memory"})
    )

    with pytest.raises(OllamaError, match="O Ollama devolveu um erro: model requires more system memory"):
        list(client.chat(QUESTION))
    assert "status 500" in caplog.text


def test_invalid_host():
    with pytest.raises(OllamaError, match="Endereço do Ollama inválido"):
        OllamaClient(Config(ollama_host="http://127.0.0.1:abc"))


def test_warm_up_uses_the_real_context_and_tools_but_generates_only_a_few_tokens(caplog):
    caplog.set_level(logging.INFO)
    sent = {}

    def handler(request):
        sent.update(json.loads(request.content))
        return httpx.Response(200, json=chunk("Ol", done=True))

    tools = [{"type": "function", "function": {"name": "calculate", "parameters": {}}}]
    assert client_for(handler, context_tokens=8192).warm_up(QUESTION, tools) is True

    assert sent["options"]["num_ctx"] == 8192
    assert 1 < sent["options"]["num_predict"] < 20  # com 1, a geração em si não é aquecida
    assert sent["stream"] is False
    assert [t["function"]["name"] for t in sent["tools"]] == ["calculate"]
    assert "Modelo aquecido" in caplog.text
    assert "segredo" not in caplog.text


def test_failed_warm_up_is_only_logged(caplog):
    client = client_for(raising(httpx.ConnectError("connection refused")))

    assert client.warm_up(QUESTION) is False
    assert "Sem conexão com o Ollama na preparação" in caplog.text


def test_decide_asks_for_json_without_thinking_or_variation_and_reads_it():
    sent = {}

    def handler(request):
        sent.update(json.loads(request.content))
        return httpx.Response(200, json=chunk('{"lembrar": [], "esquecer": [2]}', done=True))

    schema = {"type": "object"}
    assert client_for(handler).decide(QUESTION, schema) == {"lembrar": [], "esquecer": [2]}
    assert sent["format"] == schema and sent["stream"] is False and sent["think"] is False
    assert sent["options"]["temperature"] == 0 and sent["options"]["num_predict"] == 200


def test_decide_returns_none_for_text_that_is_not_json(caplog):
    def handler(request):
        return httpx.Response(200, json=chunk("Claro, Senhor!", done=True))

    assert client_for(handler).decide(QUESTION, {"type": "object"}) is None
    assert "Claro" not in caplog.text

