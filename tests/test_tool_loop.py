"""O ciclo de ferramentas do assistente, com um modelo de respostas roteirizadas."""

import logging

from core.assistant import MAX_MODEL_ROUNDS, Assistant
from core.config import Config
from core.messages import Role, ToolCall
from core.tools import Tool, ToolError, ToolRegistry


class ScriptedClient:
    """Cada chamada a chat() devolve a próxima rodada do roteiro."""

    def __init__(self, *rounds):
        self.rounds = list(rounds)
        self.calls = []  # (mensagens recebidas, ferramentas oferecidas) de cada chamada

    def chat(self, messages, tools=()):
        self.calls.append((list(messages), list(tools)))
        yield from self.rounds.pop(0)


def add(a: int, b: int) -> str:
    return str(a + b)


def refuse() -> str:
    raise ToolError("não autorizado")


def crash() -> str:
    raise RuntimeError("bug interno")


TOOLS = ToolRegistry(
    [
        Tool("add", "Soma dois números.", add),
        Tool("refuse", "Sempre recusa.", refuse),
        Tool("crash", "Sempre falha.", crash),
    ]
)


def run(client, text="pergunta"):
    assistant = Assistant(Config(), client, TOOLS)
    return assistant, "".join(assistant.ask(text))


def test_tool_result_goes_back_to_the_model():
    client = ScriptedClient(
        [ToolCall("add", {"a": 2, "b": 3})],
        ["São 5, ", "Senhor."],
    )

    assistant, reply = run(client, "Quanto é 2 + 3?")

    assert reply == "São 5, Senhor."
    second_call_messages, _ = client.calls[1]
    *_, request, result = second_call_messages
    assert request.role is Role.ASSISTANT and request.tool_calls == (ToolCall("add", {"a": 2, "b": 3}),)
    assert (result.role, result.content, result.tool_name) == (Role.TOOL, "5", "add")


def test_whole_exchange_is_stored_as_one_turn():
    client = ScriptedClient([ToolCall("add", {"a": 2, "b": 3})], ["São 5, Senhor."])

    assistant, _ = run(client)

    assert [m.role for m in assistant.history] == [Role.USER, Role.ASSISTANT, Role.TOOL, Role.ASSISTANT]


def test_tools_are_offered_except_in_the_last_round():
    client = ScriptedClient(*([[ToolCall("add", {"a": 1, "b": 1})]] * MAX_MODEL_ROUNDS))

    run(client)

    offered = [bool(tools) for _, tools in client.calls]
    assert offered == [True] * (MAX_MODEL_ROUNDS - 1) + [False]


def test_tool_call_in_last_round_is_ignored():
    client = ScriptedClient(
        [ToolCall("add", {"a": 1, "b": 1})],
        [ToolCall("add", {"a": 2, "b": 2})],
        [ToolCall("add", {"a": 3, "b": 3}), "Resposta final."],
    )

    assistant, reply = run(client)

    assert reply == "Resposta final."
    assert len(client.calls) == MAX_MODEL_ROUNDS
    assert assistant.history[-1].tool_calls == ()


def test_errors_go_back_to_the_model_without_crashing(caplog):
    client = ScriptedClient(
        [
            ToolCall("unknown"),
            ToolCall("add", {"a": 1}),
            ToolCall("refuse"),
            ToolCall("crash"),
        ],
        ["Tive problemas, Senhor."],
    )

    assistant, reply = run(client)

    results = [m.content for m in assistant.history if m.role is Role.TOOL]
    assert results == [
        "Erro: a ferramenta 'unknown' não existe.",
        "Erro: argumentos inválidos para a ferramenta 'add'.",
        "Erro: não autorizado",
        "Erro: a ferramenta 'crash' falhou.",
    ]
    assert reply == "Tive problemas, Senhor."
    assert any(r.levelno == logging.ERROR and r.exc_info for r in caplog.records)


def test_log_has_tool_names_but_never_arguments(caplog):
    caplog.set_level(logging.INFO)
    client = ScriptedClient([ToolCall("add", {"a": 123456, "b": 654321})], ["Pronto."])

    run(client)

    assert "Ferramenta add executada" in caplog.text
    assert "123456" not in caplog.text and "654321" not in caplog.text


def test_text_before_and_after_tools_is_separated():
    client = ScriptedClient(["Vou calcular.", ToolCall("add", {"a": 1, "b": 1})], ["Deu 2."])

    _, reply = run(client)

    assert reply == "Vou calcular.\nDeu 2."


def test_no_extra_separator_when_text_already_ends_with_a_line_break():
    client = ScriptedClient(["Vamos à conta:\n\n", ToolCall("add", {"a": 1, "b": 1})], ["Deu 2."])

    _, reply = run(client)

    assert reply == "Vamos à conta:\n\nDeu 2."


def test_interrupted_tool_exchange_keeps_only_the_question_and_what_was_said():
    client = ScriptedClient([ToolCall("add", {"a": 1, "b": 1})], ["Deu ", "2."])
    assistant = Assistant(Config(), client, TOOLS)

    reply = assistant.ask("pergunta")
    next(reply)
    reply.close()

    # Sem o pedido e o resultado da ferramenta: uma troca pela metade confundiria o modelo.
    assert [m.content for m in assistant.history] == ["pergunta", "Deu"]
    assert not any(m.tool_calls for m in assistant.history)


def test_continue_after_a_tool_keeps_its_result_and_does_not_run_it_again():
    client = ScriptedClient([ToolCall("add", {"a": 1, "b": 1})], ["Deu ", "2, e "], ["isso é par."])
    chat, client.chat = client.chat, lambda messages, tools=(), max_tokens=None: chat(messages, tools)
    assistant = Assistant(Config(), client, TOOLS)
    reply = assistant.ask("pergunta")
    assert next(reply) + next(reply) == "Deu 2, e "
    reply.close()

    assert "".join(assistant.ask("continue")) == "Deu 2, e isso é par."

    messages, _ = client.calls[-1]
    assert [(m.role.value, m.content) for m in messages[-4:]] == [
        ("user", "pergunta"), ("assistant", ""), ("tool", "2"), ("assistant", "Deu 2, e "),
    ]


def test_malformed_arguments_are_treated_as_missing():
    assert ToolCall("add", "não é um objeto").arguments == {}


def test_tool_messages_convert_to_ollama_format():
    from core.messages import Message

    request = Message(Role.ASSISTANT, "", tool_calls=[ToolCall("add", {"a": 1, "b": 2})])
    result = Message(Role.TOOL, "3", tool_name="add")

    assert request.to_ollama() == {
        "role": "assistant",
        "content": "",
        "tool_calls": [{"function": {"name": "add", "arguments": {"a": 1, "b": 2}}}],
    }
    assert result.to_ollama() == {"role": "tool", "content": "3", "tool_name": "add"}


def test_warm_up_sends_the_same_prompt_start_without_touching_history():
    class WarmingClient(ScriptedClient):
        def warm_up(self, messages, tools=()):
            self.warmed = (list(messages), list(tools))
            return True

    client = WarmingClient()
    assistant = Assistant(Config(), client, TOOLS)

    assert assistant.warm_up() is True

    messages, tools = client.warmed
    assert messages[0].role is Role.SYSTEM and messages[0].content.startswith(Config().system_prompt)
    assert tools == TOOLS.schemas()
    assert assistant.history == ()
