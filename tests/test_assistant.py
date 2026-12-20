import re
from datetime import datetime, timedelta

import pytest

from ai.ollama_client import OllamaError
from core.assistant import Assistant, _estimate_tokens, greeting_for, is_greeting
from core.dates import spoken_date
from core.config import Config
from core.messages import Message, Role


class FakeClient:
    """Faz o papel do Ollama: guarda o que recebeu e devolve uma resposta fixa."""

    def __init__(self, reply="Pois não, Senhor.", fail_after_first_part=False):
        self.reply = reply
        self.fail_after_first_part = fail_after_first_part
        self.received: list[Message] = []
        self.tools = None

    def chat(self, messages, tools=()):
        self.received = list(messages)
        self.tools = list(tools)
        yield self.reply[:5]
        if self.fail_after_first_part:
            raise OllamaError("conexão perdida")
        yield self.reply[5:]


def make_assistant(**client_options):
    client = FakeClient(**client_options)
    return Assistant(Config(), client), client


def test_reply_is_streamed_and_stored_as_a_turn():
    assistant, client = make_assistant()

    reply = "".join(assistant.ask("Olá"))

    assert reply == "Pois não, Senhor."
    assert [(m.role, m.content) for m in assistant.history] == [
        (Role.USER, "Olá"),
        (Role.ASSISTANT, "Pois não, Senhor."),
    ]


def test_model_receives_system_prompt_with_date_history_and_question():
    assistant, client = make_assistant()
    "".join(assistant.ask("Primeira"))

    "".join(assistant.ask("Segunda"))

    system, *history, clock, question = client.received
    assert system.role is Role.SYSTEM
    assert Config().system_prompt in system.content
    assert spoken_date(datetime.now()) in system.content
    assert f"Amanhã: {spoken_date(datetime.now() + timedelta(days=1))}." in system.content
    assert f"Ontem: {spoken_date(datetime.now() - timedelta(days=1))}." in system.content
    assert re.search(r"de \d{4}, \d{2}:\d{2}\.", system.content)
    assert "Cumprimento" not in system.content  # "Segunda" não é um cumprimento
    assert client.tools == []  # sem ferramentas registradas, nenhuma é oferecida
    assert [m.content for m in history] == ["Primeira", "Pois não, Senhor."]
    assert (question.role, question.content) == (Role.USER, "Segunda")
    # A hora de novo, perto da pergunta, para uma conversa confusa não a esconder.
    assert clock.role is Role.SYSTEM
    assert re.fullmatch(r"Agora são \d{2}:\d{2}\.", clock.content)


def test_failed_reply_stays_out_of_history():
    assistant, _ = make_assistant(fail_after_first_part=True)

    with pytest.raises(OllamaError):
        "".join(assistant.ask("Olá"))

    assert assistant.history == ()


def test_reset_forgets_the_conversation():
    assistant, client = make_assistant()
    "".join(assistant.ask("Meu cachorro se chama Feijão"))

    assistant.reset()
    "".join(assistant.ask("Como se chama meu cachorro?"))

    assert [m.role for m in client.received] == [Role.SYSTEM, Role.USER]


def test_long_conversation_drops_oldest_whole_turns_to_fit_context():
    assistant, client = make_assistant(reply="r" * 600)
    budget = Config().context_tokens - Config().reply_tokens

    for i in range(60):
        "".join(assistant.ask(f"pergunta {i} " + "p" * 300))
        assert sum(map(_estimate_tokens, client.received)) <= budget

    _, *history, _, _ = client.received  # sistema, conversa, hora e pergunta
    assert 0 < len(history) < 2 * 59
    assert [m.role for m in history] == [Role.USER, Role.ASSISTANT] * (len(history) // 2)
    assert history[-2].content.startswith("pergunta 58 ")


def test_question_larger_than_context_is_sent_alone():
    assistant, client = make_assistant()
    "".join(assistant.ask("curta"))

    "".join(assistant.ask("x" * 50_000))

    assert [m.role for m in client.received] == [Role.SYSTEM, Role.USER]


@pytest.mark.parametrize(
    ("hour", "greeting"),
    [(0, "boa noite"), (4, "boa noite"), (5, "bom dia"), (11, "bom dia"),
     (12, "boa tarde"), (17, "boa tarde"), (18, "boa noite"), (23, "boa noite")],
)
def test_greeting_matches_the_hour(hour, greeting):
    assert greeting_for(hour) == greeting


@pytest.mark.parametrize(
    ("moment", "spoken"),
    [
        (datetime(2026, 12, 13, 20, 30), "domingo, 13 de dezembro de 2026"),
        (datetime(2027, 3, 1, 9, 0), "segunda-feira, 1º de março de 2027"),
        (datetime(2026, 2, 28), "sábado, 28 de fevereiro de 2026"),
    ],
)
def test_date_is_given_in_words(moment, spoken):
    assert spoken_date(moment) == spoken


@pytest.mark.parametrize(
    "text",
    ["Boa noite, JARVIS", "Oi", "JARVIS, bom dia!", "Olá, tudo bem?", "e aí, jarvis", "Ai JARVIS, boa tarde", "  Bom dia."],
)
def test_recognizes_greetings(text):
    assert is_greeting(text)


@pytest.mark.parametrize(
    "text",
    ["Que horas são?", "Boa pergunta, mas e o resto?", "Oito vezes sete?", "JARVIS, que dia é hoje?", "Olhe isto", "Diga oi"],
)
def test_ignores_messages_that_are_not_greetings(text):
    assert not is_greeting(text)


def test_greeting_for_the_hour_is_given_only_when_the_user_greets():
    assistant, client = make_assistant()

    "".join(assistant.ask("Boa noite, JARVIS"))
    greeted = client.received[0].content
    "".join(assistant.ask("Que horas são?"))
    asked = client.received[0].content

    assert re.search(r"\nCumprimento certo para esta hora: (bom dia|boa tarde|boa noite)\.$", greeted)
    assert "Cumprimento" not in asked


def test_interrupted_reply_keeps_what_was_already_said():
    assistant, _ = make_assistant()
    parts = assistant.ask("Conte uma história")

    assert next(parts) == "Pois "
    parts.close()

    assert [(m.role, m.content) for m in assistant.history] == [
        (Role.USER, "Conte uma história"),
        (Role.ASSISTANT, "Pois"),
    ]


def test_reply_interrupted_before_the_first_word_is_forgotten():
    assistant, _ = make_assistant(reply="     Pois não")
    parts = assistant.ask("Conte uma história")

    next(parts)
    parts.close()

    assert assistant.history == ()


def test_history_is_cut_to_what_the_user_heard():
    assistant, _ = make_assistant(reply="Uma frase. Outra frase.")

    for length, kept in ((11, "Uma frase."), (23, "Uma frase. Outra frase."), (500, "Uma frase. Outra frase.")):
        assistant.reset()
        "".join(assistant.ask("Conte"))
        assistant.cut_last_reply(length)
        assert [m.content for m in assistant.history] == ["Conte", kept]

    assistant.cut_last_reply(0)  # nada chegou a ser falado
    assert assistant.history == ()


def test_cutting_after_a_failed_reply_leaves_the_older_turns_alone():
    assistant, client = make_assistant()
    "".join(assistant.ask("Primeira"))
    client.fail_after_first_part = True
    with pytest.raises(OllamaError):
        "".join(assistant.ask("Segunda"))

    assistant.cut_last_reply(0)

    assert [m.content for m in assistant.history] == ["Primeira", "Pois não, Senhor."]
