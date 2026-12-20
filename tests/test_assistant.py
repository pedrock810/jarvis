import re
from datetime import datetime, timedelta

import pytest

from ai.ollama_client import OllamaError
from core.assistant import Assistant, _estimate_tokens, greeting_for, is_continue_order, is_greeting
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
        assistant.pause_reply(0, heard=length)
        assert [m.content for m in assistant.history] == ["Conte", kept]

    "".join(assistant.ask("Outra"))
    assistant.pause_reply(0, heard=0)  # nada chegou a ser falado
    assert [m.content for m in assistant.history] == ["Conte", "Uma frase. Outra frase."]


def test_pausing_after_a_failed_reply_leaves_the_older_turns_alone():
    assistant, client = make_assistant()
    "".join(assistant.ask("Primeira"))
    client.fail_after_first_part = True
    with pytest.raises(OllamaError):
        "".join(assistant.ask("Segunda"))

    assistant.pause_reply(0, heard=0)

    assert [m.content for m in assistant.history] == ["Primeira", "Pois não, Senhor."]


# --- "continue" depois de uma interrupção


class StoryClient:
    """Escreve `STORY` palavra por palavra e continua do ponto em que a última mensagem parou."""

    def __init__(self):
        self.calls = []  # (mensagens, limite de tamanho)

    def chat(self, messages, tools=(), max_tokens=None):
        self.calls.append((list(messages), max_tokens))
        last = messages[-1]
        if last.role is Role.USER and last.content != "Conte":
            yield f"[{last.content}]"
            return
        done = last.content if last.role is Role.ASSISTANT else ""
        assert STORY.startswith(done)
        yield from re.findall(r"\S+\s*|\s+", STORY[len(done) :])


STORY = "Era uma vez um rei. Ele tinha três filhos. O mais velho saiu pelo mundo. Fim, Senhor."


def storyteller():
    client = StoryClient()
    return Assistant(Config(), client), client


def ask_until(assistant, text, written):
    """Pergunta e interrompe assim que `written` aparecer na resposta."""
    parts = assistant.ask(text)
    got = ""
    while written not in got:
        got += next(parts)
    parts.close()
    return got


def ask(assistant, text):
    return "".join(assistant.ask(text))


def test_continue_says_the_rest_already_written_without_asking_the_model():
    assistant, client = storyteller()
    ask(assistant, "Conte")
    second = STORY.index("Ele tinha")
    assistant.pause_reply(second, heard=STORY.index("O mais"))

    assert ask(assistant, "continue.") == STORY[second:]

    assert len(client.calls) == 1
    assert [m.content for m in assistant.history] == [
        "Conte", "Era uma vez um rei. Ele tinha três filhos.", "continue.", STORY[second:],
    ]


@pytest.mark.parametrize("cut", ["Era ", "rei. ", "três ", "filhos. ", "pelo "])
def test_continue_lets_the_model_finish_what_it_had_not_written(cut):
    assistant, client = storyteller()
    written = ask_until(assistant, "Conte", cut)

    rest = ask(assistant, "pode continuar")

    assert STORY.endswith(rest) and (written + rest).count("Era uma vez") <= 2
    sentence_start = max(written.rstrip().rfind(". ") + 2, 0) if ". " in written.rstrip() else 0
    assert rest == STORY[sentence_start:]  # desde o começo da frase cortada, sem pular nada
    messages, limit = client.calls[-1]
    assert (messages[-1].role, messages[-1].content) == (Role.ASSISTANT, written)
    assert messages[-2].content == "Conte"  # o modelo não vê o "continue"
    assert 0 < limit < Config().reply_tokens


def test_interrupted_twice_in_a_row():
    assistant, client = storyteller()
    ask(assistant, "Conte")
    second, third = STORY.index("Ele tinha"), STORY.index("O mais")
    assistant.pause_reply(second, heard=second)

    assert ask(assistant, "continue") == STORY[second:]
    assistant.pause_reply(third - second, heard=third - second)  # posições contadas do novo trecho

    assert ask(assistant, "continue") == STORY[third:]
    assert len(client.calls) == 1


def test_interrupted_while_the_rest_is_being_written():
    assistant, _ = storyteller()
    ask_until(assistant, "Conte", "três ")
    ask_until(assistant, "continue", "mais ")

    assert ask(assistant, "continue") == STORY[STORY.index("O mais") :]


def test_interrupted_before_the_first_word_is_answered_on_continue():
    assistant, client = storyteller()
    parts = assistant.ask("Conte")

    class Interrupted:
        def chat(self, messages, tools=()):
            raise KeyboardInterrupt
            yield

    assistant._client = Interrupted()
    with pytest.raises(KeyboardInterrupt):
        next(parts)
    assistant._client = client

    assert ask(assistant, "continue") == STORY


def test_a_finished_reply_is_never_extended():
    assistant, client = storyteller()
    ask(assistant, "Conte")
    assistant.pause_reply(len(STORY), heard=len(STORY))

    assert ask(assistant, "continue") == "[continue]"  # segue para o modelo, como um pedido comum
    assert all(limit is None for _, limit in client.calls)


def test_after_the_rest_is_said_there_is_nothing_left_to_continue():
    assistant, _ = storyteller()
    ask(assistant, "Conte")
    assistant.pause_reply(20)
    ask(assistant, "continue")

    assert ask(assistant, "continue") == "[continue]"


def test_one_question_in_between_keeps_the_place_and_two_forget_it():
    assistant, _ = storyteller()
    for questions, expected in ((1, STORY[20:]), (2, "[continue]")):
        ask(assistant, "Conte")
        assistant.pause_reply(20)
        for _ in range(questions):
            ask(assistant, "que horas são?")
        assert ask(assistant, "continue") == expected


def test_another_interrupted_reply_takes_the_place():
    assistant, _ = storyteller()
    ask(assistant, "Conte")
    assistant.pause_reply(20)
    ask(assistant, "outra")
    assistant.pause_reply(0, heard=7)

    assert ask(assistant, "continue") == "[outra]"


def test_clearing_the_conversation_forgets_the_place():
    assistant, _ = storyteller()
    ask(assistant, "Conte")
    assistant.pause_reply(20)
    assistant.reset()

    assert ask(assistant, "continue") == "[continue]"


def test_a_failure_while_continuing_keeps_the_place():
    assistant, client = storyteller()
    ask_until(assistant, "Conte", "três ")

    class Broken:
        def chat(self, messages, tools=(), max_tokens=None):
            raise OllamaError("caiu")
            yield

    assistant._client = Broken()
    with pytest.raises(OllamaError):
        ask(assistant, "continue")
    assistant._client = client

    assert ask(assistant, "continue") == STORY[STORY.index("Ele tinha") :]


@pytest.mark.parametrize(
    "text",
    ["continue", "Continue.", "continua!", "pode continuar", "Pode continuar, por favor.", "prossiga", "JARVIS, continue",
     "continue de onde parou", "continua de onde você parou.", "continue a explicação", "continue explicando",
     "pode continuar de onde você tinha parado?", "segue", "continue o que estava dizendo", "prosiga.", "pros siga"],
)
def test_recognizes_orders_to_continue(text):
    assert is_continue_order(text)


@pytest.mark.parametrize(
    "text",
    ["continue, mas mais resumido", "continua chovendo?", "continue com a história do Brasil", "quem continua no cargo?",
     "segue a receita do bolo", "pode parar", "pare", "não continue", ""],
)
def test_ignores_requests_that_only_look_like_continue(text):
    assert not is_continue_order(text)
