"""Decide, a cada mensagem do usuário, o que guardar ou apagar da memória.

É uma chamada curta e separada ao modelo, antes da resposta, com exemplos e uma resposta
em JSON. Deixar isso para ferramentas na resposta principal não funcionou com o qwen3:8b:
ele não guardava preferências, ou dizia "Anotado" sem guardar nada.
"""

import json
import logging
import sqlite3
from dataclasses import dataclass, field

from ai.ollama_client import OllamaClient, OllamaError
from core.messages import Message, Role
from memory.store import MemoryStore

log = logging.getLogger(__name__)

MAX_CHANGES = 3  # por mensagem; mais que isso é sinal de que o modelo se perdeu

INSTRUCTIONS = """\
Você cuida da memória do JARVIS sobre o usuário, que ele chama de Senhor. Leia a mensagem do \
Senhor e decida o que guardar ou apagar.

Guarde:
- o que ele pedir para lembrar ou anotar;
- fatos duradouros sobre ele: nome, família, animais, onde mora, trabalho, saúde, datas importantes;
- preferências e gostos, inclusive de como quer ser atendido.

Não guarde perguntas, pedidos, como ele está agora ou o que vai fazer hoje, conhecimentos \
gerais, nem o que já está nas memórias.

Apague as memórias que ele pedir para esquecer, pelo número. Se um fato novo corrige ou \
atualiza uma memória, informe o número dela em substitui.

Escreva cada fato curto e completo, em terceira pessoa: "O Senhor tem um cachorro chamado Feijão."

Na maioria das mensagens não há nada a guardar nem a apagar: devolva as duas listas vazias."""

SCHEMA = {
    "type": "object",
    "properties": {
        "lembrar": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"fato": {"type": "string"}, "substitui": {"type": ["integer", "null"]}},
                "required": ["fato"],
            },
        },
        "esquecer": {"type": "array", "items": {"type": "integer"}},
    },
    "required": ["lembrar", "esquecer"],
}


def _ask(memories: list[str], text: str) -> str:
    lines = "\n".join(f"[{number}] {memory}" for number, memory in enumerate(memories, start=1)) or "nenhuma"
    return f"Memórias atuais:\n{lines}\n\nMensagem do Senhor: {text}"


def _answer(*facts: str | tuple[str, int], forget: tuple[int, ...] = ()) -> str:
    remember = [{"fato": f, "substitui": None} if isinstance(f, str) else {"fato": f[0], "substitui": f[1]} for f in facts]
    return json.dumps({"lembrar": remember, "esquecer": list(forget)}, ensure_ascii=False)


# Exemplos de propósito diferentes das frases usadas nas avaliações. Um modelo pequeno segue
# exemplos muito melhor que regras: só com as regras, ele não guardava preferências.
EXAMPLES = (
    ([], "Prefiro que você me responda em tópicos.", _answer("O Senhor prefere respostas em tópicos.")),
    ([], "Seja breve: quanto é 12 vezes 12?", _answer()),
    (["O Senhor gosta de jazz."], "Não gosto de futebol.", _answer("O Senhor não gosta de futebol.")),
    (["O Senhor gosta de jazz."], "Hoje estou com dor de cabeça.", _answer()),
    ([], "Meu irmão se chama Rui e mora em Braga.", _answer("O irmão do Senhor se chama Rui e mora em Braga.")),
    ([], "Me sugira um presente para a minha mãe.", _answer()),
    (["O Senhor gosta de jazz.", "O irmão do Senhor se chama Rui."], "Pode esquecer o meu irmão.", _answer(forget=(2,))),
    (["O Senhor trabalha num banco.", "O Senhor gosta de jazz."], "Mudei de emprego, agora sou professor.", _answer(("O Senhor é professor.", 1))),
    (["O Senhor gosta de jazz."], "Qual é a capital do Japão?", _answer()),
)


@dataclass(frozen=True)
class MemoryChanges:
    saved: tuple[str, ...] = ()
    forgotten: tuple[str, ...] = ()

    def __bool__(self) -> bool:
        return bool(self.saved or self.forgotten)


@dataclass
class MemoryKeeper:
    client: OllamaClient
    store: MemoryStore
    _messages: list[Message] = field(init=False)

    def __post_init__(self):
        self._messages = [Message(Role.SYSTEM, INSTRUCTIONS)]
        for memories, text, answer in EXAMPLES:
            self._messages += [Message(Role.USER, _ask(memories, text)), Message(Role.ASSISTANT, answer)]

    def update(self, text: str) -> MemoryChanges:
        """Guarda e apaga o que a mensagem pedir. Uma falha nunca impede a resposta."""
        try:
            memories = self.store.memories()
            decision = self.client.decide([*self._messages, Message(Role.USER, _ask([m.text for m in memories], text))], SCHEMA)
            return self._apply(decision, memories)
        except (OllamaError, sqlite3.Error):
            log.exception("Não foi possível atualizar a memória")
            return MemoryChanges()

    def _apply(self, decision, memories) -> MemoryChanges:
        if not isinstance(decision, dict):
            return MemoryChanges()
        by_number = {number: memory for number, memory in enumerate(memories, start=1)}
        saved, forgotten = [], []
        for number in _numbers(decision.get("esquecer"))[:MAX_CHANGES]:
            if (memory := by_number.pop(number, None)) and self.store.forget(memory.id):
                forgotten.append(memory.text)
        for item in (decision.get("lembrar") or [])[:MAX_CHANGES]:
            if not isinstance(item, dict) or not isinstance(item.get("fato"), str) or not item["fato"].strip():
                continue
            replaced = by_number.pop(item.get("substitui"), None) if isinstance(item.get("substitui"), int) else None
            if any(item["fato"].strip() == m.text for m in memories):
                continue  # já guardado
            self.store.remember(item["fato"], replaces=replaced.id if replaced else None)
            saved.append(" ".join(item["fato"].split()))
            if replaced:
                forgotten.append(replaced.text)
        if saved or forgotten:
            log.info("Memória atualizada: guardadas=%d apagadas=%d", len(saved), len(forgotten))
        return MemoryChanges(tuple(saved), tuple(forgotten))


def _numbers(value) -> list[int]:
    return [n for n in value if isinstance(n, int) and not isinstance(n, bool)] if isinstance(value, list) else []
