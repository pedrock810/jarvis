"""Modo mãos-livres: o microfone fica aberto e o JARVIS atende quem o chama pelo nome.

Cada fala é transcrita no próprio computador. Só as que começam com "JARVIS" (ou "Ai, JARVIS",
"Ei, JARVIS"...) viram pedidos. As outras são descartadas ali mesmo: não aparecem na tela,
não vão para o modelo e não deixam registro no log, nem de que existiram.
"""

import re
import time
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, closing
from dataclasses import dataclass

from voice.stt import SpeechInput

# Além de "Ai", "Aí", "Ei" e "Hey", aceita o que o Whisper às vezes escreve no lugar deles.
# "O Jarvis" fica de fora: é alguém falando dele, não com ele.
_CALL = re.compile(r"^\W*(?:(?:ai|aí|ei|hey|ais|ah|as|às|e|hei|em)\W+)?d?j[aá]rv[ie]s(?!\w)\W*", re.IGNORECASE)


def addressed(text: str) -> str | None:
    """O pedido, sem o nome, se a fala é para o JARVIS. "" se ele só foi chamado; None se não é."""
    match = _CALL.match(text)
    return text[match.end() :].strip() if match else None


# Ordens que só calam. O fim da lista é como o Whisper às vezes escreve "pare".
_STOP = re.compile(
    r"^\W*(?:(?:já|pode|por favor)\W+)*"
    r"(?:pare|para|parar|parou|chega|basta|silêncio|(?:fica |fique )?quieto|cal[ae] a boca|cale-se"
    r"|parã|pari|par|party)"
    r"(?:\W+(?:de falar|por favor|agora))*\W*$",
    re.IGNORECASE,
)


def is_stop_order(text: str) -> bool:
    return _STOP.match(text) is not None


@dataclass(frozen=True)
class Request:
    text: str  # "" se ele só foi chamado pelo nome
    clear: bool = True  # False se a fala era para ele, mas não deu para entender
    final: bool = True  # False se só o chamado foi ouvido, e a pessoa ainda está falando


class WakeListener:
    """Transforma o que o microfone ouve em pedidos ao JARVIS, e descarta todo o resto."""

    def __init__(self, speech_input: SpeechInput):
        self._speech_input = speech_input
        self._follow_up_until = 0.0

    def microphone_open(self) -> AbstractContextManager[None]:
        """Mantém o microfone aberto durante a conversa inteira."""
        return self._speech_input.microphone_open()

    def expect_follow_up(self, seconds: float = 8.0) -> None:
        """Uma fala que comece até lá vale sem o nome. Com zero, o nome volta a ser necessário."""
        self._follow_up_until = time.monotonic() + seconds if seconds else 0.0

    def requests(self, answering: Callable[[], bool] = lambda: False) -> Iterator[Request]:
        """Escuta sem parar. Enquanto `answering` disser sim, um chamado é avisado já no começo
        da fala (`final=False`), para o JARVIS se calar logo; o pedido completo vem em seguida."""
        called_at = None
        with closing(self._speech_input.utterances(early=answering)) as utterances:
            for heard in utterances:
                text = addressed(heard.text)
                if heard.partial:
                    if text is not None:
                        called_at = heard.started_at
                        yield Request(text, final=False)
                    continue
                if text is None and heard.text and heard.started_at <= self._follow_up_until:
                    text = heard.text
                if text is None and heard.started_at == called_at:
                    text = ""  # ele já se calou por causa desta fala: pergunta o que foi
                if text is not None:
                    heard.log()
                    # Só o nome é um chamado, mesmo dito baixinho: não há o que repetir.
                    yield Request(text, clear=heard.clear or not text)
