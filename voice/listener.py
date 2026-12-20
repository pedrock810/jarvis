"""Modo mãos-livres: o microfone fica aberto e o JARVIS atende quem o chama pelo nome.

Cada fala é transcrita no próprio computador. Só as que começam com "JARVIS" (ou "Ai, JARVIS",
"Ei, JARVIS"...) viram pedidos. As outras são descartadas ali mesmo: não aparecem na tela,
não vão para o modelo e não deixam registro no log, nem de que existiram.
"""

import re
from contextlib import closing

from voice.stt import SpeechInput

# Além de "Ai", "Aí", "Ei" e "Hey", aceita o que o Whisper às vezes escreve no lugar deles.
# "O Jarvis" fica de fora: é alguém falando dele, não com ele.
_CALL = re.compile(r"^\W*(?:(?:ai|aí|ei|hey|ais|ah|as|às|hei|em)\W+)?d?j[aá]rv[ie]s(?!\w)\W*", re.IGNORECASE)


def addressed(text: str) -> str | None:
    """O pedido, sem o nome, se a fala é para o JARVIS. "" se ele só foi chamado; None se não é."""
    match = _CALL.match(text)
    return text[match.end() :].strip() if match else None


class WakeListener:
    """Espera um pedido pelo microfone, que só fica aberto durante a espera."""

    def __init__(self, speech_input: SpeechInput):
        self._speech_input = speech_input

    def wait_for_request(self) -> str:
        """Espera, sem limite de tempo, uma fala que comece com o nome. "" se foi só o nome."""
        return self._listen(timeout=None, needs_name=True) or ""

    def wait_for_follow_up(self, timeout: float = 8.0) -> str | None:
        """Depois de só "JARVIS": a próxima fala vale sem o nome. None se o tempo acabar."""
        return self._listen(timeout, needs_name=False)

    def _listen(self, timeout: float | None, needs_name: bool) -> str | None:
        with closing(self._speech_input.utterances(timeout)) as utterances:
            for heard in utterances:
                request = addressed(heard.text)
                if request is None and not needs_name and heard.text:
                    request = heard.text
                if request is not None:
                    heard.log()
                    return request
        return None
