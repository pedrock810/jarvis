"""Conversa só por voz: escuta sem parar, responde em segundo plano e aceita ser interrompido."""

import logging
import sys
import threading
from collections.abc import Callable

from core.assistant import Assistant
from voice.listener import Request, WakeListener, is_stop_order
from voice.tts import Speaker

log = logging.getLogger(__name__)

ACKNOWLEDGEMENT = "Pois não, Senhor?"
NOT_UNDERSTOOD = "Não entendi, Senhor. Pode repetir?"
MAX_REPEATS = 2  # quantas vezes ele pede para repetir antes de voltar a esperar o nome

# Escreve e fala a resposta a um pedido, até terminar ou a função recebida dizer que foi cancelada.
Respond = Callable[[str, Callable[[], bool]], None]


class HandsFree:
    """A escuta fica na linha principal, e cada resposta numa linha própria. Assim, um chamado
    no meio de uma resposta cala a voz e para a geração, e a fala seguinte já é o novo pedido."""

    def __init__(self, assistant: Assistant, listener: WakeListener, respond: Respond, speaker: Speaker | None = None):
        self._assistant = assistant
        self._listener = listener
        self._respond = respond
        self._speaker = speaker
        self._talking: threading.Thread | None = None
        self._cancelled = threading.Event()
        self._answering = False  # falando uma resposta, e não só "Pois não, Senhor?"
        self._repeats = 0

    def run(self) -> None:
        """Conversa até um Ctrl+C durante a espera ou um erro no microfone."""
        try:
            with self._listener.microphone_open():
                print('JARVIS pronto. Diga "JARVIS" e o seu pedido. Ctrl+C encerra.', flush=True)
                while self._listen():
                    pass
        except KeyboardInterrupt:
            print()
        except Exception:
            log.exception("Erro inesperado ao ouvir")
            print("Não consegui ouvir pelo microfone. Os detalhes ficaram no log.", file=sys.stderr)
        finally:
            self._interrupt()

    def _listen(self) -> bool:
        """Atende pedidos até um Ctrl+C. Devolve False se ele for para encerrar."""
        try:
            for request in self._listener.requests(answering=self._busy):
                self._handle(request)
        except KeyboardInterrupt:
            if self._busy():
                self._interrupt()  # o primeiro Ctrl+C só interrompe a resposta
                return True
            print()
        return False

    def _handle(self, request: Request) -> None:
        self._interrupt()
        if not request.final:
            return
        self._listener.expect_follow_up(0)
        if is_stop_order(request.text):
            self._repeats = 0
        elif not request.clear:
            # O que não foi entendido não vai para o modelo nem para o histórico, onde
            # atrapalharia o resto da conversa.
            self._repeats += 1
            if self._repeats > MAX_REPEATS:
                self._repeats = 0
            else:
                self._start(self._ask_user, NOT_UNDERSTOOD)
        elif not request.text:
            self._start(self._ask_user, ACKNOWLEDGEMENT)
        else:
            self._repeats = 0
            print(f"\nVocê (voz): {request.text}", flush=True)
            self._start(self._answer, request.text)

    def _busy(self) -> bool:
        return self._talking is not None and self._talking.is_alive()

    def _start(self, action: Callable[[str, threading.Event], None], text: str) -> None:
        self._cancelled = threading.Event()
        self._answering = action == self._answer
        self._talking = threading.Thread(target=action, args=(text, self._cancelled), name="resposta", daemon=True)
        self._talking.start()

    def _interrupt(self) -> None:
        if not self._busy():
            return
        self._cancelled.set()
        spoken = self._speaker.stop() if self._speaker else None
        while self._talking.is_alive():
            self._talking.join(timeout=0.2)  # espera curta, para o Ctrl+C funcionar no Windows
        if self._speaker:
            self._speaker.stop()  # o que ainda tenha entrado na fila enquanto ela terminava
        if self._answering:
            log.info("Resposta interrompida pelo usuário")
            if spoken is not None:
                self._assistant.pause_reply(spoken.start, heard=spoken.end)

    def _answer(self, text: str, cancelled: threading.Event) -> None:
        self._respond(text, cancelled.is_set)
        self._finish_speaking(cancelled)

    def _ask_user(self, sentence: str, cancelled: threading.Event) -> None:
        """Pergunta algo ao usuário. A próxima fala dele vale sem o nome, mesmo que se adiante."""
        self._listener.expect_follow_up(60)
        print(f"\nJARVIS: {sentence}", flush=True)
        if self._speaker:
            self._speaker.say(sentence)
        self._finish_speaking(cancelled)
        if not cancelled.is_set():
            self._listener.expect_follow_up()

    def _finish_speaking(self, cancelled: threading.Event) -> None:
        while self._speaker and not cancelled.is_set() and not self._speaker.wait(timeout=0.2):
            pass
