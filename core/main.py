"""Conversa com o JARVIS no terminal, ou só por voz. Uso: python -m core.main [--voz]"""

import argparse
import logging
import sys
import threading
from pathlib import Path

from actions import calculator, dates
from ai.ollama_client import OllamaClient, OllamaError
from core.assistant import Assistant
from core.config import ConfigError, load_config
from core.log import setup_logging
from core.tools import ToolRegistry
from voice.listener import WakeListener
from voice.stt import SpeechInput, start_speech_input
from voice.tts import Speaker, start_speaker

log = logging.getLogger(__name__)

HELP = """\
/ajuda   mostra esta ajuda
/limpar  esquece a conversa atual
/falar   faz uma pergunta por voz, pelo microfone
/voz     liga ou desliga a fala
/sair    encerra o JARVIS
Ctrl+C   interrompe uma resposta ou a fala"""


ACKNOWLEDGEMENT = "Pois não, Senhor?"
NOT_UNDERSTOOD = "Não entendi, Senhor. Pode repetir?"
MAX_REPEATS = 2  # quantas vezes ele pede para repetir antes de voltar a esperar o nome


def main(arguments: list[str] | None = None) -> int:
    # Garante os acentos mesmo quando a entrada ou a saída é redirecionada.
    for stream in (sys.stdin, sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(prog="python -m core.main", description="JARVIS, o seu assistente pessoal.")
    parser.add_argument("--voz", action="store_true", help='modo mãos-livres: chame "JARVIS" e fale')
    options = parser.parse_args(arguments)

    try:
        config = load_config()
    except ConfigError as error:
        print(error, file=sys.stderr)
        return 1

    try:
        setup_logging(config)
        log.info("JARVIS iniciando")
        client = OllamaClient(config)
        client.check()
    except OllamaError as error:
        print(error, file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 1
    except Exception:
        log.exception("Erro inesperado ao iniciar")
        print(_unexpected_error_message(config.log_file), file=sys.stderr)
        return 1

    assistant = Assistant(config, client, ToolRegistry([calculator.TOOL, *dates.TOOLS]))
    # Aquece o modelo enquanto a voz carrega e o usuário digita a primeira pergunta.
    warming = threading.Thread(target=warm_up, args=(assistant,), name="aquecimento", daemon=True)
    warming.start()
    speaker = start_speaker(config) if config.voice_enabled or options.voz else None
    speaking = speaker is not None
    speech_input: SpeechInput | None = None

    if options.voz:
        if speech_input := start_speech_input(config):
            if not wait_until_warm(warming):
                return 1
            hands_free(assistant, WakeListener(speech_input), config.log_file, speaker)
            if speaker:
                speaker.close()
            log.info("JARVIS encerrado")
            return 0
        print("Sem a escuta, sigo no modo de texto.")

    print(f"JARVIS pronto ({config.model}). Digite /ajuda para ver os comandos.")

    while True:
        try:
            text = input("\nVocê: ").strip()
        except KeyboardInterrupt:
            if speaker and speaker.busy:
                speaker.stop()  # o primeiro Ctrl+C só cala a voz
                continue
            print()
            break
        except EOFError:
            # A entrada redirecionada chegou ao fim: deixa terminar de falar antes de sair.
            if speaker:
                speaker.wait(timeout=120)
            print()
            break

        match text.lower():
            case "":
                continue
            case "/sair":
                break
            case "/ajuda":
                print(HELP)
            case "/falar":
                # Preparada no primeiro uso. Se falhar, a mensagem já foi mostrada,
                # e o próximo /falar tenta de novo (a internet pode ter voltado).
                speech_input = speech_input or start_speech_input(config)
                if speech_input and (heard := hear(speech_input, speaker)):
                    reply(assistant, heard, config.log_file, speaker if speaking else None)
            case "/voz":
                if speaker is None:
                    print("A voz não está disponível. O motivo está no log.")
                else:
                    speaking = not speaking
                    speaker.stop()
                    print("Voz ligada." if speaking else "Voz desligada.")
            case "/limpar":
                assistant.reset()
                log.info("Conversa esquecida a pedido do usuário")
                print("Conversa esquecida.")
            case command if command.startswith("/"):
                print("Comando desconhecido. Digite /ajuda para ver os comandos.")
            case _:
                reply(assistant, text, config.log_file, speaker if speaking else None)

    if speaker:
        speaker.close()
    log.info("JARVIS encerrado")
    return 0


def wait_until_warm(warming: threading.Thread) -> bool:
    """Por voz, "pronto" tem que ser verdade: espera o modelo aquecer. False se o usuário desistir."""
    try:
        if warming.is_alive():
            print("Preparando o modelo. Logo depois de ligar o PC, pode levar mais de um minuto...", flush=True)
        while warming.is_alive():
            warming.join(timeout=0.2)  # espera curta, para o Ctrl+C funcionar no Windows
    except KeyboardInterrupt:
        print()
        return False
    return True


def hands_free(assistant: Assistant, listener: WakeListener, log_file: Path, speaker: Speaker | None = None) -> None:
    """Conversa só por voz, até um Ctrl+C durante a espera ou um erro no microfone."""
    try:
        with listener.microphone_open():
            print('JARVIS pronto. Diga "JARVIS" e o seu pedido. Ctrl+C encerra.', flush=True)
            while True:
                if request := next_request(listener, speaker):
                    print(f"\nVocê (voz): {request}")
                    reply(assistant, request, log_file, speaker)
                    finish_speaking(speaker)
    except KeyboardInterrupt:
        print()
    except Exception:
        log.exception("Erro inesperado ao ouvir")
        print("Não consegui ouvir pelo microfone. Os detalhes ficaram no log.", file=sys.stderr)


def next_request(listener: WakeListener, speaker: Speaker | None = None) -> str | None:
    """Espera ser chamado e devolve o pedido. None se, depois do chamado, ele não veio.

    Só com o nome, ou com uma fala confusa, o JARVIS pergunta e espera de novo. O que não foi
    entendido não vai para o modelo nem para o histórico, onde atrapalharia o resto da conversa.
    """
    request = listener.wait_for_request()
    repeats = 0
    while request and not (request.text and request.clear):
        if request.clear:
            say(ACKNOWLEDGEMENT, speaker)
        elif repeats < MAX_REPEATS:
            say(NOT_UNDERSTOOD, speaker)
            repeats += 1
        else:
            return None
        request = listener.wait_for_follow_up()
    return request.text if request else None


def say(text: str, speaker: Speaker | None) -> None:
    print(f"\nJARVIS: {text}", flush=True)
    if speaker:
        speaker.say(text)
    finish_speaking(speaker)


def finish_speaking(speaker: Speaker | None) -> None:
    """Espera a fala terminar, para o microfone não ouvir o próprio JARVIS. Ctrl+C a interrompe."""
    if speaker is None:
        return
    try:
        # Em espera curta: no Windows, uma espera longa não deixa o Ctrl+C passar.
        while not speaker.wait(timeout=0.2):
            pass
    except KeyboardInterrupt:
        speaker.stop()


def reply(assistant: Assistant, text: str, log_file: Path, speaker: Speaker | None = None) -> None:
    if speaker:
        speaker.stop()  # uma nova pergunta substitui o que ainda estava sendo falado
    print("\nJARVIS: ", end="", flush=True)
    try:
        for part in assistant.ask(text):
            print(part, end="", flush=True)
            if speaker:
                speaker.feed(part)
        print()
        if speaker:
            speaker.flush()
        return
    except KeyboardInterrupt:
        log.info("Resposta interrompida pelo usuário")
        print("\n(resposta interrompida)")
    except OllamaError as error:
        print(f"\n{error}", file=sys.stderr)
    except Exception:
        log.exception("Erro inesperado durante a resposta")
        print(f"\n{_unexpected_error_message(log_file)}", file=sys.stderr)
    if speaker:
        speaker.stop()


def warm_up(assistant: Assistant) -> None:
    try:
        assistant.warm_up()
    except Exception:
        log.exception("Erro inesperado ao aquecer o modelo")


def hear(speech_input: SpeechInput, speaker: Speaker | None = None) -> str | None:
    """Ouve uma pergunta pelo microfone e mostra o que foi entendido."""
    if speaker:
        speaker.stop()  # para o microfone não ouvir a própria voz do JARVIS
    try:
        text = speech_input.listen_once(on_ready=lambda: print("Ouvindo... pode falar.", flush=True))
    except KeyboardInterrupt:
        print("(escuta cancelada)")
        return None
    except Exception:
        log.exception("Erro inesperado ao ouvir")
        print("Não consegui ouvir pelo microfone. Os detalhes ficaram no log.", file=sys.stderr)
        return None
    if not text:
        print("Não ouvi ou não entendi. Tente de novo com /falar.")
        return None
    print(f"\nVocê (voz): {text}")
    return text


def _unexpected_error_message(log_file: Path) -> str:
    return f"Ocorreu um erro inesperado. Os detalhes ficaram registrados em {log_file}"


if __name__ == "__main__":
    sys.exit(main())
