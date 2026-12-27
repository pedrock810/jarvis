"""Conversa com o JARVIS no terminal, ou só por voz. Uso: python -m core.main [--voz]"""

import argparse
import logging
import sys
import sqlite3
import threading
from collections.abc import Callable
from datetime import timedelta
from contextlib import closing
from pathlib import Path

from actions import calculator, dates
from ai.ollama_client import OllamaClient, OllamaError
from core.assistant import Assistant
from core.config import ConfigError, load_config
from core.hands_free import HandsFree
from core.log import setup_logging
from core.tools import ToolRegistry
from memory.keeper import MemoryKeeper
from memory.store import Conversation, MemoryStore
from voice.listener import WakeListener
from voice.stt import SpeechInput, start_speech_input
from voice.tts import Speaker, start_speaker

log = logging.getLogger(__name__)

HELP = """\
/ajuda        mostra esta ajuda
/limpar       esquece a conversa atual, também no disco
/memoria      mostra o que ele sabe sobre o senhor
/esquecer N   apaga a memória N
/corrigir N   reescreve a memória N: /corrigir 3 O Senhor mora no Porto.
/apagar-tudo  apaga tudo o que foi guardado, conversas e memórias, depois de confirmar
/falar        faz uma pergunta por voz, pelo microfone
/voz          liga ou desliga a fala
/sair         encerra o JARVIS
Ctrl+C        interrompe uma resposta ou a fala"""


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

    store, conversation = open_memory(config)
    assistant = build_assistant(config, client, store, conversation)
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
            announce_resumed(conversation, hint=False)

            def respond(text: str, cancelled: Callable[[], bool]) -> None:
                reply(assistant, text, config.log_file, speaker, cancelled)

            HandsFree(assistant, WakeListener(speech_input), respond, speaker).run()
            if speaker:
                speaker.close()
            log.info("JARVIS encerrado")
            return 0
        print("Sem a escuta, sigo no modo de texto.")

    print(f"JARVIS pronto ({config.model}). Digite /ajuda para ver os comandos.")
    announce_resumed(conversation)

    while True:
        try:
            text = input("\nVocê: ").strip()
        except KeyboardInterrupt:
            if speaker and speaker.busy:
                assistant.pause_reply(speaker.stop().start)  # o primeiro Ctrl+C só cala a voz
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
                if speaker and speaker.busy:
                    assistant.pause_reply(speaker.stop().start)  # para poder dizer "continue"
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
            case command if command.split(maxsplit=1)[0] in MEMORY_COMMANDS:
                if store is None:
                    print("A memória não está disponível. O motivo está no log.")
                else:
                    manage_memories(store, text)
            case "/apagar-tudo":
                if store is None:
                    print("A memória não está disponível. O motivo está no log.")
                else:
                    wipe_memory(store, assistant)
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


MEMORY_COMMANDS = ("/memoria", "/memória", "/esquecer", "/corrigir")


def build_assistant(config, client, store: MemoryStore | None, conversation: Conversation | None) -> Assistant:
    tools = ToolRegistry([calculator.TOOL, *dates.TOOLS])
    keeper = MemoryKeeper(client, store) if store else None
    return Assistant(config, client, tools, conversation, store, keeper)


def manage_memories(store: MemoryStore, text: str) -> None:
    """/memoria lista, /esquecer N apaga e /corrigir N <texto> reescreve uma memória."""
    command, _, rest = text.partition(" ")
    command = command.lower()
    try:
        if command in ("/memoria", "/memória"):
            memories = store.memories()
            print("\n".join(f"{m.id}. {m.text}" for m in memories) if memories else "Ainda não guardei nada sobre o senhor.")
            return
        number, _, new_text = rest.strip().partition(" ")
        if not number.isdigit() or (command == "/corrigir") != bool(new_text.strip()):
            print("Uso: /esquecer N ou /corrigir N <texto>. Os números aparecem em /memoria.")
            return
        if command == "/esquecer":
            done = store.forget(int(number))
        else:
            try:
                store.remember(new_text, replaces=int(number))
                done = True
            except KeyError:
                done = False
        if not done:
            print(f"Não existe a memória {number}.")
            return
        log.info("Memória %s pelo usuário", "apagada" if command == "/esquecer" else "corrigida")
        print("Memória apagada." if command == "/esquecer" else "Memória corrigida.")
    except sqlite3.Error:
        log.exception("Não foi possível mexer nas memórias")
        print("Não consegui acessar as memórias. Os detalhes estão no log.", file=sys.stderr)


def open_memory(config) -> tuple[MemoryStore | None, Conversation | None]:
    """Abre o banco e a conversa a continuar. Se falhar, o JARVIS segue sem guardar nada."""

    def warn() -> None:
        print("\nNão consegui salvar a conversa no disco. Sigo sem salvar; os detalhes estão no log.", file=sys.stderr)

    try:
        store = MemoryStore(config.memory_file)
        conversation = store.latest_conversation(timedelta(hours=config.resume_hours), on_error=warn)
    except (sqlite3.Error, OSError):
        log.exception("Não foi possível abrir a memória")
        print("Não consegui abrir a memória em data/. Sigo sem guardar as conversas; os detalhes estão no log.")
        return None, None
    if conversation.turns:
        log.info("Conversa retomada: trocas=%d", len(conversation.turns))
    return store, conversation


def announce_resumed(conversation: Conversation | None, hint: bool = True) -> None:
    if conversation and conversation.turns:
        tip = " Para começar outra: /limpar." if hint else ""
        print(f"Continuando a conversa das {conversation.updated_at:%H:%M}.{tip}", flush=True)


def wipe_memory(store: MemoryStore, assistant: Assistant, ask: Callable[[str], str] = input) -> None:
    try:
        answer = ask("Apagar todas as conversas e memórias guardadas? Não há como desfazer. Digite sim para confirmar: ")
    except (KeyboardInterrupt, EOFError):
        answer = ""
    if answer.strip().lower() != "sim":
        print("Nada foi apagado.")
        return
    try:
        store.wipe()
    except sqlite3.Error:
        log.exception("Não foi possível apagar a memória")
        print("Não consegui apagar a memória. Os detalhes estão no log.", file=sys.stderr)
        return
    assistant.reset()
    log.info("Memória apagada a pedido do usuário")
    print("Tudo apagado.")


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


def reply(
    assistant: Assistant,
    text: str,
    log_file: Path,
    speaker: Speaker | None = None,
    cancelled: Callable[[], bool] = lambda: False,
) -> None:
    """Escreve e fala a resposta, parte por parte, até terminar ou ser interrompida."""
    if speaker:
        speaker.stop()  # uma nova pergunta substitui o que ainda estava sendo falado
    print("\nJARVIS: ", end="", flush=True)
    try:
        with closing(assistant.ask(text)) as parts:
            for part in parts:
                if cancelled():
                    print("\n(resposta interrompida)")
                    return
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
        if speaker:
            assistant.pause_reply(speaker.stop().start)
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
