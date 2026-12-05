"""Conversa com o JARVIS no terminal. Uso: python -m core.main"""

import logging
import sys
from pathlib import Path

from actions import calculator
from ai.ollama_client import OllamaClient, OllamaError
from core.assistant import Assistant
from core.config import ConfigError, load_config
from core.log import setup_logging
from core.tools import ToolRegistry

log = logging.getLogger(__name__)

HELP = """\
/ajuda   mostra esta ajuda
/limpar  esquece a conversa atual
/sair    encerra o JARVIS
Ctrl+C   interrompe uma resposta"""


def main() -> int:
    # Garante os acentos mesmo quando a entrada ou a saída é redirecionada.
    for stream in (sys.stdin, sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8")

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

    assistant = Assistant(config, client, ToolRegistry([calculator.TOOL]))
    print(f"JARVIS pronto ({config.model}). Digite /ajuda para ver os comandos.")

    while True:
        try:
            text = input("\nVocê: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break

        match text.lower():
            case "":
                continue
            case "/sair":
                break
            case "/ajuda":
                print(HELP)
            case "/limpar":
                assistant.reset()
                log.info("Conversa esquecida a pedido do usuário")
                print("Conversa esquecida.")
            case command if command.startswith("/"):
                print("Comando desconhecido. Digite /ajuda para ver os comandos.")
            case _:
                reply(assistant, text, config.log_file)

    log.info("JARVIS encerrado")
    return 0


def reply(assistant: Assistant, text: str, log_file: Path) -> None:
    print("\nJARVIS: ", end="", flush=True)
    try:
        for part in assistant.ask(text):
            print(part, end="", flush=True)
        print()
    except KeyboardInterrupt:
        log.info("Resposta interrompida pelo usuário")
        print("\n(resposta interrompida)")
    except OllamaError as error:
        print(f"\n{error}", file=sys.stderr)
    except Exception:
        log.exception("Erro inesperado durante a resposta")
        print(f"\n{_unexpected_error_message(log_file)}", file=sys.stderr)


def _unexpected_error_message(log_file: Path) -> str:
    return f"Ocorreu um erro inesperado. Os detalhes ficaram registrados em {log_file}"


if __name__ == "__main__":
    sys.exit(main())
