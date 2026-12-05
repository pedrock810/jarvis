"""Conversa com o JARVIS no terminal. Uso: python -m core.main"""

import sys

from ai.ollama_client import OllamaClient, OllamaError
from core.assistant import Assistant
from core.config import ConfigError, load_config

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
        client = OllamaClient(config)
        client.check()
    except (ConfigError, OllamaError) as error:
        print(error, file=sys.stderr)
        return 1

    assistant = Assistant(config, client)
    print(f"JARVIS pronto ({config.model}). Digite /ajuda para ver os comandos.")

    while True:
        try:
            text = input("\nVocê: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0

        match text.lower():
            case "":
                continue
            case "/sair":
                return 0
            case "/ajuda":
                print(HELP)
            case "/limpar":
                assistant.reset()
                print("Conversa esquecida.")
            case command if command.startswith("/"):
                print("Comando desconhecido. Digite /ajuda para ver os comandos.")
            case _:
                reply(assistant, text)


def reply(assistant: Assistant, text: str) -> None:
    print("\nJARVIS: ", end="", flush=True)
    try:
        for part in assistant.ask(text):
            print(part, end="", flush=True)
        print()
    except KeyboardInterrupt:
        print("\n(resposta interrompida)")
    except OllamaError as error:
        print(f"\n{error}", file=sys.stderr)


if __name__ == "__main__":
    sys.exit(main())
