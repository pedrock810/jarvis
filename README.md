# JARVIS

A personal AI assistant that runs entirely on your own computer. It needs no external APIs or paid services.

JARVIS speaks Brazilian Portuguese. For now it chats in the terminal and remembers what was said during the conversation. Closing it forgets the conversation.

## Installation

You need [Python 3.13](https://www.python.org/downloads/) and [Ollama](https://ollama.com/download). Then, in PowerShell, from the project folder:

```powershell
ollama pull qwen3:8b
py -3.13 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Usage

```powershell
.venv\Scripts\python.exe -m core.main
```

| Command | What it does |
|---|---|
| `/ajuda` | Shows the commands |
| `/limpar` | Forgets the current conversation |
| `/sair` | Quits JARVIS |
| `Ctrl+C` | Stops a reply |

## Configuration

To change the model or other options, copy `.env.example` to `.env` and edit it. JARVIS's personality is in `core/config.py`.

## Project structure

| Folder | Contents |
|---|---|
| `core/` | Entry point, assistant and configuration |
| `ai/` | Communication with Ollama |
| `data/` | Local data, kept out of Git |
| `memory/`, `voice/`, `actions/`, `security/`, `interface/` | Reserved for upcoming phases |

## Roadmap

- Persistent memory (SQLite)
- Voice: Faster-Whisper, OpenWakeWord and Piper
- Windows automation
- Desktop interface (PySide6)
- Android and smart home integration

## License

MIT. See [LICENSE](LICENSE).
