# JARVIS

A personal AI assistant that runs entirely on your own computer. It needs no external APIs or paid services.

JARVIS speaks Brazilian Portuguese. For now it chats in the terminal and remembers what was said during the conversation. Closing it forgets the conversation. It knows the current date and time, and uses a built-in calculator for exact arithmetic.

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

## Logs

JARVIS writes a log to `data/logs/jarvis.log`, kept out of Git and rotated at 1 MB, with up to 3 old files. It records errors, response times and sizes, but never the text of your conversations. When something goes wrong, JARVIS shows a short message and the details go to this file.

## Development

Install the test dependencies and run the tests. They don't need Ollama.

```powershell
.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.venv\Scripts\python.exe -m pytest
```

The same tests run on GitHub for every pull request. A pull request can only be merged when they pass.

## Project structure

| Folder | Contents |
|---|---|
| `core/` | Entry point, assistant, messages, tool registry and configuration |
| `actions/` | Tools JARVIS can use (for now, the calculator) |
| `ai/` | Communication with Ollama |
| `data/` | Local data, kept out of Git |
| `tests/` | Automated tests (pytest) |
| `memory/`, `voice/`, `security/`, `interface/` | Reserved for upcoming phases |

## Roadmap

- Persistent memory (SQLite)
- Voice: Faster-Whisper, OpenWakeWord and Piper
- Windows automation
- Desktop interface (PySide6)
- Android and smart home integration

## License

MIT. See [LICENSE](LICENSE).
