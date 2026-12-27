# JARVIS

A personal AI assistant that runs entirely on your own computer. It needs no external APIs or paid services.

JARVIS speaks Brazilian Portuguese. It chats in the terminal or hands-free by voice, listens through the microphone, reads its replies aloud with a local voice, and remembers what was said during the conversation. Closing it forgets the conversation. It knows the current date and time, and uses built-in tools for exact arithmetic and calendar questions: weekdays, days until a date, adding days or hours, and Brazilian national holidays (including Carnival and Easter).

## Installation

You need [Python 3.13](https://www.python.org/downloads/) and [Ollama](https://ollama.com/download). Then, in PowerShell, from the project folder:

```powershell
ollama pull qwen3:8b
py -3.13 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

The first time JARVIS starts, it downloads its voice model (about 350 MB) to `data/models/` and checks each file's SHA-256 before using it.

## Usage

```powershell
.venv\Scripts\python.exe -m core.main
```

While you type the first question, JARVIS loads the model onto the GPU in the background, so the first reply doesn't wait for it.

To talk without the keyboard, add `--voz` (see [Hands-free mode](#hands-free-mode)).

| Command | What it does |
|---|---|
| `/ajuda` | Shows the commands |
| `/limpar` | Forgets the current conversation, on disk too |
| `/memoria` | Lists what JARVIS remembers about you, numbered |
| `/esquecer N` | Deletes memory N |
| `/corrigir N <texto>` | Rewrites memory N |
| `/apagar-tudo` | Deletes all conversations and memories, after you confirm |
| `/falar` | Asks a question by voice, through the microphone |
| `/voz` | Turns speech on or off |
| `/sair` | Quits JARVIS |
| `Ctrl+C` | Stops a reply, or stops JARVIS speaking |

## Memory

JARVIS remembers lasting facts and preferences about you: what you ask him to remember ("JARVIS, lembre que o meu carro é um Golf") and what you tell him about yourself ("prefiro respostas curtas"). He says when he notes something down. To make him forget, ask ("esqueça que eu moro em Lisboa") or use `/esquecer`; "o que você sabe sobre mim?" or `/memoria` shows what he knows.

Before each reply, a short separate call to the model decides what to save or delete; it adds about 0.4 s before the first word. The memories go into every question's prompt. When there are too many to fit (about 600 tokens), he picks the ones that share words with the question, then the most recent.

Conversations are saved in `data/jarvis.db`, a SQLite file on this computer. When you open JARVIS again within 2 hours of the last exchange, he carries on the same conversation; after that he starts a new one, and the old one stays saved. To change the 2 hours, set `JARVIS_RESUME_HOURS` (`0` always starts a new one).

- `/limpar` deletes the current conversation from the file but keeps the memories; `/apagar-tudo` deletes both. Deleted text is overwritten in the file, not just marked as free space.
- The file is not encrypted: anyone who can use your Windows account can read it.
- Nothing from the conversations goes to the log or leaves the computer.

## Configuration

To change the model or other options, copy `.env.example` to `.env` and edit it. JARVIS's personality is in `core/config.py`.

## Voice

JARVIS speaks with [Kokoro](https://huggingface.co/hexgrad/Kokoro-82M) (voice `pm_alex`), running on the CPU so the GPU stays free for the language model. Nothing leaves the computer. It starts speaking as soon as the first sentence of a reply is written, and reads times, dates and amounts in reais the way they are said.

The voice can be changed in `.env`: `JARVIS_VOICE` (on or off), `JARVIS_TTS_VOICE`, `JARVIS_TTS_SPEED` and `JARVIS_AUDIO_OUTPUT` (part of the output device's name). If the voice can't start, JARVIS keeps working in text and the reason goes to the log.

### Listening

`/falar` records one question from the microphone and sends it to JARVIS. Speech detection uses Silero VAD, and the recording ends after a short silence. [faster-whisper](https://github.com/SYSTRAN/faster-whisper) then transcribes it on the CPU, in Portuguese. The Whisper model downloads to `data/models/whisper/` the first time `/falar` is used.

Audio and transcripts never leave the computer, and they are never logged or stored: the log only keeps durations and sizes. Settings: `JARVIS_MICROPHONE`, `JARVIS_STT_MODEL` and `JARVIS_VAD_THRESHOLD`.

### Hands-free mode

```powershell
.venv\Scripts\python.exe -m core.main --voz
```

The microphone stays open, and JARVIS answers only what starts with his name: "JARVIS, que horas são?", or "Ai, JARVIS, ...". Say just "JARVIS" and he answers "Pois não, Senhor?", then takes your next sentence, for up to 8 seconds.

When he is called but can't make out the rest, he says "Não entendi, Senhor. Pode repetir?" instead of guessing, and what he misheard stays out of the conversation.

To interrupt him, say "JARVIS" while he answers: he goes quiet in about 2 seconds. "JARVIS, pare" only silences him, and "JARVIS, que horas são?" is answered right away. "JARVIS, continue" picks up at the sentence he was cut off in, with the same text he had already written. This still works after one quick question in between, and for replies stopped with `Ctrl+C`.

Anything else is transcribed on the computer and dropped at once: it is not shown, not sent to the model and not logged. `Ctrl+C` also stops a reply, or ends JARVIS while he is only listening.

Use a headset. With loudspeakers the microphone also hears JARVIS, and interrupting him won't work well.

Names that sound alike, such as "Charles" or "Travis", can wake him.

### Other devices

The speech engine sits behind an interface (`SpeechEngine` in `voice/tts.py`), so another device, such as a future phone app, can use a different voice.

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
| `actions/` | Tools JARVIS can use: the calculator, the calendar tools and his memory |
| `ai/` | Communication with Ollama |
| `voice/` | Speech and listening: voice engine, playback, microphone, speech recognition and model downloads |
| `data/` | Local data, kept out of Git |
| `tests/` | Automated tests (pytest) |
| `memory/` | Saved conversations and memories (SQLite) |
| `security/`, `interface/` | Reserved for upcoming phases |

## Roadmap

- Persistent memory (SQLite)
- Voice: hands-free mode, woken by saying "JARVIS", and interruptions
- Windows automation
- Desktop interface (PySide6)
- Android and smart home integration

## License

MIT. See [LICENSE](LICENSE).

Third-party components keep their own licences, and none of them is included in this repository: the Kokoro model is Apache-2.0; `kokoro-onnx`, `onnxruntime`, `sounddevice`, faster-whisper, the Whisper models and Silero VAD are MIT; `phonemizer` and eSpeak NG, which turn text into phonemes for the voice, are GPL-3.0.
