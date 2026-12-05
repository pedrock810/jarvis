# JARVIS

Assistente pessoal que roda inteiramente no seu computador, em português do Brasil. Não usa APIs externas nem serviços pagos.

Por enquanto ele conversa no terminal e lembra do que foi dito durante a conversa. Ao fechar, a conversa é esquecida.

## Instalação

Você precisa do [Python 3.13](https://www.python.org/downloads/) e do [Ollama](https://ollama.com/download). Depois, no PowerShell, dentro da pasta do projeto:

```powershell
ollama pull qwen3:8b
py -3.13 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Uso

```powershell
.venv\Scripts\python.exe -m core.main
```

| Comando | O que faz |
|---|---|
| `/ajuda` | Mostra os comandos |
| `/limpar` | Esquece a conversa atual |
| `/sair` | Encerra o JARVIS |
| `Ctrl+C` | Interrompe uma resposta |

## Configuração

Para trocar o modelo ou outras opções, copie `.env.example` para `.env` e edite. A personalidade do JARVIS fica em `core/config.py`.

## Estrutura

| Pasta | Conteúdo |
|---|---|
| `core/` | Programa principal, assistente e configuração |
| `ai/` | Comunicação com o Ollama |
| `data/` | Dados locais, fora do Git |
| `memory/`, `voice/`, `actions/`, `security/`, `interface/` | Reservadas para as próximas fases |

## Próximos passos

- Memória persistente (SQLite)
- Voz: Faster-Whisper, OpenWakeWord e Piper
- Automação do Windows
- Interface gráfica (PySide6)
- Android e casa inteligente
