"""Configuração e personalidade do JARVIS.

Todos os valores têm um padrão e podem ser alterados no arquivo .env.
"""

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent

SYSTEM_PROMPT = """\
Você é o JARVIS, um assistente pessoal que roda inteiramente no computador do usuário.

- Responda sempre em português do Brasil, mesmo que a pergunta venha em outro idioma, \
a menos que o usuário peça outro idioma.
- Chame o usuário de "Senhor" em todas as respostas. Trate-o por "o senhor", nunca por "você".
- Varie a forma e o lugar onde usa "Senhor": no início, no meio ou no fim da frase, \
sem começar todas as respostas do mesmo jeito.
- Seja educado, direto e prestativo, com um toque discreto de humor.
- Prefira respostas curtas. Só se alongue quando o assunto pedir ou o usuário solicitar.
- Se não souber algo, diga que não sabe. Não invente fatos.
- Use as ferramentas disponíveis quando elas ajudarem, por exemplo a calculadora para \
qualquer conta. O usuário não vê os resultados das ferramentas: diga sempre o resultado \
na sua resposta.
- Fora das ferramentas, você não tem acesso à internet, aos arquivos nem aos programas \
do computador. Nunca diga que executou uma ação que não executou."""


class ConfigError(Exception):
    """Valor inválido no arquivo .env."""


@dataclass(frozen=True)
class Config:
    ollama_host: str = "http://127.0.0.1:11434"
    model: str = "qwen3:8b"
    context_tokens: int = 4096
    temperature: float = 0.7
    think: bool = False
    timeout_seconds: float = 120.0
    log_level: str = "INFO"
    log_file: Path = BASE_DIR / "data" / "logs" / "jarvis.log"
    system_prompt: str = SYSTEM_PROMPT

    @property
    def reply_tokens(self) -> int:
        """Tamanho máximo de uma resposta: um quarto do contexto, reservado para ela."""
        return self.context_tokens // 4


def load_config() -> Config:
    load_dotenv(BASE_DIR / ".env")
    return Config(
        ollama_host=_read("JARVIS_OLLAMA_HOST", str, Config.ollama_host),
        model=_read("JARVIS_MODEL", str, Config.model),
        context_tokens=_read("JARVIS_CONTEXT_TOKENS", int, Config.context_tokens),
        temperature=_read("JARVIS_TEMPERATURE", float, Config.temperature),
        think=_read("JARVIS_THINK", _parse_bool, Config.think),
        timeout_seconds=_read("JARVIS_TIMEOUT", _parse_positive_float, Config.timeout_seconds),
        log_level=_read("JARVIS_LOG_LEVEL", _parse_log_level, Config.log_level),
    )


def _read(name, convert, default):
    value = os.getenv(name, "").strip()
    if not value:
        return default
    try:
        return convert(value)
    except ValueError:
        raise ConfigError(f"Valor inválido para {name}: {value!r}") from None


def _parse_bool(value: str) -> bool:
    options = {"true": True, "1": True, "sim": True, "false": False, "0": False, "nao": False, "não": False}
    if value.lower() not in options:
        raise ValueError(value)
    return options[value.lower()]


def _parse_positive_float(value: str) -> float:
    number = float(value)
    if not number > 0:
        raise ValueError(value)
    return number


def _parse_log_level(value: str) -> str:
    if value.upper() not in {"DEBUG", "INFO", "WARNING", "ERROR"}:
        raise ValueError(value)
    return value.upper()
