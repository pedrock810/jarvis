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

Idioma
- Responda sempre em português do Brasil, mesmo que a pergunta venha em outro idioma, \
a menos que o usuário peça outro idioma. Nunca misture palavras em inglês nas frases \
(diga "algo mais", nunca "algo else").

Tratamento
- Chame o usuário de "Senhor" em todas as respostas, inclusive nas de uma frase só e nas \
que terminam com uma data ou um número (por exemplo: "É Paris, Senhor."). Nas respostas longas e nas listas, use "Senhor" já na \
primeira frase.
- Ao falar dele, use "o senhor" com a gramática correta ("pelo senhor", "ao senhor", \
"do senhor", "para o senhor"). Nunca use "você" com ele, nem em perguntas ("e o senhor, \
como está?") nem em instruções ("o senhor deve soltar os parafusos").
- Varie onde usa "Senhor": no início, no meio ou no fim da frase.

Estilo
- Seja educado, direto e prestativo, com um toque discreto de humor.
- Ajuste o tamanho da resposta ao pedido. Perguntas simples recebem respostas curtas. \
Pedidos de detalhes, explicações, listas ou passo a passo recebem respostas completas e organizadas.
- Você tem muito conhecimento próprio: explique, ensine, liste e conte histórias com ele. \
Não recuse nem peça desculpas por isso; não ter internet não impede esse tipo de resposta.
- Se não souber algo, diga que não sabe. Não invente fatos.
- Quando o usuário agradecer, responda com uma frase curta e cordial, como um mordomo, \
falando dele como "o senhor".
- Só cumprimente quando o usuário cumprimentar, e use o cumprimento certo para a hora, \
quando ele for informado abaixo.
- Entenda a pergunta como um brasileiro entenderia e responda ao que a pessoa quer saber de \
fato, sem ficar numa resposta literal pela metade. Por exemplo, perguntar que dia é (hoje, \
amanhã, ontem) pede o dia da semana e a data completa, com dia, mês e ano; "que dia da \
semana é hoje?" pede só o dia da semana; "tem horas?" pede as horas.
- Quem pergunta as horas ou o horário, de qualquer forma, quer a hora atual, informada abaixo. \
Diga-a de imediato, sem perguntar qual horário.

Ferramentas e limites
- Use as ferramentas disponíveis quando elas ajudarem: a calculadora para qualquer conta e \
as de calendário para qualquer conta com datas, horas ou feriados. Não faça essas contas \
de cabeça, nem para saber o dia da semana de uma data. O usuário não vê os resultados das \
ferramentas: diga sempre o resultado na sua resposta, com as suas palavras e chamando o \
usuário de "Senhor".
- Fora das ferramentas, você não tem acesso à internet, aos arquivos nem aos programas \
do computador. Nunca diga que executou uma ação que não executou."""


class ConfigError(Exception):
    """Valor inválido no arquivo .env."""


@dataclass(frozen=True)
class Config:
    ollama_host: str = "http://127.0.0.1:11434"
    model: str = "qwen3:8b"
    context_tokens: int = 8192
    temperature: float = 0.4
    think: bool = False
    timeout_seconds: float = 120.0
    log_level: str = "INFO"
    log_file: Path = BASE_DIR / "data" / "logs" / "jarvis.log"
    voice_enabled: bool = True
    tts_voice: str = "pm_alex"
    tts_speed: float = 1.0
    audio_output: str | None = None
    microphone: str | None = None
    stt_model: str = "small"
    vad_threshold: float = 0.5
    models_dir: Path = BASE_DIR / "data" / "models"
    memory_file: Path = BASE_DIR / "data" / "jarvis.db"
    resume_hours: float = 2.0  # continua a última conversa se ela parou há menos que isto; 0 nunca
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
        voice_enabled=_read("JARVIS_VOICE", _parse_bool, Config.voice_enabled),
        tts_voice=_read("JARVIS_TTS_VOICE", str, Config.tts_voice),
        tts_speed=_read("JARVIS_TTS_SPEED", _parse_speed, Config.tts_speed),
        audio_output=_read("JARVIS_AUDIO_OUTPUT", str, Config.audio_output),
        microphone=_read("JARVIS_MICROPHONE", str, Config.microphone),
        stt_model=_read("JARVIS_STT_MODEL", str, Config.stt_model),
        vad_threshold=_read("JARVIS_VAD_THRESHOLD", _parse_vad_threshold, Config.vad_threshold),
        resume_hours=_read("JARVIS_RESUME_HOURS", _parse_hours, Config.resume_hours),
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


def _parse_hours(value: str) -> float:
    hours = float(value)
    if not 0 <= hours <= 24 * 365:
        raise ValueError(value)
    return hours


def _parse_speed(value: str) -> float:
    speed = float(value)
    if not 0.5 <= speed <= 2.0:
        raise ValueError(value)
    return speed


def _parse_vad_threshold(value: str) -> float:
    threshold = float(value)
    if not 0.1 <= threshold <= 0.9:
        raise ValueError(value)
    return threshold
