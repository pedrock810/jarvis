"""Comunicação com o modelo de linguagem local, através do Ollama."""

import json
import logging
import time
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from typing import Any

import httpx
import ollama

from core.config import Config
from core.messages import Message, ToolCall

log = logging.getLogger(__name__)

# Tempo para abrir a conexão. O tempo de resposta do modelo é o JARVIS_TIMEOUT.
CONNECT_TIMEOUT_SECONDS = 5.0

# Mostrado quando a resposta atinge o tamanho máximo.
EMPTY_THINKING = "<think>\n\n</think>\n\n"
TRUNCATED_NOTICE = "\n(Resposta cortada no limite de tamanho, Senhor. Peça para eu continuar.)"

WARM_UP_TOKENS = 8


class OllamaError(Exception):
    """Falha ao falar com o Ollama, com uma mensagem pronta para mostrar ao usuário."""


class OllamaClient:
    def __init__(self, config: Config, transport: httpx.BaseTransport | None = None):
        """`transport` permite simular o Ollama nos testes."""
        self._config = config
        timeout = httpx.Timeout(config.timeout_seconds, connect=CONNECT_TIMEOUT_SECONDS)
        try:
            self._client = ollama.Client(
                host=config.ollama_host, timeout=timeout, transport=transport
            )
        except (httpx.InvalidURL, ValueError) as error:
            log.error("Endereço do Ollama inválido: %s", config.ollama_host)
            raise OllamaError(f"Endereço do Ollama inválido: {config.ollama_host}") from error

    def check(self) -> None:
        """Confirma que o Ollama está rodando e que o modelo está instalado."""
        with self._friendly_errors("verificação"):
            self._client.show(self._config.model)
        log.info("Ollama pronto em %s com o modelo %s", self._config.ollama_host, self._config.model)

    def warm_up(self, messages: Sequence[Message], tools: Sequence[dict[str, Any]] = ()) -> bool:
        """Carrega o modelo na placa de vídeo e processa o início do prompt, sem responder de verdade.

        Logo depois de ligar o PC, a primeira resposta pode levar cerca de um minuto. Feito em
        segundo plano enquanto o usuário digita, o aquecimento tira essa espera da primeira
        pergunta. Usa o mesmo contexto e as mesmas ferramentas das perguntas reais, para o
        Ollama reaproveitar o que já processou. Nunca lança erro: só registra no log.
        """
        started = time.monotonic()
        try:
            with self._friendly_errors("preparação"):
                self._client.chat(
                    model=self._config.model,
                    messages=[message.to_ollama() for message in messages],
                    tools=list(tools) or None,
                    stream=False,
                    think=self._config.think,
                    options={
                        "num_ctx": self._config.context_tokens,
                        # Com 1 só, o Ollama não chega a gerar palavra por palavra, e a primeira
                        # geração depois de ligar o PC é lenta (21 s medidos para 13 tokens).
                        "num_predict": WARM_UP_TOKENS,
                        "temperature": self._config.temperature,
                    },
                )
        except OllamaError:
            return False  # o motivo já foi para o log
        log.info("Modelo aquecido em %.1f s", time.monotonic() - started)
        return True

    def chat(
        self, messages: Sequence[Message], tools: Sequence[dict[str, Any]] = (), max_tokens: int | None = None
    ) -> Iterator[str | ToolCall]:
        """Envia a conversa ao modelo e devolve a resposta em partes.

        Cada parte é um trecho de texto ou um pedido de ferramenta (`ToolCall`). Se a última
        mensagem for do assistente, o modelo a continua a partir da última palavra.
        """
        max_tokens = max_tokens or self._config.reply_tokens
        sent = [message.to_ollama() for message in messages]
        if sent and sent[-1]["role"] == "assistant" and not self._config.think:
            # O Ollama só põe o bloco de pensamento vazio quando a última mensagem não é do
            # assistente. Sem ele, o qwen3 trata o começo da resposta como pensamento: completa
            # a frase, fecha o bloco e escreve a resposta inteira de novo.
            sent[-1] = {**sent[-1], "content": EMPTY_THINKING + sent[-1]["content"]}
        started = time.monotonic()
        reply_chars = 0
        tool_calls = 0
        with self._friendly_errors("resposta"):
            stream = self._client.chat(
                model=self._config.model,
                messages=sent,
                tools=list(tools) or None,
                stream=True,
                think=self._config.think,
                options={
                    "num_ctx": self._config.context_tokens,
                    # Sem limite, um modelo que entra em repetição geraria texto para sempre.
                    "num_predict": max_tokens,
                    "temperature": self._config.temperature,
                },
            )
            for chunk in stream:
                for call in chunk.message.tool_calls or ():
                    tool_calls += 1
                    yield ToolCall(call.function.name, dict(call.function.arguments or {}))
                if chunk.message.content:
                    reply_chars += len(chunk.message.content)
                    yield chunk.message.content
                if chunk.done:
                    log.info(
                        "Resposta: mensagens=%d tokens_entrada=%d caracteres_resposta=%d "
                        "pedidos_ferramenta=%d segundos=%.1f fim=%s",
                        len(messages),
                        chunk.prompt_eval_count or 0,
                        reply_chars,
                        tool_calls,
                        time.monotonic() - started,
                        chunk.done_reason,
                    )
                    if chunk.done_reason == "length":
                        log.warning("Resposta cortada no limite de %d tokens", max_tokens)
                        yield TRUNCATED_NOTICE

    def decide(self, messages: Sequence[Message], schema: dict[str, Any], max_tokens: int = 200) -> Any:
        """Pede ao modelo uma decisão curta em JSON, no formato `schema`, sem pensar e sem variar.

        Devolve None se o modelo não devolver um JSON válido.
        """
        started = time.monotonic()
        with self._friendly_errors("decisão"):
            response = self._client.chat(
                model=self._config.model,
                messages=[message.to_ollama() for message in messages],
                format=schema,
                stream=False,
                think=False,
                options={"num_ctx": self._config.context_tokens, "num_predict": max_tokens, "temperature": 0},
            )
        log.info("Decisão do modelo em %.2f s", time.monotonic() - started)
        try:
            return json.loads(response.message.content)
        except ValueError:
            log.warning("O modelo não devolveu um JSON válido")
            return None

    @contextmanager
    def _friendly_errors(self, operation: str):
        try:
            yield
        except ollama.ResponseError as error:
            log.error("Erro do Ollama na %s (status %s): %s", operation, error.status_code, error.error)
            if error.status_code == 404:
                raise OllamaError(
                    f"O modelo '{self._config.model}' não está instalado. "
                    f"Para instalar: ollama pull {self._config.model}"
                ) from error
            raise OllamaError(f"O Ollama devolveu um erro: {error.error}") from error
        except httpx.TimeoutException as error:
            log.error("Tempo esgotado na %s: %s", operation, type(error).__name__)
            seconds = self._config.timeout_seconds
            unit = "segundo" if seconds == 1 else "segundos"
            raise OllamaError(
                f"O modelo demorou mais de {seconds:g} {unit} para responder. "
                "Tente de novo ou aumente JARVIS_TIMEOUT no arquivo .env."
            ) from error
        except (ConnectionError, httpx.TransportError) as error:
            log.error("Sem conexão com o Ollama na %s: %s", operation, type(error).__name__)
            raise OllamaError(
                f"Não consegui falar com o Ollama em {self._config.ollama_host}. "
                "Verifique se ele está aberto."
            ) from error
