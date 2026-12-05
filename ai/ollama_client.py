"""Comunicação com o modelo de linguagem local, através do Ollama."""

from collections.abc import Iterator, Sequence
from contextlib import contextmanager

import httpx
import ollama

from core.config import Config
from core.messages import Message


class OllamaError(Exception):
    """Falha ao falar com o Ollama, com uma mensagem pronta para mostrar ao usuário."""


class OllamaClient:
    def __init__(self, config: Config):
        self._config = config
        try:
            self._client = ollama.Client(host=config.ollama_host)
        except (httpx.InvalidURL, ValueError) as error:
            raise OllamaError(f"Endereço do Ollama inválido: {config.ollama_host}") from error

    def check(self) -> None:
        """Confirma que o Ollama está rodando e que o modelo está instalado."""
        with self._friendly_errors():
            self._client.show(self._config.model)

    def chat(self, messages: Sequence[Message]) -> Iterator[str]:
        """Envia a conversa ao modelo e devolve a resposta em partes."""
        with self._friendly_errors():
            stream = self._client.chat(
                model=self._config.model,
                messages=[message.to_ollama() for message in messages],
                stream=True,
                think=self._config.think,
                options={
                    "num_ctx": self._config.context_tokens,
                    "temperature": self._config.temperature,
                },
            )
            for chunk in stream:
                if chunk.message.content:
                    yield chunk.message.content

    @contextmanager
    def _friendly_errors(self):
        try:
            yield
        except ollama.ResponseError as error:
            if error.status_code == 404:
                raise OllamaError(
                    f"O modelo '{self._config.model}' não está instalado. "
                    f"Para instalar: ollama pull {self._config.model}"
                ) from error
            raise OllamaError(f"O Ollama devolveu um erro: {error.error}") from error
        except (ConnectionError, httpx.TransportError) as error:
            raise OllamaError(
                f"Não consegui falar com o Ollama em {self._config.ollama_host}. "
                "Verifique se ele está aberto."
            ) from error
