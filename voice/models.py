"""Download dos modelos de voz, uma única vez, para data/models/.

Cada arquivo tem o tamanho e o SHA-256 conhecidos: um download corrompido ou adulterado
é descartado, e nada chega a ser carregado.
"""

import hashlib
import logging
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import httpx

log = logging.getLogger(__name__)

KOKORO_RELEASE = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0"


@dataclass(frozen=True)
class ModelFile:
    name: str
    url: str
    size: int
    sha256: str


KOKORO_FILES = (
    ModelFile(
        "kokoro-v1.0.onnx",
        f"{KOKORO_RELEASE}/kokoro-v1.0.onnx",
        325_532_387,
        "7d5df8ecf7d4b1878015a32686053fd0eebe2bc377234608764cc0ef3636a6c5",
    ),
    ModelFile(
        "voices-v1.0.bin",
        f"{KOKORO_RELEASE}/voices-v1.0.bin",
        28_214_398,
        "bca610b8308e8d99f32e6fe4197e7ec01679264efed0cac9140fe9c29f1fbf7d",
    ),
)


class ModelDownloadError(Exception):
    """Não foi possível obter um modelo de voz íntegro."""


def ensure_files(
    files: tuple[ModelFile, ...],
    directory: Path,
    on_download: Callable[[ModelFile], None] = lambda file: None,
    client: httpx.Client | None = None,
) -> list[Path]:
    """Garante que os arquivos existem em `directory`, baixando os que faltarem.

    Um arquivo já presente é aceito pelo tamanho; o SHA-256 é conferido a cada download.
    """
    directory.mkdir(parents=True, exist_ok=True)
    paths = []
    for file in files:
        path = directory / file.name
        if not (path.exists() and path.stat().st_size == file.size):
            on_download(file)
            _download(file, path, client)
        paths.append(path)
    return paths


def _download(file: ModelFile, path: Path, client: httpx.Client | None) -> None:
    partial = path.with_name(path.name + ".part")
    digest = hashlib.sha256()
    own_client = client is None
    client = client or httpx.Client(follow_redirects=True, timeout=httpx.Timeout(30.0))
    try:
        with client.stream("GET", file.url) as response:
            response.raise_for_status()
            with partial.open("wb") as output:
                for block in response.iter_bytes(1 << 20):
                    digest.update(block)
                    output.write(block)
    except httpx.HTTPError as error:
        partial.unlink(missing_ok=True)
        log.error("Falha ao baixar %s: %s", file.name, type(error).__name__)
        raise ModelDownloadError(f"Não consegui baixar {file.name}. Verifique a internet.") from error
    except BaseException:  # inclusive Ctrl+C: não deixa arquivo pela metade
        partial.unlink(missing_ok=True)
        raise
    finally:
        if own_client:
            client.close()

    if partial.stat().st_size != file.size or digest.hexdigest() != file.sha256:
        partial.unlink()
        log.error("Arquivo %s baixado não confere com o esperado", file.name)
        raise ModelDownloadError(f"O arquivo {file.name} baixado está corrompido ou foi alterado.")
    partial.replace(path)
    log.info("Modelo %s baixado e verificado", file.name)
