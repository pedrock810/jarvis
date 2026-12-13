"""Download verificado dos modelos de voz, com um servidor simulado."""

import hashlib

import httpx
import pytest

from voice.models import ModelDownloadError, ModelFile, ensure_files

CONTENT = b"modelo de voz" * 1000


def model_file(content=CONTENT, name="voz.onnx"):
    return ModelFile(name, f"https://exemplo.test/{name}", len(content), hashlib.sha256(content).hexdigest())


def client_serving(body: bytes, status: int = 200, requests: list | None = None):
    def handler(request):
        if requests is not None:
            requests.append(request.url.path)
        return httpx.Response(status, content=body)

    return httpx.Client(transport=httpx.MockTransport(handler))


def test_missing_file_is_downloaded_and_verified(tmp_path):
    announced = []

    paths = ensure_files((model_file(),), tmp_path / "models", announced.append, client_serving(CONTENT))

    assert paths == [tmp_path / "models" / "voz.onnx"]
    assert paths[0].read_bytes() == CONTENT
    assert [f.name for f in announced] == ["voz.onnx"]


def test_file_already_present_is_not_downloaded_again(tmp_path):
    (tmp_path / "voz.onnx").write_bytes(CONTENT)
    requests = []

    ensure_files((model_file(),), tmp_path, client=client_serving(CONTENT, requests=requests))

    assert requests == []


def test_file_with_wrong_size_is_downloaded_again(tmp_path):
    (tmp_path / "voz.onnx").write_bytes(b"pela metade")

    ensure_files((model_file(),), tmp_path, client=client_serving(CONTENT))

    assert (tmp_path / "voz.onnx").read_bytes() == CONTENT


def test_tampered_download_is_discarded(tmp_path):
    tampered = CONTENT[:-1] + b"X"  # mesmo tamanho, conteúdo diferente

    with pytest.raises(ModelDownloadError, match="corrompido ou foi alterado"):
        ensure_files((model_file(),), tmp_path, client=client_serving(tampered))

    assert list(tmp_path.iterdir()) == []


def test_http_error_leaves_no_partial_file(tmp_path):
    with pytest.raises(ModelDownloadError, match="Verifique a internet"):
        ensure_files((model_file(),), tmp_path, client=client_serving(b"", status=404))

    assert list(tmp_path.iterdir()) == []


def test_interrupted_download_leaves_no_partial_file(tmp_path):
    def handler(request):
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        ensure_files((model_file(),), tmp_path, client=httpx.Client(transport=httpx.MockTransport(handler)))

    assert list(tmp_path.iterdir()) == []
