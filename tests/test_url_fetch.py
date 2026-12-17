"""POST /detect/url makes the server fetch an address: who may ask, and for which addresses."""

import io
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from perceptra_detector.api.server import create_app

SECRET = b"internal-only: not for the caller"
AUTH = {"Authorization": "Bearer key-one"}


def _png() -> bytes:
    buffer = io.BytesIO()
    Image.fromarray(np.zeros((32, 32, 3), dtype=np.uint8)).save(buffer, format="PNG")
    return buffer.getvalue()


class _Origin:
    """A web server on loopback: stands for something inside the network."""

    def __init__(self) -> None:
        origin = self
        self.hits: list = []

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:  # noqa: N802
                origin.hits.append(self.path)
                if self.path.startswith("/redirect"):
                    self.send_response(302)
                    self.send_header("Location", f"http://127.0.0.1:{origin.port}/image.png")
                    self.end_headers()
                    return
                body, kind = (SECRET, "text/plain") if self.path.startswith("/secret") else (_png(), "image/png")
                self.send_response(200)
                self.send_header("Content-Type", kind)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args) -> None:
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.server.server_address[1]
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def url(self, path: str = "/image.png") -> str:
        return f"http://127.0.0.1:{self.port}{path}"

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def origin():
    server = _Origin()
    yield server
    server.close()


def _post(client: TestClient, url: str, headers=None):
    return client.post("/detect/url", params={"url": url}, headers=headers or {})


def test_off_by_default(origin: _Origin) -> None:
    client = TestClient(create_app())
    for url in (origin.url(), "https://example.com/a.jpg", "http://169.254.169.254/latest/meta-data/"):
        assert _post(client, url).status_code == 403
    assert origin.hits == []


def test_switching_it_on_without_api_keys_leaves_it_off(origin: _Origin) -> None:
    client = TestClient(create_app(allow_url_fetch=True, url_allowed_hosts=[f"127.0.0.1:{origin.port}"]))
    assert _post(client, origin.url()).status_code == 403
    assert origin.hits == []


def test_from_the_environment(origin: _Origin, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PERCEPTRA_DETECTOR_API_KEYS", "key-one, key-two")
    monkeypatch.setenv("PERCEPTRA_DETECTOR_ALLOW_URL_FETCH", "true")
    client = TestClient(create_app())
    assert _post(client, origin.url()).status_code == 401
    assert _post(client, origin.url(), {"Authorization": "Bearer key"}).status_code == 403
    assert _post(client, origin.url(), AUTH).status_code == 400  # asked properly; a loopback address is refused
    assert origin.hits == []


@pytest.mark.parametrize(
    "url",
    [
        "http://127.0.0.1:{port}/image.png", "http://localhost:{port}/image.png", "http://[::1]:{port}/image.png",
        "http://169.254.169.254/latest/meta-data/", "http://[::ffff:169.254.169.254]/", "http://10.0.0.5/a.png",
        "http://2130706433:{port}/image.png", "http://0x7f.0.0.1:{port}/image.png",
        "file:///etc/passwd", "gopher://127.0.0.1:6379/_FLUSHALL", "http://user:pw@127.0.0.1:{port}/image.png",
        "invalid_url",
    ],
)
def test_internal_addresses_are_refused(origin: _Origin, url: str) -> None:
    client = TestClient(create_app(api_keys=["key-one"], allow_url_fetch=True))
    response = _post(client, url.format(port=origin.port), AUTH)
    assert response.status_code == 400, response.text
    assert "refused" in response.json()["detail"]
    assert origin.hits == []


def test_an_internal_store_the_operator_named(origin: _Origin) -> None:
    client = TestClient(create_app(api_keys=["key-one"], allow_url_fetch=True,
                                   url_allowed_hosts=[f"127.0.0.1:{origin.port}"]))
    # fetched and decoded; no model is loaded in this test, hence 404 "no models", not a fetch error
    response = _post(client, origin.url(), AUTH)
    assert response.status_code == 404, response.text
    assert origin.hits == ["/image.png"]

    # a redirect is not followed, and what is not an image is not read back to the caller
    assert _post(client, origin.url("/redirect"), AUTH).status_code == 400
    response = _post(client, origin.url("/secret"), AUTH)
    assert response.status_code == 400
    assert SECRET.decode() not in response.text and "text/plain" not in response.text
    assert origin.hits == ["/image.png", "/redirect", "/secret"]


def test_api_keys_cover_every_detection_route() -> None:
    client = TestClient(create_app(api_keys=["key-one"]))
    assert client.get("/health").status_code == 200
    assert client.get("/").status_code == 200
    files = {"file": ("a.png", _png(), "image/png")}
    assert client.post("/detect", files=files).status_code == 401
    assert client.get("/models").status_code == 401
    assert client.get("/stats").status_code == 401
    for wrong in ("key", "key-one ", "KEY-ONE"):
        assert client.post("/detect", files=files, headers={"Authorization": f"Bearer {wrong}"}).status_code == 403
    assert client.get("/stats", headers=AUTH).status_code == 200


def test_without_api_keys_uploads_work_as_before() -> None:
    client = TestClient(create_app())
    assert client.get("/stats").status_code == 200
    files = {"file": ("a.png", _png(), "image/png")}
    assert client.post("/detect", files=files).status_code in (404, 500)  # reached; no model loaded here
