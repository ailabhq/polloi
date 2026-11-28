import asyncio
from pathlib import Path

import httpx2
import pytest
from starlette.responses import PlainTextResponse
from starlette.types import ASGIApp

from polloi.store import migrate
from polloi.ui import app
from polloi.ui.guard import Guard

PORT = 8642
OWN = f"http://127.0.0.1:{PORT}"
CSP = (
    "default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self' data:;"
    " connect-src 'self'; form-action 'self'; base-uri 'none'; frame-ancestors 'none'"
)


def fetch(asgi: ASGIApp, method: str, path: str, headers: dict[str, str | None]) -> httpx2.Response:
    async def go() -> httpx2.Response:
        transport = httpx2.ASGITransport(app=asgi)
        async with httpx2.AsyncClient(transport=transport, base_url=OWN) as client:
            sent = {k: v for k, v in headers.items() if v is not None}
            return await client.request(method, path, headers=sent)

    return asyncio.run(go())


def assert_secured(response: httpx2.Response) -> None:
    assert response.headers["content-security-policy"] == CSP
    assert response.headers["x-frame-options"] == "DENY"
    assert response.headers["x-content-type-options"] == "nosniff"
    assert not [h for h in response.headers if h.lower().startswith("access-control-allow")]


HOSTS = {
    "own": f"127.0.0.1:{PORT}",
    "localhost": f"localhost:{PORT}",
    "rebound": "evil.test",
    "wrong port": "127.0.0.1:9999",
}
ORIGINS = {
    "own": OWN,
    "null": "null",
    "missing": None,
    "other localhost app": "http://localhost:9999",
}

ROWS = [
    ("GET", "own", "missing", None, 200),
    ("GET", "localhost", "missing", None, 200),
    ("GET", "rebound", "missing", None, 403),
    ("GET", "wrong port", "missing", None, 403),
    ("GET", "own", "other localhost app", "cross-site", 200),
    ("GET", "rebound", "own", "same-origin", 403),
    ("POST", "own", "own", "same-origin", 200),
    ("POST", "own", "missing", "same-origin", 200),
    ("POST", "own", "own", "same-site", 403),
    ("POST", "own", "own", "cross-site", 403),
    ("POST", "own", "other localhost app", "same-site", 403),
    ("POST", "own", "null", "cross-site", 403),
    ("POST", "own", "own", None, 200),
    ("POST", "own", "null", None, 403),
    ("POST", "own", "missing", None, 403),
    ("POST", "own", "other localhost app", None, 403),
    ("POST", "localhost", "missing", "same-origin", 200),
    ("POST", "rebound", "own", "same-origin", 403),
    ("POST", "wrong port", "own", "same-origin", 403),
]


@pytest.mark.parametrize(("method", "host", "origin", "site", "status"), ROWS)
def test_the_guard_admits_only_this_servers_host_and_its_own_pages_writes(
    method: str, host: str, origin: str, site: str | None, status: int
) -> None:
    response = fetch(
        Guard(PlainTextResponse("ok"), PORT),
        method,
        "/",
        {"host": HOSTS[host], "origin": ORIGINS[origin], "sec-fetch-site": site},
    )
    assert response.status_code == status
    assert_secured(response)


def test_a_post_from_a_page_served_as_localhost_passes_on_its_own_origin() -> None:
    headers: dict[str, str | None] = {"host": f"localhost:{PORT}"}
    guarded = Guard(PlainTextResponse("ok"), PORT)
    own = fetch(guarded, "POST", "/", {**headers, "origin": f"http://localhost:{PORT}"})
    assert own.status_code == 200
    assert fetch(guarded, "POST", "/", {**headers, "origin": OWN}).status_code == 403


@pytest.mark.parametrize("path", ["/", "/static/app.css", "/static/vega.min.js"])
def test_the_ui_guards_its_pages_and_static_files(tmp_path: Path, path: str) -> None:
    migrate(tmp_path)
    ui = app.create(tmp_path, PORT)
    allowed = fetch(ui, "GET", path, {"host": HOSTS["own"]})
    assert allowed.status_code == 200
    assert_secured(allowed)
    refused = fetch(ui, "GET", path, {"host": HOSTS["rebound"]})
    assert refused.status_code == 403
    assert_secured(refused)
