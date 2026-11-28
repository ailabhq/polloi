from starlette.datastructures import Headers
from starlette.responses import PlainTextResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

CSP = (
    "default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self' data:;"
    " connect-src 'self'; form-action 'self'; base-uri 'none'; frame-ancestors 'none'"
)
SECURE_HEADERS = [
    (b"content-security-policy", CSP.encode()),
    (b"x-frame-options", b"DENY"),
    (b"x-content-type-options", b"nosniff"),
]
READS = frozenset({"GET", "HEAD"})


class Guard:
    """Answers 403 to a request whose Host is not this server, which stops DNS rebinding, and to
    a write that did not come from one of this server's own pages, which stops cross-site forms
    and other localhost apps. Every response forbids framing and inline code."""

    def __init__(self, app: ASGIApp, port: int) -> None:
        self.app = app
        self.hosts = frozenset({f"127.0.0.1:{port}", f"localhost:{port}"})

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "lifespan":
            await self.app(scope, receive, send)
            return
        if scope["type"] != "http":
            await send({"type": "websocket.close", "code": 1008})
            return

        async def secured(message: Message) -> None:
            if message["type"] == "http.response.start":
                message = {**message, "headers": [*message.get("headers", []), *SECURE_HEADERS]}
            await send(message)

        if self._allowed(Headers(scope=scope), scope["method"]):
            await self.app(scope, receive, secured)
        else:
            await PlainTextResponse("forbidden", 403)(scope, receive, secured)

    def _allowed(self, headers: Headers, method: str) -> bool:
        host = headers.get("host")
        if host not in self.hosts:
            return False
        if method in READS:
            return True
        site = headers.get("sec-fetch-site")
        if site is not None:
            return site == "same-origin"
        return headers.get("origin") == f"http://{host}"
