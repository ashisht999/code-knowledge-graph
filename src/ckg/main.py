"""The server: REST API, MCP endpoint (/mcp), graph viewer (/ui) and the distill worker."""

from __future__ import annotations

import asyncio
import json
import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles

from . import api, mcp_tools, semantic, worker
from .config import Settings
from .db import DB
from .graph import GraphError

log = logging.getLogger(__name__)


class AuthMiddleware:
    """Bearer-token check for /api and /mcp. Sets scope state 'user' to the person's name.

    With no tokens configured the server runs in open dev mode: it trusts the
    X-CKG-User header (sent by the hooks, from git) and otherwise credits the
    server machine's git author. Don't expose it to a network like that.
    """

    def __init__(self, app, settings: Settings):
        self.app = app
        self.settings = settings

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        headers = {k.decode().lower(): v.decode() for k, v in scope.get("headers", [])}
        state = scope.setdefault("state", {})
        path = scope["path"]
        protected = (path.startswith("/api") and path != "/api/health") or path.startswith("/mcp")
        if self.settings.open_mode or not protected:
            state["user"] = headers.get("x-ckg-user") or self.settings.default_user
            return await self.app(scope, receive, send)
        auth = headers.get("authorization", "")
        name = self.settings.api_tokens.get(auth[7:].strip()) if auth.lower().startswith("bearer ") else None
        if not name:
            body = json.dumps({"detail": "Missing or invalid bearer token"}).encode()
            await send({"type": "http.response.start", "status": 401,
                        "headers": [(b"content-type", b"application/json")]})
            await send({"type": "http.response.body", "body": body})
            return
        state["user"] = name
        await self.app(scope, receive, send)


_DEFAULT = object()


def create_app(settings: Settings | None = None, *, embedder=_DEFAULT) -> FastAPI:
    """embedder is a seam for tests (None = words-only search); the server always builds the real one."""
    settings = settings or Settings()
    if embedder is _DEFAULT:
        embedder = semantic.Embedder(settings)
    mcp = mcp_tools.build_mcp()
    # Stateless + JSON responses: every MCP call is one plain HTTP request, which
    # suits a shared server behind a load balancer and needs no sticky sessions.
    mcp_app = mcp.streamable_http_app(stateless_http=True, json_response=True, host=settings.host)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        db = DB(settings)
        await db.init_schema()
        # The embedding model lives only in this server process. It loads in the
        # background; until it's ready, search falls back to keywords.
        app.state.db = db
        app.state.settings = settings
        app.state.embedder = embedder
        mcp_tools.state.db = db
        mcp_tools.state.settings = settings
        mcp_tools.state.embedder = embedder
        if settings.open_mode:
            log.warning("CKG_API_TOKENS is not set: running in open dev mode with no authentication")
        stop = asyncio.Event()
        tasks = []
        if settings.run_worker:
            tasks.append(asyncio.create_task(worker.run_forever(db, settings, stop)))
        if embedder:
            tasks.append(asyncio.create_task(embedder.start()))
            tasks.append(asyncio.create_task(semantic.embed_forever(db, embedder, stop)))
        # Mounted Starlette apps don't get their own lifespan run, so start MCP's here.
        async with mcp.session_manager.run():
            yield
        stop.set()
        await asyncio.gather(*tasks, return_exceptions=True)
        await db.close()

    app = FastAPI(title="Code Knowledge Graph", lifespan=lifespan)
    app.add_middleware(AuthMiddleware, settings=settings)

    @app.exception_handler(GraphError)
    async def graph_error(_, exc: GraphError):
        return JSONResponse({"detail": str(exc)}, status_code=400)

    app.include_router(api.router)

    @app.get("/", include_in_schema=False)
    async def root():
        return RedirectResponse("/ui/")

    app.mount("/ui", StaticFiles(directory=Path(__file__).parent / "static", html=True), name="ui")
    app.mount("/", mcp_app)  # serves /mcp; mounted last so the routes above win
    return app


def run() -> None:
    import uvicorn

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    settings = Settings()
    # Without a limit, shutdown waits forever on any client that keeps a connection open.
    uvicorn.run(create_app(settings), host=settings.host, port=settings.port, timeout_graceful_shutdown=5)
