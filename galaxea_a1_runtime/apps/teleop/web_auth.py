"""Authenticate A1 workspace sessions before exposing telemetry or workflows."""

from __future__ import annotations

import asyncio
from functools import partial
from pathlib import Path
import secrets
from time import monotonic

from aiohttp import web

from galaxea_a1_runtime.runtime.web_access import (
    MAX_PASSWORD_LENGTH,
    MIN_PASSWORD_LENGTH,
    set_password,
    verify_password,
)

_COOKIE = "__Host-a1-workspace"
_SESSION_DURATION_S = 8 * 60 * 60
_MAX_SESSIONS = 32
_AUTH_ROUTES = frozenset({"/login", "/health", "/favicon.ico", "/workspace/panel.css"})


def require_origin(request) -> None:
    if request.headers.get("Origin") != f"{request.scheme}://{request.host}":
        raise web.HTTPForbidden(text="Use the workspace from its own browser origin")


class WorkspaceAuth:
    def __init__(self, directory: Path, assets: Path) -> None:
        self.directory = directory
        self.assets = assets
        self.sessions: dict[str, float] = {}
        self.password_check = asyncio.Lock()

    def authenticated(self, request) -> bool:
        token = request.cookies.get(_COOKIE)
        if token is None:
            return False
        expiry = self.sessions.get(token, 0)
        if expiry > monotonic():
            return True
        self.sessions.pop(token, None)
        return False

    @web.middleware
    async def protect(self, request, handler):
        if request.path not in _AUTH_ROUTES and not self.authenticated(request):
            if request.method == "GET" and request.path in {"/", "/operations"}:
                raise web.HTTPSeeOther("/login")
            raise web.HTTPUnauthorized(text="Sign in to the A1 workspace")
        return await handler(request)

    async def login_page(self, request):
        if self.authenticated(request):
            raise web.HTTPSeeOther("/")
        body = (self.assets / "login.html").read_text(encoding="utf-8")
        error = (
            '<p class="form-message" role="alert">Incorrect password.</p>'
            if request.query.get("invalid") == "1"
            else ""
        )
        return web.Response(
            text=body.replace("__LOGIN_ERROR__", error),
            content_type="text/html",
            headers={"Cache-Control": "no-store"},
        )

    async def login(self, request):
        require_origin(request)
        form = await request.post()
        password = form.get("password", "")
        if not isinstance(password, str) or not await self._verify(password):
            raise web.HTTPSeeOther("/login?invalid=1")
        raise self._authenticate(web.HTTPSeeOther("/"))

    async def password(self, request):
        require_origin(request)
        try:
            payload = await request.json()
        except (ValueError, TypeError):
            raise web.HTTPBadRequest(text="Invalid password request") from None
        if not isinstance(payload, dict) or set(payload) != {"current", "new"}:
            raise web.HTTPBadRequest(text="Invalid password request")
        current, new = payload["current"], payload["new"]
        if (
            not isinstance(current, str)
            or not isinstance(new, str)
            or not MIN_PASSWORD_LENGTH <= len(new) <= MAX_PASSWORD_LENGTH
        ):
            return web.json_response(
                {
                    "error": f"Use {MIN_PASSWORD_LENGTH} to {MAX_PASSWORD_LENGTH} characters."
                },
                status=400,
            )
        if not await self._verify(current, replacement=new):
            return web.json_response(
                {"error": "Current password is incorrect."}, status=403
            )
        self.sessions.clear()
        return self._authenticate(web.json_response({"changed": True}))

    async def logout(self, request):
        require_origin(request)
        self.sessions.pop(request.cookies.get(_COOKIE, ""), None)
        response = web.HTTPSeeOther("/login")
        response.set_cookie(
            _COOKIE,
            "",
            max_age=0,
            path="/",
            httponly=True,
            secure=True,
            samesite="Strict",
        )
        raise response

    async def _verify(self, password: str, *, replacement: str | None = None) -> bool:
        if self.password_check.locked():
            raise web.HTTPTooManyRequests(text="Wait before trying again")
        async with self.password_check:
            verify = partial(verify_password, self.directory, password)
            if not await asyncio.to_thread(verify):
                await asyncio.sleep(0.5)
                return False
            if replacement is not None:
                await asyncio.to_thread(set_password, self.directory, replacement)
            return True

    def _authenticate(self, response):
        now = monotonic()
        self.sessions = {
            key: expiry for key, expiry in self.sessions.items() if expiry > now
        }
        if len(self.sessions) >= _MAX_SESSIONS:
            self.sessions.pop(next(iter(self.sessions)))
        token = secrets.token_urlsafe(32)
        self.sessions[token] = now + _SESSION_DURATION_S
        response.set_cookie(
            _COOKIE,
            token,
            max_age=_SESSION_DURATION_S,
            path="/",
            httponly=True,
            secure=True,
            samesite="Strict",
        )
        return response
