"""Authenticate A1 workspace sessions before exposing telemetry or workflows."""

from __future__ import annotations

import asyncio
from functools import partial
from hashlib import sha256
from pathlib import Path
import secrets
from time import monotonic, time

from aiohttp import web
from embodied_ops.artifacts import atomic_write_json, read_json_object

from galaxea_a1_runtime.runtime.web_access import (
    AUTH_DIRECTORY,
    MAX_PASSWORD_LENGTH,
    MIN_PASSWORD_LENGTH,
    PASSWORD_FILE,
    SECONDARY_PASSWORD_FILE,
    change_password,
    verify_password,
)

_COOKIE = "a1-workspace"
_SESSION_DURATION_S = 8 * 60 * 60
_REMEMBER_DURATION_S = 7 * 24 * 60 * 60
_REMEMBER_FILE = f"{AUTH_DIRECTORY}/remembered-sessions.json"
_MAX_SESSIONS = 32
_AUTH_ROUTES = frozenset({"/login", "/health", "/favicon.ico"})
_PUBLIC_ASSETS = "/workspace/assets/"


def require_origin(request) -> None:
    if request.headers.get("Origin") != f"{request.scheme}://{request.host}":
        raise web.HTTPForbidden(text="Use the workspace from its own browser origin")


def _token_digest(token: str) -> str:
    return sha256(token.encode("utf-8", errors="surrogatepass")).hexdigest()


class WorkspaceAuth:
    def __init__(self, directory: Path) -> None:
        self.directory = directory
        self.sessions: dict[str, float] = {}
        self.password_generation = self._password_generation()
        self.remembered = self._load_remembered()
        self.password_check = asyncio.Lock()

    def authenticated(self, request) -> bool:
        token = request.cookies.get(_COOKIE)
        if token is None:
            return False
        expiry = self.sessions.get(token, 0)
        if expiry > monotonic():
            return True
        self.sessions.pop(token, None)
        return self.remembered.get(_token_digest(token), 0) > time()

    @web.middleware
    async def protect(self, request, handler):
        public_asset = request.method in {"GET", "HEAD"} and request.path.startswith(
            _PUBLIC_ASSETS
        )
        if (
            request.path not in _AUTH_ROUTES
            and not public_asset
            and not self.authenticated(request)
        ):
            if request.method == "GET" and request.path == "/":
                raise web.HTTPSeeOther("/login")
            raise web.HTTPUnauthorized(text="Sign in to the A1 workspace")
        return await handler(request)

    def login_page(self, page):
        async def login_page(request):
            if self.authenticated(request):
                raise web.HTTPSeeOther("/")
            return await page(request)

        return login_page

    async def login(self, request):
        require_origin(request)
        form = await request.post()
        password = form.get("password", "")
        if not isinstance(password, str) or not await self._verify(password):
            raise web.HTTPSeeOther("/login?invalid=1")
        self._forget(request.cookies.get(_COOKIE, ""))
        raise self._authenticate(
            web.HTTPSeeOther("/"), remember=form.get("remember") == "1"
        )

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
        self.remembered.clear()
        self.password_generation = self._password_generation()
        return self._authenticate(web.json_response({"changed": True}))

    async def logout(self, request):
        require_origin(request)
        self._forget(request.cookies.get(_COOKIE, ""))
        response = web.HTTPSeeOther("/login")
        response.set_cookie(
            _COOKIE,
            "",
            max_age=0,
            path="/",
            httponly=True,
            samesite="Strict",
        )
        raise response

    async def _verify(self, password: str, *, replacement: str | None = None) -> bool:
        if self.password_check.locked():
            raise web.HTTPTooManyRequests(text="Wait before trying again")
        async with self.password_check:
            check = (
                partial(verify_password, self.directory, password)
                if replacement is None
                else partial(change_password, self.directory, password, replacement)
            )
            if await asyncio.to_thread(check):
                return True
            await asyncio.sleep(0.5)
            return False

    def _password_generation(self) -> str:
        try:
            primary = (self.directory / PASSWORD_FILE).read_bytes()
            try:
                secondary = (self.directory / SECONDARY_PASSWORD_FILE).read_bytes()
            except FileNotFoundError:
                return sha256(primary).hexdigest()
            return sha256(primary + b"\0" + secondary).hexdigest()
        except OSError:
            return ""

    def _load_remembered(self) -> dict[str, int]:
        try:
            record = read_json_object(self.directory / _REMEMBER_FILE)
        except (OSError, ValueError):
            return {}
        if (
            not self.password_generation
            or record.get("password_generation") != self.password_generation
            or not isinstance(record.get("sessions"), dict)
        ):
            return {}
        now = int(time())
        return {
            key: expiry
            for key, expiry in record["sessions"].items()
            if len(key) == 64 and type(expiry) is int and expiry > now
        }

    def _persist_remembered(self, sessions: dict[str, int]) -> None:
        if not self.password_generation:
            raise web.HTTPServiceUnavailable(text="Remembered logins are unavailable")
        try:
            atomic_write_json(
                self.directory / _REMEMBER_FILE,
                {
                    "password_generation": self.password_generation,
                    "sessions": sessions,
                },
            )
        except (OSError, ValueError) as exc:
            raise web.HTTPServiceUnavailable(
                text="Could not update remembered logins"
            ) from exc
        self.remembered = sessions

    def _forget(self, token: str) -> None:
        self.sessions.pop(token, None)
        digest = _token_digest(token)
        if digest in self.remembered:
            self._persist_remembered(
                {
                    key: expiry
                    for key, expiry in self.remembered.items()
                    if key != digest
                }
            )

    def _authenticate(self, response, *, remember: bool = False):
        token = secrets.token_urlsafe(32)
        if remember:
            now = int(time())
            remembered = {
                key: expiry for key, expiry in self.remembered.items() if expiry > now
            }
            if len(remembered) >= _MAX_SESSIONS:
                del remembered[min(remembered, key=remembered.__getitem__)]
            remembered[_token_digest(token)] = now + _REMEMBER_DURATION_S
            self._persist_remembered(remembered)
        else:
            now = monotonic()
            self.sessions = {
                key: expiry for key, expiry in self.sessions.items() if expiry > now
            }
            if len(self.sessions) >= _MAX_SESSIONS:
                self.sessions.pop(next(iter(self.sessions)))
            self.sessions[token] = now + _SESSION_DURATION_S
        response.set_cookie(
            _COOKIE,
            token,
            max_age=_REMEMBER_DURATION_S if remember else None,
            path="/",
            httponly=True,
            samesite="Strict",
        )
        return response
