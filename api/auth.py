"""One shared password for the whole dashboard, checked by the server.

Set EVRP_PASSWORD and every request, the live WebSocket included, needs the
cookie that `POST /login` hands out. Without it (local use) nothing is asked.
`scripts/demo.sh share` always sets one: a public URL lets anyone start runs.

This is a gate for a demo, not user accounts. Sessions are signed with a key
made at start-up, so restarting the server signs everybody out.
"""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import os
import secrets
import time

from fastapi import APIRouter, HTTPException, Request, Response
from pydantic import BaseModel, Field
from starlette.requests import HTTPConnection
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send

COOKIE = "evrp_session"
SESSION_S = 12 * 3600
WRONG_PASSWORD_DELAY_S = 1.0
OPEN_PATHS = {"/login", "/auth"}

_KEY = secrets.token_bytes(32)
_attempt = asyncio.Lock()

router = APIRouter()


def _password() -> str:
    return os.environ.get("EVRP_PASSWORD", "")


def _sign(expires: str) -> str:
    # The password is part of the message: changing it ends old sessions.
    message = f"{expires}:{_password()}".encode()
    return hmac.new(_KEY, message, hashlib.sha256).hexdigest()


def new_session(now: float | None = None) -> str:
    expires = str(int((time.time() if now is None else now) + SESSION_S))
    return f"{expires}.{_sign(expires)}"


def is_signed_in(connection: HTTPConnection) -> bool:
    if not _password():
        return True
    expires, _, signature = connection.cookies.get(COOKIE, "").partition(".")
    if not hmac.compare_digest(signature.encode(), _sign(expires).encode()):
        return False
    return int(expires) > time.time()


class RequireLogin:
    """Turns away HTTP requests and WebSockets without a valid session."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if (
            scope["type"] not in ("http", "websocket")
            or (scope["type"] == "http" and scope["path"] in OPEN_PATHS)
            or is_signed_in(HTTPConnection(scope))
        ):
            await self.app(scope, receive, send)
        elif scope["type"] == "websocket":
            await receive()  # websocket.connect
            await send({"type": "websocket.close", "code": 1008, "reason": "login"})
        else:
            await JSONResponse({"detail": "login required"}, 401)(scope, receive, send)


class LoginRequest(BaseModel):
    password: str = Field(max_length=200)


@router.get("/auth")
async def auth_state(request: Request) -> dict:
    return {"signed_in": is_signed_in(request)}


@router.post("/login")
async def login(body: LoginRequest, request: Request, response: Response) -> dict:
    # One attempt at a time, and a wrong one costs a second: guessing is slow
    # however many connections it uses.
    async with _attempt:
        if not hmac.compare_digest(body.password.encode(), _password().encode()):
            await asyncio.sleep(WRONG_PASSWORD_DELAY_S)
            raise HTTPException(status_code=401, detail="Wrong password")
    https = request.headers.get("x-forwarded-proto", request.url.scheme) == "https"
    response.set_cookie(
        COOKIE, new_session(), max_age=SESSION_S, httponly=True, samesite="strict",
        secure=https)
    return {"signed_in": True}
