"""The dashboard's password gate, at the level the server speaks (ASGI)."""

from __future__ import annotations

import asyncio
import json

import pytest

pytest.importorskip("fastapi")

import api.auth as auth  # noqa: E402
from api.live.ws import StartRequest  # noqa: E402
from api.server import app  # noqa: E402


def _call(path, *, method="GET", body=None, cookie=None, kind="http", headers=()):
    """Status and headers of one request, or the first message a WebSocket
    client gets back."""
    raw = json.dumps(body).encode() if body is not None else b""
    head = [(b"host", b"test"), (b"content-type", b"application/json"), *headers]
    if cookie:
        head.append((b"cookie", f"{auth.COOKIE}={cookie}".encode()))
    scope = dict(
        type=kind, asgi=dict(version="3.0"), http_version="1.1", path=path,
        raw_path=path.encode(), query_string=b"", headers=head, root_path="",
        scheme="ws" if kind == "websocket" else "http", client=("test", 1),
        server=("test", 80), subprotocols=[], method=method)
    incoming = [
        {"type": "websocket.connect"} if kind == "websocket"
        else {"type": "http.request", "body": raw, "more_body": False}]
    sent: list[dict] = []

    async def receive():
        return incoming.pop() if incoming else {
            "type": "websocket.disconnect" if kind == "websocket"
            else "http.disconnect", "code": 1000}

    async def send(message):
        sent.append(message)

    asyncio.run(app(scope, receive, send))
    return sent[0]


@pytest.fixture
def password(monkeypatch):
    monkeypatch.setenv("EVRP_PASSWORD", "correct horse")
    monkeypatch.setattr(auth, "WRONG_PASSWORD_DELAY_S", 0.0)
    # An asyncio.Lock belongs to the loop it was first used in.
    monkeypatch.setattr(auth, "_attempt", asyncio.Lock())


def _login(word, **kw):
    return _call("/login", method="POST", body={"password": word}, **kw)


def _session(reply):
    (value,) = [v.decode() for k, v in reply["headers"] if k == b"set-cookie"]
    return value.split("=", 1)[1].split(";", 1)[0], value.lower()


def test_without_a_password_nothing_is_asked(monkeypatch):
    monkeypatch.delenv("EVRP_PASSWORD", raising=False)
    assert _call("/live/status")["status"] == 200
    assert _call("/live/stream", kind="websocket")["type"] == "websocket.accept"


def test_every_door_is_closed_until_login(password):
    for path in ("/live/status", "/instances", "/docs", "/openapi.json", "/nope"):
        assert _call(path)["status"] == 401, path
    assert _call("/live/start", method="POST", body={})["status"] == 401
    assert _call("/live/stream", kind="websocket")["type"] == "websocket.close"
    assert _call("/auth")["status"] == 200


def test_login_opens_http_and_the_live_stream(password):
    assert _login("wrong")["status"] == 401
    assert _login("")["status"] == 401
    cookie, flags = _session(_login("correct horse"))
    assert "httponly" in flags and "samesite=strict" in flags and "secure" not in flags
    assert _call("/live/status", cookie=cookie)["status"] == 200
    opened = _call("/live/stream", kind="websocket", cookie=cookie)
    assert opened["type"] == "websocket.accept"


def test_cookie_is_https_only_behind_a_public_url(password):
    reply = _login("correct horse", headers=((b"x-forwarded-proto", b"https"),))
    assert "secure" in _session(reply)[1]


def test_forged_expired_and_outdated_sessions_are_refused(password, monkeypatch):
    good = auth.new_session()
    expires, signature = good.split(".")
    for bad in (
        f"{int(expires) + 999}.{signature}", f"{expires}.", expires, "x.y", "é.é",
        auth.new_session(now=0.0),
    ):
        assert _call("/live/status", cookie=bad)["status"] == 401, bad
    assert _call("/live/status", cookie=good)["status"] == 200
    monkeypatch.setenv("EVRP_PASSWORD", "changed")
    assert _call("/live/status", cookie=good)["status"] == 401


@pytest.mark.parametrize("bad", [
    {"instance_path": "../../etc/passwd"}, {"instance_path": "data/raw/x.json"},
    {"static_budget_seconds": 1e9}, {"new_request_rate": -1}, {"policy_name": "P9"},
    {"energy_model": "magic"},
])
def test_unreasonable_runs_are_refused(bad):
    with pytest.raises(ValueError):
        StartRequest(**bad)
