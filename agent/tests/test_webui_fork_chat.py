"""#2375: WebSocket ``fork_chat`` bridges to ``SessionService.fork_session``.

The REST API has ``POST /sessions/{id}/fork`` since the fork feature landed,
but the WebUI's WebSocket channel answered every ``fork_chat`` frame with a
structured "unsupported" error. This wires the frame to the same service call
and attaches the caller to the new chat.
"""
from __future__ import annotations

import asyncio
from typing import Any


class _FakeSession:
    session_id = "def"


class _FakeService:
    """Minimal SessionService double recording fork calls."""

    def __init__(self, session=None, exc: Exception | None = None):
        self.calls: list[tuple[str, str, str]] = []
        self._session = session if session is not None else _FakeSession()
        self._exc = exc

    def fork_session(self, session_id: str, turn_id: str, *, title: str = ""):
        self.calls.append((session_id, turn_id, title))
        if self._exc is not None:
            raise self._exc
        return self._session


class _FakeChannel:
    """The slice of WebSocketChannel the handler touches."""

    def __init__(self, session_manager: Any, session_id: str | None):
        self.gateway = type("G", (), {"session_manager": session_manager})()
        self._session_id = session_id
        self.sent: list[dict[str, Any]] = []
        self.attached: list[tuple[Any, str]] = []
        self.hydrated: list[str] = []

    def read_session_id(self, chat_id: str) -> str | None:
        return self._session_id

    def _attach(self, connection: Any, chat_id: str) -> None:
        self.attached.append((connection, chat_id))

    async def _send_event(self, connection: Any, event: str, **fields: Any) -> None:
        self.sent.append({"event": event, **fields})

    async def _hydrate_after_subscribe(self, chat_id: str) -> None:
        self.hydrated.append(chat_id)


class _FakeConnection:
    pass


def _run(handler, channel, connection, envelope):
    asyncio.run(handler(channel, connection, envelope))


def test_fork_chat_calls_service_and_attaches_to_new_chat():
    from src.channelsui.forking import handle_webui_fork_chat

    svc = _FakeService()
    channel = _FakeChannel(svc, session_id="websocket:abc")
    conn = _FakeConnection()

    _run(
        handle_webui_fork_chat, channel, conn,
        {"type": "fork_chat", "chat_id": "abc", "turn_id": "turn-7", "title": "My fork"},
    )

    assert svc.calls == [("websocket:abc", "turn-7", "My fork")]
    assert channel.attached == [(conn, "def")], "caller must be attached to the new chat"
    events = [s["event"] for s in channel.sent]
    assert "forked" in events and "attached" in events
    assert channel.hydrated == ["def"]


def test_fork_chat_auto_titles_when_title_missing():
    from src.channelsui.forking import handle_webui_fork_chat

    svc = _FakeService()
    channel = _FakeChannel(svc, session_id="websocket:abc")
    _run(
        handle_webui_fork_chat, channel, _FakeConnection(),
        {"type": "fork_chat", "chat_id": "abc", "turn_id": "turn-1"},
    )
    assert svc.calls[0][2] == ""


def test_fork_chat_running_turn_maps_to_conflict():
    from src.session.service import SessionBusyError
    from src.channelsui.forking import handle_webui_fork_chat

    svc = _FakeService(exc=SessionBusyError("turn still running"))
    channel = _FakeChannel(svc, session_id="websocket:abc")
    conn = _FakeConnection()

    _run(
        handle_webui_fork_chat, channel, conn,
        {"type": "fork_chat", "chat_id": "abc", "turn_id": "t"},
    )
    err = next(s for s in channel.sent if s["event"] == "error")
    assert err["detail"] == "turn still running"
    # busy is not a forked state: no attach, no hydrate
    assert channel.attached == [] and channel.hydrated == []


def test_fork_chat_missing_turn_maps_to_not_found():
    from src.channelsui.forking import handle_webui_fork_chat

    svc = _FakeService(exc=ValueError("Turn t not found"))
    channel = _FakeChannel(svc, session_id="websocket:abc")
    _run(
        handle_webui_fork_chat, channel, _FakeConnection(),
        {"type": "fork_chat", "chat_id": "abc", "turn_id": "t"},
    )
    err = next(s for s in channel.sent if s["event"] == "error")
    assert "not found" in err["detail"]


def test_fork_chat_without_session_runtime_stays_unsupported():
    from src.channelsui.forking import handle_webui_fork_chat

    channel = _FakeChannel(None, session_id=None)
    conn = _FakeConnection()
    _run(
        handle_webui_fork_chat, channel, conn,
        {"type": "fork_chat", "chat_id": "abc", "turn_id": "t"},
    )
    err = next(s for s in channel.sent if s["event"] == "error")
    assert "not available" in err["detail"]


def test_fork_chat_requires_turn_id():
    from src.channelsui.forking import handle_webui_fork_chat

    svc = _FakeService()
    channel = _FakeChannel(svc, session_id="websocket:abc")
    _run(
        handle_webui_fork_chat, channel, _FakeConnection(),
        {"type": "fork_chat", "chat_id": "abc"},
    )
    err = next(s for s in channel.sent if s["event"] == "error")
    assert "turn_id" in err["detail"]
