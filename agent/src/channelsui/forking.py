"""#2375: WebUI fork-chat over the WebSocket channel.

Bridges the ``fork_chat`` frame to ``SessionService.fork_session`` — the same
service the REST endpoint ``POST /sessions/{id}/fork`` uses — so the WebUI can
branch a finished conversation instead of getting the structured
"unsupported" error.
"""

from __future__ import annotations

from typing import Any

from src.session.service import SessionBusyError

_WS_SESSION_PREFIX = "websocket:"


def _session_id_for_chat(chat_id: str) -> str:
    """Map a WebSocket chat_id to its backing session id."""
    return f"{_WS_SESSION_PREFIX}{chat_id}"


async def handle_webui_fork_chat(*args: Any, **kwargs: Any) -> None:
    """Fork the chat through a completed turn and attach the caller to the fork."""
    del kwargs
    if len(args) < 3:
        return
    channel, connection, envelope = args[0], args[1], args[2]

    chat_id = str(envelope.get("chat_id", "")).strip()
    turn_id = str(envelope.get("turn_id", "")).strip()
    title = str(envelope.get("title", "")).strip()

    session_manager = getattr(getattr(channel, "gateway", None), "session_manager", None)
    if session_manager is None or not chat_id or not turn_id:
        if not turn_id:
            detail = "fork_chat requires a turn_id"
        elif not chat_id:
            detail = "fork_chat requires a chat_id"
        else:
            detail = "fork_chat is not available in this runtime"
        await channel._send_event(connection, "error", detail=detail)
        return

    svc = getattr(session_manager, "_service", session_manager)
    fork = getattr(svc, "fork_session", None)
    if not callable(fork):
        await channel._send_event(
            connection, "error", detail="fork_chat is not available in this runtime"
        )
        return

    try:
        session = fork(_session_id_for_chat(chat_id), turn_id, title=title)
    except SessionBusyError as exc:
        await channel._send_event(connection, "error", detail=str(exc))
        return
    except ValueError as exc:
        await channel._send_event(connection, "error", detail=str(exc))
        return

    new_id = getattr(session, "session_id", None) or ""
    channel._attach(connection, new_id)
    await channel._send_event(connection, "forked", chat_id=new_id, source_chat_id=chat_id)
    await channel._send_event(connection, "attached", chat_id=new_id)
    await channel._hydrate_after_subscribe(new_id)
