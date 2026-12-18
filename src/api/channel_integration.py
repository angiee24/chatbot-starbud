"""UMKM Business Channel Integration Adapters (WhatsApp Cloud API & Telegram Bot Webhook Design).

Note: External live webhook delivery requires user-provided business tokens (WHATSAPP_VERIFY_TOKEN,
WHATSAPP_ACCESS_TOKEN, TELEGRAM_BOT_TOKEN) and public HTTPS URL. This module provides the
ready-to-wire payload parsers and response formatters without relying on paid third-party middleware.
"""

from __future__ import annotations

from typing import Any


def parse_telegram_update(payload: dict[str, Any]) -> tuple[str | None, str | None]:
    """Extract (chat_id, text) from a Telegram Bot API webhook update."""
    msg = payload.get("message") or payload.get("edited_message") or {}
    chat = msg.get("chat") or {}
    chat_id = str(chat["id"]) if "id" in chat else None
    text = msg.get("text")
    return chat_id, (str(text).strip() if text else None)


def parse_whatsapp_webhook(payload: dict[str, Any]) -> tuple[str | None, str | None]:
    """Extract (sender_wa_id, text) from a Meta WhatsApp Cloud API webhook payload."""
    try:
        entry = payload["entry"][0]
        change = entry["changes"][0]["value"]
        msg = change["messages"][0]
        sender = str(msg.get("from", ""))
        text = msg.get("text", {}).get("body")
        return (sender or None), (str(text).strip() if text else None)
    except (KeyError, IndexError, TypeError):
        return None, None
