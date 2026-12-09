"""Operator alerts in the log channel (FORWARD_LOG_CHANNEL_ID).

Each topic posts at most once per hour. Send times are kept in
data/ops_alerts.json, so a restart inside that hour stays quiet too.
"""

from __future__ import annotations

import asyncio
import html
import json
import logging
import time
from pathlib import Path
from typing import Any

from aiogram import Bot
from aiogram.exceptions import TelegramAPIError

from core.atomic_io import atomic_write_bytes

from .backup import normalize_channel_id

log = logging.getLogger(__name__)

ALERT_INTERVAL_S = 3600
SPOTIFY_CHECK_INTERVAL_S = 60
STATE_VERSION = 1


class OpsAlerts:
    def __init__(self, bot: Bot, channel_id: Any, state_path: Path):
        self._bot = bot
        self._chat_id = normalize_channel_id(channel_id)
        self._state_path = state_path
        self._last_sent = self._load()
        self._lock = asyncio.Lock()

    def _load(self) -> dict[str, float]:
        try:
            data = json.loads(self._state_path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return {}
        except (OSError, ValueError) as e:
            log.warning("[alert] %s unreadable (%s), starting empty", self._state_path, e)
            return {}
        if not isinstance(data, dict) or data.get("version") != STATE_VERSION:
            return {}
        sent = data.get("last_sent")
        if not isinstance(sent, dict):
            return {}
        return {str(k): float(v) for k, v in sent.items() if isinstance(v, (int, float))}

    def _save(self) -> None:
        body = {"version": STATE_VERSION, "last_sent": self._last_sent}
        try:
            atomic_write_bytes(self._state_path, json.dumps(body).encode("utf-8"))
        except OSError as e:
            # The alert itself still goes out; only the restart memory is lost.
            log.warning("[alert] could not save %s: %s", self._state_path, e)

    async def send(self, topic: str, text: str) -> None:
        """Log `text` and post it to the log channel, unless `topic` was
        already posted within the last hour."""
        async with self._lock:
            now = time.time()
            if now - self._last_sent.get(topic, 0.0) < ALERT_INTERVAL_S:
                return
            self._last_sent[topic] = now
            self._save()
        log.warning("[alert] %s: %s", topic, text)
        if self._chat_id is None:
            return
        try:
            await self._bot.send_message(self._chat_id, f"⚠️ {html.escape(text)}")
        except TelegramAPIError as e:
            log.warning("[alert] posting to log channel %s failed: %s", self._chat_id, e)


async def watch_spotify_auth(alerts: OpsAlerts, spotify: Any) -> None:
    """Alert while Spotify keeps refusing to mint a token for our cookie."""
    while True:
        if spotify.auth_failure:
            await alerts.send("spotify_auth", spotify.auth_failure)
        await asyncio.sleep(SPOTIFY_CHECK_INTERVAL_S)
