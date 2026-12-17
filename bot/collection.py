"""Whole albums and playlists in DM.

A collection link gets one message with a yes / no question. On yes the
tracks go to the download queue as low-priority jobs, a few at a time, and
that same message shows the progress on its button. Each track arrives like
any single download; one that fails gets its own message with the reason.

Nothing is stored. The message links to the collection, so the button
handlers rebuild the request from it, and a run cut off by a restart can be
started again from the same message.
"""

from __future__ import annotations

import asyncio
import contextlib
from dataclasses import dataclass
from typing import Optional, Union

from aiogram import Bot
from aiogram.exceptions import TelegramAPIError
from aiogram.types import InlineKeyboardMarkup, Message

from core.exceptions import DlmusError
from core.logging_setup import logger
from core.models import Album, Playlist
from core.queue import DownloadQueue
from core.url_parser import parse_all
from providers.base import Provider
from providers.registry import Registry

from .jobs import DeliveryTarget, JobRunner
from .status import collection_done_kb, collection_progress_kb
from .ui import esc, n_of

COLLECTION_PROVIDERS = frozenset({"spotify", "soundcloud"})
COLLECTION_KINDS = ("album", "playlist")

# Telegram allows about one edit per second in a chat; the tracks
# themselves need that budget more than the counter does.
PROGRESS_EDIT_INTERVAL_S = 3.0


async def fetch_collection(
    provider: Provider, kind: str, entity_id: str, limit: int
) -> Optional[Union[Album, Playlist]]:
    """The collection with its first `limit` tracks; `total_tracks` still
    reports the full length."""
    if kind == "album":
        return await provider.get_album(entity_id, limit=limit)
    return await provider.get_playlist(entity_id, limit=limit)


@dataclass(frozen=True)
class CollectionRequest:
    provider: Provider
    kind: str  # "album" | "playlist"
    entity_id: str
    url: str
    chat_id: int
    user_id: int
    # the question message; its button turns into the progress label
    message_id: int


def request_from_message(
    message: Optional[Message], user_id: int, kind: str, registry: Registry
) -> Optional[CollectionRequest]:
    """Rebuild the request from the message a collection button sits on,
    whose text links to the collection. None when the message is too old
    for Telegram to hand over or doesn't carry a link we still support."""
    if (
        message is None
        or kind not in COLLECTION_KINDS
        or message.chat.type != "private"
        or message.chat.id != user_id
    ):
        return None
    for entity in getattr(message, "entities", None) or []:
        if entity.type != "text_link" or not entity.url:
            continue
        for parsed in parse_all(entity.url, registry):
            if parsed.kind != kind and not (
                parsed.provider == "soundcloud" and parsed.kind == "url"
            ):
                continue
            provider = registry.get(parsed.provider)
            if provider is not None and parsed.provider in COLLECTION_PROVIDERS:
                return CollectionRequest(
                    provider=provider,
                    kind=kind,
                    entity_id=parsed.entity_id,
                    url=parsed.url,
                    chat_id=message.chat.id,
                    user_id=user_id,
                    message_id=message.message_id,
                )
    return None


class CollectionRunner:
    def __init__(
        self,
        bot: Bot,
        job_runner: JobRunner,
        queue: DownloadQueue,
        max_tracks: int,
    ):
        self._bot = bot
        self._job_runner = job_runner
        self._queue = queue
        self._max_tracks = max(1, int(max_tracks))
        # user id -> (question message id, task). One collection per user
        # at a time: together with `max_tracks` that bounds how much one
        # user can have in the low-priority lane.
        self._running: dict[int, tuple[int, asyncio.Task]] = {}

    @property
    def max_tracks(self) -> int:
        return self._max_tracks

    def start(self, req: CollectionRequest) -> bool:
        """Begin downloading. False when this user already has a
        collection running; nothing is started then."""
        if req.user_id in self._running:
            return False
        task = asyncio.create_task(self._run(req))
        self._running[req.user_id] = (req.message_id, task)
        task.add_done_callback(lambda _t: self._running.pop(req.user_id, None))
        return True

    def is_running(self, user_id: int, message_id: int) -> bool:
        entry = self._running.get(user_id)
        return entry is not None and entry[0] == message_id

    async def close(self) -> None:
        tasks = [task for _mid, task in self._running.values()]
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    async def _run(self, req: CollectionRequest) -> None:
        # Between two tracks the queue can be empty for a moment; the hold
        # keeps the yt-dlp updater from taking that for a quiet bot.
        with self._queue.busy():
            sent = total = 0
            try:
                sent, total = await self._download(req)
            except asyncio.CancelledError:
                raise
            except DlmusError as e:
                logger.warning(
                    "collection failed [{}:{}] {}",
                    req.provider.name,
                    req.kind,
                    type(e).__name__,
                )
            except Exception:
                logger.error(
                    "collection crashed [{}:{}]",
                    req.provider.name,
                    req.kind,
                )
            await self._set_kb(req, collection_done_kb(sent, total))

    async def _download(self, req: CollectionRequest) -> tuple[int, int]:
        """Returns (tracks delivered, tracks requested)."""
        await self._set_kb(req, collection_progress_kb(req.kind))
        found = await fetch_collection(
            req.provider, req.kind, req.entity_id, self._max_tracks
        )
        tracks = list(found.tracks)[: self._max_tracks] if found else []
        if found is None:
            return 0, 0
        total = max(len(tracks), min(found.total_tracks or 0, self._max_tracks))
        if not tracks:
            return 0, total
        logger.info(
            "<cyan>[collection]</cyan> user={} {}:{} tracks={} (of {})",
            req.user_id,
            req.provider.name,
            req.kind,
            total,
            found.total_tracks or total,
        )
        await self._job_runner.send_log_attribution(
            req.user_id,
            note=f"{esc(found.title)} · {n_of(total, 'track')}",
        )
        # Providers can skip entries whose metadata is unavailable.
        done = total - len(tracks)
        await self._set_kb(req, collection_progress_kb(req.kind, done, total))

        loop = asyncio.get_running_loop()
        pending = iter(tracks)
        sent = 0
        last_edit = loop.time()
        dm_closed = False

        async def feed() -> None:
            nonlocal sent, done, last_edit, dm_closed
            for track in pending:
                if dm_closed:
                    return
                target = DeliveryTarget(
                    chat_id=req.chat_id,
                    user_id=req.user_id,
                    collection_item=True,
                    request_source="dm_collection",
                )
                outcome = await self._job_runner.deliver(
                    self._queue, req.provider, track, target
                )
                done += 1
                sent += outcome == "delivered"
                dm_closed = dm_closed or outcome == "dm_blocked"
                now = loop.time()
                if done < total and now - last_edit >= PROGRESS_EDIT_INTERVAL_S:
                    last_edit = now
                    await self._set_kb(
                        req, collection_progress_kb(req.kind, done, total)
                    )

        # Tracks start in collection order, as many at once as the queue
        # has workers; the rest stay here, so the queue never holds a
        # whole playlist.
        async with asyncio.TaskGroup() as feeders:
            for _ in range(min(self._queue.concurrency, len(tracks))):
                feeders.create_task(feed())
        return sent, total

    async def _set_kb(
        self, req: CollectionRequest, kb: InlineKeyboardMarkup
    ) -> None:
        # Cosmetic: the message may be deleted or unchanged, the chat
        # throttled or the bot blocked. None of that may stop the run.
        with contextlib.suppress(TelegramAPIError):
            await self._bot.edit_message_reply_markup(
                chat_id=req.chat_id,
                message_id=req.message_id,
                reply_markup=kb,
            )
