"""Callback queries.

download:<provider>:<track_id>     start / retry a download (purr-style)
status:<stage>                     status-button click → alert popup
                                   describing what the bot is doing
                                   (downloading / decrypting / converting
                                   / tagging / uploading / failed /
                                   final_failed). See `STATUS_ALERTS` in
                                   bot/status.py for the message text.
download_status                    legacy no-op label (kept for any old
                                   inline messages still in transit).
permission_info                    no-op alert (Permission Required)
coll:yes:<kind>                    answer to "download the whole album /
coll:no                            playlist?", see bot/collection.py
coll:status:<kind>                 progress button of a running one
"""

from __future__ import annotations

import asyncio
import contextlib
from typing import Optional

from aiogram import Router
from aiogram.exceptions import TelegramBadRequest
from aiogram.types import CallbackQuery

from core.cache import FileIdCache
from core.exceptions import DlmusError, ProviderError
from core.logging_setup import logger
from providers.registry import Registry

from ..collection import CollectionRunner, request_from_message
from ..dm_probe import DMProbe
from ..jobs import DeliveryTarget, JobRunner
from ..status import (
    collection_confirm_kb,
    failed_kb,
    final_failed_kb,
    lookup_status_alert,
    permission_required_kb,
)

router = Router(name="callbacks")


@router.callback_query(lambda q: q.data == "download_status")
async def on_status_label(cb: CallbackQuery) -> None:
    # Legacy no-op (kept for old inline messages still in flight before
    # the status:<stage> rollout).
    with contextlib.suppress(TelegramBadRequest):
        await cb.answer()


@router.callback_query(lambda q: q.data and q.data.startswith("status:"))
async def on_status_alert(cb: CallbackQuery) -> None:
    """Status button tap → show a popup explaining what's happening at
    that stage. Callback data shape: `status:<stage>[:reason]`. Reason is
    optional — `lookup_status_alert` falls back from the full key down
    to the bare stage name, so generic stages need no per-reason entry.
    If the callback_query is too old (Telegram only accepts answers
    within a few seconds) we suppress the resulting BadRequest."""
    raw = cb.data or ""
    key = raw.split(":", 1)[1] if ":" in raw else ""
    msg = lookup_status_alert(key)
    with contextlib.suppress(TelegramBadRequest):
        await cb.answer(msg, show_alert=True)


@router.callback_query(lambda q: q.data == "permission_info")
async def on_permission_info(cb: CallbackQuery) -> None:
    with contextlib.suppress(TelegramBadRequest):
        await cb.answer(
            "I can't message you until you start a chat with me. "
            "Tap the button below.",
            show_alert=True,
        )


@router.callback_query(lambda q: q.data and q.data.startswith("coll:"))
async def on_collection(
    cb: CallbackQuery,
    registry: Registry,
    collections: CollectionRunner,
) -> None:
    """Buttons under the "download the whole album / playlist?" message."""
    _prefix, action, *rest = (cb.data or "").split(":")
    msg = cb.message
    alert: Optional[str] = None
    toast: Optional[str] = None

    if msg is None or msg.chat.type != "private" or msg.chat.id != cb.from_user.id:
        alert = "This button no longer works. Send the link again."
    elif action == "no":
        with contextlib.suppress(TelegramBadRequest):
            await cb.bot.delete_message(msg.chat.id, msg.message_id)
    else:
        req = request_from_message(
            msg, cb.from_user.id, rest[0] if rest else "", registry
        )
        if req is None:
            alert = "This button no longer works. Send the link again."
        elif action == "yes":
            if collections.start(req):
                toast = "Download started! The tracks will appear one by one."
            else:
                alert = (
                    "You already have an album or playlist downloading. "
                    "Wait for it to finish, then tap Yes again."
                )
        elif collections.is_running(req.user_id, req.message_id):
            alert = (
                "Sending the tracks one by one. Single tracks you request "
                "meanwhile go first."
            )
        else:
            # A progress button nobody is updating: the run ended with a
            # restart. The message still links to the collection, so the
            # question goes back up instead of leaving a dead label.
            with contextlib.suppress(TelegramBadRequest):
                await cb.bot.edit_message_reply_markup(
                    chat_id=req.chat_id,
                    message_id=req.message_id,
                    reply_markup=collection_confirm_kb(req.kind, req.url),
                )
            alert = "This download was interrupted. Tap Yes to start it again."

    with contextlib.suppress(TelegramBadRequest):
        await cb.answer(alert or toast, show_alert=alert is not None)


@router.callback_query(lambda q: q.data and q.data.startswith("download:"))
async def on_download(
    cb: CallbackQuery,
    registry: Registry,
    cache: FileIdCache,
    job_runner: JobRunner,
    queue,
    dm_probe: DMProbe,
    bot_username: str,
) -> None:
    parts = (cb.data or "").split(":", 2)
    if len(parts) != 3:
        await cb.answer("Bad callback")
        return

    _verb, provider_name, track_id = parts
    provider = registry.get(provider_name)
    if provider is None:
        await cb.answer(f"Unknown provider: {provider_name}", show_alert=True)
        return

    target = _target_for(cb)
    if not target.inline_message_id and job_runner.is_pending(
        provider_name, track_id, cb.from_user.id
    ):
        await cb.answer("This track is already queued or downloading.")
        return

    if target.inline_message_id and not await dm_probe.can_dm(cb.bot, cb.from_user.id):
        with contextlib.suppress(TelegramBadRequest):
            await cb.bot.edit_message_reply_markup(
                inline_message_id=target.inline_message_id,
                reply_markup=permission_required_kb(bot_username, provider_name, track_id),
            )
        await cb.answer("Open the DM with the bot first.")
        return

    try:
        track = await provider.get_track(track_id)
    except ProviderError as e:
        logger.warning("callback track fetch failed [{}:{}]: {}", provider_name, track_id, e)
        if target.inline_message_id:
            with contextlib.suppress(TelegramBadRequest):
                await cb.bot.edit_message_reply_markup(
                    inline_message_id=target.inline_message_id,
                    reply_markup=final_failed_kb(e.reason) if e.reason else failed_kb(provider_name, track_id),
                )
        await cb.answer("Couldn't fetch that one. Try again?")
        return
    except DlmusError as e:
        logger.warning("callback track fetch failed [{}:{}]: {}", provider_name, track_id, e)
        if target.inline_message_id:
            with contextlib.suppress(TelegramBadRequest):
                await cb.bot.edit_message_reply_markup(
                    inline_message_id=target.inline_message_id,
                    reply_markup=failed_kb(provider_name, track_id),
                )
        await cb.answer("Couldn't fetch that one. Try again?")
        return
    except Exception:
        # get_track can raise plain exceptions the providers don't wrap
        # (e.g. a malformed track_id from a stale/unresolved callback).
        # Never let one bad callback take the whole bot down — and never
        # re-embed the same track_id in another retry button, since
        # whatever made it unparsable will make the retry fail identically.
        logger.exception(
            "callback track fetch crashed [{}:{}]", provider_name, track_id
        )
        if target.inline_message_id:
            with contextlib.suppress(TelegramBadRequest):
                await cb.bot.edit_message_reply_markup(
                    inline_message_id=target.inline_message_id,
                    reply_markup=final_failed_kb(),
                )
        with contextlib.suppress(TelegramBadRequest):
            await cb.answer("Couldn't fetch that one.", show_alert=True)
        return

    outcome_task = job_runner.enqueue(queue, provider, track, target)
    # Wait briefly for the dispatch outcome so the toast matches reality
    # (cached tracks deliver instantly; the per-user cap may reject).
    # Shielded: a timeout must not cancel the dispatch itself. On timeout
    # the request is still in flight — fall back to the generic text.
    try:
        outcome = await asyncio.wait_for(asyncio.shield(outcome_task), timeout=3.0)
    except Exception:
        outcome = None
    await cb.answer(
        {
            "cached": "🎧 Sent! Check the track above.",
            "pending": "This track is already queued or downloading.",
            "queue_full": "Queue limit reached — wait for your downloads to finish.",
            "dm_blocked": "Open the DM with the bot first.",
            "failed": "Couldn't send that one. Try again?",
        }.get(outcome, "Download started! The track will appear shortly.")
    )


def _target_for(cb: CallbackQuery) -> DeliveryTarget:
    if cb.inline_message_id:
        return DeliveryTarget(
            user_id=cb.from_user.id,
            inline_message_id=cb.inline_message_id,
            request_source="callback_inline",
        )
    msg = cb.message
    chat_id: Optional[int] = msg.chat.id if msg else cb.from_user.id
    return DeliveryTarget(
        chat_id=chat_id,
        user_id=cb.from_user.id,
        reply_to_message_id=msg.message_id if msg else None,
        request_source="callback_chat",
        request_query=((msg.text or msg.caption or "").strip()[:220] if msg else None),
    )
