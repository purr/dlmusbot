"""DM link handler.

Posts the FULL placeholder (purr-style):
    text   = format_track_caption(track, bot_username)
    buttons= [Source · Artist] [⏳ Downloading...]

Then the job runner sends the audio with the same caption + final buttons
[Source · Artist] and deletes the placeholder.

An album or playlist link gets a yes / no question instead; the answer is
handled in handlers/callbacks.py and the download in bot/collection.py.
"""

from __future__ import annotations

from aiogram import F, Router
from aiogram.enums import ChatType
from aiogram.types import InlineKeyboardButton, InlineKeyboardMarkup, Message
from core.exceptions import (
    DlmusError,
    ProviderError,
    TrackNotFoundError,
    UnsupportedURLError,
)
from core.logging_setup import logger
from core.models import Track
from core.url_parser import ParsedURL, looks_like_url, parse_all, resolve_url_kind
from providers.registry import Registry

from ..collection import COLLECTION_PROVIDERS, CollectionRunner, fetch_collection
from ..dm_probe import DMProbe
from ..jobs import DeliveryTarget, JobRunner
from ..status import (
    collection_confirm_kb,
    failed_kb,
    failed_status_button,
    final_failed_kb,
    placeholder_kb,
)
from ..ui import PREPARING_TEXT, format_collection_text, format_url_caption

# Pretty labels for the album/playlist DM-rejection notice.
_KIND_LABEL = {
    "album": ("💿", "albums"),
    "playlist": ("📚", "playlists"),
}


def _failure_kb(parsed: ParsedURL) -> InlineKeyboardMarkup:
    """Failure indicator, with a retry button only when `entity_id` is an
    actual track id `get_track` can use. A `kind="url"` failure means
    entity_id is still the raw pasted URL — wiring that into a retry
    callback would crash the download on tap instead of just failing."""
    if parsed.kind == "track":
        return failed_kb(parsed.provider, parsed.entity_id)
    return InlineKeyboardMarkup(inline_keyboard=[[failed_status_button()]])


async def _reject_collection(
    message: Message,
    parsed: ParsedURL,
    kind_label: str = "album",
) -> None:
    """For providers outside `COLLECTION_PROVIDERS`, whose albums /
    playlists can't be downloaded whole. Politely refuse with a
    button that fills the user's chatbox with the same URL via inline
    mode (`switch_inline_query_current_chat`), so they pick individual
    tracks from the inline result list."""
    emoji, plural = _KIND_LABEL.get(kind_label, ("📁", "collections"))
    await message.reply(
        f"{emoji} <b>{plural.capitalize()} aren't supported in DM.</b>\n"
        f"Tap below to open the {kind_label} inline and pick the tracks "
        f"you want.",
        reply_markup=InlineKeyboardMarkup(
            inline_keyboard=[
                [
                    InlineKeyboardButton(
                        text=f"🔍 Open {kind_label} inline",
                        switch_inline_query_current_chat=parsed.url,
                    ),
                ]
            ]
        ),
        disable_notification=True,
        disable_web_page_preview=True,
    )


async def _offer_collection(
    message: Message,
    kind: str,
    title: str,
    url: str,
    total: int,
    limit: int,
) -> None:
    """Ask before downloading a whole album / playlist: one message with
    yes / no buttons and the inline picker as the third way out. Nothing
    is queued until the user taps yes."""
    if total <= 0:
        raise TrackNotFoundError(f"{kind} has no tracks: {url}")
    await message.reply(
        format_collection_text(kind, title, url, total, limit),
        reply_markup=collection_confirm_kb(kind, url),
        disable_notification=True,
        disable_web_page_preview=True,
    )


async def _reject_artist(message: Message, parsed: ParsedURL) -> None:
    """Artist pages have no single track to download — mirror the
    album/playlist bounce: a switch-inline button seeded with the artist
    URL itself. Inline mode expands artist URLs into the artist's track
    list, so no name resolution is needed."""
    await message.reply(
        "👤 <b>Artist links aren't supported in DM.</b>\n"
        "Tap below to open the artist inline and pick the tracks "
        "you want.",
        reply_markup=InlineKeyboardMarkup(
            inline_keyboard=[
                [
                    InlineKeyboardButton(
                        text="🔍 Open artist inline",
                        switch_inline_query_current_chat=parsed.url,
                    )
                ]
            ]
        ),
        disable_notification=True,
        disable_web_page_preview=True,
    )


def _unsupported_url_text(registry: Registry) -> str:
    """Reply for a link no provider claims. Names the services actually
    registered rather than a hardcoded list, so it can't drift."""
    services = ", ".join(p.label for p in registry.all())
    return (
        "🤷 <b>I can't do anything with that link.</b>\n"
        f"Send a track, album, playlist or artist link from {services}."
    )


router = Router(name="dm")


async def _post_placeholder(
    message: Message,
    track: Track,
    job_runner: JobRunner,
    *,
    original_spotify_url: str | None = None,
) -> int:
    """Send the placeholder reply: full caption + Source/Artist/Downloading
    buttons. Returns the message_id we'll later delete."""
    sent = await message.reply(
        job_runner.caption(track, original_spotify_url=original_spotify_url),
        reply_markup=placeholder_kb(track),
        disable_notification=True,
        disable_web_page_preview=True,
    )
    return sent.message_id


async def _enqueue_track(
    provider,
    track: Track,
    message: Message,
    job_runner: JobRunner,
    queue,
    *,
    original_spotify_url: str | None = None,
    request_query: str | None = None,
) -> None:
    status_id = await _post_placeholder(
        message,
        track,
        job_runner,
        original_spotify_url=original_spotify_url,
    )
    target = DeliveryTarget(
        chat_id=message.chat.id,
        user_id=message.from_user.id,
        reply_to_message_id=message.message_id,
        status_message_id=status_id,
        original_spotify_url=original_spotify_url,
        request_query=request_query,
        request_source="dm_link",
    )
    job_runner.enqueue(queue, provider, track, target)


async def _enqueue_url(
    parsed: ParsedURL,
    message: Message,
    registry: Registry,
    job_runner: JobRunner,
    queue,
    collections: CollectionRunner,
) -> None:
    logger.info(
        "url received: provider={} kind={} from user={}",
        parsed.provider,
        parsed.kind,
        message.from_user.id if message.from_user else "?",
    )
    provider = registry.get(parsed.provider)
    if provider is None:
        raise UnsupportedURLError(f"no provider for {parsed.provider}")

    # Resolve shortlinks up front so every kind check below sees the real,
    # final kind — one dispatch, not two copies that can drift apart.
    if parsed.kind == "url":
        new_parsed = await resolve_url_kind(parsed, registry)
        if new_parsed is None:
            raise UnsupportedURLError(
                f"could not resolve {parsed.provider} shortlink: {parsed.entity_id}"
            )
        parsed = new_parsed

    # A pasted album / playlist is never queued on sight: the user is
    # asked first, and providers that can't deliver a whole collection
    # bounce to inline via `switch_inline_query_current_chat`.
    if parsed.kind in ("album", "playlist"):
        if parsed.provider not in COLLECTION_PROVIDERS:
            await _reject_collection(message, parsed, kind_label=parsed.kind)
            return
        # One track is enough to learn the title and the full length.
        found = await fetch_collection(
            provider, parsed.kind, parsed.entity_id, limit=1
        )
        if found is None:
            raise TrackNotFoundError(f"{parsed.kind} not found: {parsed.url}")
        await _offer_collection(
            message,
            parsed.kind,
            found.title,
            parsed.url,
            found.total_tracks or len(found.tracks),
            collections.max_tracks,
        )
        return

    if parsed.kind == "artist":
        await _reject_artist(message, parsed)
        return

    if parsed.kind == "track":
        track = await provider.get_track(parsed.entity_id)
        logger.info(
            "track resolved: [{}:{}] {} ({})",
            parsed.provider,
            parsed.entity_id,
            track.display_title,
            track.duration_str,
        )
        await _enqueue_track(
            provider,
            track,
            message,
            job_runner,
            queue,
            request_query=parsed.url,
        )
        return

    if parsed.kind == "url" and parsed.provider == "soundcloud":
        from providers.soundcloud.provider import (  # noqa: SLF001
            SoundCloudProvider,
            _track_from_json,
        )

        if not isinstance(provider, SoundCloudProvider):
            raise UnsupportedURLError("expected SoundCloudProvider")
        kind, data = await provider.resolve_kind(parsed.entity_id)
        if kind == "track":
            t = _track_from_json(data)
            if t is None:
                raise TrackNotFoundError("could not parse SoundCloud track")
            if (t.extra or {}).get("is_goplus"):
                await message.reply(
                    job_runner.caption(t),
                    reply_markup=final_failed_kb("goplus"),
                    disable_web_page_preview=True,
                )
                return
            await _enqueue_track(
                provider,
                t,
                message,
                job_runner,
                queue,
                request_query=parsed.url,
            )
            return
        if kind == "playlist":
            # SoundCloud lumps both albums and playlists under
            # kind="playlist"; only the `is_album` flag distinguishes
            # them. The resolve already carries title and track list.
            await _offer_collection(
                message,
                "album" if data.get("is_album") else "playlist",
                data.get("title") or "<unknown>",
                # query-free, so the button handlers parse it back
                provider.canonical_url(parsed.kind, parsed.entity_id),
                len(data.get("tracks") or []),
                collections.max_tracks,
            )
            return
        if kind == "user":
            # Artist profile — same bounce as the generic artist branch.
            await _reject_artist(message, parsed)
            return
        raise UnsupportedURLError(f"unknown SoundCloud entity kind: {kind}")

    raise UnsupportedURLError(f"don't know how to handle {parsed.kind}")


@router.message(F.chat.type == ChatType.PRIVATE, F.text)
async def on_dm_text(
    message: Message,
    registry: Registry,
    job_runner: JobRunner,
    queue,
    collections: CollectionRunner,
    dm_probe: DMProbe,
    bot_username: str,
) -> None:
    dm_probe.mark_open(message.from_user.id)

    text = message.text or ""
    urls = parse_all(text, registry)
    if not urls:
        # A link we don't claim (a podcast episode, a YouTube channel, some
        # other service) used to be met with silence, which reads as a dead
        # bot. Answer it — but only when the message is *just* a link, so
        # chat that happens to contain one stays unanswered.
        if looks_like_url(text):
            logger.info(
                "<cyan>[dm]</cyan> user={} unsupported url",
                message.from_user.id,
            )
            try:
                await message.reply(
                    _unsupported_url_text(registry),
                    disable_notification=True,
                    disable_web_page_preview=True,
                )
            except Exception as e:
                logger.error(
                    "dm unsupported-url reply failed ({}): {}", type(e).__name__, e
                )
        return
    logger.info(
        "<cyan>[dm]</cyan> user={} urls={}",
        message.from_user.id,
        len(urls),
    )

    # Instant ack only when we'll actually queue more than one track —
    # single-track URLs get the rich placeholder, album/playlist URLs get
    # their yes / no question (sending PREPARING_TEXT in those cases
    # would just be a duplicate confirmation message).
    track_urls = sum(1 for u in urls if u.kind == "track")
    if track_urls > 1:
        try:
            await message.reply(PREPARING_TEXT, disable_notification=True)
        except Exception as e:
            logger.error("PREPARING_TEXT reply failed ({}): {}", type(e).__name__, e)

    for parsed in urls:
        try:
            await _enqueue_url(
                parsed, message, registry, job_runner, queue, collections
            )
        except ProviderError as e:
            logger.error(
                "dm enqueue failed [{}] (ProviderError reason={})",
                parsed.provider,
                getattr(e, "reason", None),
            )
            try:
                await message.reply(
                    format_url_caption(parsed.url, bot_username, parsed.provider),
                    reply_markup=final_failed_kb(e.reason)
                    if e.reason
                    else _failure_kb(parsed),
                    disable_web_page_preview=True,
                )
            except Exception as re:
                logger.error(
                    "dm failure-reply send failed [{}] ({})",
                    parsed.provider,
                    type(re).__name__,
                )
        except DlmusError as e:
            logger.error(
                "dm enqueue failed [{}] ({})", parsed.provider, type(e).__name__
            )
            try:
                await message.reply(
                    format_url_caption(parsed.url, bot_username, parsed.provider),
                    reply_markup=_failure_kb(parsed),
                    disable_web_page_preview=True,
                )
            except Exception as re:
                logger.error(
                    "dm failure-reply send failed [{}] ({})",
                    parsed.provider,
                    type(re).__name__,
                )
        except Exception:
            logger.error("dm enqueue crashed [{}]", parsed.provider)
            try:
                await message.reply(
                    format_url_caption(parsed.url, bot_username, parsed.provider),
                    reply_markup=_failure_kb(parsed),
                    disable_web_page_preview=True,
                )
            except Exception as re:
                logger.error(
                    "dm crash-reply send failed [{}] ({})",
                    parsed.provider,
                    type(re).__name__,
                )
