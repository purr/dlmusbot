"""Local configuration template. Copy to `config.py` and fill in real values.

`config.py` is git-ignored so secrets never leave the machine.
No environment variables are used — everything lives here.
"""

# --- Telegram ---------------------------------------------------------------

# BotFather token. Required.
BOT_TOKEN: str = "123456:REPLACE_ME"

# Optional channel where each successful delivery is forwarded for logging.
# The bot also posts a "Requested by ..." attribution line as a reply.
# Supports numeric IDs ("-100...") or public usernames ("@channel_name").
# Empty = disabled.
FORWARD_LOG_CHANNEL_ID: str = ""


# --- Cloud backup (cache + stats -> Telegram channel) ----------------------

# Fully automatic. cache.json + bot_stats.json are continuously backed up to
# a private Telegram channel and MERGED back in on every startup, so the data
# survives a server switch or a wiped disk with zero manual steps. It turns
# itself on as soon as a usable channel exists (this one, or a dedicated one
# below) — no enable flag.
#
# Requirements for the channel:
#   - PRIVATE (never public — the backup contains user IDs).
#   - This bot is an ADMIN with "Post Messages" AND "Edit Messages" rights
#     (channels require "Edit Messages" to pin; the normal pin right does not
#     apply to channels). If the right is missing the backup quietly disables
#     itself and logs why — nothing breaks.
#   - Nothing else gets pinned there (the bot finds its backup via the pin).
#
# Only cache.json + stats are ever uploaded — never tokens/cookies/sp_dc.
# Empty -> reuse FORWARD_LOG_CHANNEL_ID. Both empty -> backup off.
BACKUP_CHANNEL_ID: str = ""
BACKUP_INTERVAL_MINUTES: int = 10
# How many recent backups to retain in the channel (older ones are pruned
# only after a new one is safely uploaded + pinned). A backup is uploaded in
# parts of at most 18 MiB (Telegram bots can download 20 MB per file) plus
# one pinned index message that lists them.
BACKUP_KEEP: int = 3
BACKUP_STATE_FILE: str = "data/backup_state.json"


# --- Spotify ---------------------------------------------------------------

# `sp_dc` cookie value from open.spotify.com. Required for any Spotify use
# (search + download). Get it from the browser dev tools after logging in.
SP_DC: str = ""


# --- SoundCloud ------------------------------------------------------------

# Public web client_id is auto-extracted from soundcloud.com on cold start
# and refreshed automatically on 401. No config required.


# --- YouTube Music ---------------------------------------------------------

# Optional cookie file path for age-gated content or your private uploads.
# Recommended location: "data/cookies.youtube.txt"
# Must be in Netscape format (first line "# Netscape HTTP Cookie File") -
# it is load-tested at startup, and an unreadable one is logged as an error
# and ignored rather than breaking every YouTube request.
# Empty = no cookies (public tracks work without them). If YouTube refuses
# the signed-in session ("The page needs to be reloaded"), that download is
# retried once without cookies.
YT_COOKIES_FILE: str = ""

# When YouTube answers "Sign in to confirm you're not a bot", mint a
# proof-of-origin token in a headless chromium and retry that download
# once. Only fires on that specific gate, never on a normal download.
# The browser installs itself in the background the first time it's
# needed (~115 MB, plus apt libraries on a root linux host) - nothing to
# install by hand. The token is bound to the video AND to this machine's
# IP, so it has to be minted here; it can't be generated elsewhere and
# copied over. False = never launch a browser.
YT_BROWSER_POTOKEN: bool = True

# YouTube breaks old yt-dlp releases every few weeks and the fix ships as a
# new release. True = check PyPI hourly; when a newer yt-dlp is out, wait
# until no download runs, pip-install it into this interpreter and restart
# the bot to load it. The log channel gets a note. False = update by hand.
YT_DLP_AUTO_UPDATE: bool = True


# --- Download / queue ------------------------------------------------------

# Concurrent downloads. 0 = automatic (one worker per CPU core). Set a
# positive number to override and pin the pool regardless of host.
DOWNLOAD_CONCURRENCY: int = 0

# Hard cap on output file size in MB. Telegram bot limit is 50 MB without
# Premium, 2000 MB with. Files above this are rejected with a friendly note.
MAX_FILE_MB: int = 50

# Most fresh downloads (no cached file_id yet) a single user may have in
# the download queue at once. Requests over the cap get a failure keyboard
# with a Try Again button. Cached tracks bypass the queue and never count.
MAX_USER_QUEUE: int = 10

# Most tracks one "download the whole album / playlist" takes (Spotify and
# SoundCloud links in DM, after a yes / no question). A longer one is cut to
# its first tracks and the question says so. These tracks run at low
# priority, outside MAX_USER_QUEUE, one collection per user at a time.
# A fresh Spotify track takes about 11 s, so 100 keep three of four workers
# busy for roughly 6 minutes.
MAX_COLLECTION_TRACKS: int = 100

# JSON cache mapping (provider, track_id, format) -> Telegram file_id. This
# is just metadata — no audio bytes are stored locally. Survives restarts so
# repeat downloads return instantly via Telegram's CDN.
CACHE_FILE: str = "data/cache.json"

# JSON file backing /stats — one event per successful delivery, pruned to
# the last 366 days so the rolling-year window stays accurate.
STATS_FILE: str = "data/bot_stats.json"

# Audio downloads use a per-job temporary directory created with
# tempfile.TemporaryDirectory. Files are deleted immediately after upload.
# Nothing persists on disk except the JSON cache above.


# --- Search / inline -------------------------------------------------------

# How many results to show in inline mode. Telegram caps at 50.
INLINE_RESULTS: int = 50

# How many results to ask each provider for before fuzzy-merging. Higher gives
# better quality at the cost of latency.
SEARCH_PER_PROVIDER: int = 25

# Providers searched by inline text queries. Order doesn't matter — results
# are merged then sorted by fuzzy match score.
INLINE_SEARCH_PROVIDERS: list[str] = ["spotify", "soundcloud"]

# Telegram inline result cache TTL in seconds.
INLINE_CACHE_SECONDS: int = 60 * 60
