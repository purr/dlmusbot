"""Keep yt-dlp current and restart onto a new release.

YouTube changes break older yt-dlp releases every few weeks, and the fix
ships as a new release. On 2026-12-08 yt-dlp 2026.06.09 failed every video
with "The page needs to be reloaded" while 2026.12.6 played them. So the bot
asks PyPI every hour. When a newer release is out it waits for a quiet
moment, stops polling, lets running downloads finish, pip-installs the
release into its own interpreter and restarts to load it (main.py).

pip runs only once the bot has stopped taking work: replacing yt-dlp's
files under a process that still has the old release loaded would mix two
versions for anything yt-dlp imports lazily.
"""

from __future__ import annotations

import asyncio
import importlib
import importlib.metadata
import importlib.util
import logging
import re
import sys
import sysconfig
from pathlib import Path
from typing import Awaitable, Callable, Optional

import aiohttp
import yt_dlp.version

from core.queue import DownloadQueue

from .ops_alert import OpsAlerts

log = logging.getLogger(__name__)

PYPI_URL = "https://pypi.org/pypi/yt-dlp/json"
# The [default] extra pulls yt-dlp-ejs, the challenge solver scripts that
# YouTube playback needs since yt-dlp moved to external JS runtimes.
REQUIREMENT = "yt-dlp[default]"
FIRST_CHECK_DELAY_S = 60
CHECK_INTERVAL_S = 3600
QUIET_WAIT_MAX_S = 15 * 60
DRAIN_WAIT_MAX_S = 5 * 60
IDLE_POLL_S = 5
PIP_TIMEOUT_S = 600
_HTTP_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/142.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json",
}


def version_key(version: str) -> tuple[int, ...]:
    """Installed '2026.12.06' and PyPI's '2026.12.6' compare equal; a
    nightly's extra build number sorts above that day's stable release."""
    return tuple(int(part) for part in re.findall(r"\d+", version))


def _has_ejs() -> bool:
    return importlib.util.find_spec("yt_dlp_ejs") is not None


def pip_command() -> list[str]:
    cmd = [
        sys.executable, "-m", "pip", "install", "--upgrade", "--quiet",
        "--disable-pip-version-check", "--no-input", REQUIREMENT,
    ]
    in_venv = sys.prefix != sys.base_prefix
    managed = Path(sysconfig.get_path("stdlib")) / "EXTERNALLY-MANAGED"
    # Debian/Ubuntu mark the system interpreter as externally managed
    # (PEP 668) and pip refuses it without this flag. The bot's own
    # dependencies were pip-installed there the same way.
    if not in_venv and managed.exists():
        cmd.append("--break-system-packages")
    return cmd


class YtDlpUpdater:
    def __init__(
        self,
        *,
        queue: DownloadQueue,
        alerts: OpsAlerts,
        stop_polling: Callable[[], Awaitable[None]],
    ):
        self._queue = queue
        self._alerts = alerts
        self._stop_polling = stop_polling
        # Set right before polling is stopped for an update. bot.app then
        # calls install() and main.py restarts the process.
        self.update_due: Optional[str] = None

    async def run(self) -> None:
        await asyncio.sleep(FIRST_CHECK_DELAY_S)
        while True:
            try:
                target = await self._due_version()
            except Exception:
                # A bug here must not end the hourly checks; logged in full.
                log.exception("[yt-dlp] update check crashed")
                target = None
            if target is not None:
                log.info("[yt-dlp] update to %s due, waiting for a quiet moment", target)
                await self._wait_idle(QUIET_WAIT_MAX_S)
                self.update_due = target
                await self._stop_polling()
                return
            await asyncio.sleep(CHECK_INTERVAL_S)

    async def _due_version(self) -> Optional[str]:
        try:
            latest = await self._latest_release()
        except (aiohttp.ClientError, asyncio.TimeoutError, KeyError, ValueError) as e:
            log.warning("[yt-dlp] PyPI version check failed, next try in 1h: %s", e)
            return None
        installed = importlib.metadata.version("yt-dlp")
        if version_key(installed) < version_key(latest) or not _has_ejs():
            return latest
        # Already upgraded on disk (by hand or an earlier run) but not loaded.
        if version_key(installed) > version_key(yt_dlp.version.__version__):
            return installed
        return None

    async def _latest_release(self) -> str:
        timeout = aiohttp.ClientTimeout(total=30)
        async with aiohttp.ClientSession(headers=_HTTP_HEADERS, timeout=timeout) as s:
            async with s.get(PYPI_URL) as resp:
                resp.raise_for_status()
                data = await resp.json()
        return str(data["info"]["version"])

    async def _wait_idle(self, max_s: int) -> None:
        waited = 0
        while not self._queue.idle and waited < max_s:
            await asyncio.sleep(IDLE_POLL_S)
            waited += IDLE_POLL_S
        if not self._queue.idle:
            log.warning("[yt-dlp] downloads still running after %ds, going on", max_s)

    async def install(self) -> None:
        """Run after polling stopped, while the bot session is still open
        for alerts. The process restarts afterwards either way: polling is
        already stopped, and a failed install leaves the old release."""
        await self._wait_idle(DRAIN_WAIT_MAX_S)
        loaded = yt_dlp.version.__version__
        log.info("[yt-dlp] running: %s", " ".join(pip_command()))
        proc = await asyncio.create_subprocess_exec(
            *pip_command(),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
        )
        try:
            out, _ = await asyncio.wait_for(proc.communicate(), PIP_TIMEOUT_S)
            code = proc.returncode
        except asyncio.TimeoutError:
            proc.kill()
            await proc.wait()
            out, code = f"pip hung for {PIP_TIMEOUT_S}s and was killed".encode(), None
        if code != 0:
            tail = out.decode("utf-8", "replace").strip()[-600:]
            log.error("[yt-dlp] pip install failed (exit %s): %s", code, tail)
            await self._alerts.send(
                "ytdlp_update_failed",
                f"yt-dlp auto-update to {self.update_due} failed (pip exit {code}), "
                f"still on {loaded}. YouTube downloads may stay broken until it "
                f"is installed by hand.\n{tail}",
            )
            return
        importlib.invalidate_caches()
        installed = importlib.metadata.version("yt-dlp")
        await self._alerts.send(
            "ytdlp_update",
            f"yt-dlp {loaded} -> {installed} installed, restarting the bot to load it.",
        )
