"""Background download queue with N concurrent workers.

Jobs are opaque async callables — the bot layer enqueues `lambda: process(...)`
and awaits their completion via the returned `asyncio.Future`.

Fair scheduling: jobs are bucketed by submitter key (`submit(job, key=user)`)
and workers pull round-robin across buckets — one user pasting 100 tracks no
longer delays another user's single request by the whole backlog. Jobs sharing
a key (and all keyless jobs) stay FIFO among themselves; with a single bucket
the queue degenerates to plain FIFO, matching the old behaviour.

Two priorities: `submit(job, low=True)` puts a job in a second set of buckets
that is only served while no normal job waits. Low jobs also never hold every
worker at once (one stays free when the pool has more than one), so a bulk
download cannot make a single request wait for a whole track to finish.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from collections import OrderedDict, deque
from typing import Awaitable, Callable, Generic, Iterator, Optional, TypeVar

T = TypeVar("T")
log = logging.getLogger(__name__)

_Item = tuple[Callable[[], Awaitable[T]], asyncio.Future[T]]
_Buckets = OrderedDict[object, deque[_Item[T]]]


class DownloadQueue(Generic[T]):
    def __init__(self, concurrency: int = 1):
        if concurrency < 1:
            raise ValueError("concurrency must be >= 1")
        self._concurrency = concurrency
        # key -> FIFO of (job, fut). Key order IS the round-robin rotation
        # order: workers pop from the first bucket, then move it to the
        # back. Emptied buckets are dropped so rotation only visits keys
        # with work.
        self._buckets: _Buckets[T] = OrderedDict()
        # Same shape for low-priority jobs; served only when `_buckets`
        # is empty and fewer than `_low_slots` low jobs are running.
        self._low_buckets: _Buckets[T] = OrderedDict()
        self._low_slots = max(1, concurrency - 1)
        self._low_active = 0
        # Fires whenever the pending set changes (job submitted or pulled)
        # or a low slot frees up. Idle workers wait on it, and position
        # trackers refresh exactly on change instead of polling.
        self._change: asyncio.Event = asyncio.Event()
        self._workers: list[asyncio.Task] = []
        self._running = False
        self._active = 0
        self._holds = 0

    async def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._workers = [
            asyncio.create_task(self._worker(i), name=f"dlworker-{i}")
            for i in range(self._concurrency)
        ]

    async def stop(self) -> None:
        if not self._running:
            return
        self._running = False
        for w in self._workers:
            w.cancel()
        await asyncio.gather(*self._workers, return_exceptions=True)
        self._workers = []

    def submit(
        self,
        job: Callable[[], Awaitable[T]],
        key: object = None,
        *,
        low: bool = False,
    ) -> asyncio.Future[T]:
        """Queue `job` under `key` (e.g. the requesting user id). Jobs with
        the same key run FIFO relative to each other; different keys are
        drained round-robin. `low=True` jobs wait behind every normal one."""
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[T] = loop.create_future()
        buckets = self._low_buckets if low else self._buckets
        bucket = buckets.get(key)
        if bucket is None:
            bucket = deque()
            buckets[key] = bucket
        bucket.append((job, fut))
        self._signal_change()
        return fut

    def promote(self, future: asyncio.Future[T], key: object) -> None:
        """A single request now needs the same pending collection download."""
        for owner, bucket in self._low_buckets.items():
            for item in bucket:
                if item[1] is future:
                    bucket.remove(item)
                    if not bucket:
                        del self._low_buckets[owner]
                    self._buckets.setdefault(key, deque()).append(item)
                    self._signal_change()
                    return

    @staticmethod
    def _pop_from(buckets: _Buckets[T]) -> Optional[_Item[T]]:
        """Take the next job round-robin: head of the first bucket, which
        then rotates to the back (or is dropped when emptied)."""
        while buckets:
            key = next(iter(buckets))
            bucket = buckets[key]
            if not bucket:
                del buckets[key]
                continue
            item = bucket.popleft()
            if bucket:
                buckets.move_to_end(key)
            else:
                del buckets[key]
            return item
        return None

    def _pop_next(self) -> Optional[tuple[_Item[T], bool]]:
        """Next runnable job and whether it is a low-priority one. None
        when nothing waits, or only low jobs wait and their slots are
        taken."""
        item = self._pop_from(self._buckets)
        if item is not None:
            return item, False
        if self._low_active < self._low_slots:
            item = self._pop_from(self._low_buckets)
            if item is not None:
                return item, True
        return None

    def _signal_change(self) -> None:
        """Wake everything waiting on a queue change, then install a fresh
        event so the next waiter starts clean."""
        old, self._change = self._change, asyncio.Event()
        old.set()

    @property
    def change_event(self) -> asyncio.Event:
        """The current change-event. Snapshot this *before* reading queue
        state; awaiting it then catches any change that lands afterwards
        (the event is already set if a change raced in between)."""
        return self._change

    @property
    def concurrency(self) -> int:
        """Number of worker slots — the most jobs that can run at once."""
        return self._concurrency

    @property
    def pending(self) -> int:
        """Number of jobs still waiting for a worker (not yet running).

        A job cancelled while mid-queue keeps its slot until a worker
        drains up to it, so this can briefly over-count by the number of
        such cancelled jobs. Fine for the cosmetic position label."""
        return sum(
            len(b)
            for buckets in (self._buckets, self._low_buckets)
            for b in buckets.values()
        )

    @property
    def idle(self) -> bool:
        """True when no job is running or waiting for a worker, and no
        caller holds the queue busy."""
        return self._active == 0 and self.pending == 0 and self._holds == 0

    @contextlib.contextmanager
    def busy(self) -> Iterator[None]:
        """Keep `idle` False for work that feeds the queue job by job and
        would otherwise look finished between two of them."""
        self._holds += 1
        try:
            yield
        finally:
            self._holds -= 1

    def _pending_in_order(self) -> list[asyncio.Future[T]]:
        """Futures in projected dequeue order under round-robin draining:
        depth 0 of every bucket in rotation order, then depth 1, and so
        on; all normal jobs before any low one. Exact for the cosmetic
        position label as long as no new submits land in between (a
        submit fires the change event and the tracker recomputes)."""
        out: list[asyncio.Future[T]] = []
        for group in (self._buckets, self._low_buckets):
            buckets = list(group.values())
            depth = 0
            found = True
            while found:
                found = False
                for b in buckets:
                    if depth < len(b):
                        out.append(b[depth][1])
                        found = True
                depth += 1
        return out

    def position(self, fut: asyncio.Future[T]) -> int:
        """0-based index of `fut` in the projected dequeue order among the
        jobs still waiting for a worker. Returns -1 once the job has been
        picked up (or if it was never queued here)."""
        try:
            return self._pending_in_order().index(fut)
        except ValueError:
            return -1

    async def _worker(self, idx: int) -> None:
        while self._running:
            # Snapshot before looking: nothing can be submitted between
            # the failed pop and the wait, both run without yielding.
            changed = self._change
            got = self._pop_next()
            if got is None:
                try:
                    await changed.wait()
                except asyncio.CancelledError:
                    return
                continue
            (job, fut), low = got
            self._signal_change()
            if fut.cancelled():
                continue
            self._active += 1
            if low:
                self._low_active += 1
            try:
                result = await job()
                if not fut.done():
                    fut.set_result(result)
            except asyncio.CancelledError:
                if not fut.done():
                    fut.cancel()
                raise
            except Exception as e:
                log.exception("download worker %d job failed", idx)
                if not fut.done():
                    fut.set_exception(e)
            finally:
                self._active -= 1
                if low:
                    self._low_active -= 1
                    # a worker that passed on low jobs may take one now
                    self._signal_change()
