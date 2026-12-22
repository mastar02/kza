"""RV394-A. One optional diagnostic on borrowed synthetic PCM, outside the service.

The caller owns consent, the one-way revocation event and the backing samples.
It must keep the buffer stable until native work returns, even after finish()
abandons a read. The injected synchronous decoder must cooperate with stop(),
retain no inputs and return only marks. No text, actions or RPCs in this lane.
"""

from collections.abc import Callable
from dataclasses import dataclass, field
import threading
from time import monotonic_ns

import numpy as np

_Codes = tuple[int, int, int, int]
_Decode = Callable[[np.ndarray, Callable[[], bool]], _Codes | None]


def _codes(value: object) -> _Codes | None:
    # Same value constraints as review_spanish.Pair.valid, for a single view.
    # Accept a Marks named tuple too. Never keep a reader-owned tuple subclass.
    if not isinstance(value, tuple) or tuple.__len__(value) != 4:
        return None
    codes = tuple.__getitem__(value, slice(None))
    if not all(type(x) is int for x in codes):
        return None
    address, caution, target, action = codes
    if (
        0 <= address <= 2
        and 0 <= caution <= 4
        and 0 <= target <= 3
        and 0 <= action <= 4
        and (address != 0 or codes == (0, 0, 0, 0))
        and (action == 0 or (address == 2 and caution == 0 and target != 0))
    ):
        return codes
    return None


@dataclass(slots=True, repr=False)
class _Attempt:
    # Neither a caller's ticket nor a native stop callback can retain the PCM.
    revoked: threading.Event
    deadline_ns: int
    ticket: object = field(default_factory=object)
    cancelled: threading.Event = field(default_factory=threading.Event)
    result: _Codes | None = None
    done: bool = False

    def invalid(self) -> bool:
        return monotonic_ns() >= self.deadline_ns or self.revoked.is_set()

    def stop(self) -> bool:
        return self.invalid() or self.cancelled.is_set()


class Probe:
    """One native worker. A busy lane declines immediately, without queuing."""

    def __init__(self, decode: _Decode):
        self._cv = threading.Condition()
        self._closed = False
        self._slot: _Attempt | None = None
        self._pending: np.ndarray | None = None
        self._thread = threading.Thread(
            target=self._serve, args=(decode,), name="rv394"
        )
        self._thread.start()

    def start(
        self, pcm: np.ndarray, revoked: threading.Event, deadline_ns: int
    ) -> object | None:
        """Offer one borrowed interval. The deadline is absolute monotonic time."""
        if (
            type(revoked) is not threading.Event
            or type(deadline_ns) is not int
            or revoked.is_set()
            or monotonic_ns() >= deadline_ns
            or type(pcm) is not np.ndarray
            or pcm.ndim != 1
            or pcm.dtype != np.float32
            or pcm.dtype.metadata is not None
            or not 5120 <= pcm.size <= 64000
        ):
            return None
        with self._cv:
            if self._closed:
                return None
            if self._slot is not None:
                if not self._slot.done or not self._slot.invalid():
                    return None
                self._discard(self._slot)

        # The actual RPC decoder owns a writable ndarray. A read-only buffer
        # export also prevents restoring write access on this view. No PCM copy.
        view = np.asarray(memoryview(pcm).toreadonly(), copy=False)
        if not (view.min() >= -1 and view.max() <= 1):  # Also rejects NaN and infinity.
            return None
        job = _Attempt(revoked, deadline_ns)
        with self._cv:
            if self._closed or self._slot is not None or job.invalid():
                return None
            self._slot = job
            self._pending = view
            self._cv.notify_all()
            return job.ticket

    def _discard(self, job: _Attempt) -> None:
        # Under _cv. Native work is not interruptible in general, so only its
        # owner can free the slot between handoff and completion.
        job.cancelled.set()
        job.result = None
        if self._pending is not None or job.done:
            self._pending = None
            self._slot = None

    def finish(self, ticket: object) -> _Codes | None:
        """Observe exactly once, abandoning any unfinished attempt without waiting."""
        with self._cv:
            job = self._slot
            if job is None or job.ticket is not ticket or job.cancelled.is_set():
                return None
            value = job.result
            self._discard(job)
            return None if job.invalid() else value

    def close(self) -> None:
        """Cancel the current grant locally and reject further starts."""
        with self._cv:
            self._closed = True
            if self._slot is not None:
                self._discard(self._slot)
            self._cv.notify_all()

    def join(self) -> None:
        """Drain only outside the RPC, after close()."""
        self._thread.join()

    def _serve(self, decode: _Decode) -> None:
        while True:
            with self._cv:
                while self._pending is None and not self._closed:
                    self._cv.wait()
                if self._closed:
                    return
                job, view = self._slot, self._pending
                assert job is not None and view is not None
                self._pending = None
            value = None
            try:
                if not job.stop():
                    value = _codes(decode(view, job.stop))
            except BaseException:
                # No future, traceback or threading.excepthook diagnostics,
                # including cancellation from the injected native adapter.
                pass
            finally:
                del view
            with self._cv:
                job.done = True
                if job.stop():
                    self._slot = None
                else:
                    job.result = value
                self._cv.notify_all()
            del job, value
