"""Optional offline CPU comparison. One native operation, no waiting requests."""

import asyncio
import logging
import os
import pathlib
import sys
import threading
import time
from collections.abc import Callable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager, suppress
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Literal

import numpy as np

from nexa_ml.literal_probe import LiteralProbe, LiteralReading
from nexa_ml.observability import InferenceTiming
from nexa_ml.offline import OfflineViolationError, assert_offline_effective, reject_remote_source
from nexa_ml.review_literal import ReviewLiteralProbe
from nexa_ml.review_spanish import Pair, SpanishReader
from nexa_ml.slot import InvalidInputError, ResourceExhaustedError, SlotUnavailableError
from nexa_ml.trial_voice import Activity, TrialVoice
from nexa_ml.wake_replay import Peaks, RatePeaks, WakeReplay, valid_base, valid_rates
from nexa_ml.whisper_slot import TranscribeOptions, Transcription, transcribe_blocking

logger = logging.getLogger(__name__)

REVIEW_SLOT_ID = "stt-review"
REVIEW_MODEL_ID = "whisper-large-v3-int8-cpu"
REVIEW_MAX_SECONDS = 12
# Measured from close(), including the overlapping gRPC grace period.
# systemd allows 10 seconds for the entire process to stop.
_DRAIN_WARN_S = 7.0
_REPLAY_MAX_S = 2.0
_TRIAL_REPLAY_MAX_S = 0.350
_TRIAL_VOICE_MAX_S = 0.080
_LITERAL_MAX_S = 0.900
_PREPARE_MAX_S = 1.600
_SPANISH_PREPARE_MAX_S = 1.000
_SPANISH_MAX_S = 0.210
# Reserve the primary CPU decode separately from replay and reply margins.
_DECODE_RESERVE_S = 9.0
_ASSET_RETRY_S = 60.0
_REPLY_MARGIN_S = 0.1
_OPTIONS = TranscribeOptions(language="es", beam_size=1, vad_filter=False, initial_prompt=None, hotwords=None)


class ProbeStage(StrEnum):
    """Ephemeral execution status. FINISHED still requires separate output validation."""

    NONE = "none"
    SKIPPED = "skipped"
    LATE = "late"
    UNAVAILABLE = "unavailable"
    FINISHED = "finished"


@dataclass
class ReplayRequest:
    """Only the event-loop thread may consult the gRPC deadline and cancellation state.

    An optional one-way event lets a local owner revoke this replay between
    native calls. Never clear it or transfer it to a new consent generation.
    """

    remaining: Callable[[], float | None]
    result: Peaks | None = None
    status: str = "not_run"
    elapsed_ms: int | None = None
    include_rates: bool = False
    rates: RatePeaks | None = None
    revoked: threading.Event | None = None
    include_voice: bool = False
    voice: Activity | None = None
    include_literal: bool = False
    literal: LiteralReading | None = None
    spanish_pair_recipe: int = 0
    spanish_pair: Pair | None = None
    literal_stage: ProbeStage = field(default=ProbeStage.NONE, init=False, repr=False, compare=False)
    spanish_stage: ProbeStage = field(default=ProbeStage.NONE, init=False, repr=False, compare=False)

    def _private_probes(self, samples: int) -> bool:
        return (
            self.include_literal is True
            and self.include_rates is True
            and self.include_voice is False
            and self.revoked is not None
            and 5120 <= samples <= 112000
        )

    def _spanish_requested(self, samples: int) -> bool:
        # The negotiated RPC budget is shorter than the offline reader's physical limit.
        return (
            self._private_probes(samples)
            and type(self.spanish_pair_recipe) is int
            and self.spanish_pair_recipe == 1
            and samples <= 64000
        )

    def reset(self) -> None:
        self.result = self.rates = self.elapsed_ms = None
        self.voice = None
        self.literal = None
        self.spanish_pair = None
        self.literal_stage = self.spanish_stage = ProbeStage.NONE
        self.status = "not_run"


@dataclass
class _Operation:
    """Last native submission under the review permit, even if its await is cancelled."""

    revoked: threading.Event | None
    native: Future[Any] | None = None
    literal_ready: bool = False
    spanish_eligible: bool = False
    # Provisional causes for an unstarted read. Never use them for admission.
    literal_block: ProbeStage = ProbeStage.UNAVAILABLE
    spanish_block: ProbeStage = ProbeStage.UNAVAILABLE

    def remaining(self, replay: ReplayRequest) -> float | None:
        # Event-loop only. A replacement generation cannot resume this clip.
        return replay.remaining() if replay.revoked is self.revoked else 0.0


@dataclass
class _Preparation:
    """Independent load limits and retry windows for the two optional bundles."""

    reader: Literal["literal", "spanish"]
    limit: float
    retry_at: float = 0.0


class _MissingBundle(SlotUnavailableError):
    """The local bundle is absent or incomplete."""


class _UnsupportedBackend(SlotUnavailableError):
    """The loader did not provide the required CPU int8 backend."""


def review_loader(models_dir: str | None, *, offline: bool) -> Callable[[], Any]:
    """Only accept the exact local CT2 bundle, even when Hub caches are populated."""

    def load() -> Any:
        if not offline or not models_dir:
            raise SlotUnavailableError("offline review requires a local model directory")
        assert_offline_effective()
        reject_remote_source(models_dir)
        root = pathlib.Path(models_dir) / "whisper-large-v3"
        if not root.is_absolute() or ".." in root.parts:
            raise SlotUnavailableError("review requires an absolute model directory")
        # Without tokenizer.json faster-whisper can call Tokenizer.from_pretrained.
        if not all(
            (root / filename).is_file() for filename in ("model.bin", "config.json", "tokenizer.json")
        ):
            raise _MissingBundle("missing local review files")
        from faster_whisper import WhisperModel  # noqa: PLC0415 - lazy, offline

        model = WhisperModel(
            str(root), device="cpu", compute_type="int8", cpu_threads=4, num_workers=1, local_files_only=True
        )
        if model.model.device != "cpu" or model.model.compute_type not in ("int8", "int8_float32"):
            model.model.unload_model()
            raise _UnsupportedBackend("unsupported review backend")
        return model

    return load


class ReviewWhisper:
    """Load once on first use, outside live slot health, reload and admission."""

    def __init__(
        self,
        loader: Callable[[], Any],
        wake: WakeReplay | None = None,
        voice: TrialVoice | None = None,
        *,
        literal: LiteralProbe | None = None,
        spanish: SpanishReader | None = None,
    ) -> None:
        self._loader = loader
        self._wake = wake
        self._voice = voice
        self._literal = literal
        self._spanish = spanish
        self._literal_load = _Preparation("literal", _PREPARE_MAX_S)
        self._spanish_load = _Preparation("spanish", _SPANISH_PREPARE_MAX_S)
        self._executor: ThreadPoolExecutor | None = None
        self._model: Any = None
        self._permit = threading.Lock()
        self._closed = False
        self._drain: Future[float] | None = None
        self._drain_started = 0.0
        self._drain_warned = False

    @staticmethod
    def options(*, language: str, beam_size: int, initial_prompt: str, hotwords: str) -> TranscribeOptions:
        if language not in ("", "es") or beam_size not in (0, 1) or initial_prompt or hotwords:
            raise InvalidInputError("REVIEW accepts Spanish, beam 1 and no hints")
        return _OPTIONS

    def _load(self) -> None:
        reason = "priority"
        try:
            if sys.platform == "linux":
                # On Linux nice is per thread. New CT2 workers inherit this priority.
                os.nice(10)
            reason = "loader"
            self._model = self._loader()
            if self._model is not None:
                return
        except _MissingBundle:
            reason = "missing_bundle"
        except _UnsupportedBackend:
            reason = "unsupported_backend"
        except OfflineViolationError:
            reason = "offline_guard"
        except SlotUnavailableError:
            reason = "configuration"
        except Exception:  # noqa: BLE001 - log only the fixed phase, never native diagnostics
            pass
        logger.warning("Private review unavailable until restart reason=%s", reason)

    @contextmanager
    def _operation(self, replay: ReplayRequest | None) -> Iterator[_Operation]:
        if self._closed:
            raise SlotUnavailableError("review closed")
        if not self._permit.acquire(blocking=False):
            raise ResourceExhaustedError("review busy")
        work = _Operation(replay.revoked if replay is not None else None)
        try:
            yield work
        finally:
            # Cancelling an asyncio Future does not stop an executing native call.
            if work.native is None:
                self._permit.release()
            else:
                work.native.add_done_callback(lambda _: self._permit.release())

    async def _prepare(
        self,
        work: _Operation,
        replay: ReplayRequest,
        probe: ReviewLiteralProbe | SpanishReader,
        budget: _Preparation,
        *,
        replay_deadline: float | None = None,
    ) -> tuple[bool, ProbeStage]:
        """Readiness and the reason if blocked. A ready model still needs time to read."""
        revoked = work.revoked
        if (
            self._closed
            or self._executor is None
            or self._wake is None
            or revoked is None
            or replay.revoked is not revoked
            or revoked.is_set()
        ):
            return False, ProbeStage.NONE
        if probe.ready:
            return True, ProbeStage.NONE
        if time.monotonic() < budget.retry_at:
            return False, ProbeStage.UNAVAILABLE
        remaining = work.remaining(replay)
        reserve = budget.limit + _REPLY_MARGIN_S
        if replay_deadline is None:
            reserve += _DECODE_RESERVE_S + _REPLAY_MAX_S
        elif time.monotonic() + budget.limit > replay_deadline:
            return False, ProbeStage.SKIPPED
        if remaining is None or not reserve <= remaining <= 18.0:
            return False, ProbeStage.SKIPPED

        # Only model bytes on the serial, low-priority lane. This is part
        # of the RPC deadline. Never pass the request or its PCM to the loader.
        deadline = time.monotonic() + budget.limit
        if replay_deadline is not None:
            deadline = min(deadline, replay_deadline)
        stopped = threading.Event()

        def stop() -> bool:
            return self._closed or stopped.is_set() or revoked.is_set() or time.monotonic() >= deadline

        timer = None
        try:
            work.native = self._executor.submit(probe.prepare, stop=stop)
            if replay_deadline is None:
                ready = await asyncio.wrap_future(work.native)
            else:
                # Never enqueue another job behind an indivisible ONNX load.
                # The permit stays held after timeout until the native call exits.
                async with asyncio.timeout(deadline - time.monotonic()) as timer:
                    ready = await asyncio.wrap_future(work.native)
            if ready is True and probe.ready and not stop():
                return True, ProbeStage.NONE
        except Exception:  # Preserve the ordinary read after optional setup failure.
            pass
        finally:
            stopped.set()
        if not self._closed and not revoked.is_set():
            # Do not rehash a damaged bundle on every review. A
            # valid session returned after the loader deadline stays warm.
            if not probe.ready:
                budget.retry_at = time.monotonic() + _ASSET_RETRY_S
            late = time.monotonic() >= deadline or (timer is not None and timer.expired())
            reason = "late" if late else "unavailable"
            with suppress(Exception):
                logger.warning(
                    "Private review auxiliary model preparation failed reason=%s reader=%s",
                    reason,
                    budget.reader,
                )
            return False, ProbeStage.LATE if late else ProbeStage.UNAVAILABLE
        return False, ProbeStage.NONE

    def _check_active(self, work: _Operation, replay: ReplayRequest | None) -> None:
        # Only the RPC's event loop can check that a deadline still holds.
        if replay is None:
            return
        if self._closed:
            replay.status = "closing"
            raise SlotUnavailableError("review closed")
        remaining = work.remaining(replay)
        if replay.revoked is not work.revoked or (work.revoked is not None and work.revoked.is_set()):
            replay.status = "cancelled"
            raise SlotUnavailableError("review revoked")
        if remaining is not None and remaining <= 0:
            replay.status = "deadline"
            raise SlotUnavailableError("review deadline")

    async def transcribe(
        self,
        audio: np.ndarray,
        opts: TranscribeOptions,
        *,
        timing: InferenceTiming,
        replay: ReplayRequest | None = None,
    ) -> Transcription:
        if replay is not None:
            replay.reset()
        with self._operation(replay) as work:
            self._check_active(work, replay)
            if self._executor is None:
                self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="nexa-ml-stt-review")
                # A cancelled cold request leaves only the model loading, without
                # holding its audio in the executor or starting a later decode.
                work.native = self._executor.submit(self._load)
                await asyncio.shield(asyncio.wrap_future(work.native))
            if self._closed or self._model is None:
                raise SlotUnavailableError("review unavailable")
            if replay is not None and replay.include_literal is True:
                try:
                    literal = self._literal
                    if literal is not None and replay._private_probes(len(audio)):
                        if isinstance(literal, ReviewLiteralProbe):
                            work.literal_ready, work.literal_block = await self._prepare(
                                work, replay, literal, self._literal_load
                            )
                        else:
                            work.literal_ready = True
                    if self._spanish is not None and replay._spanish_requested(len(audio)):
                        # Preserve the original cold-load admission check, but
                        # do not spend any of the preceding readers' budget.
                        if self._spanish.ready:
                            work.spanish_eligible = True
                        else:
                            remaining = work.remaining(replay)
                            reserve = (
                                self._spanish_load.limit + _DECODE_RESERVE_S + _REPLAY_MAX_S + _REPLY_MARGIN_S
                            )
                            work.spanish_eligible = remaining is not None and reserve <= remaining <= 18.0
                            if not work.spanish_eligible:
                                work.spanish_block = ProbeStage.SKIPPED
                except asyncio.CancelledError:
                    replay.status = "cancelled"
                    raise
            self._check_active(work, replay)
            infer = timing.wrap(
                REVIEW_SLOT_ID, lambda model: transcribe_blocking(model, audio, opts, REVIEW_MODEL_ID)
            )
            work.native = self._executor.submit(infer, self._model)
            try:
                result = await asyncio.wrap_future(work.native)
            except InvalidInputError:
                raise InvalidInputError("invalid review input") from None
            except ResourceExhaustedError:
                raise ResourceExhaustedError("review resources exhausted") from None
            except Exception:
                raise SlotUnavailableError("review inference failed") from None
            if replay is not None and self._wake is not None and not self._closed:
                await self._replay(
                    work,
                    audio,
                    replay,
                    _REPLAY_MAX_S,
                    include_rates=replay.include_rates is True,
                )
            return result

    async def trial_replay(self, audio: np.ndarray, replay: ReplayRequest) -> None:
        """Borrow the warm CPU lane. Never load Large or queue behind it."""
        replay.reset()
        try:
            with self._operation(replay) as work:
                if self._executor is None or self._wake is None or not self._wake.warm:
                    replay.status = "not_ready"
                    return
                await self._replay(
                    work, audio, replay, _TRIAL_REPLAY_MAX_S, include_voice=replay.include_voice is True
                )
        except ResourceExhaustedError:
            replay.status = "busy"
        except SlotUnavailableError:
            replay.status = "closing"

    async def _replay(
        self,
        work: _Operation,
        audio: np.ndarray,
        replay: ReplayRequest,
        limit: float,
        *,
        include_rates: bool = False,
        include_voice: bool = False,
    ) -> None:
        stopped = threading.Event()
        revoked = work.revoked
        started = time.monotonic()
        replay.status = "deadline"

        def withdrawn() -> bool:
            return self._closed or (revoked is not None and revoked.is_set())

        try:
            # Give pending RPC cancellation a turn without releasing the native permit.
            await asyncio.sleep(0)
            remaining = work.remaining(replay)
            now = time.monotonic()
            budget = limit - (now - started)
            if remaining is not None:
                budget = min(remaining - _REPLY_MARGIN_S, budget)
            if withdrawn() or not budget > 0 or self._executor is None or self._wake is None:
                return
            deadline = now + budget

            def stop() -> bool:
                return stopped.is_set() or withdrawn() or time.monotonic() >= deadline

            work.native = self._executor.submit(self._wake.evaluate, audio, stop=stop)
            async with asyncio.timeout(deadline - time.monotonic()):
                peaks = await asyncio.wrap_future(work.native)
            remaining = work.remaining(replay)
            if stop() or (remaining is not None and not remaining > 0):
                return
            if peaks is None:
                replay.status = "unavailable"
                return

            if include_voice and self._voice is not None and len(audio) >= 1280:
                # Fit the optional cold VAD in the existing deadline. No
                # submission behind the next live request, no second permit.
                now = time.monotonic()
                deadline = min(deadline, now + _TRIAL_VOICE_MAX_S)
                if remaining is not None:
                    deadline = min(deadline, now + remaining - _REPLY_MARGIN_S)
                if not stop():
                    try:
                        work.native = self._executor.submit(self._voice.evaluate, audio, stop=stop)
                        async with asyncio.timeout(deadline - time.monotonic()):
                            voice = await asyncio.wrap_future(work.native)
                    except Exception:  # noqa: BLE001 - keep the base pair after a native failure or timeout
                        voice = None
                    remaining = work.remaining(replay)
                    if remaining is not None and not remaining > 0:
                        return
                    if not stop() and (remaining is None or remaining > _REPLY_MARGIN_S):
                        replay.voice = voice
            elif include_rates:
                # Keep the base local until cancellation/consent is checked after
                # each view. Losing the optional budget alone must not lose it.
                views = []
                for rate in (11, 12):
                    if remaining is not None:
                        if remaining <= _REPLY_MARGIN_S:
                            break
                        deadline = min(deadline, time.monotonic() + (remaining - _REPLY_MARGIN_S))
                    if stop():
                        break
                    try:
                        work.native = self._executor.submit(self._wake.evaluate_rate, audio, rate, stop=stop)
                        async with asyncio.timeout(deadline - time.monotonic()):
                            view = await asyncio.wrap_future(work.native)
                    except Exception:  # noqa: BLE001 - timeout or native failure, preserve the base
                        view = None
                    remaining = work.remaining(replay)
                    if remaining is not None and not remaining > 0:
                        return
                    if view is None or stop():
                        break
                    views.append(view)
                if len(views) == 2 and (remaining is None or remaining > _REPLY_MARGIN_S):
                    rates = RatePeaks(*views[0], *views[1])
                    # Classify blocked preparation too. Only ready readers can submit work.
                    if (
                        replay._private_probes(len(audio))
                        and valid_base(peaks, len(audio))
                        and valid_rates(rates, len(audio))
                    ):
                        if not await self._probes(work, audio, replay, deadline, remaining, stop):
                            return
                    replay.rates = rates

            replay.result = peaks
            replay.status = "ok"
        except asyncio.CancelledError:
            replay.status = "cancelled"
            raise
        except TimeoutError:
            replay.status = "deadline"
        except Exception:  # noqa: BLE001 - optional; preserve the completed transcription
            replay.status = "unavailable"
        finally:
            stopped.set()
            if withdrawn() or replay.revoked is not revoked:
                replay.reset()
                replay.status = "closing" if self._closed else "cancelled"
            replay.elapsed_ms = int((time.monotonic() - started) * 1000)

    async def _probes(
        self,
        work: _Operation,
        audio: np.ndarray,
        replay: ReplayRequest,
        deadline: float,
        remaining: float | None,
        stop: Callable[[], bool],
    ) -> bool:
        """Keep both optional results local until the final RPC and consent checks."""
        executor = self._executor

        async def attempt(read: Callable[..., Any], limit: float) -> tuple[Any, ProbeStage]:
            nonlocal deadline, remaining
            now = time.monotonic()
            if remaining is not None:
                deadline = min(deadline, now + remaining - _REPLY_MARGIN_S)
            # Each callback closes over its own immutable, possibly shorter
            # deadline. A later attempt cannot renew a previous native call.
            expires = min(deadline, now + limit)

            def expired() -> bool:
                return stop() or time.monotonic() >= expires

            # An asyncio timeout need not have stopped the native worker.
            # Do not replace its future or queue another operation behind it.
            if executor is None:
                return None, ProbeStage.UNAVAILABLE
            if expired():
                return None, ProbeStage.SKIPPED
            if work.native is not None and not work.native.done():
                return None, ProbeStage.UNAVAILABLE
            timer = None
            try:
                work.native = executor.submit(read, audio, stop=expired)
                async with asyncio.timeout(expires - time.monotonic()) as timer:
                    value = await asyncio.wrap_future(work.native)
            except Exception:  # Native errors are private. Preserve earlier completed reads.
                value = None
            remaining = work.remaining(replay)
            if expired() or (remaining is not None and not remaining > _REPLY_MARGIN_S):
                return None, ProbeStage.LATE
            if value is None:
                late = timer is not None and timer.expired()
                return None, ProbeStage.LATE if late else ProbeStage.UNAVAILABLE
            return value, ProbeStage.FINISHED

        def spanish_allowed() -> bool:
            return (
                work.spanish_eligible
                and replay._spanish_requested(len(audio))
                and type(remaining) in (int, float)
                and _REPLY_MARGIN_S < remaining <= 18.0
            )

        reading = pair = None
        literal_stage = work.literal_block
        if work.literal_ready and self._literal is not None:
            reading, literal_stage = await attempt(self._literal.evaluate, _LITERAL_MAX_S)
        reader = self._spanish
        if reader is not None and spanish_allowed() and not reader.ready:
            # Cold model bytes come last. If the remaining replay horizon
            # cannot accommodate setup, return the earlier reads immediately.
            work.spanish_eligible = False
            if stop():
                work.spanish_block = ProbeStage.SKIPPED
            elif work.native is not None and not work.native.done():
                work.spanish_block = ProbeStage.UNAVAILABLE
            else:
                deadline = min(deadline, time.monotonic() + remaining - _REPLY_MARGIN_S)
                work.spanish_eligible, work.spanish_block = await self._prepare(
                    work, replay, reader, self._spanish_load, replay_deadline=deadline
                )
                remaining = work.remaining(replay)
        # Readiness never certifies that the remaining RPC margin allows a read.
        spanish_stage = ProbeStage.SKIPPED if work.spanish_eligible else work.spanish_block
        if reader is not None and spanish_allowed():
            value, spanish_stage = await attempt(reader.compare, _SPANISH_MAX_S)
            if spanish_allowed() and type(value) is Pair and value.valid() and value.samples == len(audio):
                pair = value
        if remaining is not None and not remaining > 0:
            return False
        replay.literal_stage = literal_stage
        if replay._spanish_requested(len(audio)):
            replay.spanish_stage = spanish_stage
        replay.literal = reading
        replay.spanish_pair = pair
        return True

    def _unload(self) -> float:
        self._wake = None
        self._voice = None
        self._literal = None
        self._spanish = None
        model, self._model = self._model, None
        if model is not None:
            try:
                model.model.unload_model()
            except Exception:  # noqa: BLE001 - shutdown is best effort
                logger.warning("Private review model unload failed")
        return time.monotonic() - self._drain_started

    def close(self) -> None:
        """Reject new reviews and unload on the model thread after any active operation."""
        if self._closed:
            return
        self._closed = True
        if self._executor is not None:
            self._drain_started = time.monotonic()
            self._drain = self._executor.submit(self._unload)
            self._executor.shutdown(wait=False)

    async def wait_closed(self) -> None:
        """Warn once if slow, retaining ownership until native work has returned."""
        if self._drain is None:
            return
        drain = asyncio.wrap_future(self._drain)
        remaining = _DRAIN_WARN_S - (time.monotonic() - self._drain_started)
        # wait() times out without cancelling the queued unload behind the decode.
        _, pending = await asyncio.wait({drain}, timeout=max(0.0, remaining))
        if pending and not self._drain_warned:
            self._drain_warned = True
            elapsed = time.monotonic() - self._drain_started
            logger.warning("Private review drain still pending elapsed_ms=%d", elapsed * 1000)
        elapsed = await asyncio.shield(drain)
        if elapsed >= _DRAIN_WARN_S and not self._drain_warned:
            # A delayed server.stop() can enter wait_closed() after native completion.
            self._drain_warned = True
            logger.warning("Private review drain finished late elapsed_ms=%d", elapsed * 1000)
        else:
            logger.info("Private review drain finished elapsed_ms=%d", elapsed * 1000)
