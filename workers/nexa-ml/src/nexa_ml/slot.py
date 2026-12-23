"""Model slot base: one model instance, its own execution lane and explicit lifecycle.

A slot owns exactly one model object. Load, inference, unload and reload all run
on the slot's own standard ``ThreadPoolExecutor(max_workers=1)`` (or, for the CPU
embedding slot, a FIFO in the loop's default executor), so a model is
never touched by two threads. ``reload()`` drains in-flight work, unloads
(``unload_model()``/``close()`` + ``del`` + ``gc``) and recreates the model on that
same lane. A failed (re)load leaves the slot ``UNAVAILABLE`` until an explicit
``ReloadModel``: there is no lazy reload on the request path.
"""

import asyncio
import concurrent.futures
import contextvars
import gc
import logging
import threading
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum
from functools import partial
from typing import Any

logger = logging.getLogger(__name__)


class SlotState(Enum):
    """Lifecycle state of a model slot."""

    LOADING = "loading"
    READY = "ready"
    RELOADING = "reloading"
    UNAVAILABLE = "unavailable"


class InvalidInputError(ValueError):
    """Request payload rejected (maps to ``INVALID_ARGUMENT``)."""


class SlotUnavailableError(RuntimeError):
    """Slot is not loaded / failed / reloading (maps to ``UNAVAILABLE``)."""


class ResourceExhaustedError(RuntimeError):
    """Queue full or device out of memory (maps to ``RESOURCE_EXHAUSTED``)."""


class ExecutorKind(Enum):
    """How a slot runs blocking model calls."""

    DEDICATED = "dedicated"  # ThreadPoolExecutor(max_workers=1) owned by the slot
    TO_THREAD = "to_thread"  # Shared pool, one context per call


@dataclass(frozen=True)
class SlotSnapshot:
    """Point-in-time health view of a slot (no request data)."""

    slot_id: str
    model_name: str
    device: str
    state: SlotState
    consecutive_failures: int
    vram_mib: int


def is_out_of_memory(exc: BaseException) -> bool:
    """Duck-typed OOM detection (torch ``OutOfMemoryError``, CTranslate2/CUDA messages)."""
    if isinstance(exc, MemoryError) or type(exc).__name__ == "OutOfMemoryError":
        return True
    text = str(exc).lower()
    return "out of memory" in text and ("cuda" in text or "cublas" in text or "alloc" in text)


def _default_unload(model: Any) -> None:
    """Release a model's native resources before dropping the reference.

    CTranslate2 Whisper exposes ``model.model.unload_model()``; adapters may expose
    ``close()``. Both are optional.
    """
    inner = getattr(model, "model", None)
    unload = getattr(inner, "unload_model", None)
    if callable(unload):
        unload()
    close = getattr(model, "close", None)
    if callable(close):
        close()


def _running_loop() -> asyncio.AbstractEventLoop | None:
    # The production runtime is created before asyncio.run and may be
    # disposed after it. A synchronous call then has no local event loop.
    try:
        return asyncio.get_running_loop()
    except RuntimeError:
        return None


class _SlotFuture(asyncio.Future[Any]):
    """Propagate cancellation to the lane before returning to the caller.

    asyncio.wrap_future defers cancellation to the next event loop turn.
    The worker could already have picked up a cancelled waiting job by then.
    """

    def __init__(self, job: concurrent.futures.Future[Any]) -> None:
        super().__init__()
        self._job: concurrent.futures.Future[Any] | None = job
        job.add_done_callback(self._completed)

    def cancel(self, msg: object = None) -> bool:
        if not super().cancel(msg):
            return False
        # Detach first. Cancelling a waiting job executes its callbacks
        # synchronously; enqueuing a second delivery would retain each
        # cancelled handle until the caller yields.
        job, self._job = self._job, None
        if job is not None:
            # A job which won the race still owns its native reservation.
            job.cancel()
        return True

    def _completed(self, job: concurrent.futures.Future[Any]) -> None:
        if self._job is None:
            return
        try:
            self.get_loop().call_soon_threadsafe(self._deliver, job)
        except RuntimeError:
            # The event loop already closed during shutdown.
            self._job = None

    def _deliver(self, job: concurrent.futures.Future[Any]) -> None:
        self._job = None
        if self.done():
            return
        if job.cancelled():
            super().cancel()
        elif (error := job.exception()) is not None:
            # Match wrap_future: a cancelled native call is not a model failure.
            if type(error) is concurrent.futures.CancelledError:
                error = asyncio.CancelledError(*error.args)
            elif type(error) is concurrent.futures.InvalidStateError:
                error = asyncio.InvalidStateError(*error.args)
            self.set_exception(error)
        else:
            self.set_result(job.result())


class _Lane:
    """One bounded FIFO per model, with at most one submitted drain.

    A cancelled Future in ThreadPoolExecutor still leaves its work item and
    arguments queued until an earlier inference finishes. Keep the waiting
    calls here so cancellation can actually release their inputs. The slot
    reserves capacity on the event loop before calling submit().
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._pending: dict[concurrent.futures.Future[Any], Callable[[], Any]] = {}
        self._running = False

    def submit(
        self, schedule: Callable[[Callable[[], None]], object], call: Callable[[], Any]
    ) -> concurrent.futures.Future[Any]:
        job: concurrent.futures.Future[Any] = concurrent.futures.Future()
        job.add_done_callback(self._discard)
        with self._lock:
            self._pending[job] = call
            if not self._running:
                self._running = True
                try:
                    schedule(self._drain)
                except BaseException:
                    self._running = False
                    del self._pending[job]
                    raise
        return job

    def _discard(self, job: concurrent.futures.Future[Any]) -> None:
        if job.cancelled():
            with self._lock:
                discarded = self._pending.pop(job, None)
            # Releasing a payload may run a finalizer that submits or
            # cancels another job. Do that outside the non-reentrant lock.
            del discarded

    def _drain(self) -> None:
        while True:
            with self._lock:
                if not self._pending:
                    self._running = False
                    return
                job = next(iter(self._pending))
                call = self._pending.pop(job)
            # Future arbitrates cancellation vs. execution atomically.
            if job.set_running_or_notify_cancel():
                try:
                    result = call()
                except BaseException as error:
                    job.set_exception(error)
                else:
                    job.set_result(result)
                    del result
            del job, call


class ModelSlot:
    """Owns one model instance and serialises every access to it.

    Args:
        slot_id: Stable identifier exposed in ``GetHealth`` and ``ReloadModel``.
        model_name: Human-readable model id reported to clients.
        device: Device string (``cuda:N``/``cpu``).
        loader: Zero-arg factory building the model; runs on the slot's lane.
        max_pending: Maximum queued+running jobs before ``ResourceExhaustedError``.
        executor_kind: Dedicated single-thread executor or the loop's shared pool.
        unloader: Releases native resources of a model before it is dropped.
        on_change: Callback (event-loop thread) fired when capacity/state changes.
    """

    def __init__(
        self,
        slot_id: str,
        model_name: str,
        device: str,
        loader: Callable[[], Any],
        *,
        max_pending: int = 8,
        executor_kind: ExecutorKind = ExecutorKind.DEDICATED,
        unloader: Callable[[Any], None] = _default_unload,
        on_change: Callable[[], None] | None = None,
    ) -> None:
        self.slot_id = slot_id
        self.model_name = model_name
        self.device = device
        self._loader = loader
        self._unloader = unloader
        self._max_pending = max_pending
        self._kind = executor_kind
        self._executor: concurrent.futures.ThreadPoolExecutor | None = None
        if executor_kind is ExecutorKind.DEDICATED:
            self._executor = concurrent.futures.ThreadPoolExecutor(
                max_workers=1, thread_name_prefix=f"nexa-ml-{slot_id}"
            )
        self._lane = _Lane()
        self._model: Any = None
        self._state = SlotState.LOADING
        # Admission and lifecycle changes belong to the loop. A synchronous
        # owner may close from another thread, including during a native swap.
        self._admission = threading.Lock()
        self._loop = _running_loop()
        self._loading = False
        self._closed = False
        self._failures = 0
        self._inflight = 0
        self._idle: asyncio.Event | None = None
        self._lifecycle_task: asyncio.Future[None] | None = None
        self.on_change = on_change

    # ------------------------------------------------------------------ state
    @property
    def state(self) -> SlotState:
        """Current lifecycle state."""
        return self._state

    @property
    def inflight(self) -> int:
        """Jobs submitted and not yet finished on the worker thread."""
        return self._inflight

    def snapshot(self) -> SlotSnapshot:
        """Return a health snapshot without touching the model thread."""
        vram = 0
        model = None if self._closed else self._model
        probe = getattr(model, "vram_mib", None)
        if callable(probe):
            try:
                vram = int(probe())
            except Exception:  # noqa: BLE001 - health must never fail on a probe
                vram = 0
        return SlotSnapshot(self.slot_id, self.model_name, self.device, self._state, self._failures, vram)

    def _idle_event(self) -> asyncio.Event:
        if self._idle is None:
            self._idle = asyncio.Event()
            if self._inflight == 0:
                self._idle.set()
        return self._idle

    def _changed(self) -> None:
        if self.on_change is not None:
            self.on_change()

    # --------------------------------------------------------------- lanes
    def _dispatch(self, call: Callable[[], Any]) -> asyncio.Future[Any]:
        """Run ``call`` on the slot lane; release accounting when the thread finishes."""
        loop = asyncio.get_running_loop()
        owner = threading.get_ident()

        def release_threadsafe(job: concurrent.futures.Future[Any]) -> None:
            # A pre-start cancellation is final when cancel() returns. A
            # gather of already cancelled futures need not yield to the loop.
            # Return this capacity now, but keep every running reservation
            # until native completion has reached the event loop.
            if job.cancelled() and threading.get_ident() == owner:
                self._release()
                return
            try:
                loop.call_soon_threadsafe(self._release)
            except RuntimeError:  # loop already closed during shutdown
                pass

        reserved = False
        try:
            # Serialize the handoff with close(). Never hold this lock while
            # awaiting a result, notifying observers or invoking model code.
            with self._admission:
                self._require_open()
                self._loop = loop
                self._inflight += 1
                reserved = True
                self._idle_event().clear()
                if self._executor is not None:
                    cf = self._lane.submit(self._executor.submit, call)
                else:
                    # Share the loop's pool without occupying extra threads waiting
                    # on a per-model lock. Like to_thread, copy context per call,
                    # even if a running drain picks up another caller's job.
                    schedule = partial(loop.run_in_executor, None)
                    cf = self._lane.submit(schedule, partial(contextvars.copy_context().run, call))
        except BaseException:
            if reserved:
                self._release()
            raise
        cf.add_done_callback(release_threadsafe)
        return _SlotFuture(cf)

    def _release(self) -> None:
        self._inflight -= 1
        if self._inflight == 0:
            self._idle_event().set()
        self._changed()

    def submit(self, fn: Callable[[Any], Any]) -> asyncio.Future[Any]:
        """Schedule ``fn(model)`` on the slot lane without awaiting it.

        Capacity is reserved synchronously so callers (e.g. the ambient pool) can
        pick and reserve a slot atomically within one event-loop step.

        Args:
            fn: Blocking callable receiving the model; runs on the slot thread.

        Returns:
            Future resolving to ``fn``'s result.

        Raises:
            SlotUnavailableError: Slot not ``READY``.
            ResourceExhaustedError: ``max_pending`` reached.
        """
        if self._state is not SlotState.READY:
            raise SlotUnavailableError(f"slot {self.slot_id} is {self._state.value}")
        if self._inflight >= self._max_pending:
            raise ResourceExhaustedError(f"slot {self.slot_id} queue is full")
        model = self._model
        return self._dispatch(lambda: fn(model))

    async def run(self, fn: Callable[[Any], Any]) -> Any:
        """Run ``fn(model)`` on the slot lane and track success/failure.

        Raises:
            InvalidInputError: Propagated from ``fn`` (not counted as failure).
            ResourceExhaustedError: Queue full or device OOM.
            SlotUnavailableError: Slot not ready.
        """
        return await self.track(self.submit(fn))

    async def track(self, future: asyncio.Future[Any]) -> Any:
        """Await a submitted job and update the consecutive-failure counter."""
        try:
            result = await future
        except (InvalidInputError, asyncio.CancelledError):
            raise
        except Exception as exc:
            self._failures += 1
            if is_out_of_memory(exc):
                raise ResourceExhaustedError(f"slot {self.slot_id} out of memory") from exc
            raise
        self._failures = 0
        return result

    # ------------------------------------------------------------ lifecycle
    def _swap(self) -> None:
        """Unload the current model and build a new one (runs on the slot lane)."""
        self._require_open()
        old, self._model = self._model, None
        if old is not None:
            try:
                self._unloader(old)
            finally:
                del old
                gc.collect()
        # close() may have arrived during a blocking unload or load.
        self._require_open()
        model = self._loader()
        if self._closed:
            self._dispose(model)
        else:
            self._model = model

    def _require_open(self) -> None:
        if self._closed:
            raise SlotUnavailableError(f"slot {self.slot_id} is closed")

    def _transition(self, state: SlotState) -> None:
        with self._admission:
            self._require_open()
            self._loop = asyncio.get_running_loop()
            self._state = state

    def _load_model(self) -> None:
        try:
            self._swap()
        except (asyncio.CancelledError, concurrent.futures.CancelledError) as exc:
            # This cancellation came from the synchronous backend, never
            # from the caller. Surface it as an unavailable model at the RPC.
            raise SlotUnavailableError("native model swap cancelled") from exc

    async def _run_lifecycle(self, verb: str) -> None:
        try:
            await self._dispatch(self._load_model)
        except (Exception, asyncio.CancelledError) as exc:
            # A cancelled loader must not strand a slot in a transient state.
            # A late native completion still owns its permit until release.
            self._state = SlotState.UNAVAILABLE
            if not self._closed:
                self._changed()
            if isinstance(exc, asyncio.CancelledError):
                raise
            logger.error("Slot %s %s failed: %s", self.slot_id, verb, type(exc).__name__)
            raise SlotUnavailableError(f"slot {self.slot_id} {verb} failed") from exc
        # close() can race a blocking load that has already started.
        self._transition(SlotState.READY)
        self._require_open()
        self._failures = 0
        self._changed()
        self._require_open()
        logger.info("Slot %s %s ok (%s on %s)", self.slot_id, verb, self.model_name, self.device)

    async def load(self) -> None:
        """Initial load. On failure the slot stays ``UNAVAILABLE`` (no retry).

        Raises:
            ResourceExhaustedError: The slot has outstanding native work.
            SlotUnavailableError: The loader failed or the slot is closed.
        """
        self._require_open()
        # Reload has an explicit drain. Initial load must never jump the
        # queue, even after the original waiter withdrew its request.
        if self._loading or self._inflight or self._state is SlotState.RELOADING:
            raise ResourceExhaustedError(f"slot {self.slot_id} is busy")
        self._transition(SlotState.LOADING)
        self._loading = True
        try:
            await self._run_lifecycle("load")
        finally:
            self._loading = False

    async def reload(self) -> None:
        """Drain in-flight work, unload, ``del``+``gc`` and recreate on the slot lane.

        New requests are rejected with ``UNAVAILABLE`` while reloading. The drain and
        swap run in a slot-owned task, so a cancelled caller (deadline/disconnect)
        never strands the slot in ``RELOADING``: it always ends ``READY`` or
        ``UNAVAILABLE``.

        Raises:
            ResourceExhaustedError: A load/reload is already in progress.
            SlotUnavailableError: Recreating the model failed (slot stays unavailable).
        """
        self._require_open()
        if self._state in (SlotState.LOADING, SlotState.RELOADING):
            raise ResourceExhaustedError(f"slot {self.slot_id} is already {self._state.value}")
        self._transition(SlotState.RELOADING)
        self._require_open()
        self._changed()
        self._require_open()
        task = asyncio.ensure_future(self._drain_and_swap())
        self._lifecycle_task = task
        task.add_done_callback(_consume)
        await asyncio.shield(task)

    async def _drain_and_swap(self) -> None:
        await self._idle_event().wait()
        self._require_open()
        await self._run_lifecycle("reload")

    def _dispose(self, model: Any) -> None:
        try:
            self._unloader(model)
        except Exception as exc:  # noqa: BLE001 - shutdown is best effort
            logger.warning("Slot %s unload failed: %s", self.slot_id, type(exc).__name__)

    def _drop(self) -> None:
        # Read the final model only after all accepted work, including swaps.
        model, self._model = self._model, None
        if model is not None:
            self._dispose(model)

    @staticmethod
    def _schedule_close(drain: Callable[[], None]) -> None:
        # A synchronous owner may close an idle CPU slot after asyncio.run.
        # Never close the shared pool or block the caller in a model callback.
        try:
            asyncio.get_running_loop().run_in_executor(None, drain)
        except RuntimeError:  # no running loop, or the default pool has shut down
            threading.Thread(target=drain, name="nexa-ml-unload", daemon=False).start()

    def _notify_closed(self) -> None:
        # Futures and observers (including the shared Whisper condition)
        # may only be touched by the owning event loop.
        if self._lifecycle_task is not None and not self._lifecycle_task.done():
            self._lifecycle_task.cancel()
        self._changed()

    def close(self) -> None:
        """Stop accepting work and release the model (best effort, non-blocking)."""
        with self._admission:
            if self._closed:
                return
            self._closed = True
            self._state = SlotState.UNAVAILABLE
            owner = self._loop
        if self._executor is not None:
            self._executor.submit(self._drop)
            self._executor.shutdown(wait=False, cancel_futures=False)
        elif self._inflight or self._model is not None:
            # Join the same FIFO, never release a still-running job's model.
            self._lane.submit(self._schedule_close, self._drop)
        current = _running_loop()
        if current is not None and (owner is current or owner is None):
            self._notify_closed()
        elif owner is not None and owner.is_running():
            try:
                owner.call_soon_threadsafe(self._notify_closed)
            except RuntimeError:
                # Shutdown finished between is_running() and the enqueue.
                pass


def _consume(task: asyncio.Future[Any]) -> None:
    """Mark a shielded task's exception as retrieved (avoid 'never retrieved' noise)."""
    if not task.cancelled():
        task.exception()
