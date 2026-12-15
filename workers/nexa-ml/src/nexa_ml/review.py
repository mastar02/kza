"""Optional offline CPU comparison. One native operation, no waiting requests."""

import asyncio
import logging
import os
import pathlib
import sys
import threading
import time
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

import numpy as np

from nexa_ml.observability import InferenceTiming
from nexa_ml.offline import OfflineViolationError, assert_offline_effective, reject_remote_source
from nexa_ml.slot import InvalidInputError, ResourceExhaustedError, SlotUnavailableError
from nexa_ml.wake_replay import Peaks, WakeReplay
from nexa_ml.whisper_slot import TranscribeOptions, Transcription, transcribe_blocking

logger = logging.getLogger(__name__)

REVIEW_SLOT_ID = "stt-review"
REVIEW_MODEL_ID = "whisper-large-v3-int8-cpu"
REVIEW_MAX_SECONDS = 12
# Measured from close(), including the overlapping gRPC grace period.
# systemd allows 10 seconds for the entire process to stop.
_DRAIN_WARN_S = 7.0
_REPLAY_MAX_S = 2.0
_REPLY_MARGIN_S = 0.1
_OPTIONS = TranscribeOptions(language="es", beam_size=1, vad_filter=False, initial_prompt=None, hotwords=None)


@dataclass
class ReplayRequest:
    """Only the event-loop thread may consult the gRPC deadline and cancellation state."""

    remaining: Callable[[], float | None]
    result: Peaks | None = None
    status: str = "not_run"
    elapsed_ms: int | None = None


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

    def __init__(self, loader: Callable[[], Any], wake: WakeReplay | None = None) -> None:
        self._loader = loader
        self._wake = wake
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

    async def transcribe(
        self,
        audio: np.ndarray,
        opts: TranscribeOptions,
        *,
        timing: InferenceTiming,
        replay: ReplayRequest | None = None,
    ) -> Transcription:
        if self._closed:
            raise SlotUnavailableError("review closed")
        if not self._permit.acquire(blocking=False):
            raise ResourceExhaustedError("review busy")
        native: Future[Any] | None = None
        try:
            if self._executor is None:
                self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="nexa-ml-stt-review")
                # A cancelled cold request leaves only the model loading, without
                # holding its audio in the executor or starting a later decode.
                native = self._executor.submit(self._load)
                await asyncio.shield(asyncio.wrap_future(native))
            if self._closed or self._model is None:
                raise SlotUnavailableError("review unavailable")
            infer = timing.wrap(
                REVIEW_SLOT_ID, lambda model: transcribe_blocking(model, audio, opts, REVIEW_MODEL_ID)
            )
            native = self._executor.submit(infer, self._model)
            try:
                result = await asyncio.wrap_future(native)
            except InvalidInputError:
                raise InvalidInputError("invalid review input") from None
            except ResourceExhaustedError:
                raise ResourceExhaustedError("review resources exhausted") from None
            except Exception:
                raise SlotUnavailableError("review inference failed") from None
            if replay is not None and self._wake is not None and not self._closed:
                # Never queue a replay behind Whisper. Let a pending RPC cancellation
                # run first and keep the same native permit throughout both stages.
                await asyncio.sleep(0)
                stopped = threading.Event()
                started = time.monotonic()
                replay.status = "deadline"
                try:
                    remaining = replay.remaining()
                    budget = _REPLAY_MAX_S
                    if remaining is not None:
                        budget = min(budget, remaining - _REPLY_MARGIN_S)
                    if budget > 0 and not self._closed:
                        deadline = time.monotonic() + budget

                        def stop() -> bool:
                            return stopped.is_set() or self._closed or time.monotonic() >= deadline

                        native = self._executor.submit(self._wake.evaluate, audio, stop=stop)
                        async with asyncio.timeout(budget):
                            peaks = await asyncio.wrap_future(native)
                        remaining = replay.remaining()
                        if not stop() and (remaining is None or remaining > 0):
                            replay.result = peaks
                            replay.status = "ok" if peaks is not None else "unavailable"
                        elif self._closed:
                            replay.status = "closing"
                except asyncio.CancelledError:
                    replay.status = "cancelled"
                    raise
                except TimeoutError:
                    replay.status = "deadline"
                except Exception:  # noqa: BLE001 - optional; preserve the completed transcription
                    replay.status = "unavailable"
                finally:
                    stopped.set()
                    replay.elapsed_ms = int((time.monotonic() - started) * 1000)
            return result
        finally:
            # Cancelling an asyncio Future does not stop an executing native call.
            if native is None:
                self._permit.release()
            else:
                native.add_done_callback(lambda _: self._permit.release())

    def _unload(self) -> float:
        self._wake = None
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
