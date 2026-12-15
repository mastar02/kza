"""Optional offline CPU comparison. One native operation, no waiting requests."""

import asyncio
import logging
import os
import pathlib
import sys
import threading
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any

import numpy as np

from nexa_ml.observability import InferenceTiming
from nexa_ml.offline import assert_offline_effective, reject_remote_source
from nexa_ml.slot import InvalidInputError, ResourceExhaustedError, SlotUnavailableError
from nexa_ml.whisper_slot import TranscribeOptions, Transcription, transcribe_blocking

logger = logging.getLogger(__name__)

REVIEW_SLOT_ID = "stt-review"
REVIEW_MODEL_ID = "whisper-large-v3-int8-cpu"
REVIEW_MAX_SECONDS = 12
_OPTIONS = TranscribeOptions("es", 1, False, None, None)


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
            raise SlotUnavailableError("missing local review files")
        from faster_whisper import WhisperModel  # noqa: PLC0415 - lazy, offline

        model = WhisperModel(
            str(root), device="cpu", compute_type="int8", cpu_threads=4, num_workers=1, local_files_only=True
        )
        if model.model.device != "cpu" or model.model.compute_type not in ("int8", "int8_float32"):
            model.model.unload_model()
            raise SlotUnavailableError("unsupported review backend")
        return model

    return load


class ReviewWhisper:
    """Load once on first use, outside live slot health, reload and admission."""

    def __init__(self, loader: Callable[[], Any]) -> None:
        self._loader = loader
        self._executor: ThreadPoolExecutor | None = None
        self._model: Any = None
        self._permit = threading.Lock()
        self._closed = False
        self._drain: Future[None] | None = None

    @staticmethod
    def options(*, language: str, beam_size: int, initial_prompt: str, hotwords: str) -> TranscribeOptions:
        if language not in ("", "es") or beam_size not in (0, 1) or initial_prompt or hotwords:
            raise InvalidInputError("REVIEW accepts Spanish, beam 1 and no hints")
        return _OPTIONS

    def _load(self) -> None:
        try:
            if sys.platform == "linux":
                # On Linux nice is per thread. New CT2 workers inherit this priority.
                os.nice(10)
            self._model = self._loader()
        except Exception:  # noqa: BLE001 - unavailable until restart, no native diagnostics
            logger.warning("Private review model unavailable")

    async def transcribe(
        self, audio: np.ndarray, opts: TranscribeOptions, *, timing: InferenceTiming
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
                return await asyncio.wrap_future(native)
            except Exception:
                raise SlotUnavailableError("review inference failed") from None
        finally:
            # Cancelling an asyncio Future does not stop an executing native call.
            if native is None:
                self._permit.release()
            else:
                native.add_done_callback(lambda _: self._permit.release())

    def _unload(self) -> None:
        model, self._model = self._model, None
        if model is not None:
            try:
                model.model.unload_model()
            except Exception:  # noqa: BLE001 - shutdown is best effort
                logger.warning("Private review model unload failed")

    def close(self) -> None:
        """Reject new reviews and unload on the model thread after any active operation."""
        if self._closed:
            return
        self._closed = True
        if self._executor is not None:
            self._drain = self._executor.submit(self._unload)
            self._executor.shutdown(wait=False)

    async def wait_closed(self) -> None:
        """Drain on worker shutdown without blocking the event loop."""
        if self._drain is not None:
            await asyncio.shield(asyncio.wrap_future(self._drain))
