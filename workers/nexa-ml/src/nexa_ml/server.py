"""``nexa.v1.MlService`` over a mode-0600 Unix domain socket (``grpc.aio``).

Status codes are fixed and never carry audio or text: ``INVALID_ARGUMENT`` for
bad input/voice/slot, ``UNAVAILABLE`` for a slot that is down or reloading,
``RESOURCE_EXHAUSTED`` for full queues or OOM, ``CANCELLED`` when the client
cancels (Kokoro stops at the next Result) and ``INTERNAL`` for anything else.
"""

import asyncio
import contextlib
import errno
import fcntl
import logging
import os
import pathlib
import signal
import socket
import stat
import sys
import threading
import time
from collections import Counter
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import asdict, dataclass, field

import grpc
import numpy as np
from google.protobuf.unknown_fields import UnknownFieldSet

from nexa_ml import review_spanish
from nexa_ml.audio import WHISPER_SAMPLE_RATE, decode_pcm_f32le
from nexa_ml.embed_slot import EMBED_SLOT_ID
from nexa_ml.literal_probe import LiteralReading
from nexa_ml.notify import SdNotifier
from nexa_ml.observability import InferenceTiming
from nexa_ml.pb import common_pb2, ml_pb2, ml_pb2_grpc
from nexa_ml.review import REVIEW_MAX_SECONDS, REVIEW_SLOT_ID, ProbeStage, ReplayRequest
from nexa_ml.runtime import HealthLevel, MlRuntime
from nexa_ml.slot import (
    InvalidInputError,
    ResourceExhaustedError,
    SlotSnapshot,
    SlotState,
    SlotUnavailableError,
)
from nexa_ml.speaker_slot import MIN_SPEAKER_SECONDS, SPEAKER_SLOT_ID
from nexa_ml.trial_voice import Activity
from nexa_ml.tts_slot import TTS_SLOT_ID
from nexa_ml.wake_replay import valid_base, valid_rates
from nexa_ml.whisper_slot import COMMAND_SLOT_ID, SharedWhisperAmbient, TranscribeOptions

logger = logging.getLogger(__name__)

SERVICE_NAME = "nexa-ml"
MIN_MESSAGE_BYTES = 16 * 1024 * 1024
MESSAGE_OVERHEAD_BYTES = 1024 * 1024
STOP_GRACE_S = 5.0
# sockaddr_un.sun_path: 104 bytes on Darwin/BSD, 108 on Linux (incl. NUL).
MAX_SOCKET_PATH = 103 if sys.platform == "darwin" else 107
_REPLAY_ERRORS = (AttributeError, OverflowError, TypeError, ValueError)
_SPANISH_RECIPE = ml_pb2.SPANISH_PAIR_RECIPE_ES_RNNT_160_V1
_SPANISH_RPC_MAX = 64_000  # A tighter RPC budget than the reader's physical limit.
_TRIAL_MAX_SECONDS = 7
_TRIAL_RPC_S = 2.0
_TRIAL_MODEL = "whisper-v3-turbo"
_TRIAL_OPTIONS = TranscribeOptions(
    language="es", beam_size=5, vad_filter=False, initial_prompt=None, hotwords=None
)

_LEVEL_TO_PB = {
    HealthLevel.OK: common_pb2.HEALTH_STATE_OK,
    HealthLevel.DEGRADED: common_pb2.HEALTH_STATE_DEGRADED,
    HealthLevel.UNAVAILABLE: common_pb2.HEALTH_STATE_UNAVAILABLE,
}


def _trial_options(
    runtime: MlRuntime, request: ml_pb2.TranscribeRequest, audio: np.ndarray
) -> TranscribeOptions:
    """Validate the exact signal_views recipe on the existing, low-priority lane."""
    if (
        request.language != _TRIAL_OPTIONS.language
        or request.beam_size != _TRIAL_OPTIONS.beam_size
        or request.initial_prompt
        or request.hotwords
        or len(UnknownFieldSet(request))
        or audio.min() < -1
        or audio.max() >= 1
    ):
        raise InvalidInputError("invalid signal trial input")
    # The caller already applied the transform and rounded to S16. Never
    # quantize, scale, filter or pad again in the worker.
    scaled = audio * 32768
    if not np.array_equal(scaled, np.rint(scaled)):
        raise InvalidInputError("invalid signal trial PCM")
    cfg = runtime.config
    target = runtime.ambient
    model = pathlib.Path(cfg.ambient_stt_model)
    if (
        not cfg.offline
        or not isinstance(target, SharedWhisperAmbient)
        or target.slot is not runtime.command.slot
        or cfg.ambient_stt_device != "cuda:0"
        or target.slot.device != cfg.ambient_stt_device
        or cfg.ambient_stt_compute_type != "float16"
        or target.slot.model_name != cfg.ambient_stt_model
        or (model.name if model.is_absolute() else cfg.ambient_stt_model) != _TRIAL_MODEL
    ):
        raise SlotUnavailableError("signal trial unavailable")
    return _TRIAL_OPTIONS


def _valid_activity(voice: Activity, samples: int) -> bool:
    return type(voice) is Activity and voice.valid_counts() and voice.frames == samples // 1280


def _write_replay(
    response: ml_pb2.TranscribeResponse,
    replay: ReplayRequest,
    samples: int,
    *,
    include_rates: bool,
    include_voice: bool = False,
    include_literal: bool = False,
    spanish_pair_recipe: int = 0,
) -> None:
    if replay.revoked is not None and replay.revoked.is_set():
        return
    base = replay.result
    if not valid_base(base, samples):
        raise ValueError
    response.wake_replay.CopyFrom(ml_pb2.WakeReplay(**asdict(base)))
    if include_voice:
        voice = replay.voice
        if voice is not None and _valid_activity(voice, samples):
            # Preserve valid counts, including when the optional endpoints
            # are absent or inconsistent. Never replace unknowns with zeros.
            result = ml_pb2.TrialVoice(
                recipe="silero80-v1",
                frames=voice.frames,
                voiced=voice.voiced,
                strong=voice.strong,
                longest=voice.longest,
            )
            if voice.bounds is not None and voice.valid_bounds():
                result.bounds.CopyFrom(ml_pb2.TrialVoiceBounds(**asdict(voice.bounds)))
            response.wake_replay.trial_voice.CopyFrom(result)
        return

    # Publish the complete pair atomically. A missing field on an older worker
    # or invalid optional output must leave the already validated base intact.
    rates = replay.rates
    if not include_rates or rates is None:
        return
    if not valid_rates(rates, samples):
        raise ValueError
    response.wake_replay.rates.CopyFrom(ml_pb2.WakeRates(recipe="oww-tempo-v1", **asdict(rates)))
    # Neither a legacy request nor an optional result opts into a new view.
    # Absence is different from an explicit abstention.
    if not include_literal:
        return
    writers = (_write_literal,)
    if type(spanish_pair_recipe) is int and spanish_pair_recipe == _SPANISH_RECIPE:
        writers += (_write_spanish_pair,)
    # Both optional measurements depend on the rates but are independent of
    # one another. Preserve a valid sibling even with older protobuf bindings.
    invalid = False
    for write in writers:
        if replay.revoked is None or replay.revoked.is_set():
            break
        try:
            write(response.wake_replay, replay, samples)
        except _REPLAY_ERRORS:
            invalid = True
    if invalid:
        raise ValueError


def _write_literal(wake: ml_pb2.WakeReplay, replay: ReplayRequest, samples: int) -> None:
    value = replay.literal
    if value is None:
        return
    if not (
        type(value) is LiteralReading
        and type(value.samples) is int
        and 5120 <= value.samples == samples <= 112000
        and type(value.label) is int
        and 0 <= value.label <= 4
        and type(value.band) is int
        and 0 <= value.band <= 3
        and bool(value.label) == bool(value.band)
    ):
        raise ValueError
    wake.literal_probe.CopyFrom(ml_pb2.LiteralProbe(recipe="char-es-wn9-v1", **asdict(value)))


def _write_spanish_pair(wake: ml_pb2.WakeReplay, replay: ReplayRequest, samples: int) -> None:
    pair = replay.spanish_pair
    if pair is None:
        return
    recipe = replay.spanish_pair_recipe
    if not (
        type(recipe) is int
        and recipe == _SPANISH_RECIPE
        and replay.include_rates is True
        and replay.include_literal is True
        and replay.include_voice is False
        and type(pair) is review_spanish.Pair
        and pair.valid()
        and pair.samples == samples <= _SPANISH_RPC_MAX
    ):
        raise ValueError
    # Construct before attaching so neither view can escape on its own.
    result = ml_pb2.SpanishPair(
        recipe=recipe,
        samples=samples,
        plain=ml_pb2.SpanishMarks(**pair.plain._asdict()),
        lead160=ml_pb2.SpanishMarks(**pair.lead160._asdict()),
    )
    if replay.revoked is not None and not replay.revoked.is_set():
        wake.spanish_pair.CopyFrom(result)


def _role_name(value: int) -> str:
    """Enum name for a role, tolerating unknown proto3 numeric values (never raises)."""
    known = common_pb2.Role.DESCRIPTOR.values_by_number.get(value)
    return known.name if known is not None else f"ROLE_UNKNOWN_{value}"


def _slot_health(snap: SlotSnapshot) -> ml_pb2.ModelSlotHealth:
    if snap.state is SlotState.READY:
        state = common_pb2.HEALTH_STATE_DEGRADED if snap.consecutive_failures else common_pb2.HEALTH_STATE_OK
    else:
        state = common_pb2.HEALTH_STATE_UNAVAILABLE
    return ml_pb2.ModelSlotHealth(
        slot_id=snap.slot_id,
        model_name=snap.model_name,
        device=snap.device,
        state=state,
        vram_mib=max(0, snap.vram_mib),
        consecutive_failures=snap.consecutive_failures,
    )


def _error_status(exc: Exception) -> tuple[grpc.StatusCode, str]:
    if isinstance(exc, InvalidInputError):
        return grpc.StatusCode.INVALID_ARGUMENT, str(exc)
    if isinstance(exc, SlotUnavailableError):
        return grpc.StatusCode.UNAVAILABLE, str(exc)
    if isinstance(exc, ResourceExhaustedError):
        return grpc.StatusCode.RESOURCE_EXHAUSTED, str(exc)
    return grpc.StatusCode.INTERNAL, "internal error"


@dataclass
class RpcObservation:
    timing: InferenceTiming
    started_ns: int = field(default_factory=time.perf_counter_ns)
    status: grpc.StatusCode = grpc.StatusCode.OK
    mode: str | None = None
    audio_ms: int | None = None
    input_count: int | None = None
    ttfa_ms: int | None = None
    chunks: int | None = None
    error_kind: str | None = None
    replay_status: str | None = None
    replay_ms: int | None = None

    def elapsed_ms(self) -> int:
        return (time.perf_counter_ns() - self.started_ns) // 1_000_000

    def log(self, rpc: str) -> None:
        infer_ms, inference_finished = self.timing.snapshot()
        fields = {
            "rpc": rpc,
            "slot": self.timing.slot,
            "mode": self.mode,
            "voice": self.timing.voice,
            "audio_ms": self.audio_ms,
            "input_count": self.input_count,
            "rpc_ms": self.elapsed_ms(),
            "infer_ms": infer_ms,
            "inference_finished": inference_finished,
            "ttfa_ms": self.ttfa_ms,
            "chunks": self.chunks,
            "status": self.status.name,
            "error_kind": self.error_kind,
        }
        if self.mode in ("review", "signal_trial"):
            fields.update(replay_status=self.replay_status, replay_ms=self.replay_ms)
        if self.status not in (grpc.StatusCode.OK, grpc.StatusCode.CANCELLED):
            level = logging.WARNING
        else:
            level = logging.DEBUG if rpc == "GetHealth" else logging.INFO
        # Emit fields in the message for the worker's default journal formatter.
        message = " ".join(f"{key}={value}" for key, value in fields.items())
        logger.log(level, "ml_rpc %s", message, extra=fields)


class _ProbeTally:
    """Service-local counts on the asyncio thread. Never retain requests or partial logs."""

    def __init__(self) -> None:
        self._literal: Counter[str] = Counter()
        self._spanish: Counter[str] = Counter()

    @staticmethod
    def _add(counts: Counter[str], reader: str, stage: ProbeStage, present: bool) -> None:
        if type(stage) is not ProbeStage or stage is ProbeStage.NONE:
            return
        if stage is ProbeStage.FINISHED:
            key = "measured" if present else "rejected"
        elif stage in (ProbeStage.SKIPPED, ProbeStage.LATE, ProbeStage.UNAVAILABLE):
            key = stage.value
        else:
            return
        counts[key] += 1
        if counts.total() == 32:
            values = tuple(counts[k] for k in ("skipped", "late", "unavailable", "rejected", "measured"))
            counts.clear()
            # A failed flush must not skip the sibling's observation.
            with contextlib.suppress(Exception):
                logger.info(
                    "ml_review_probes reader=%s n=32 skipped=%d late=%d "
                    "unavailable=%d rejected=%d measured=%d",
                    reader,
                    *values,
                )

    def record(
        self,
        replay: ReplayRequest,
        wake: ml_pb2.WakeReplay,
        grant: threading.Event,
        *,
        samples: int,
        spanish: bool,
    ) -> None:
        # Count opportunities with valid rates, not requests or delivered results.
        # Do not trust a stage to opt a client into an additional reader.
        if not wake.HasField("rates") or replay.revoked is not grant or grant.is_set():
            return
        remaining = replay.remaining()
        if (
            type(remaining) not in (float, int)
            or not 0 < remaining <= 18.0
            or replay.revoked is not grant
            or grant.is_set()
            or not replay._private_probes(samples)
        ):
            return
        self._add(self._literal, "literal", replay.literal_stage, wake.HasField("literal_probe"))
        if (
            spanish is True
            and replay.revoked is grant
            and not grant.is_set()
            and replay._spanish_requested(samples)
        ):
            self._add(self._spanish, "spanish", replay.spanish_stage, wake.HasField("spanish_pair"))


class MlServicer(ml_pb2_grpc.MlServiceServicer):
    """gRPC adapter over the model runtime with process-local RPC counters.

    Args:
        runtime: Slot composition root.
    """

    def __init__(self, runtime: MlRuntime) -> None:
        self._rt = runtime
        self._rpc_totals: Counter[str] = Counter()
        self._probes = _ProbeTally()

    @contextlib.asynccontextmanager
    async def _observe(
        self, context: grpc.aio.ServicerContext, rpc: str, slot: str = "unresolved"
    ) -> AsyncIterator[RpcObservation]:
        obs = RpcObservation(InferenceTiming(slot))
        try:
            yield obs
        except (asyncio.CancelledError, GeneratorExit):
            obs.status = grpc.StatusCode.CANCELLED
            obs.error_kind = "client_cancelled"
            raise
        except grpc.aio.AbortError:
            # Authorization branches set a fixed status before aborting.
            raise
        except Exception as exc:  # noqa: BLE001 - mapped to fixed status codes
            obs.status, detail = _error_status(exc)
            obs.error_kind = type(exc).__name__
            if obs.mode == "signal_trial":
                # Even a typed exception from a decoder must not echo private data.
                detail = "signal trial failed"
                obs.error_kind = obs.status.name.lower()
            if isinstance(exc, ResourceExhaustedError):
                # ModelSlot chains OOMs from the native error. Capacity limits have no cause.
                obs.error_kind = "model_oom" if exc.__cause__ is not None else "capacity_exhausted"
            await context.abort(obs.status, detail)
        finally:
            if rpc != "GetHealth":
                if obs.status == grpc.StatusCode.OK:
                    self._rpc_totals["rpc_ok"] += 1
                elif obs.status == grpc.StatusCode.CANCELLED:
                    self._rpc_totals["rpc_cancelled"] += 1
                else:
                    self._rpc_totals["rpc_errors"] += 1
            obs.log(rpc)

    async def GetHealth(
        self, request: common_pb2.Empty, context: grpc.aio.ServicerContext
    ) -> ml_pb2.MlHealthResponse:  # noqa: N802
        """Report aggregate and per-slot health without touching model threads."""
        async with self._observe(context, "GetHealth", "worker"):
            level, detail = self._rt.aggregate()
            totals = " ".join(
                f"{key}={self._rpc_totals[key]}" for key in ("rpc_ok", "rpc_errors", "rpc_cancelled")
            )
            base = common_pb2.HealthResponse(
                service=SERVICE_NAME,
                version=self._rt.version,
                state=_LEVEL_TO_PB[level],
                uptime_ms=self._rt.uptime_ms(),
                detail=f"{detail}; {totals}",
            )
            return ml_pb2.MlHealthResponse(base=base, models=[_slot_health(s) for s in self._rt.snapshots()])

    async def Transcribe(
        self, request: ml_pb2.TranscribeRequest, context: grpc.aio.ServicerContext
    ) -> ml_pb2.TranscribeResponse:  # noqa: N802
        """Route live speech and isolated private comparisons by mode."""

        async with self._observe(context, "Transcribe") as obs:
            if request.include_wake_rates and request.mode != ml_pb2.STT_MODE_REVIEW:
                raise InvalidInputError("wake rates require REVIEW")
            if request.include_literal_probe and (
                not request.include_wake_rates or self._rt.config.offline is not True
            ):
                raise InvalidInputError("literal probe requires offline REVIEW with rates")
            recipe = request.spanish_pair_recipe
            # The literal opt-in already requires offline REVIEW and both rates.
            if recipe and (
                recipe != _SPANISH_RECIPE
                or not request.include_literal_probe
                or not 4 * review_spanish.MIN_SAMPLES <= len(request.pcm_f32le) <= 4 * _SPANISH_RPC_MAX
            ):
                raise InvalidInputError("invalid Spanish review request")
            max_seconds = self._rt.config.max_audio_seconds
            trial = request.mode == ml_pb2.STT_MODE_SIGNAL_TRIAL
            if request.include_trial_voice and not trial:
                raise InvalidInputError("trial voice requires SIGNAL_TRIAL")
            if request.mode == ml_pb2.STT_MODE_COMMAND:
                obs.mode = "command"
                obs.timing.slot = COMMAND_SLOT_ID
                target = self._rt.command
                template = target
            elif request.mode == ml_pb2.STT_MODE_AMBIENT or trial:
                obs.mode = "signal_trial" if trial else "ambient"
                obs.timing.slot = "stt-ambient-pool"
                target = self._rt.ambient
                template = target.template
                if trial:
                    max_seconds = min(max_seconds, _TRIAL_MAX_SECONDS)
            elif request.mode == ml_pb2.STT_MODE_REVIEW:
                obs.mode = "review"
                obs.timing.slot = REVIEW_SLOT_ID
                target = template = self._rt.review
                max_seconds = min(max_seconds, REVIEW_MAX_SECONDS)
            else:
                raise InvalidInputError("mode must be COMMAND, AMBIENT, REVIEW or SIGNAL_TRIAL")
            audio = decode_pcm_f32le(request.pcm_f32le, request.sample_rate, max_seconds=max_seconds)
            samples = len(audio)
            obs.audio_ms = samples * 1000 // WHISPER_SAMPLE_RATE
            if trial:
                opts = _trial_options(self._rt, request, audio)
            else:
                opts = template.options(
                    language=request.language,
                    beam_size=request.beam_size,
                    initial_prompt=request.initial_prompt,
                    hotwords=request.hotwords,
                )

            def remaining() -> float | None:
                if context.done() or context.cancelled():
                    return 0.0
                rpc = context.time_remaining()
                # Include loading, queueing and inference even for older clients
                # that enforce the timeout locally without a gRPC deadline.
                elapsed_ns = time.perf_counter_ns() - obs.started_ns
                if trial:
                    local = _TRIAL_RPC_S - elapsed_ns / 1e9
                else:
                    # Brain's 18 s CPU budget. Subtract in ns to avoid rounding
                    # the last 100 ms above the reply margin.
                    local = (18_000_000_000 - elapsed_ns) / 1e9
                return local if rpc is None else min(rpc, local)

            replay = None
            revoked = None
            if request.mode == ml_pb2.STT_MODE_REVIEW:
                if request.include_wake_rates:
                    # The completion callback retains only this RPC's one-way event.
                    revoked = threading.Event()
                    context.add_done_callback(lambda _: revoked.set())
                    replay = ReplayRequest(
                        remaining,
                        include_rates=True,
                        revoked=revoked,
                        include_literal=request.include_literal_probe,
                        spanish_pair_recipe=recipe,
                    )
                else:
                    replay = ReplayRequest(remaining)
                try:
                    result = await self._rt.review.transcribe(audio, opts, timing=obs.timing, replay=replay)
                except asyncio.CancelledError:
                    if replay.revoked is not None:
                        replay.revoked.set()
                    raise
                finally:
                    obs.replay_status, obs.replay_ms = replay.status, replay.elapsed_ms
            else:
                result = await target.transcribe(audio, opts, timing=obs.timing)
            model_id = result.model_id
            if trial:
                if model_id != self._rt.config.ambient_stt_model:
                    raise SlotUnavailableError("signal trial model changed")
                model_id = pathlib.Path(model_id).name
            response = ml_pb2.TranscribeResponse(
                text=result.text,
                compression_ratio=result.compression_ratio,
                avg_logprob=result.avg_logprob,
                no_speech_prob=result.no_speech_prob,
                latency_ms=result.latency_ms,
                model_id=model_id,
            )
            if trial:
                # The GPU lane has completed and the exact Turbo response is valid.
                replay = ReplayRequest(remaining)
                if request.include_trial_voice:
                    revoked = threading.Event()
                    context.add_done_callback(lambda _: revoked.set())
                    replay.include_voice = True
                    replay.revoked = revoked
                try:
                    await self._rt.review.trial_replay(audio, replay)
                except asyncio.CancelledError:
                    if replay.revoked is not None:
                        replay.revoked.set()
                    raise
                except Exception:  # noqa: BLE001 - never lose Turbo on an optional adapter failure
                    replay.result, replay.status, replay.elapsed_ms = None, "unavailable", None
                finally:
                    obs.replay_status, obs.replay_ms = replay.status, replay.elapsed_ms
            if replay is not None and replay.result is not None:
                try:
                    _write_replay(
                        response,
                        replay,
                        samples,
                        include_rates=request.include_wake_rates,
                        include_voice=trial and request.include_trial_voice,
                        include_literal=request.include_literal_probe,
                        spanish_pair_recipe=recipe if replay.revoked is revoked else 0,
                    )
                except _REPLAY_ERRORS:
                    # Keep the text even during a mixed-version rollout.
                    obs.replay_status = "invalid_output"
                if (
                    request.mode == ml_pb2.STT_MODE_REVIEW
                    and request.include_literal_probe
                    and obs.replay_status == "ok"
                    and revoked is not None
                    and replay.revoked is revoked
                    and not revoked.is_set()
                ):
                    # A failed metric must never change the result of an RPC.
                    with contextlib.suppress(Exception):
                        self._probes.record(
                            replay,
                            response.wake_replay,
                            revoked,
                            samples=samples,
                            spanish=recipe == _SPANISH_RECIPE,
                        )
                # A cancelled or replaced grant also revokes fields already
                # written while the two independent probes were serialized.
                if revoked is not None and (replay.revoked is not revoked or revoked.is_set()):
                    response.ClearField("wake_replay")
                    obs.replay_status = "cancelled"
            return response

    async def SynthesizeStream(
        self, request: ml_pb2.SynthesizeRequest, context: grpc.aio.ServicerContext
    ) -> AsyncIterator[ml_pb2.TtsAudioChunk]:  # noqa: N802
        """Stream one chunk per Kokoro Result, then an empty ``is_final`` chunk."""
        tts = self._rt.tts
        async with self._observe(context, "SynthesizeStream", TTS_SLOT_ID) as obs:
            obs.input_count = len(request.text)
            obs.chunks = 0
            output_samples = 0
            opts = tts.options(
                text=request.text, voice=request.voice, lang_code=request.lang_code, speed=request.speed
            )
            # aclosing: on client cancel the inner generator's finally (stop flag) runs now,
            # not whenever the abandoned async generator is garbage-collected.
            async with contextlib.aclosing(tts.stream(opts, timing=obs.timing)) as chunks:
                async for pcm in chunks:
                    if obs.ttfa_ms is None:
                        obs.ttfa_ms = obs.elapsed_ms()
                    sequence = obs.chunks
                    obs.chunks += 1
                    output_samples += len(pcm)
                    obs.audio_ms = output_samples * 1000 // tts.sample_rate
                    yield ml_pb2.TtsAudioChunk(
                        sequence=sequence,
                        sample_rate=tts.sample_rate,
                        pcm_f32le=pcm.astype("<f4", copy=False).tobytes(),
                    )
            yield ml_pb2.TtsAudioChunk(sequence=obs.chunks, sample_rate=tts.sample_rate, is_final=True)

    async def EmbedSpeaker(
        self, request: ml_pb2.EmbedSpeakerRequest, context: grpc.aio.ServicerContext
    ) -> ml_pb2.SpeakerEmbeddingResponse:  # noqa: N802
        """Return the raw 192-d ECAPA vector (voice is never authority)."""

        async with self._observe(context, "EmbedSpeaker", SPEAKER_SLOT_ID) as obs:
            audio = decode_pcm_f32le(
                request.pcm_f32le,
                request.sample_rate,
                min_seconds=MIN_SPEAKER_SECONDS,
                max_seconds=self._rt.config.max_audio_seconds,
            )
            obs.audio_ms = len(audio) * 1000 // WHISPER_SAMPLE_RATE
            emb = await self._rt.speaker.embed(audio, timing=obs.timing)
            return ml_pb2.SpeakerEmbeddingResponse(
                vector=emb.vector.tolist(), encoder_model_key=emb.encoder_model_key, latency_ms=emb.latency_ms
            )

    async def EmbedText(
        self, request: ml_pb2.EmbedTextRequest, context: grpc.aio.ServicerContext
    ) -> ml_pb2.BatchEmbeddingResponse:  # noqa: N802
        """Return one 1024-d BGE-M3 vector per input text."""

        async with self._observe(context, "EmbedText", EMBED_SLOT_ID) as obs:
            obs.input_count = len(request.texts)
            out = await self._rt.embed.embed(list(request.texts), timing=obs.timing)
            return ml_pb2.BatchEmbeddingResponse(
                vectors=[ml_pb2.EmbeddingVector(values=row.tolist()) for row in out.vectors],
                model_id=out.model_id,
                latency_ms=out.latency_ms,
            )

    async def ReloadModel(
        self, request: ml_pb2.ReloadModelRequest, context: grpc.aio.ServicerContext
    ) -> common_pb2.HealthResponse:  # noqa: N802
        """Drain, unload and recreate one slot; failure leaves it ``UNAVAILABLE``.

        Administrative: the verified ``ActorContext`` from the control plane is
        mandatory (``UNAUTHENTICATED`` if absent or without subject) and must be an
        ``ROLE_OPERATOR`` holding ``PERMISSION_ADMIN_MANAGE`` (``PERMISSION_DENIED``
        otherwise). Both checks run before the slot id is resolved or logged; the
        audit log only records the canonical slot id and role, never the subject.
        """

        async with self._observe(context, "ReloadModel") as obs:
            actor = request.actor if request.HasField("actor") else None
            if actor is None or not actor.subject:
                obs.status = grpc.StatusCode.UNAUTHENTICATED
                obs.error_kind = "missing_actor"
                logger.warning("ReloadModel rejected: missing actor context")
                await context.abort(grpc.StatusCode.UNAUTHENTICATED, "actor context required")
            if (
                actor.role != common_pb2.ROLE_OPERATOR
                or common_pb2.PERMISSION_ADMIN_MANAGE not in actor.permissions
            ):
                obs.status = grpc.StatusCode.PERMISSION_DENIED
                obs.error_kind = "insufficient_permissions"
                logger.warning("ReloadModel denied for role %s", _role_name(actor.role))
                await context.abort(grpc.StatusCode.PERMISSION_DENIED, "operator with admin.manage required")
            if request.slot_id not in self._rt.slot_ids:
                raise InvalidInputError("unknown slot_id")
            obs.timing.slot = request.slot_id
            logger.info("ReloadModel %s authorized (role=ROLE_OPERATOR)", request.slot_id)
            snap = await self._rt.reload(request.slot_id)
            return common_pb2.HealthResponse(
                service=f"{SERVICE_NAME}/{snap.slot_id}",
                version=self._rt.version,
                state=_slot_health(snap).state,
                uptime_ms=self._rt.uptime_ms(),
                detail="reloaded",
            )


def remove_owned_socket(path: pathlib.Path, binding: pathlib.Path) -> bool:
    """Remove the published link only while the private gRPC binding pins its inode."""
    try:
        current = path.lstat()
        original = binding.lstat()
        if stat.S_ISSOCK(current.st_mode) and os.path.samestat(current, original):
            path.unlink()
            return True
    except FileNotFoundError:
        return False
    logger.warning("Socket path no longer holds this worker's socket; leaving it in place")
    return False


def prepare_socket_path(path: pathlib.Path) -> None:
    """Reject foreign or live endpoints and remove only a refused, owned socket."""
    if len(os.fsencode(path)) > MAX_SOCKET_PATH:
        raise ValueError(f"socket path longer than {MAX_SOCKET_PATH} bytes")
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    try:
        st = path.lstat()
    except FileNotFoundError:
        return
    if not stat.S_ISSOCK(st.st_mode) or st.st_uid != os.geteuid():
        raise ValueError("socket path exists and is not an owned socket")
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as probe:
        probe.setblocking(False)
        if probe.connect_ex(os.fspath(path)) != errno.ECONNREFUSED:
            raise ValueError("socket is in use")
    if not os.path.samestat(path.lstat(), st):
        raise ValueError("socket changed during stale check")
    path.unlink()


@dataclass
class BoundServer:
    """Keep the lock and private gRPC endpoint alive until shutdown completes."""

    server: grpc.aio.Server
    path: pathlib.Path
    binding: pathlib.Path
    lock: int | None

    async def stop(self, grace: float | None) -> None:
        """Withdraw our link before gRPC unlinks its private endpoint on stop."""
        if self.lock is None:
            return
        lock, self.lock = self.lock, None
        try:
            try:
                remove_owned_socket(self.path, self.binding)
            finally:
                await self.server.stop(grace)
        finally:
            os.close(lock)


async def start_server(runtime: MlRuntime, socket_path: pathlib.Path) -> BoundServer:
    """Publish a mode-0600 MlService without giving gRPC the public path to unlink."""
    # gRPC unlinks its bind address even if a successor has replaced that socket.
    # A private hard link also prevents inode reuse during the ownership check.
    private = socket_path.with_name(f".{socket_path.name}")
    binding = private / "s"
    if len(os.fsencode(binding)) > MAX_SOCKET_PATH:
        raise ValueError("socket path too long for private binding")
    socket_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    private.mkdir(mode=0o700, exist_ok=True)
    lock = os.open(private, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    server = None
    try:
        info = os.fstat(lock)
        if info.st_uid != os.geteuid() or stat.S_IMODE(info.st_mode) != 0o700:
            raise ValueError("worker socket directory must be private")
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError("socket is in use") from exc
        prepare_socket_path(socket_path)
        prepare_socket_path(binding)
        pcm_bytes = int(runtime.config.max_audio_seconds * WHISPER_SAMPLE_RATE * 4)
        max_bytes = max(MIN_MESSAGE_BYTES, pcm_bytes + MESSAGE_OVERHEAD_BYTES)
        server = grpc.aio.server(
            options=[
                ("grpc.max_receive_message_length", max_bytes),
                ("grpc.max_send_message_length", max_bytes),
            ]
        )
        ml_pb2_grpc.add_MlServiceServicer_to_server(MlServicer(runtime), server)
        if server.add_insecure_port(f"unix:{binding}") == 0:
            raise RuntimeError("failed to bind ml socket")
        await server.start()
        os.chmod(binding, 0o600)
        os.link(binding, socket_path, follow_symlinks=False)
        return BoundServer(server, socket_path, binding, lock)
    except BaseException:
        try:
            if server is not None:
                await server.stop(0)
        finally:
            os.close(lock)
        raise


async def serve(
    runtime: MlRuntime,
    socket_path: pathlib.Path,
    notifier: SdNotifier,
    stop_event: asyncio.Event | None = None,
) -> None:
    """Full worker lifecycle: bind, load slots, ``READY=1``, watchdog, ``STOPPING=1``.

    Args:
        runtime: Slot composition root (slots not yet loaded).
        socket_path: UDS path.
        notifier: systemd notifier (no-op off systemd).
        stop_event: Optional external stop trigger; SIGTERM/SIGINT also set it.
    """
    stop = stop_event or asyncio.Event()
    loop = asyncio.get_running_loop()

    def detach(sig: signal.Signals) -> None:
        with contextlib.suppress(NotImplementedError, RuntimeError, ValueError):
            loop.remove_signal_handler(sig)

    async def supervise(name: str, run: Callable[[], Awaitable[None]]) -> None:
        # Individual slot failures are already handled by load_all. A dead
        # supervisor must wake serve() even after a degraded startup. Cleanup
        # observes the error and exits unsuccessfully for Restart=on-failure.
        try:
            await run()
        except Exception as exc:
            stop.set()
            # Keep a bounded diagnosis. No input, path, model error text or
            # third-party exception name may reach the service journal.
            known = (TimeoutError, MemoryError, OSError, ValueError, TypeError, RuntimeError)
            kind = next((cls.__name__ for cls in known if isinstance(exc, cls)), "Other")
            logger.error("ML %s supervisor failed kind=%s", name, kind)
            raise RuntimeError(f"ML {name} task failed") from None

    async def cancel(task: asyncio.Task) -> None:
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task

    # Register each cleanup immediately. A failed bind, load or shutdown
    # callback must not leave a listener or signal hook behind.
    async with contextlib.AsyncExitStack() as cleanup:
        for sig in (signal.SIGTERM, signal.SIGINT):
            with contextlib.suppress(NotImplementedError, RuntimeError, ValueError):
                loop.add_signal_handler(sig, stop.set)
                cleanup.callback(detach, sig)
        cleanup.push_async_callback(runtime.review.wait_closed)
        cleanup.callback(runtime.close)
        if stop.is_set():
            notifier.notify("STOPPING=1")
            return

        server = await start_server(runtime, socket_path)
        cleanup.push_async_callback(server.stop, STOP_GRACE_S)
        if stop.is_set():
            notifier.notify("STOPPING=1")
            return

        watchdog = asyncio.create_task(supervise("watchdog", notifier.watchdog_loop))
        cleanup.push_async_callback(cancel, watchdog)
        loading = asyncio.create_task(supervise("loading", runtime.load_all))
        cleanup.push_async_callback(cancel, loading)
        stopping = asyncio.create_task(stop.wait())
        cleanup.push_async_callback(cancel, stopping)
        cleanup.callback(runtime.review.close)
        cleanup.callback(notifier.notify, "STOPPING=1")
        notifier.notify("STATUS=loading models")

        # A timeout leaves slow native loads running. A stop takes priority
        # even if loading completes in the same event loop turn.
        await asyncio.wait(
            {loading, stopping},
            timeout=runtime.config.startup_timeout_s,
            return_when=asyncio.FIRST_COMPLETED,
        )
        if stop.is_set():
            return
        if loading.done():
            loading.result()
        else:
            logger.error("Model loading exceeded %.0f s; serving degraded", runtime.config.startup_timeout_s)
        level, detail = runtime.aggregate()
        notifier.notify("READY=1", f"STATUS={level}: {detail}")
        logger.info("nexa-ml ready (%s: %s)", level, detail)
        await stopping
