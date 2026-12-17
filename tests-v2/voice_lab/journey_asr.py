"""FJ1-R. One offline COMMAND model and one private Unix RPC for synthetic runs."""

import asyncio
import fcntl
import math
import os
import re
import stat
import sys
import tempfile
import time
from collections import Counter
from contextlib import asynccontextmanager, contextmanager
from copy import deepcopy
from pathlib import Path

import grpc
from google.protobuf.message import DecodeError
from google.protobuf.unknown_fields import UnknownFieldSet

import experiment as exp
import journey_asr_worker as worker
from experiment import require
from verifier_io import encode, sha

RATE = 16000
BEAM = 5
QUALITY = ("compression_ratio", "avg_logprob", "no_speech_prob")
OPTIONS = (
    "pcm_sha256",
    "pcm_bytes",
    "sample_rate",
    "mode",
    "language",
    "beam_size",
    "initial_prompt_chars",
    "hotwords_chars",
    "initial_prompt_sha256",
    "hotwords_sha256",
    "include_wake_rates",
    "include_trial_voice",
)
RESULT = ("worker_ms", "model_id", "text_sha256", *QUALITY)


def describe(request):
    return dict(
        pcm_sha256=sha(request.pcm_f32le),
        pcm_bytes=len(request.pcm_f32le),
        sample_rate=request.sample_rate,
        mode=request.mode,
        language="es" if request.language == "es" else None,
        beam_size=request.beam_size,
        initial_prompt_chars=len(request.initial_prompt),
        hotwords_chars=len(request.hotwords),
        initial_prompt_sha256=sha(request.initial_prompt.encode()),
        hotwords_sha256=sha(request.hotwords.encode()),
        include_wake_rates=request.include_wake_rates,
        include_trial_voice=request.include_trial_voice,
    )


class Service:
    """Snapshots are independent copies, in RPC arrival order, excluding warmup."""

    def __init__(self, path, runtime, identity, load_ns):
        from nexa_ml.server import MlServicer

        self.path = path
        self._adapter = MlServicer(runtime)
        self._lane = runtime.command.slot
        self._identity = identity
        self._load_ns = load_ns
        self._warmup = None
        self._calls = []

    def snapshot(self):
        statuses = Counter(r["status"] for r in self._calls)
        counts = dict(
            ok=statuses["OK"],
            cancelled=statuses["CANCELLED"],
            pending=statuses["PENDING"],
        )
        counts["error"] = len(self._calls) - sum(counts.values())
        return dict(
            schema="nexa-synthetic-journey-command-asr-v1",
            identity=deepcopy(self._identity),
            load_ns=self._load_ns,
            warmup=deepcopy(self._warmup),
            calls=[dict(r) for r in self._calls],
            inflight=self._lane.inflight,
            counts=counts,
        )

    async def _transcribe(self, payload, context):
        # Parse inside the handler to account for malformed protobufs too.
        from nexa_ml.pb import ml_pb2 as pb

        start = time.perf_counter_ns()
        row = dict(
            index=len(self._calls),
            status="PENDING",
            elapsed_ns=None,
            **dict.fromkeys((*OPTIONS, *RESULT)),
        )
        self._calls.append(row)
        try:
            try:
                request = pb.TranscribeRequest.FromString(payload)
            except DecodeError:
                await context.abort(
                    grpc.StatusCode.INVALID_ARGUMENT, "invalid protobuf"
                )
            row.update(describe(request))
            if (
                request.mode != pb.STT_MODE_COMMAND
                or request.language != "es"
                or request.beam_size != BEAM
                or request.initial_prompt
                or request.hotwords
                or request.include_wake_rates
                or request.include_trial_voice
                or len(UnknownFieldSet(request))
            ):
                await context.abort(
                    grpc.StatusCode.INVALID_ARGUMENT, "expected FJ1-R COMMAND"
                )
            # Production validates and decodes this exact PCM, then writes the
            # actual scores to the protobuf float fields (already rounded to f32).
            reply = await self._adapter.Transcribe(request, context)
            if (
                reply.model_id != worker.MODEL
                or reply.HasField("wake_replay")
                or not all(math.isfinite(getattr(reply, key)) for key in QUALITY)
            ):
                await context.abort(grpc.StatusCode.INTERNAL, "invalid command result")
            row.update(
                status="OK",
                model_id=reply.model_id,
                worker_ms=reply.latency_ms,
                text_sha256=sha(reply.text.encode()),
                **{k: getattr(reply, k) for k in QUALITY},
            )
            return reply
        except (asyncio.CancelledError, GeneratorExit):
            row["status"] = "CANCELLED"
            raise
        except grpc.aio.AbortError:
            row["status"] = (context.code() or grpc.StatusCode.UNKNOWN).name
            raise
        except Exception:
            row["status"] = "INTERNAL"
            await context.abort(grpc.StatusCode.INTERNAL, "command failed")
        finally:
            row["elapsed_ns"] = time.perf_counter_ns() - start

    async def _warm(self):
        from nexa_ml.pb import ml_pb2 as pb, ml_pb2_grpc

        request = pb.TranscribeRequest(
            pcm_f32le=bytes(RATE * 4),
            sample_rate=RATE,
            language="es",
            mode=pb.STT_MODE_COMMAND,
            beam_size=BEAM,
        )
        async with grpc.aio.insecure_channel(f"unix:{self.path}") as client:
            reply = await ml_pb2_grpc.MlServiceStub(client).Transcribe(
                request, timeout=30
            )
        require(
            len(self._calls) == 1
            and self._calls[0]["status"] == "OK"
            and describe(request).items() <= self._calls[0].items()
            and self._calls[0]["text_sha256"] == sha(reply.text.encode()),
            "fj_asr_warmup",
        )
        self._warmup = self._calls.pop()
        self._warmup["index"] = -1


@contextmanager
def directory(runtime: Path):
    require(
        runtime.parent in (Path("/tmp"), Path("/tmp").resolve())
        and re.fullmatch(r"fj1-[A-Za-z0-9_-]{8}", runtime.name),
        "fj_asr_directory",
    )
    fd = os.open(runtime, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        info = os.fstat(fd)
        require(
            info.st_uid == os.getuid() == os.geteuid()
            and stat.S_IMODE(info.st_mode) == 0o700
            and not os.listdir(fd)
            and os.path.samestat(runtime.lstat(), info),
            "fj_asr_private",
        )
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield fd
    finally:
        os.close(fd)


@asynccontextmanager
async def endpoint(service, fd, config):
    from nexa_ml import server
    from nexa_ml.pb import ml_pb2 as pb

    path = service.path
    binding = path.with_name(".asr.bind")
    require(
        os.path.samestat(path.parent.lstat(), os.fstat(fd))
        and not os.path.lexists(path)
        and not os.path.lexists(binding)
        and max(len(os.fsencode(p)) for p in (path, binding)) <= server.MAX_SOCKET_PATH,
        "fj_asr_location",
    )
    size = max(
        server.MIN_MESSAGE_BYTES,
        int(config.max_audio_seconds * RATE * 4) + server.MESSAGE_OVERHEAD_BYTES,
    )
    rpc = grpc.aio.server(
        options=[
            ("grpc.max_receive_message_length", size),
            ("grpc.max_send_message_length", size),
        ]
    )
    # Do not register GetHealth, ReloadModel, embeddings, or any other method.
    methods = {
        "Transcribe": grpc.unary_unary_rpc_method_handler(
            service._transcribe,
            response_serializer=pb.TranscribeResponse.SerializeToString,
        )
    }
    name = pb.DESCRIPTOR.services_by_name["MlService"].full_name
    rpc.add_generic_rpc_handlers((grpc.method_handlers_generic_handler(name, methods),))
    rpc.add_registered_method_handlers(name, methods)
    bound = None
    try:
        require(rpc.add_insecure_port(f"unix:{binding}") != 0, "fj_asr_bind")
        await rpc.start()
        os.chmod(binding, 0o600)
        # gRPC unlinks its own address on stop. Publish a hard link so a
        # replacement of the public socket is never unlinked by this server.
        bound = server.BoundServer(rpc, path, binding, os.dup(fd))
        os.link(binding, path, follow_symlinks=False)
        info = path.lstat()
        require(
            stat.S_ISSOCK(info.st_mode)
            and stat.S_IMODE(info.st_mode) == 0o600
            and info.st_uid == os.getuid()
            and os.path.samestat(info, binding.lstat()),
            "fj_asr_socket",
        )
        yield
    finally:
        if bound is not None:
            await bound.stop(0)
        else:
            await rpc.stop(0)


@asynccontextmanager
async def serve(root: Path, runtime: Path):
    """Use an existing empty /tmp/fj1-xxxxxxxx (0700). Caller owns the directory."""
    with directory(runtime) as fd:
        async with worker.command(root) as (target, identity, elapsed):
            service = Service(runtime / "asr.sock", target, identity, elapsed)
            async with endpoint(service, fd, target.config):
                await service._warm()
                yield service


async def check(root):
    with tempfile.TemporaryDirectory(prefix="fj1-", dir="/tmp") as tmp:
        async with serve(root, Path(tmp)) as service:
            return service.snapshot()


def main():
    parser = exp.Parser(description=__doc__, allow_abbrev=False)
    parser.add_argument("root", type=Path)
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    try:
        if args.preflight:
            result, _ = worker.inventory(args.root)
            worker.config(args.root)
        else:
            result = asyncio.run(check(args.root))
        sys.stdout.buffer.write(encode(result))
    except exp.Invalid as error:
        accepted = {
            "fj_asr_environment",
            "fj_asr_root",
            "fj_asr_packages",
            "fj_asr_import",
            "fj_asr_config",
            "fj_asr_decoder",
            "fj_asr_socket",
            "fj_asr_warmup",
            "fj_asr_drift",
            "fj_asr_bind",
            "fj_asr_unload",
            "si1_model_path",
            "si1_weights",
            "missing_model_or_runtime",
            "empty_model_bundle",
        }
        reason = error.args[0] if len(error.args) == 1 else None
        print(
            "FJ1-R ASR",
            reason if type(reason) is str and reason in accepted else "unavailable",
            file=sys.stderr,
        )
        return 1
    except (Exception, SystemExit):
        print("FJ1-R ASR unavailable", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
