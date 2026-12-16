"""AC4-D. Optional signal-trial voice summary over a fresh private Unix socket."""

from __future__ import annotations

import asyncio
import logging
import os
import re
import signal
import stat
import sys
import tempfile
import time
from collections.abc import Callable
from pathlib import Path

import experiment as exp
import recognize
import signal_rpc as sr
import trial_voice_rpc_inputs as inputs
import trial_voice_rpc_score as score
from experiment import Invalid, require
from fresh_bank import publish
from hybrid_run import encode, sha
from phase_repeat_inputs import parse


class Arm:
    """Reuse the original request and deadlines. Only B asks for activity."""

    def __init__(self, stub, enabled):
        self.stub, self.enabled = stub, enabled

    async def Transcribe(self, request, *, timeout):
        request.include_trial_voice = self.enabled
        return await self.stub.Transcribe(request, timeout=timeout)


async def exercise(
    stub: sr.rpc.MlServiceStub,
    refs: list[inputs.Reference],
    sample: Callable[[str], None],
) -> dict:
    """Run the two warm-ups and the frozen pair schedule on one channel."""
    first = refs[0]
    baseline = score.warmup(first, *await sr.call(stub, first.pcm, warmup=True))
    arms = {"A": Arm(stub, False), "B": Arm(stub, True)}

    async def run(i, order):
        ref = refs[i]
        calls = {}
        for key in order:
            calls[key] = await sr.call(arms[key], ref.pcm)
        return score.pair(ref, i, order, calls)

    warm = await run(0, "AB")
    await asyncio.to_thread(sample, "warm")
    rows = [await run(i, inputs.order(i)) for i in range(len(refs))]
    await asyncio.to_thread(sample, "end")
    return dict(review=baseline, warm=warm, pairs=rows)


def config(models: Path) -> sr.MlConfig:
    """Use the same offline shared slot as SIGNAL_RPC."""
    turbo = str(models / sr.nbest.MODEL)
    return sr.MlConfig(
        command_stt_model=turbo,
        ambient_stt_model=turbo,
        command_stt_device="cuda:0",
        ambient_stt_device="cuda:0",
        command_stt_compute_type="float16",
        ambient_stt_compute_type="float16",
        ambient_stt_workers=1,
        models_dir=str(models),
        paths_models_dir=str(models),
        offline=True,
        speaker_encoder_device="cpu",
        tts_device="cpu",
    )


async def worker(refs: list[inputs.Reference], models: Path) -> dict:
    """Measure one isolated worker without connecting to a running service."""
    require(
        sys.platform == "linux" and os.environ.get("CUDA_VISIBLE_DEVICES") == "0",
        "ac4d_gpu",
    )
    cfg = config(models)
    rt = sr.runtime.MlRuntime(cfg, sr.runtime.real_loaders(cfg))
    gpu = {}

    def sample(key):
        gpu[key] = recognize.gpu_mib()

    log = sr.server.logger
    diag = sr.Diagnostics()
    level, propagate = log.level, log.propagate
    log.addHandler(diag)
    log.setLevel(logging.INFO)
    log.propagate = False
    try:
        require(cfg.offline and rt.command.slot is rt.ambient.slot, "ac4d_shared")
        await asyncio.to_thread(sample, "before")
        start = time.perf_counter_ns()
        await rt.command.slot.load()
        load_ns = time.perf_counter_ns() - start
        await asyncio.to_thread(sample, "loaded")
        with tempfile.TemporaryDirectory(dir="/tmp", prefix="ac4d-") as directory:
            root = Path(directory)
            sock = root / "s"
            require(
                stat.S_IMODE(root.stat().st_mode) == 0o700 and not sock.exists(),
                "ac4d_dir",
            )
            service = await sr.server.start_server(rt, sock)
            try:
                require(
                    sock.is_socket() and stat.S_IMODE(sock.stat().st_mode) == 0o600,
                    "ac4d_socket",
                )
                async with sr.grpc.aio.insecure_channel(
                    f"unix:{sock}", options=(("grpc.enable_http_proxy", 0),)
                ) as channel:
                    results = await exercise(
                        sr.rpc.MlServiceStub(channel), refs, sample
                    )
            finally:
                await service.stop(0)
    finally:
        log.removeHandler(diag)
        log.setLevel(level)
        log.propagate = propagate
        rt.close()
        await rt.review.wait_closed()
    return dict(
        **results,
        load_ns=load_ns,
        gpu_mib=gpu,
        diagnostics=dict(statuses=dict(diag.statuses), times_ms=diag.times),
    )


def report(
    meta: dict, reference_sha256: str, refs: list[inputs.Reference], observed: dict
) -> dict:
    """Rebuild a deterministic report from sealed transport observations."""
    return dict(
        schema="nexa-synthetic-trial-voice-rpc-v1",
        synthetic_only=True,
        production_authorized_by_report=False,
        origin=meta,
        reference_sha256=reference_sha256,
        settings=dict(
            profiles=inputs.PROFILES,
            indices=list(sr.INDICES),
            epsilon=sr.EPS,
            voice_recipe="silero80-v1",
            review_s=120,
            trial_s=2,
            replay_s=inputs.review._TRIAL_REPLAY_MAX_S,
            voice_s=inputs.review._TRIAL_VOICE_MAX_S,
            margin_s=inputs.review._REPLY_MARGIN_S,
            warm_order="AB",
            even_order="AB",
            odd_order="BA",
            beam=5,
        ),
        observations=observed,
        summary=score.summarize(observed, refs),
    )


def read(path: Path, digest: str) -> bytes:
    """Read a private single-link report and check the external seal."""
    require(
        re.fullmatch("[a-f0-9]{64}", digest)
        and path.is_file()
        and path == exp.outside(path)
        and stat.S_IMODE(path.stat().st_mode) == 0o600
        and path.stat().st_nlink == 1
        and 0 < path.stat().st_size < 2**20,
        "ac4d_report",
    )
    raw = path.read_bytes()
    require(sha(raw) == digest, "ac4d_seal")
    return raw


def run(root: Path, output: Path, verify: str | None = None) -> str:
    """Measure once or recheck CPU references and the sealed report."""
    require(
        output.parent == root
        and output == exp.outside(output)
        and not output.is_symlink()
        and re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,95}\.json", output.name)
        and (verify is not None or not output.exists()),
        "ac4d_destination",
    )
    saved = read(output, verify) if verify is not None else None
    bank = inputs.load(root)
    if saved is not None:
        previous = parse(saved)
        require(
            encode(previous) == saved and previous["origin"] == bank.meta, "ac4d_origin"
        )
    refs, times, pin = inputs.references(bank, timed=saved is None)
    if saved is None:
        observed = dict(**asyncio.run(worker(refs, bank.models)), direct_ns=times)
    else:
        observed = previous["observations"]
    raw = encode(report(bank.meta, pin, refs, observed))
    after = inputs.load(root)
    require(after.meta == bank.meta and after.stamps == bank.stamps, "ac4d_changed")
    if saved is None:
        require(0 < len(raw) < 2**20, "ac4d_size")
        publish(output, raw)
    else:
        require(raw == saved, "ac4d_mismatch")
    digest = sha(raw)
    require(read(output, digest) == raw, "ac4d_publish")
    return digest


def main(argv: list[str] | None = None) -> int:
    """Emit only the report digest or a closed error code."""
    parser = exp.Parser(description=__doc__, allow_abbrev=False)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--verify")
    original = os.environ.copy()
    mask = os.umask(0o077)
    try:
        args = parser.parse_args(argv)
        require(
            sys.platform == "linux"
            and (args.verify is not None or original.get("CUDA_VISIBLE_DEVICES") == "0")
            and original.get("OMP_NUM_THREADS") == "2"
            and original.get("OPENBLAS_NUM_THREADS") == "1",
            "ac4d_environment",
        )
        clean = exp.environment()
        os.environ.clear()
        os.environ.update(
            clean, CUDA_VISIBLE_DEVICES=original.get("CUDA_VISIBLE_DEVICES", "")
        )
        print(run(**vars(args)))
        return 0
    except Invalid as exc:
        code = str(exc)
        print(
            code if re.fullmatch("[a-z0-9_]{1,64}", code) else "ac4d_invalid",
            file=sys.stderr,
        )
    except (Exception, KeyboardInterrupt):
        print("ac4d_incomplete", file=sys.stderr)
    finally:
        os.environ.clear()
        os.environ.update(original)
        os.umask(mask)
    return 2


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, exp.terminate)
    sys.exit(main())
