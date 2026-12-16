"""Comparar niveles de entrada sobre señales sintéticas o verificar una corrida."""

import hashlib
import json
import math
import multiprocessing
import os
import signal
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import bridge_proof_inputs as frozen
import corpus
import experiment as exp
import mic_levels_score as score
import mic_levels_signal as audio
import phase_repeat_inputs as inventory
import wake_signal as wake
from experiment import require
from nbest import fingerprint
from phase_repeat import publish

REGISTRATION = "fdaac314d90317e91d22fcb38022ef8637fb1926"
PLAN = "0d8bb7f3b918f6a9f64732f8ca1b5f31e16b309baf1e27b79b9cb9c067e0251e"
NEAR = dict(tune=174, guard=144, holdout=70)
HEADER = dict(
    schema="nexa-synthetic-mic-levels-v1",
    synthetic_only=True,
    asr_measured=False,
    actions_measured=False,
    production_authorized_by_report=False,
)


def _pins() -> dict:
    # The module imports ORT lazily only when WakeReplay evaluates a signal.
    root = exp.ROOT / "workers/nexa-ml/src"
    sys.path.insert(0, str(root))
    try:
        from nexa_ml import wake_replay
    finally:
        sys.path.pop(0)
    require(
        Path(wake_replay.__file__).resolve() == root / "nexa_ml/wake_replay.py"
        and wake_replay.RECIPE == wake.RECIPE
        and wake_replay._FRAME == corpus.FRAME
        and wake_replay._TAIL == 10,
        "wrong_worker",
    )
    return dict(wake_replay._PINS)


def protocol() -> dict:
    """Freeze the DSP choices, labels, archived manifests and worker recipe."""
    import numpy as np

    source = wake.source()
    for name in (
        "mic_levels.py",
        "mic_levels_signal.py",
        "mic_levels_score.py",
        "MIC_LEVELS.md",
        "phase_repeat_inputs.py",
        "nbest.py",
        "phase_repeat.py",
    ):
        source["runners"]["tests-v2/voice_lab/" + name] = exp.digest(exp.LAB / name)
    plan = (
        (exp.LAB / "MIC_LEVELS.md")
        .read_bytes()
        .partition("\n## Reproducción".encode())[0]
    )
    require(hashlib.sha256(plan).hexdigest() == PLAN, "wrong_registration")
    return dict(
        registration=REGISTRATION,
        plan_sha256=PLAN,
        source=source,
        recipe=wake.RECIPE,
        weights=_pins(),
        numpy=np.__version__,
        hz=corpus.HZ,
        frame=corpus.FRAME,
        frames=wake.FRAMES,
        tail=10,
        prefix=audio.PREFIX,
        near=NEAR,
        manifests=frozen.binder.BANKS,
        levels=audio.LEVELS,
        gains=audio.GAINS,
        views=audio.VIEWS,
        groups=wake.GROUPS,
        gates=wake.GATES,
        pole=audio.POLE,
        near_full=audio.NEAR_FULL,
        workers=3,
        noise="pcg64_normal_seed_full_wav_sha256_big_endian",
        quantization="worker_trunc_clip_f32_x32767",
    )


def _checked_peaks(value: dict) -> dict:
    """Trust only pinned measured peaks and times. Reapply inclusive f32 gates."""
    ms = value["ms"]
    require(
        type(ms) in (int, float) and math.isfinite(ms) and ms >= 0, "invalid_duration"
    )
    raw = {
        h + "_" + k: value["heads"][h][k] for h in wake.GATES for k in ("peak", "frame")
    }
    return dict(ms=ms, heads=wake.scores(SimpleNamespace(recipe=wake.RECIPE, **raw)))


def observe(
    case: dict, samples, index: int, pin: str, *, model=None, saved=None
) -> dict:
    """Generate one immutable mixture per level before rotating the ten calls."""
    require(
        (model is None) != (saved is None) and case["profile"] == "near", "wrong_view"
    )
    require(
        type(case["samples"]) is int and case["end"] <= case["samples"], "wrong_end"
    )
    mixes, meta = audio.mixtures(samples, case["onset"], case["end"], case["sha256"])
    views = {}
    for name in audio.order(index):
        signal, info = audio.view(samples, mixes, name)
        if name != "original":
            require(
                info["mix_f64le_sha256"] == meta["levels"][name[0]]["mix_f64le_sha256"],
                "changed_mix",
            )
        if saved is None:
            result = wake.evaluate(model, signal)
            require(
                hashlib.sha256(signal.astype("<f4", copy=False).tobytes()).hexdigest()
                == info["f32le_sha256"],
                "changed_signal",
            )
        else:
            result = _checked_peaks(saved["views"][name])
        views[name] = info | result
    row = dict(
        index=index,
        protocol_sha256=pin,
        id=case["id"],
        sha256=case["sha256"],
        group=wake.group(case),
        profile=case["profile"],
        mixing=meta,
        order=list(views),
        views=views,
    )
    row["row_sha256"] = fingerprint(row)
    if saved is not None:
        require(fingerprint(row) == fingerprint(saved), "changed_observation")
    return row


def _bank(path: Path) -> tuple:
    cases, info = frozen.bank(path)
    selected = [c for c in cases.values() if c["profile"] == "near"]
    require(
        len(selected) == NEAR[path.name] and info["cases"] == len(cases),
        "wrong_near_count",
    )
    return selected, info


def _series(bank: Path, work: Path, pin: str, *, assets=None, saved=None) -> dict:
    import numpy as np

    selected, info = _bank(bank)
    path = work / (bank.name + ".jsonl")
    model = None
    require(not path.is_symlink(), "symlink")
    if saved is None:
        model, paths, meta = wake.runtime(assets)
        stamps = exp.stamps(paths)
        cold = wake.evaluate(model, np.zeros(wake.SAMPLES, dtype=np.float32))
    else:
        require(exp.digest(path) == saved["rows_sha256"], "wrong_rows")
        cold = _checked_peaks(saved["warmup"])
        meta = saved["runtime"]
    require(
        meta["recipe"] == wake.RECIPE
        and meta["sha256"] == _pins()
        and meta["numpy"] == np.__version__
        and isinstance(meta["onnxruntime"], str)
        and meta["onnxruntime"]
        and isinstance(meta["python"], str),
        "wrong_weights",
    )
    rows = []
    with path.open("x" if saved is None else "r", encoding="utf8") as stream:
        for i, case in enumerate(selected):
            original = wake.reference(bank, case)
            prior = None if saved is None else inventory.parse(stream.readline())
            row = observe(case, original, i, pin, model=model, saved=prior)
            if saved is None:
                stream.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
                if (i + 1) % 25 == 0:
                    print(bank.name, i + 1, len(selected), flush=True)
            rows.append(row)
        if saved is not None:
            require(not stream.read(1), "extra_row")
    if saved is None:
        require(
            stamps == exp.stamps(paths)
            and all(exp.digest(p) == meta["sha256"][k] for k, p in paths.items()),
            "weights_changed",
        )
    report = dict(
        inputs=info,
        runtime=meta,
        warmup=cold,
        rows_sha256=exp.digest(path),
        **score.report(rows),
    )
    if saved is not None:
        require(fingerprint(report) == fingerprint(saved), "wrong_metrics")
    return report


def _worker(bank: Path, assets: Path, work: Path, pin: str) -> tuple[int, dict]:
    return os.getpid(), _series(bank, work, pin, assets=assets)


def parallel(banks: list[Path], assets: Path, work: Path, pin: str) -> dict:
    """Each bank owns a separate spawned Python process and a cold CPU lane."""
    context = multiprocessing.get_context("spawn")
    jobs = {}
    with ExitStack() as stack:
        for bank in banks:
            pool = stack.enter_context(
                ProcessPoolExecutor(max_workers=1, mp_context=context)
            )
            jobs[bank.name] = pool.submit(_worker, bank, assets, work, pin)
        results = {k: job.result() for k, job in jobs.items()}
    require(
        len({pid for pid, _ in results.values()} | {os.getpid()}) == 4, "worker_reused"
    )
    return {k: r for k, (_, r) in results.items()}


def execute(
    banks: list[Path], assets: Path | None, work: Path, saved: dict | None
) -> dict:
    """Reread complete banks and code identities before publishing a decision."""
    recipe = protocol()
    pin = fingerprint(recipe)
    if saved is None:
        results = parallel(banks, assets, work, pin)
    else:
        require(
            saved["protocol_sha256"] == pin == fingerprint(saved["protocol"])
            and saved["banks"].keys() == NEAR.keys(),
            "wrong_protocol",
        )
        results = {
            p.name: _series(p, work, pin, saved=saved["banks"][p.name]) for p in banks
        }
    for bank in banks:
        report = results[bank.name]
        require(
            report["runtime"] == results["tune"]["runtime"]
            and _bank(bank)[1] == report["inputs"]
            and exp.digest(work / (bank.name + ".jsonl")) == report["rows_sha256"],
            "inputs_changed",
        )
    require(fingerprint(protocol()) == pin, "source_changed")
    criterion = score.criterion(results)
    if saved is not None:
        require(
            fingerprint(criterion) == fingerprint(saved["criterion"]), "wrong_decision"
        )
    return dict(
        protocol=recipe, protocol_sha256=pin, banks=results, criterion=criterion
    )


def run(args) -> dict:
    """Only a new, external output is writable. Verification is read-only."""
    paths = [getattr(args, s) for s in wake.BANKS]
    require(
        all(
            not p.is_symlink() and p.name == s
            for p, s in zip(paths, wake.BANKS, strict=True)
        )
        and not args.output.is_symlink(),
        "wrong_paths",
    )
    banks = [exp.outside(p) for p in paths]
    target = exp.outside(args.output)
    assets = exp.outside(args.assets) if args.assets else None
    require(
        all(
            not target.is_relative_to(p) and not p.is_relative_to(target)
            for p in [*banks, *([assets] if assets else [])]
        ),
        "overlap",
    )
    if args.verify is not None:
        if assets is not None:
            for name, expected in _pins().items():
                folder = (
                    "review-models" if name == "probe-12.onnx" else "models/wakeword"
                )
                path = assets / folder / name
                require(
                    path == exp.outside(path) and exp.digest(path) == expected,
                    "wrong_weights",
                )
        index = target / "run.json"
        saved = inventory.checked(index, args.verify)
        require(
            saved["state"] == "complete"
            and all(
                type(saved[k]) is type(v) and saved[k] == v for k, v in HEADER.items()
            ),
            "wrong_report",
        )
        verified = execute(banks, assets, target, saved)
        require(exp.digest(index) == args.verify, "changed_report")
        return dict(state="verified", criterion=verified["criterion"], **HEADER)
    require(assets and target.parent.is_dir(), "assets_required")
    target.mkdir(mode=0o700)
    reservation = target.lstat()
    start = dict(started_utc=datetime.now(UTC).isoformat(), **HEADER)
    with tempfile.TemporaryDirectory(dir=target.parent, prefix=".mic-levels-") as temp:
        work = Path(temp) / "series"
        work.mkdir(mode=0o700)
        try:
            result = execute(banks, assets, work, None)
            publish(
                work,
                target,
                reservation,
                start
                | result
                | dict(state="complete", completed_utc=datetime.now(UTC).isoformat()),
            )
        except (Exception, KeyboardInterrupt):
            failure = Path(temp) / "failure"
            failure.mkdir(mode=0o700)
            publish(failure, target, reservation, start | dict(state="error"))
            raise
    return dict(state="complete", sha256=exp.digest(target / "run.json"), **HEADER)


def main(argv: list[str] | None = None) -> int:
    parser = exp.Parser(description=__doc__, allow_abbrev=False)
    parser.add_argument("output", type=Path)
    for name in wake.BANKS:
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--assets", type=Path)
    parser.add_argument("--verify", metavar="RUN_SHA256")
    args = parser.parse_args(argv)
    original, mask = os.environ.copy(), os.umask(0o077)
    try:
        env = exp.environment()
        os.environ.clear()
        os.environ.update(
            env,
            OMP_NUM_THREADS="1",
            OPENBLAS_NUM_THREADS="1",
            MKL_NUM_THREADS="1",
            VECLIB_MAXIMUM_THREADS="1",
        )
        print(json.dumps(run(args), sort_keys=True))
        return 0
    except (Exception, KeyboardInterrupt):
        print("No se pudo validar el ensayo de niveles sintéticos.", file=sys.stderr)
        return 2
    finally:
        os.environ.clear()
        os.environ.update(original)
        os.umask(mask)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, exp.terminate)
    sys.exit(main())
