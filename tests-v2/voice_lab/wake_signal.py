"""Offline stereo-independent sensitivity test on registered synthetic WAVs only."""

from __future__ import annotations

import hashlib
import io
import json
import math
import multiprocessing
import os
import struct
import sys
import tempfile
import time
import wave
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

import bridge_proof_inputs as frozen
import corpus
import experiment as exp
import measure
import signal_views as dsp
from experiment import require

PREREGISTRATION = "50a91dca7a2563053323b6bd1bf3b2c1fe5dab6f"
BANKS = ("tune", "guard", "holdout")
GROUPS = ("request", "addressed_control", "unaddressed")
VIEWS = ("neutral", "peak", "hp100")
FRAMES = 87
SAMPLES = FRAMES * corpus.FRAME
RECIPE = "oww-p12-v1"


def f32(value):
    return struct.unpack("<f", struct.pack("<f", value))[0]


GATES = {"primary": f32(0.40), "probe": f32(0.90)}


def source():
    s = exp.source()
    for path in (
        "tests-v2/voice_lab/wake_signal.py",
        "tests-v2/voice_lab/WAKE_SIGNAL.md",
        "tests-v2/voice_lab/signal_views.py",
        "tests-v2/voice_lab/bridge_proof_inputs.py",
        "tests-v2/voice_lab/rebind_reads.py",
        "tests-v2/voice_lab/ctc_crops.py",
        "workers/nexa-ml/src/nexa_ml/wake_replay.py",
        "workers/nexa-ml/src/nexa_ml/offline.py",
    ):
        s["runners"][path] = exp.digest(exp.ROOT / path)
    return s


def reference(bank, case):
    """Hash the same bytes we subsequently decode, never a pathname alone."""
    import numpy as np

    key = case["id"]
    require(Path(key).name == key, "bad_case_key")
    path = bank / (key + ".wav")
    require(not path.is_symlink() and path.is_file(), "missing_wave")
    data = path.read_bytes()
    require(hashlib.sha256(data).hexdigest() == case["sha256"], "changed_wave")
    with wave.open(io.BytesIO(data)) as stream:
        require(
            stream.getnchannels() == 1
            and stream.getsampwidth() == 2
            and stream.getframerate() == corpus.HZ
            and stream.getnframes() == case["samples"] >= SAMPLES
            and 0 <= case["onset"] < SAMPLES,
            "wrong_window",
        )
        pcm = stream.readframes(SAMPLES)
    require(len(pcm) == SAMPLES * 2, "short_input")
    return np.frombuffer(pcm, "<i2").astype(np.float32) / 32768


def group(case):
    named, request = case["named"], case["request"]
    require(type(named) is bool and type(request) is bool, "missing_label")
    require(not request or named, "unnamed_request")
    return "request" if request else "addressed_control" if named else "unaddressed"


def scores(result):
    require(result is not None and result.recipe == RECIPE, "replay_failed")
    heads = {}
    for head, cut in GATES.items():
        peak = getattr(result, head + "_peak")
        frame = getattr(result, head + "_frame")
        require(
            type(peak) is float
            and 0 <= peak <= 1
            and peak == f32(peak)
            and type(frame) is int
            and 1 <= frame <= FRAMES + 10,
            "invalid_peak",
        )
        heads[head] = dict(peak=peak, frame=frame, crossed=peak >= cut)
    return heads


def evaluate(model, samples):
    started = time.perf_counter_ns()
    result = model.evaluate(samples)
    elapsed = (time.perf_counter_ns() - started) / 1_000_000
    require(math.isfinite(elapsed) and elapsed >= 0, "bad_duration")
    return dict(ms=elapsed, heads=scores(result))


def observe(model, case, samples, index):
    import numpy as np

    require(
        samples.shape == (SAMPLES,) and samples.dtype == np.float32,
        "wrong_pcm",
    )
    dsp.pcm_units(samples)
    pos = index % len(VIEWS)
    views = {}
    original = samples.copy()
    for name in VIEWS[pos:] + VIEWS[:pos]:
        if name == "neutral":
            signal, gain = samples.copy(), 1.0
        else:
            signal, gain = dsp.transform(samples, name)
        before = signal.astype("<f4", copy=False).tobytes()
        require(len(before) == 4 * SAMPLES, "changed_duration")
        record = evaluate(model, signal)
        require(
            before == signal.astype("<f4", copy=False).tobytes()
            and np.array_equal(original, samples),
            "modified_input",
        )
        record.update(gain=float(gain), pcm_sha256=hashlib.sha256(before).hexdigest())
        views[name] = record
    return dict(
        id=case["id"],
        sha256=case["sha256"],
        group=group(case),
        profile=case["profile"],
        end_outside=case["end"] > SAMPLES,
        order=list(views),
        views=views,
    )


def summarize(rows):
    result = dict(
        n=len(rows),
        end_outside=sum(r["end_outside"] for r in rows),
        views={},
    )
    for view in VIEWS:
        metric = dict(ms=measure.percentiles([r["views"][view]["ms"] for r in rows]))
        for head in GATES:
            pairs = [
                (
                    r["views"]["neutral"]["heads"][head],
                    r["views"][view]["heads"][head],
                )
                for r in rows
            ]
            cross = sum(b["crossed"] for _, b in pairs)
            gained = sum(b["crossed"] and not a["crossed"] for a, b in pairs)
            lost = sum(a["crossed"] and not b["crossed"] for a, b in pairs)
            require(
                cross == sum(a["crossed"] for a, _ in pairs) + gained - lost,
                "inconsistent_delta",
            )
            metric[head] = dict(
                crossed=cross,
                gained=gained,
                lost=lost,
                shifted=sum(a["frame"] != b["frame"] for a, b in pairs),
                tail_peak=sum(b["frame"] > FRAMES for _, b in pairs),
                tail_above=sum(b["crossed"] and b["frame"] > FRAMES for _, b in pairs),
            )
        result["views"][view] = metric
    return result


def by_group(rows):
    groups = {
        name: summarize([r for r in rows if r["group"] == name]) for name in GROUPS
    }
    require(sum(g["n"] for g in groups.values()) == len(rows), "unknown_group")
    return groups


def decision(banks, head, view):
    require(set(banks) == set(BANKS), "incomplete_evidence")
    require(head in GATES and view in VIEWS[1:], "unknown_setting")
    gains, lost, new, addressed = {}, 0, 0, 0
    for bank, item in banks.items():
        groups = item["groups"]
        pos = groups["request"]["views"][view][head]
        gains[bank] = pos["gained"]
        lost += pos["lost"]
        new += groups["unaddressed"]["views"][view][head]["gained"]
        addressed += groups["addressed_control"]["views"][view][head]["gained"]
    eligible = gains["tune"] > 0 and gains["holdout"] > 0 and not (lost or new)
    return dict(
        request_gains=gains,
        lost_requests=lost,
        new_unaddressed=new,
        new_addressed_controls=addressed,
        additional_lab_test_only=eligible,
    )


def runtime(assets):
    sys.path.insert(0, str(exp.ROOT / "workers/nexa-ml/src"))
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    import numpy as np
    import onnxruntime as ort
    from nexa_ml import wake_replay

    require(
        Path(wake_replay.__file__).resolve()
        == exp.ROOT / "workers/nexa-ml/src/nexa_ml/wake_replay.py"
        and wake_replay.RECIPE == RECIPE,
        "unexpected_runner",
    )
    models = assets / "models"
    pins = wake_replay._PINS
    files = {
        k: (assets / "review-models" if k == "probe-12.onnx" else models / "wakeword")
        / k
        for k in pins
    }
    require(
        all(p.resolve() == p and exp.digest(p) == pins[k] for k, p in files.items()),
        "unverified_models",
    )
    meta = dict(
        sha256=dict(pins),
        onnxruntime=ort.__version__,
        numpy=np.__version__,
        python=sys.version.split()[0],
        recipe=RECIPE,
    )
    return wake_replay.WakeReplay(models), files, meta


def execute(bank, assets, dest):
    import numpy as np

    cases, info = frozen.bank(bank)
    model, paths, meta = runtime(assets)
    stamp = exp.stamps(paths)
    cold = evaluate(model, np.zeros(SAMPLES, dtype=np.float32))
    evidence = dest / (bank.name + ".jsonl")
    rows = []
    with evidence.open("x", encoding="utf8") as out:
        for i, case in enumerate(cases.values()):
            row = observe(model, case, reference(bank, case), i)
            rows.append(row)
            out.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
            if len(rows) % 50 == 0:
                print(bank.name, len(rows), flush=True)
    require(
        list(cases) == [r["id"] for r in rows]
        and len(rows) == info["cases"]
        and frozen.bank(bank) == (cases, info)
        and exp.stamps(paths) == stamp
        and all(exp.digest(p) == meta["sha256"][k] for k, p in paths.items()),
        "inputs_changed",
    )
    profiles = sorted({r["profile"] for r in rows})
    return dict(
        inputs=info,
        runtime=meta,
        cold_ms=cold["ms"],
        cases_sha256=exp.digest(evidence),
        overall=summarize(rows),
        groups=by_group(rows),
        by_profile={
            name: by_group([r for r in rows if r["profile"] == name])
            for name in profiles
        },
    )


def run(args):
    src = source()
    start = datetime.now(UTC).isoformat()
    paths = [getattr(args, k) for k in BANKS]
    require(
        all(
            p.name == name and not p.is_symlink()
            for p, name in zip(paths, BANKS, strict=True)
        ),
        "unexpected_split",
    )
    banks = [exp.outside(p) for p in paths]
    assets = exp.outside(args.assets)
    target = exp.outside(args.output)
    require(
        not args.output.is_symlink()
        and not target.exists()
        and target.parent.is_dir()
        and not any(target.is_relative_to(p) for p in banks + [assets]),
        "invalid_output",
    )
    target.mkdir(mode=0o700)
    reservation = target.lstat()
    with tempfile.TemporaryDirectory(dir=target.parent) as temp:
        dest = Path(temp) / "series"
        dest.mkdir(mode=0o700)
        with ProcessPoolExecutor(
            max_workers=args.jobs, mp_context=multiprocessing.get_context("spawn")
        ) as pool:
            jobs = {p.name: pool.submit(execute, p, assets, dest) for p in banks}
            results = {name: job.result() for name, job in jobs.items()}
        require(
            src == source()
            and all(
                x["runtime"] == results["tune"]["runtime"] for x in results.values()
            )
            and all(
                exp.digest(dest / (k + ".jsonl")) == r["cases_sha256"]
                for k, r in results.items()
            ),
            "unverified_evidence",
        )
        report = dict(
            schema="nexa-wake-signal-v1",
            state="complete",
            preregistration=PREREGISTRATION,
            synthetic_only=True,
            asr_measured=False,
            actions_measured=False,
            production_authorized_by_report=False,
            source=src,
            started=start,
            ended=datetime.now(UTC).isoformat(),
            settings=dict(
                workers=args.jobs,
                frames=FRAMES,
                frame_samples=corpus.FRAME,
                hz=corpus.HZ,
                gates=GATES,
                profiles=list(VIEWS),
            ),
            banks=results,
            criterion={
                h: {v: decision(results, h, v) for v in VIEWS[1:]} for h in GATES
            },
        )
        payload = json.dumps(report, indent=2, sort_keys=True, allow_nan=False)
        (dest / "run.json").write_text(payload + "\n", encoding="utf8")
        require(os.path.samestat(target.lstat(), reservation), "lost_reservation")
        dest.rename(target)
    return report


def main(argv=None):
    parser = exp.Parser(description=__doc__)
    parser.add_argument("output", type=Path)
    for name in (*BANKS, "assets"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--jobs", type=int, choices=(1, 3), default=1)
    args = parser.parse_args(argv)
    mask = os.umask(0o077)
    try:
        result = run(args)
    except Exception:
        # No paths, native exception details or user-provided data in console output.
        print("No se pudo validar la serie de comparaciones.", file=sys.stderr)
        return 2
    finally:
        os.umask(mask)
    print(json.dumps(result["criterion"], sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
