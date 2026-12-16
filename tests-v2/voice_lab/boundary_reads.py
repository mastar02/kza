"""Offline neutral Turbo on each distinct pinned EA2 crop, plus live reread."""

from __future__ import annotations

import re
import time
from pathlib import Path

import numpy as np

import boundary_audit as audit
import bridge_admission_inputs as turbo
import experiment as exp
import factor_reads as fa
import recognize
import solo_island as si
from experiment import Invalid, require
from fresh_bank import publish
from hybrid_run import encode, sha

PAD = 320
SCORE = fa._wire(0.95)


def crop(data, case, row):
    clip = row["clip"]
    require(
        row["id"] == case["id"]
        and row["sha256"] == case["sha256"]
        and clip is not None
        and row["pulse_end"] == 48640
        and clip["start"] == row["pulse_end"] - 16 * 1280,
        "ea2_prefix",
    )
    audit.check_pcm(data, case, [clip])
    start, end = clip["start"], clip["end"]
    pcm = np.frombuffer(data, dtype="<i2", offset=44)[start:end].astype("<f4")
    pcm /= np.float32(32768)
    # Sum of S16 squares is an integer below 2**53 even for a full recording.
    # The conversion to normalized f64 energy is therefore exact. Round the
    # final RMS once as frame_rms does, after proving ordinary pre-roll in R2.
    energy = (pcm.astype(np.float64) ** 2).sum()
    rms = fa._wire(float((energy / len(pcm)) ** 0.5))
    spec = dict(
        start=start,
        end=end,
        rms=rms,
        kind=1,
        score=SCORE,
        solo=True,
        leading_speech_cut=clip["cut"],
        shadow="",
        shadow_ms=0,
        command_tail=clip["tail"],
    )
    return spec, pcm


def decode(model, slot, pcm):
    reads, costs = [], []
    # The first input stays untouched. Reread only prepends zeros.
    for view in (pcm, np.pad(pcm, (16 * PAD, 0))):
        pin = sha(view)
        obs, timing = fa._invoke(model, slot, view, "000")
        require(sha(view) == pin, "ea2_mutation")
        reads.append(
            dict(**obs, model_id=fa.nbest.MODEL, latency_ms=timing["worker_ms"])
        )
        costs.append(timing)
    return dict(
        reads=reads,
        cpu_ms=costs[0]["cpu_ms"],
        latency_ms=costs[0]["wall_ms"],
        reread_ms=costs[1]["wall_ms"],
        reread_padding_ms=PAD,
    )


def bind(case, spec, pair):
    row = dict(
        schema="nexa-synthetic-v1",
        id=case["id"],
        sha256=case["sha256"],
        clip=0,
        samples=spec["end"] - spec["start"],
        **pair,
        **{k: v for k, v in spec.items() if k not in ("start", "end")},
    )
    turbo._read(row, case, spec)
    return row


def cases(root, args):
    trials, paths = audit.files(root, args)
    rows = audit.readings(trials, paths)
    manifest = audit.lines(root / "ea2-bank-a/manifest.jsonl", audit.MANIFEST)
    return manifest, rows


def matrix(case, data, native, infer):
    shared = {}
    output = {}
    # The audit validates the full grid, including unpublished controls.
    # Never fabricate recognition for a missing delivery.
    views = {
        arm: crop(data, case, row)
        for arm, row in native.items()
        if row["clip"] is not None
    }
    for arm, (spec, pcm) in views.items():
        row = native[arm]
        key = (row["clip"]["pcm"], spec["start"], spec["end"])
        if key not in shared:
            shared[key] = infer(pcm)
            require(sha(pcm) == key[0], "ea2_mutation")
        pair = shared[key]
        output[arm] = bind(
            case, spec, dict(pair, reads=[obs.copy() for obs in pair["reads"]])
        )
    return output


def context(root, args):
    source = fa._source()
    audit_result = audit.evaluate(root, args)
    return dict(
        schema="nexa-ea2-reads-v1",
        source=source,
        synthetic_only=True,
        production_authorized_by_report=False,
        runner=exp.digest(Path(__file__)),
        binder=exp.digest(Path(turbo.__file__)),
        packages=fa._packages(),
        weights=si.TURBO,
        env=fa.ENV,
        audit_sha256=sha(encode(audit_result)),
        trials=audit_result["trials"],
        manifest_sha256=audit.MANIFEST,
        mode="000",
        reread_padding_ms=PAD,
        model=fa.nbest.MODEL,
        device="cuda:0",
        precision="float16",
        beam=5,
        language="es",
        threads=2,
    )


def run(root, args, out):
    require(
        out.parent == root
        and re.fullmatch(r"ea2-reads-[a-z0-9-]+", out.name)
        and exp.outside(out) == out
        and not out.is_symlink()
        and not out.exists(),
        "ea2_out",
    )
    fa._environment()
    initial = context(root, args)
    stamps = si.weights(root)
    manifest, native = cases(root, args)
    # Reserve the directory exclusively before inference. The report is
    # the completion marker; partial runs never verify.
    out.mkdir(mode=0o700)
    model, stats = fa._model(root)
    slot = fa._worker()
    telemetry = []
    calls = 0

    def infer(pcm):
        nonlocal calls
        if calls % 10 == 0:
            reading = fa._sample()
            telemetry.append([calls, reading, recognize.gpu_mib()])
            # Share GPU 0 with the live service. Bound thermal pressure
            # outside the decode latency interval and retain the hard cap.
            if reading[1] >= 74:
                time.sleep(0.5)
        calls += 1
        return decode(model, slot, pcm)

    bodies = {arm: bytearray() for arm in native}
    for i, case in enumerate(manifest):
        data = audit.read(root / "ea2-bank-a" / (case["id"] + ".wav"), 2**20)
        group = matrix(case, data, {k: v[i] for k, v in native.items()}, infer)
        for arm, row in group.items():
            bodies[arm].extend(encode(row))
        if i % 100 == 99:
            print("verified", i + 1, flush=True)
    telemetry.append([calls, fa._sample(), recognize.gpu_mib()])
    require(context(root, args) == initial and si.weights(root) == stamps, "ea2_drift")
    pins = {k: sha(v) for k, v in bodies.items()}
    meta = encode(
        dict(**initial, files=pins, unique_pairs=calls, load=stats, samples=telemetry)
    )
    for k, body in bodies.items():
        path = out / (k + ".jsonl")
        publish(path, body)
        require(audit.read(path, 16 * 2**20) == body, "ea2_output")
    publish(out / "report.json", meta)
    require(audit.read(out / "report.json", 2**20) == meta, "ea2_output")
    print(sha(meta))


def main(argv=None):
    p = exp.Parser(description=__doc__, allow_abbrev=False)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--arm", action="append", nargs=4, required=True)
    a = p.parse_args(argv)
    try:
        run(a.root, a.arm, a.out)
    except Invalid as exc:
        code = exc.args[0] if len(exc.args) == 1 else None
        print(
            code
            if type(code) is str and re.fullmatch(r"(?:ea2|fa1|si1)_[a-z_]{1,40}", code)
            else "invalid"
        )
        return 2
    except OSError:
        print("ea2_io_failed")
        return 2
    except Exception:
        print("ea2_inference_failed")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
