"""LP5-R. Decode both fragments of every verified LP4 double publication."""

from __future__ import annotations

import math
import os
import sys
import time
from importlib.metadata import version
from pathlib import Path

import bridge_proof_inputs as proof
import contrast_names
import experiment as exp
import forced_prefix as fa
import late_pressure_inputs as lp
import late_pressure_verify as verify
import measure
import phase_repeat_inputs as strict
import recognize
from experiment import require
from verifier_io import checked, encode, save, sha

PLAN = "8c46976e8342befda45e5882396608514a7b1fdd379bed0350bf34977eda7d0f"
A = (
    "2b877e3bacd21763a246fb3b21d76ad57d123b42",
    "c8badeb5fc4ed5b00dc54c205acc173c974dd52992d8d029dfbcf589eca48abd",
)
B = (
    "f5483df8bf638e03884db476223111bfff40b7aa",
    "47a2268ba4d7902697801383b88dc60a84ab2f43bfa94deface4c2a41bd399af",
)
FIELDS = ("text", "avg_logprob", "compression_ratio", "no_speech_prob")
TAILS = ("unknown", "quiet", "continued")


def artifact(path, arm, ref):
    head, *rows, end = checked(path, ref[1])
    require(
        head["schema"] == "nexa-synthetic-onset-pressure-v1"
        and head["plan"] == PLAN
        and head["arm"] == arm
        and head["git"] == ref[0]
        and len(rows) == 1204
        and end == dict(complete=1204, plan=PLAN),
        "lp5_log",
    )
    return rows


def check_run(run, ticks, pcm):
    pulse = run["p"]
    trace = run["timeline"]
    require(
        type(pulse) is int
        and 0 < pulse < len(ticks)
        and lp.served(ticks, pulse) == run["served"]
        and len(run["clips"]) == 2
        and trace["published"] == 2
        and not trace["dropped"],
        "lp5_pulse",
    )
    scores = [lp.bits(0.99) if i == pulse else t.score for i, t in enumerate(ticks)]
    verify.timeline(trace, ticks, scores, pulse)
    for clip, selected in zip(run["clips"], trace["selected"], strict=True):
        verify.check_clip(clip, pcm, scores, selected)
        require(
            not clip["ambiguous"] and clip["solo"] and clip["end"] % lp.FRAME == 0,
            "lp5_source",
        )


def identical(a, b):
    """Finite condition for inclusion. All LP4 trials are hash-bound separately."""
    require(
        a["id"] == b["id"]
        and a["slots"] == b["slots"]
        and a["runs"][0] == a["runs"][-1] == b["runs"][0] == b["runs"][-1]
        and len(a["runs"][0]["clips"]) < 2,
        "lp5_control",
    )
    seen = set()
    for j, (left, right) in enumerate(zip(a["runs"], b["runs"], strict=True)):
        n = len(right["clips"])
        require(n == len(left["clips"]) and n <= 2, "lp5_publications")
        if n == 2:
            require(
                encode(left) == encode(right)
                and 1 <= j <= 6
                and right["p"] not in seen
                and any(
                    s["run"] == j
                    and s["p"] == right["p"]
                    and s["served"] == right["served"]
                    for s in b["slots"]
                ),
                "lp5_drift",
            )
            seen.add(right["p"])
            yield j, right


def fragment(clip, slot, pcm, key, index, origin, run, pulse):
    start, end = clip["start"], clip["end"]
    raw = pcm[4 * start : 4 * end]
    require(0 <= start < end <= len(pcm) // 4 and sha(raw) == clip["pcm"], "lp5_pcm")
    meta = dict(
        schema="nexa-synthetic-v1",
        id=key,
        clip=slot,
        kind=clip["kind"],
        score=lp.cache.probability(clip["score"]),
        solo=clip["solo"],
        rms=lp.cache.probability(clip["rms"]),
        samples=end - start,
        shadow="",
        leading_speech_cut=clip["cut"],
        start=start,
        end=end,
        paired_source=dict(
            method="onset",
            index=index,
            origin=origin,
            run=run,
            pulse=pulse,
            pcm=clip["pcm"],
        ),
    )
    return meta, raw


def restore(root, plan, a, b):
    require(
        all(p == exp.outside(p) and p.is_relative_to(root) for p in (root, plan, a, b)),
        "lp5_paths",
    )
    rows = strict.parse(bank_bytes(plan, PLAN))["rows"]
    sides = (artifact(a, "A", A), artifact(b, "B", B))
    sources = {}
    for name in lp.SPLITS:
        sources.update(proof.bank(root / name)[0])
    cases, clips = {}, {}
    for expected, one, two, (case, pcm, ticks) in zip(
        rows, *sides, lp.inputs(root), strict=True
    ):
        require(
            encode(expected) == encode(case)
            and all(
                two[k] == one[k] == case[k]
                for k in (
                    "id",
                    "frames",
                    "extended",
                    "natural",
                    "split",
                    "wav",
                    "pcm",
                    "onset",
                    "end",
                )
            ),
            "lp5_lineage",
        )
        for j, run in identical(one, two):
            check_run(run, ticks, pcm)
            index = len(cases)
            split = "guard" if index < 18 else "holdout"
            require(case["split"] == split, "lp5_bank")
            key = f"{split}-94-{index:03d}"
            cases[key] = sources[case["id"]]
            for i, c in enumerate(run["clips"]):
                clips[key, i] = fragment(c, i, pcm, key, index, case["id"], j, run["p"])
    require(
        len(cases) == 37
        and len(clips) == 74
        and len({c["id"] for c in cases.values()}) == 30,
        "lp5_size",
    )
    return cases, clips


def bank_bytes(path, pin):
    require(path.is_file() and path.stat().st_size < 32 * 2**20, "lp5_size")
    raw = path.read_bytes()
    require(sha(raw) == pin, "lp5_pin")
    return raw


def first(read):
    out = {k: read[k] for k in FIELDS}
    require(
        type(out["text"]) is str
        and len(out["text"].encode()) <= 16384
        and all(
            type(out[k]) in (float, int) and math.isfinite(out[k]) for k in FIELDS[1:]
        )
        and 0 <= out["no_speech_prob"] <= 1,
        "lp5_read",
    )
    return out


def decode(clips, reader, reverse):
    import numpy as np

    ordered = list(clips)
    data = {}
    times = []
    for slot in reversed(ordered) if reverse else ordered:
        meta, raw = clips[slot]
        signal = np.frombuffer(raw, dtype="<f4")
        require(
            len(signal) == meta["samples"]
            and recognize.pcm_digest(signal) == meta["paired_source"]["pcm"]
            and np.isfinite(signal).all()
            and not signal.flags.writeable,
            "lp5_decode",
        )
        start = time.perf_counter_ns()
        row = first(reader(signal))
        times.append((time.perf_counter_ns() - start) / 1e6)
        data[slot] = dict(meta, reads=[row])
    stream = b"".join(encode(data[k]) for k in ordered)
    return stream, measure.percentiles(times)


def source():
    src = fa.provenance()
    paths = (
        "onset_reads.py",
        "ONSET_READS.md",
        "late_pressure_inputs.py",
        "late_pressure_verify.py",
        "verifier_io.py",
        "phase_repeat_inputs.py",
    )
    src["runners"].update(
        {"tests-v2/voice_lab/" + k: exp.digest(exp.LAB / k) for k in paths}
    )
    return src


def directory(root, out):
    require(
        out.parent == root == exp.outside(root)
        and root.is_dir()
        and out == exp.outside(out)
        and out.name.startswith("lp5-")
        and not out.exists(),
        "lp5_target",
    )


def run(root, plan, a, b, out):
    import numpy as np

    require(
        os.environ.get("CUDA_VISIBLE_DEVICES") == "0"
        and os.environ.get("CUDA_DEVICE_ORDER") == "PCI_BUS_ID",
        "lp5_device",
    )
    directory(root, out)
    config = source()
    assets = root / "assets"
    stamps = fa.artifacts(assets)
    cases, clips = restore(root, plan, a, b)
    sys.path.insert(0, str(exp.ROOT / "workers/nexa-ml/src"))
    reader = recognize.load_whisper(contrast_names.decoder_options(assets, "plain"))
    first(reader(np.zeros(16000, dtype=np.float32)))
    body, primary = decode(clips, reader, False)
    other, reverse = decode(clips, reader, True)
    gpu = recognize.gpu_mib()
    del reader
    require(body == other and len(body.splitlines()) == 74, "lp5_repeat")
    require(fa.artifacts(assets) == stamps and source() == config, "lp5_modified")
    report = dict(
        schema="nexa-synthetic-lp5-r-v1",
        source=config,
        plan=PLAN,
        a=A[1],
        b=B[1],
        weights=fa.WEIGHTS,
        rows=sha(body),
        sessions=len(cases),
        synthetic_only=True,
        production_authorized_by_report=False,
        packages={k: version(k) for k in ("ctranslate2", "faster-whisper", "numpy")},
        gpu_process_sample_mib=gpu,
        latency_ms=dict(primary=primary, reverse=reverse),
    )
    out.mkdir(mode=0o700)
    save(out / "first.jsonl", body)
    raw = encode(report)
    save(out / "reads.json", raw)
    print(sha(body), sha(raw))


def main(argv=None):
    p = exp.Parser(description=__doc__)
    for name in ("root", "plan", "a", "b", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    args = p.parse_args(argv)
    try:
        run(args.root, args.plan, args.a, args.b, args.output)
    except (Exception, SystemExit):
        print("lp5_read_failed", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
