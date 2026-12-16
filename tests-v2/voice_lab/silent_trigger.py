"""SP1. Verify an intervention that is expected to restore every unpulsed trace."""

import argparse
import json
import math
import wave
from collections import Counter, defaultdict
from pathlib import Path

import late_pressure as lab
import late_pressure_inputs as lp
from experiment import require
from rebind_reads import same

PLAN = "8c46976e8342befda45e5882396608514a7b1fdd379bed0350bf34977eda7d0f"
CONTROL = "f593acd6279a52b8c38caef605c5613d7640a9e5e95197436d759c4081815b17"
CURRENT = "eeccfdac94d00514e338e84c73948265d5e44b387d8c0f01e06f92386e5f74af"
BASE = "9d74becdaadb6b1366dd940e5dff9adcdef2a21b"
INTERVENTION = "cee4636dbe3f632935551c06eea7193d59da75d0"
RELEASE = "de4aa9da60bf50c5e7b5144c6caf3f03e781fd45"
PAIRS = "5993dd541b13ab696db18cf366fa00f1ccc54da513bf1bc412b5fdf6af87217c"
MANIFEST = "5930dbdbfdc5f50a59f46c4714118ee02ec8456f81a00785e71203ab90fa0dfb"


def exposure(ticks):
    """Upper bound assuming an idle channel and no playback or discontinuity."""
    n = hits = quiet = 0
    for t in ticks:
        quiet = (
            quiet + 1
            if (
                0 <= lp.cache.probability(t.vad) < lp.native_score(0.20)
                and 0 <= t.rms <= lp.native_score(0.004)
            )
            else 0
        )
        if lp.cache.probability(t.score) >= lp.binder.THRESHOLD:
            n += 1
            hits += int(quiet >= 15)
    return dict(
        waves=1, crossings=n, crossed=int(n > 0), quiet=hits, affected=int(hits > 0)
    )


def pairs(directory, scores):
    bank = json.loads(lab.pinned(scores, PAIRS))["bank"]
    cases = lab.pinned(directory / "manifest.jsonl", MANIFEST).splitlines()
    require(len(cases) == 360 and bank["key"]["manifest"] == MANIFEST, "pairs")
    totals = Counter()
    for raw, record in zip(cases, bank["waves"], strict=True):
        case = lab.parse(raw)
        s = record["signal"]
        require(case["id"] == s["id"] and case["sha256"] == s["wav"], "identity")
        path = directory / (case["id"] + ".wav")
        lp.proof.check_pins({path: s["wav"]})
        ticks = []
        with wave.open(str(path), "rb") as wav:
            require(
                (
                    wav.getnchannels(),
                    wav.getsampwidth(),
                    wav.getframerate(),
                    wav.getnframes(),
                )
                == (1, 2, 16000, case["samples"]),
                "pcm_format",
            )
            for block, score in zip(s["frames"], record["scores"], strict=True):
                data = lp.cache.S16.unpack(wav.readframes(lp.FRAME))
                require(
                    lp.sha(lp.cache.PCM.pack(*(x / 32768 for x in data))) == block,
                    "frame",
                )
                rms = lp.native_score(
                    math.sqrt(sum(x * x for x in data) / lp.FRAME) / 32768
                )
                ticks.append(lp.Tick(score["vad"], score["primary"], rms))
            require(
                not wav.readframes(1) and len(ticks) * lp.FRAME == case["samples"],
                "length",
            )
        totals.update(exposure(ticks))
    return totals


def conservation(candidate, row, reference):
    # LP1 requires the pulse to be detected. SP1 instead requires the exact
    # complete timeline AND clips of the verified *unperturbed* reference,
    # with identity and model inputs of each original intervention.
    runs = candidate["runs"]
    require(
        same({k: v for k, v in candidate.items() if k != "runs"}, {"id": row["id"]}),
        "wave",
    )
    count = 0
    for chosen, arm in zip(runs, lp.arms(row), strict=True):
        expected = {**reference, **{k: arm[k] for k in ("gap", "p", "served")}}
        require(same(chosen, expected), "altered_trace_or_clip")
        count += 1
    return count


def run(args):
    head, tools = lab.identify()
    frozen = lab.parse(lab.pinned(args.plan, PLAN))
    require(same(frozen, lab.plan(frozen["rows"], tools)), "changed_plan")
    ref = (args.baseline, CONTROL, BASE)
    variant = (args.candidate, args.sha, INTERVENTION)
    original = lab.observations(ref, lab.expected("A", BASE, PLAN))
    submitted = lab.observations(variant, lab.expected("B", INTERVENTION, PLAN))
    # The reference generator predates a proto change. Bind the complete
    # 2.5.33 dump separately, including its producer header.
    current = iter(lab.pinned(args.release, CURRENT).splitlines())
    require(lab.parse(next(current))["git"] == RELEASE, "release")
    counts, grid = defaultdict(Counter), defaultdict(Counter)
    attempts = 0
    for row, (actual, pcm, ticks), a, b in zip(
        frozen["rows"], lp.inputs(args.root), original, submitted, strict=True
    ):
        require(
            same(actual, row) and same(lab.parse(next(current)), a), "wrong_reference"
        )
        validated = lab.verify.runs(a, row, pcm, ticks)
        attempts += conservation(b, row, validated[0])
        counts[row["split"]].update(exposure(ticks[lp.PREFIX :]))
        group = "requests" if row["request"] else "controls"
        for old, new in zip(a["runs"][1:-1], b["runs"][1:-1], strict=True):
            left, right = [
                lab.score.observe(row, event, ticks)[0] for event in (old, new)
            ]
            slot = grid[row["split"] + "_" + group]
            slot["pulses"] += 1
            for name in (
                "pulse_detected",
                "complete",
                "published",
                "multiple",
                "cut",
                "incomplete",
            ):
                slot[name + "_before"] += int(left[name])
                slot[name + "_after"] += int(right[name])
            slot["opened"] += int(not left["published"] and right["published"])
            slot["suppressed"] += int(left["published"] and not right["published"])
    require(
        attempts == 3555
        and same(lab.parse(next(current)), dict(complete=1204, plan=PLAN))
        and next(current, None) is None,
        "incomplete",
    )
    counts["pairs"] = pairs(args.pairs, args.scores)
    require((head, tools) == lab.identify(), "changed_source")
    return dict(
        schema="nexa-sp1-v1",
        source=head,
        plan=PLAN,
        baseline=CONTROL,
        candidate=args.sha,
        release=CURRENT,
        restored=attempts,
        spontaneous=dict(counts),
        pulsed=dict(grid),
        production_authorized_by_report=False,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for name in (
        "root",
        "plan",
        "baseline",
        "release",
        "candidate",
        "pairs",
        "scores",
        "output",
    ):
        parser.add_argument(name, type=Path)
    parser.add_argument("--sha", required=True)
    parser.add_argument("--verify")
    options = parser.parse_args()
    result = run(options)
    if options.verify:
        require(
            lab.encode(result) == lab.pinned(options.output, options.verify), "report"
        )
        print("verified", options.verify)
    else:
        print("complete", lab.save(options.output, result))
