"""HF22. Compare a model-free diagnostic to sealed synthetic HF5/HF19/HF20."""

from pathlib import Path
import re
import sys

import experiment as exp
from experiment import require
from hybrid_run import encode, sha
import peer_context as pc
import peer_context_ledger as ledger
import peer_structure_signal as signal
import peer_voice as hf
from phase_repeat_inputs import parse
from profile_stage import locked, private

PROTOCOL = "e7c58d7148a3249e97dcebb4845f260f6c5aacadd6e9c33324f0cc9dd1df8524"
HF19 = "hf19-rc52hf19b1.jsonl"
HF20 = "rc52hf20n4-report.jsonl"
LEDGER = "e6ae3c5d06ff9c58043932215fa73145db8d10dfd90f4735338bdbf8ee1b1a30"
RESET = "6a68e1c6f87efe24c72a5aa7be956f23270f31f8fd548fabeb9924787643f350"


def _source():
    source = hf._source()
    names = (
        "PEER_STRUCTURE.md",
        "peer_structure.py",
        "peer_structure_signal.py",
        "peer_context.py",
        "peer_context_ledger.py",
        "peer_phase.py",
        "profile_stage.py",
    )
    files = {name: exp.digest(exp.LAB / name) for name in names}
    require(files["PEER_STRUCTURE.md"] == PROTOCOL, "hf22_protocol")
    return sha(encode([source, files]))


def _inputs(root):
    private(root, folder=True)
    return _source(), locked(root / HF19, LEDGER), locked(root / HF20, RESET)


def _check_reset(raw, hits):
    """HF20 has four aggregate rows. It cannot identify any single trial."""
    require(
        0 < hits < hf.SIZE and raw.endswith(b"\n") and raw.count(b"\n") == 4,
        "hf22_reset",
    )
    arms = [(rooms, reset) for rooms in (1, 4) for reset in (False, True)]
    for line, (rooms, reset) in zip(raw[:-1].split(b"\n"), arms, strict=True):
        row = parse(line.decode("utf-8"))
        n = rooms * hf.SIZE
        for key, limit in (("prep", 1000), ("worker", 250000)):
            times = row.pop(key + "_us_p50_p95_p99_max", None)
            require(
                type(times) is list
                and len(times) == 4
                and all(type(t) is int and 0 <= t < 2**128 for t in times)
                and sorted(times) == times
                and (rooms != 1 or times[2] <= limit),
                "hf22_timings",
            )
        # Compare the closed schema and JSON types (true is not 1).
        expected = dict(
            rooms=rooms,
            with_window=reset,
            opportunities=n,
            calls=n * (1 + reset),
            no_job=0,
            peak_concurrent_reads=rooms,
            peer_missing_after_job=0,
            missing_reset_after_peer=0,
            peer_assessed=n,
            peer_positive=rooms * hits,
            reset_assessed=n * reset,
            both_positive=rooms * hits * reset,
            mismatches=0,
        )
        expected["pass"] = True
        require(encode(row) == encode(expected), "hf22_reset")


def _plan(meta):
    expected = [
        dict(group=g, voice=v, content=c, profile=p, level=level)
        for v in range(3)
        for c in hf.ITEMS.values()
        for p in ("near", "far")
        for level in hf.LEVELS
        for g in pc.GROUPS[:3]
    ]
    expected.extend(
        dict(group="control", family=f, take=t, level=level)
        for f in ("white", "filtered", "mains", "pulsed", "tone", "knocks")
        for t in range(3)
        for level in hf.LEVELS
    )
    expected.extend(
        dict(group="control", family=f, level="fixed")
        for f in ("silence", "dc", "saturated", "tail_16ms")
    )
    require(encode(meta) == encode(expected), "hf22_labels")
    originals = [(i, None) for i in range(hf.SIZE)]
    # The 48 main windows occupy every third slot before the 40 controls.
    return originals + [(3 * j, f) for f in signal.FAMILIES for j in range(48)]


def _measure(native, reset, root, reverse):
    pins, pcm, meta = pc._signals(root)
    cold = pc._positive(ledger.load(native, LEDGER, pins)["cold"]).tolist()
    _check_reset(reset, sum(cold))
    plan = _plan(meta)
    rows = []
    for index, family in reversed(plan) if reverse else plan:
        source = pcm[index]
        if family is None:
            wave = source
            attributes = meta[index]
            baseline = cold[index]
        else:
            wave = signal.control(source, index // 3, family)
            attributes = dict(group=family, level=meta[index]["level"])
            baseline = None
        rows.append(
            dict(
                **attributes,
                pin=sha(wave.tobytes()),
                cold=baseline,
                result=signal.score(wave),
            )
        )
    if reverse:
        rows.reverse()
    require(
        len(rows) == len({r["pin"] for r in rows}) == 328
        and tuple(r["pin"] for r in rows[: hf.SIZE]) == pins
        and tuple(sha(w.tobytes()) for w in pcm) == pins,
        "hf22_signals",
    )
    return rows


def _counts(rows):
    result = dict(
        positive=sum(r["result"] == "positive" for r in rows),
        negative=sum(r["result"] == "negative" for r in rows),
        weak=sum(r["result"] == "weak" for r in rows),
        clipped=sum(r["result"] == "clipped" for r in rows),
    )
    require(sum(result.values()) == len(rows), "hf22_decisions")
    result["n"] = len(rows)
    if rows[0]["cold"] is not None:
        hits = sum(r["cold"] for r in rows)
        both = sum(r["cold"] and r["result"] == "positive" for r in rows)
        result.update(
            cold_positive=hits,
            both=both,
            structure_only=result["positive"] - both,
            cold_only=hits - both,
            cold_only_abstained=sum(
                r["cold"] and r["result"] in ("weak", "clipped") for r in rows
            ),
        )
    return result


def _partition(rows, key):
    return {
        str(v): _counts([r for r in rows if r[key] == v])
        for v in sorted({r[key] for r in rows})
    }


def _summary(rows):
    groups = _partition(rows, "group")
    originals = [r for r in rows if r["group"] == "main"]
    splits = {
        k: _partition(originals, k) for k in ("level", "content", "voice", "profile")
    }
    controls = _partition([r for r in rows if r["group"] == "control"], "family")
    main = groups["main"]
    checks = dict(
        overall=main["positive"] >= 36,
        both_levels=all(
            splits["level"][level]["positive"] >= 16 for level in hf.LEVELS
        ),
        no_control_hits=all(
            groups[k]["positive"] == 0 for k in ("control", *signal.FAMILIES)
        ),
        added_main=main["structure_only"] > 0,
    )
    return dict(
        groups=groups,
        main=splits,
        controls=controls,
        checks=checks,
        meets_criteria=all(checks.values()),
    )


def run(root: Path):
    before = _inputs(root)
    source, native, reset = before
    rows = _measure(native, reset, root, False)
    require(_measure(native, reset, root, True) == rows, "hf22_reverse")
    require(_inputs(root) == before, "hf22_drift")
    return dict(
        schema="nexa-hf22-v1",
        protocol=PROTOCOL,
        source=source,
        tune=hf.TUNE,
        hf5=pc.phase.SERIES,
        hf19=LEDGER,
        hf20=RESET,
        signals=hf._seal([r["pin"] for r in rows]),
        measurements=sha(encode(rows)),
        windows=len(rows),
        orders=2,
        synthetic_only=True,
        **_summary(rows),
    )


def main(argv=None):
    args = sys.argv[1:] if argv is None else argv
    try:
        require(
            len(args) == 1
            or (
                len(args) == 3
                and args[1] == "--verify"
                and re.fullmatch("[a-f0-9]{64}", args[2])
            ),
            "hf22_args",
        )
        raw = encode(run(Path(args[0])))
        if len(args) == 3:
            require(sha(raw) == args[2], "hf22_previous")
        print(raw.decode("ascii"), end="")
    except Exception as error:
        reason = str(error) if isinstance(error, exp.Invalid) else ""
        if not re.fullmatch("hf22_[a-z0-9_]+", reason):
            reason = "invalid"
        print("HF22 rejected", reason, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
