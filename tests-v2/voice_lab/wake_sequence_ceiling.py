"""WN1. One hypothetical pulse per synthetic wave, through onset checks only."""

from collections import Counter, deque
import os
from pathlib import Path
import re
import sys

import addressed_inputs as ai
import addressed_run as acquisition
import experiment as exp
from experiment import require
from fresh_bank import publish
from hybrid_run import encode, sha
import profile_stage as stage
from rearm_proof_inputs import Tick, signal
from rearm_proof_witness import trigger
import wake_onset_gate as gate

PLAN = "17b2a8d1ad5185e78e2c4e6e1e81f4adf4ad4fb8afb7ef6a3121593e5e296c71"
REPLAY = "d34572bde6409f910d731030455588c00a03543d54c7c7b5aceeda2c82bb3bdb"
OUTCOMES = (
    "ordinary",
    "no_vad",
    "short_pulse",
    "short_wait",
    "onset_veto",
    "opportunity",
)
HISTORY = ("published", "detected_only", "undetected")
CATEGORIES = ("request", "negated", "cancelled", "quoted", "confusable", "omitted")


def _timing(cross, pulse, fire):
    if cross is None:
        return "none"
    if pulse is None:
        return "without_vad"
    if cross < pulse:
        return "before"
    if cross == pulse:
        return "pulse"
    if cross < fire:
        return "wait"
    return "fire" if cross == fire else "after"


def evaluate(ticks: list[Tick]) -> dict:
    """Use authenticated ticks only. Pulse and fire are nominal, even past EOF."""
    require(bool(ticks), "wn1_empty")
    f = next((i for i, t in enumerate(ticks) if t.vad >= gate.VOICE), None)
    pulse = None if f is None else f + 15
    fire = None if f is None else f + 18
    if pulse is not None and pulse < len(ticks):
        require(trigger(ticks, pulse) == fire, "wn1_timer")

    # Only the first ordinary crossing can close the probe. Later heads
    # and the presence of either head anywhere are for the report alone.
    primary = next(
        (i for i, t in enumerate(ticks) if t.primary >= gate.THRESHOLD), None
    )
    bank = next((i for i, t in enumerate(ticks) if t.bank >= gate.BANK_MIN), None)
    cross = min((i for i in (primary, bank) if i is not None), default=None)
    when = _timing(cross, pulse, fire)
    heads = ("none", "primary", "bank", "both")
    present = heads[int(primary is not None) + 2 * int(bank is not None)]
    first = present if primary == bank else ("primary" if cross == primary else "bank")

    reasons = []
    if when not in ("none", "after"):
        result = "ordinary"
    elif pulse is None:
        result = "no_vad"
    elif pulse >= len(ticks):
        result = "short_pulse"
    elif fire >= len(ticks):
        result = "short_wait"
    else:
        # No earlier ordinary candidate, hence still idle. The current
        # frame contributes neither VAD nor background RMS to its own check.
        noise = deque(maxlen=125)
        last = None
        for i, t in enumerate(ticks[:fire]):
            if t.vad < gate.BACKGROUND:
                noise.append(t.rms)
            if t.vad >= gate.VOICE:
                last = i
        if fire <= gate.PREROLL:
            reasons.append("no_left_margin")
        reasons.extend(gate._window(ticks, fire, noise, last)["reject"])
        result = "onset_veto" if reasons else "opportunity"
    return dict(
        frames=len(ticks),
        first_vad=f,
        pulse=pulse,
        fire=fire,
        first_primary=primary,
        first_bank=bank,
        heads=present,
        first=first,
        when=when,
        result=result,
        reasons=reasons,
    )


def _partition(rows):
    counts = dict.fromkeys(OUTCOMES, 0)
    clear = late = 0
    for row in rows:
        counts[row["result"]] += 1
        if row["result"] == "opportunity":
            clear += row["when"] == "none"
            late += row["when"] == "after"
    require(counts["opportunity"] == clear + late, "wn1_partition")
    return dict(
        waves=sum(counts.values()),
        outcomes=counts,
        opportunity_clear=clear,
        opportunity_late=late,
    )


def _group(rows):
    by_history = {h: _partition(r for r in rows if r["history"] == h) for h in HISTORY}
    require(sum(g["waves"] for g in by_history.values()) == len(rows), "wn1_history")
    return dict(
        **_partition(rows),
        frames=sum(r["frames"] for r in rows),
        by_history=by_history,
        heads=dict(Counter(r["heads"] for r in rows)),
        first=dict(Counter(r["first"] for r in rows)),
        when=dict(Counter(r["when"] for r in rows)),
        vetoes=dict(Counter(reason for r in rows for reason in r["reasons"])),
    )


def summarize(rows):
    categories = {
        c: _group([r for r in rows if r["category"] == c]) for c in CATEGORIES
    }
    requests = [r for r in rows if r["category"] == "request"]
    missing = [r for r in requests if r["history"] != "published"]
    literal = [r for r in requests if r["item"] == 0]
    absent = [r for r in missing if r["item"] == 0]
    total = _group(rows)
    # These are historical denominators. No condition on the WN1 output.
    require(
        total["waves"] == 1152
        and total["frames"] == 143349
        and all(g["waves"] == 192 for g in categories.values())
        and len(missing) == 102
        and len(absent) == 7
        and [(r["voice"], r["profile"]) for r in literal]
        == [(v, p) for v in range(4) for p in ("near", "far", "pause", "overlap")],
        "wn1_population",
    )
    missed_literal = _group(absent)
    return dict(
        all=total,
        categories=categories,
        named_controls=_group([r for r in rows if r["category"] in CATEGORIES[1:3]]),
        unnamed_controls=_group([r for r in rows if r["category"] in CATEGORIES[3:]]),
        missing_requests=_group(missing),
        literal=_group(literal),
        missing_literal=missed_literal,
        literal_grid=literal,
        discard=missed_literal["opportunity_clear"] == 0,
        decisions_sha256=sha(encode(rows)),
    )


def _measure(root):
    cases, runs, info = ai.load(root, acquisition.NATIVE, acquisition._spec(REPLAY))
    events = runs["current"]
    seals = info["seals"]
    archive = ai.cache._archive(root / ai.NATIVE, ai.BANK + ".json", seals["cache"])
    require(
        list(events) == list(cases)
        and len(archive["waves"]) == len(cases)
        and info["comparison"]["repeat"]["current"]["waves"] == 0,
        "wn1_trace",
    )
    rows = []
    for (key, case), record in zip(cases.items(), archive["waves"], strict=True):
        event = events[key]
        wav = ai.cache.read(root / ai.BANK, key + ".wav", case["sha256"])
        ticks, _ = signal(record, event, wav[44:])
        decision = evaluate(ticks)
        # Labels and delivery history enter only after the acoustic decision.
        history = "detected_only" if event["detected"] else "undetected"
        rows.append(
            dict(
                **decision,
                category=case["category"],
                item=case["item"],
                voice=case["voice_index"],
                profile=case["profile"],
                history="published" if event["clips"] else history,
            )
        )
    require(sum(r["frames"] for r in rows) == info["frames"], "wn1_frames")
    return rows, dict(
        manifest=seals["manifest"],
        cache=seals["cache"],
        native=seals["native"][1],
        replay=seals["replay"][1],
    )


def _source():
    source = exp.source()
    require(exp.digest(exp.LAB / "WAKE_SEQUENCE.md") == PLAN, "wn1_plan")
    return dict(git=source["git"], plan=PLAN, code=exp.digest(Path(__file__)))


def run(root: Path, out: Path, verify=None):
    stage.private(root, folder=True)
    require(
        out.parent == root and re.fullmatch(r"wn1-[a-z0-9-]+\.json", out.name),
        "wn1_path",
    )
    if verify is None:
        require(not os.path.lexists(out), "wn1_exists")
    else:
        require(re.fullmatch("[0-9a-f]{64}", verify), "wn1_digest")
        stored = stage.locked(out, verify)
    source = _source()
    rows, inputs = _measure(root)
    raw = encode(
        dict(
            schema="nexa-wn1-ceiling-v1",
            synthetic_only=True,
            production_authorized_by_report=False,
            source=source,
            inputs=inputs,
            **summarize(rows),
        )
    )
    require(source == _source(), "wn1_changed")
    if verify is None:
        publish(out, raw)
    else:
        require(raw == stored, "wn1_replay")
    require(stage.locked(out) == raw, "wn1_output")
    return sha(raw)


def main(argv=None):
    parser = exp.Parser(allow_abbrev=False)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--verify")
    args = parser.parse_args(argv)
    try:
        seal = run(args.root, args.out, args.verify)
    except Exception:
        print("WN1 rejected", file=sys.stderr)
        return 1
    print(seal)
    return 0


if __name__ == "__main__":
    sys.exit(main())
