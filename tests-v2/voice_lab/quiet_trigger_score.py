"""QD10-S: check every low-level veto before comparing synthetic captures."""

import re
from collections import Counter, defaultdict
from pathlib import Path

import experiment as exp
import quiet_follow_score as geometry
import quiet_reads as reads
import quiet_replay as replay
from boundary_audit import read
from experiment import require
from fresh_bank import publish
from hybrid_run import encode, sha

PROTOCOL = "75deb7a1a0b1462aa870c38c80abfc1598e4538b"
SIDE = "nexa-synthetic-quiet-trigger-v1"
LIMIT = 2**20
COUNT = 612
CLOCK = 136683


def recount(index, key, pin, trace, frames):
    """Recompute the flag after including the current frame, starting cold."""
    run = low = crossings = 0
    valid = {}
    for i, ((score, _, _), (vad, rms)) in enumerate(zip(trace, frames, strict=True)):
        run = run + 1 if vad < replay.SILENT_VAD and rms <= replay.SILENT_RMS else 0
        low += run >= 26
        if score >= replay.GATE:
            crossings += 1
            if run < 26:
                valid[i] = score
    return dict(
        schema=SIDE,
        index=index,
        id=key,
        sha256=pin,
        frames=len(frames),
        low26=low,
        raw=crossings,
        masked=crossings - len(valid),
        valid=len(valid),
    ), valid


def check_row(index, case, a, b, frames, recorded):
    # Timing varies. Both heads of the raw trace must be unchanged.
    require(
        all(x[:2] == y[:2] for x, y in zip(a["trace"], b["trace"], strict=True))
        and a["peak"] == b["peak"],
        "qd10_trace",
    )
    row, valid = recount(index, case["id"], case["sha256"], a["trace"], frames)
    require(encode(row) == encode(recorded), "qd10_counter")
    require(
        a["detected"] + a["guard"] <= row["raw"]
        and b["detected"] + b["guard"] <= len(valid),
        "qd10_balance",
    )
    for clip in b["clips"]:
        start = clip["start"] // geometry.FRAME
        stop = (clip["end"] + geometry.FRAME - 1) // geometry.FRAME
        require(
            any(i in valid and valid[i] == clip["score"] for i in range(start, stop)),
            "qd10_trigger",
        )
    if not row["masked"]:
        require(
            all(a[k] == b[k] for k in (*geometry.NATIVE, "clips")), "qd10_unaffected"
        )
    return row


def measure(case, event):
    clips = event["clips"]
    shape = geometry.geometry(case["onset"], case["end"], None, clips)
    return {
        **{k: event[k] for k in geometry.NATIVE},
        **{k: int(v) for k, v in shape.items() if k != "causal_late"},
        "deliveries": len(clips),
    }


def tally(case, row, a, b):
    left, right = (measure(case, e) for e in (a, b))
    delta = Counter(cases=1, affected=int(row["masked"] > 0))
    for k in ("frames", "raw", "low26", "masked", "valid"):
        delta[k] = row[k]
    for k, value in left.items():
        delta["a_" + k] = value
        delta["b_" + k] = right[k]
        delta["more_" + k] = int(value < right[k])
        delta["less_" + k] = int(value > right[k])
    return delta


def summarize(cases, events, activity, side):
    require(
        len(cases) == len(side) == COUNT and list(events) == ["a", "b"], "qd10_arms"
    )
    counts = defaultdict(Counter)
    total = Counter()
    for i, (key, c) in enumerate(cases.items()):
        a, b = (col[key] for col in events.values())
        row = check_row(i, c, a, b, activity[key]["activity"], side[key])
        inc = tally(c, row, a, b)
        total.update(inc)
        counts[c["arm"] + "/" + c["group"]].update(inc)
        if c["expected"] == "off":
            counts[c["arm"] + "/local_off"].update(inc)
    require(total["frames"] == CLOCK and total["masked"] > 0, "qd10_no_contrast")
    for arm in ("tone", "shift", "floor"):
        for kind, n in (
            ("request", 100),
            ("control", 100),
            ("empty", 4),
            ("local_off", 20),
        ):
            require(counts[arm + "/" + kind]["cases"] == n, "qd10_count")
    vetoes = []
    for name, metrics in counts.items():
        for k in ("less_first_full", "more_unmarked_late", "more_multiple"):
            if metrics[k]:
                vetoes.append(name + "/" + k)
        if name.endswith(("/control", "/empty")) and metrics["more_deliveries"]:
            vetoes.append(name + "/more_deliveries")
    tone = [counts["tone/" + k] for k in ("request", "control", "empty")]
    if sum(m["a_no_speech"] - m["b_no_speech"] for m in tone) <= 0:
        vetoes.append("tone/no_reduction")
    return dict(total=total, groups=counts, capture_vetoes=sorted(vetoes))


def frozen(root, rows, pin):
    require(
        [a[0] for a in rows] == ["a", "b"]
        and rows[0][2] == rows[1][2]
        and re.fullmatch(reads.ep.DIGEST, pin),
        "qd10_same_build",
    )
    inventory = reads.inventory(root, rows)
    path = root / inventory["b"]["label"] / "capture.jsonl.qd10.jsonl"
    raw = read(path, LIMIT)
    require(sha(raw) == pin, "qd10_side")
    return inventory, raw


def source():
    stamps = exp.source()
    names = (
        "quiet_trigger_score.py",
        "QUIET_TRIGGER_SCORE.md",
        "quiet_replay.py",
        "quiet_reads.py",
        "quiet_follow.py",
        "quiet_follow_score.py",
    )
    stamps["analysis"] = {k: exp.digest(exp.LAB / k) for k in names}
    return stamps


def run(root, out, arms, pin, verify=None):
    require(
        out.parent == root
        and out == exp.outside(out)
        and re.fullmatch(r"qd10s-[a-z0-9]{1,28}\.json", out.name)
        and not out.is_symlink(),
        "qd10_path",
    )
    if verify is None:
        require(not out.exists(), "qd10_exists")
    else:
        require(
            re.fullmatch(reads.ep.DIGEST, verify) and sha(read(out, LIMIT)) == verify,
            "qd10_pin",
        )
    origin = source()
    inventory, raw = frozen(root, arms, pin)
    cases, events, folder, meta = reads.load(root, inventory)
    activity = read(folder.parent / "activity.jsonl", reads.ep.LIMIT)
    require(sha(activity) == reads.ACTIVITY, "qd10_activity")
    result = summarize(
        cases, events, replay.indexed(activity, cases), replay.indexed(raw, cases)
    )
    payload = encode(
        dict(
            schema="nexa-quiet-trigger-summary-v1",
            synthetic_only=True,
            actions_measured=False,
            production_authorized_by_report=False,
            source=origin,
            protocol=PROTOCOL,
            inputs=meta,
            sidecar=pin,
            **result,
        )
    )
    require(
        len(payload) <= LIMIT
        and source() == origin
        and frozen(root, arms, pin) == (inventory, raw),
        "qd10_drift",
    )
    if verify is None:
        publish(out, payload)
    require(read(out, LIMIT) == payload, "qd10_output")
    return sha(payload)


def main(argv=None):
    parser = exp.Parser(description=__doc__, allow_abbrev=False)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--arm", nargs=4, action="append", required=True)
    parser.add_argument("--side", required=True)
    parser.add_argument("--verify")
    args = parser.parse_args(argv)
    try:
        print(run(args.root, args.out, args.arm, args.side, args.verify))
        return 0
    except exp.Invalid as error:
        tag = error.args[0] if len(error.args) == 1 else None
        if type(tag) is str and re.fullmatch(r"(?:qd[0-9]+|qr)_[a-z_]{1,48}", tag):
            print(tag)
            return 2
    except Exception:
        pass
    print("qd10_failed")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
