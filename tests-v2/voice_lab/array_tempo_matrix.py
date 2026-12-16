"""PR5-B. Replay a sealed PR5-A cache without ONNX. No ASR or physical actions."""

from __future__ import annotations

import hashlib
import os
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

import array_lab as lab
import array_tempo as cache
import array_tempo_matrix_score as score
import experiment as exp
from array_delay_native import records
from experiment import require

TEST = "measured::tempo::run::pipeline::synthetic_array_tempo_matrix"
PROTOCOL = "482251bf46e03df35cf17bcaa14e7e965239ff3a"
PRE = {"provisional", "standby", "arbitration"}
DROPS = {
    "provisional": {
        "primary_threshold_met",
        "primary_active",
        "reserve_active",
        "quiet_proof_invalid",
    },
    "standby": {"reserve_expired"},
    "arbitration": {"claim_expired"},
    "secondary_publication": {"quiet_proof_invalid", "lab_secondary_yield"},
    "secondary_verification": {"next_turn"},
}
COUNTERS = lab.COUNTERS | {"pending_capture", "pending_send", "guard"}


def _natural(value):
    return type(value) is int and value >= 0


def _fields(data, names):
    require(type(data) is dict and set(data) == set(names.split()), "fields")


def _list(data, size=None):
    require(type(data) is list and (size is None or len(data) == size), "array")
    return data


def _room(room, trace, enabled, arm):
    require(
        type(room) is dict
        and set(room) == COUNTERS | {"pcm", "tempo", "opens", "drops"}
        and room["tempo"] is enabled
        and room["pcm"] == trace["pcm_sha256"],
        "wrong_channel",
    )
    n = len(trace["vad"])
    require(all(_natural(room[k]) and room[k] <= n for k in COUNTERS), "counter")
    last = -1
    for opening in _list(room["opens"], room["detected"]):
        _fields(opening, "frame tempo score")
        frame, bits = opening["frame"], opening["score"]
        require(
            _natural(frame) and last < frame < n and type(opening["tempo"]) is bool,
            "opening_clock",
        )
        last = frame
        p = cache.engine.probability(bits)
        primary = trace["primary"]["scores"][frame]
        if opening["tempo"]:
            require(
                enabled
                and p >= cache.EXTRA
                and cache.engine.probability(primary) < cache.THRESHOLD
                and any(
                    cache.engine.probability(trace["extra"][i]) >= cache.EXTRA
                    and cache.engine.probability(trace["extra"][i]) <= p
                    and all(
                        cache.engine.probability(v) < cache.THRESHOLD
                        for v in trace["primary"]["scores"][i : frame + 1]
                    )
                    and max(
                        map(cache.engine.probability, trace["extra"][i : frame + 1])
                    )
                    == p
                    for i in range(max(0, frame - 10), frame - 2)
                ),
                "foreign_tempo_score",
            )
        else:
            require(p >= cache.THRESHOLD and bits == primary, "foreign_primary_score")
    pre = 0
    for drop in _list(room["drops"], room["dropped"]):
        _fields(drop, "stage cause")
        stage, cause = drop["stage"], drop["cause"]
        require(
            cause in DROPS.get(stage, ())
            and (enabled or stage in {"standby", "arbitration"})
            and (cause != "lab_secondary_yield" or arm != "desk"),
            "unexpected_drop",
        )
        pre += stage in PRE
    require(
        room["detected"]
        == sum(
            room[k]
            for k in (
                "no_speech",
                "incomplete",
                "yielded",
                "selected",
                "pending_capture",
            )
        )
        + pre
        and room["selected"]
        == room["published"] + room["pending_send"] + room["dropped"] - pre
        and room["recovered"] <= room["selected"],
        "accounting",
    )


def _location(start, length, samples):
    return (
        _natural(start)
        and start % lab.FRAME == 0
        and _natural(length)
        and length > 0
        and length % (lab.FRAME // 2) == 0
        and start + length <= samples
    )


def _clips(row, samples):
    rooms = row["rooms"]
    calls = []
    for call in _list(row["calls"]):
        _fields(call, "pcm samples starts")
        starts = _list(call["starts"], 4)
        require(
            cache._sha(call["pcm"])
            and any(s is not None for s in starts)
            and all(
                s is None or _location(s, call["samples"], samples) for s in starts
            ),
            "verifier_input",
        )
        # In a tie several room origins can be byte-identical.
        require(
            any(
                start is not None
                and room["tempo"]
                and room["selected"]
                and any(
                    o["tempo"]
                    and start <= o["frame"] * lab.FRAME < start + call["samples"]
                    for o in room["opens"]
                )
                for start, room in zip(starts, rooms, strict=True)
            ),
            "verifier_unselected",
        )
        calls.append(call)
    counts = Counter()
    unused = [list(r["opens"]) for r in rooms]
    for clip in _list(row["published"]):
        _fields(clip, "room kind score solo ambiguous cut start end pcm")
        r, kind = clip["room"], clip["kind"]
        start, end = clip["start"], clip["end"]
        require(
            _natural(r)
            and r < 4
            and kind in ("primary", "recovered", "tempo")
            and all(type(clip[k]) is bool for k in ("solo", "ambiguous", "cut"))
            and cache._sha(clip["pcm"])
            and _natural(end)
            and _natural(start)
            and _location(start, end - start, samples)
            and _natural(clip["score"]),
            "publication",
        )
        counts[r] += 1
        opening = next(
            (
                o
                for o in unused[r]
                if o["tempo"] == (kind == "tempo")
                and o["score"] == clip["score"]
                and start <= o["frame"] * lab.FRAME < end
            ),
            None,
        )
        require(opening is not None, "unopened_clip")
        unused[r].remove(opening)
        if kind == "recovered":
            counts[r, "recovered"] += 1
            require(clip["ambiguous"] and not clip["solo"], "recovery_claim")
        if kind == "tempo":
            match = next(
                (
                    c
                    for c in calls
                    if c["pcm"] == clip["pcm"]
                    and c["samples"] == end - start
                    and c["starts"][r] == start
                ),
                None,
            )
            require(match is not None, "unverified_tempo")
            calls.remove(match)
    for r, room in enumerate(rooms):
        require(
            counts[r] == room["published"]
            and counts[r, "recovered"] == room["recovered"],
            "publication_count",
        )
    # Every unused call must have a possible cancellation, pending result
    # or secondary veto. Cancellations can precede dispatch to the double.
    need = sum(
        d["stage"] == "secondary_publication" for room in rooms for d in room["drops"]
    )
    may = sum(
        room["pending_send"]
        + sum(d["stage"] == "secondary_verification" for d in room["drops"])
        for room in rooms
    )
    require(need <= len(calls) <= need + may, "verifier_count")


def _checked(row, expected, grid, links, raw):
    _fields(row, "index rotation reverse arm order rooms calls published")
    index, rotation, reverse, arm = expected
    t = grid["trials"][index]
    order = [(role + rotation) % 4 for role in t["order"]]
    if reverse:
        order.reverse()
    require(
        _natural(row["index"])
        and row["index"] == index
        and _natural(row["rotation"])
        and row["rotation"] == rotation
        and row["reverse"] is reverse
        and row["arm"] == arm
        and row["order"] == order
        and all(_natural(n) for n in row["order"]),
        "trial_order",
    )
    keys = links[index]["pcm_sha256"]
    for r, room in enumerate(_list(row["rooms"], 4)):
        motion = raw[keys[(r - rotation) % 4]]
        _room(room, motion, r == 0 or arm.startswith("all_"), arm)
    _clips(row, grid["samples"][t["sample"]]["samples"])
    return row


def _source():
    state = cache.engine.source()
    runner = lab.RUST.with_suffix("") / "measured/tempo/run"
    for path in [
        runner / "pipeline.rs",
        *(runner / "pipeline").glob("*.rs"),
        Path(__file__),
        exp.LAB / "array_tempo_matrix_score.py",
        exp.LAB / "ARRAY_TEMPO_MATRIX.md",
    ]:
        state["runners"][path.relative_to(exp.ROOT).as_posix()] = exp.digest(path)
    return state


def _input(root, out, origin):
    cache._paths(root, out)
    name, seal = origin
    require(
        re.fullmatch("rc[0-9]+pr5a[a-z0-9-]*", name) and root / name != out, "origin"
    )
    grid, _, links, parent = cache.load_verified(root, root / name, seal)
    return (
        grid,
        links,
        dict(
            directory=name,
            sha256=seal,
            git=parent["source"]["git"],
            files=parent["files"],
        ),
        _source(),
    )


def _launch(root, out, source):
    cmd = lab.CARGO.copy()
    pos = cmd.index("--test")
    cmd[pos:pos] = ["--features", "voice-lab"]
    cmd[cmd.index("synthetic_array_election")] = TEST
    env = exp.environment()
    env.update(
        NEXA_TEMPO_ROOT=str(root),
        NEXA_TEMPO_OUT=str(out),
        NEXA_TEMPO_CACHE=str(root / source["directory"]),
        **{
            f"NEXA_TEMPO_{k.upper()}_SHA256": source["files"][filename]
            for k, filename in (
                ("plan", "plan.json"),
                ("links", "links.jsonl"),
                ("trace", "trace.jsonl"),
            )
        },
    )
    require(exp.invoke(cmd, env) == 0, "native_failed")


def _inventory(out, names):
    require(
        out.is_dir()
        and not out.is_symlink()
        and out.stat().st_mode & 0o777 == 0o700
        and {p.name for p in out.iterdir()} == set(names),
        "inventory",
    )
    return {f: exp.digest(cache._regular(out / f)) for f in names}


def _inspect(root, out, state, verify):
    grid, links, parent, source = state
    expected = (
        ("observed.jsonl", "paired.jsonl", "run.json")
        if verify
        else ("observed.jsonl",)
    )
    files = _inventory(out, expected)
    observed = iter(records(out / "observed.jsonl"))
    raw = {
        t["pcm_sha256"]: t for t in records(root / parent["directory"] / "trace.jsonl")
    }
    results = score.Results()
    digest = hashlib.sha256()
    with (out / "paired.jsonl").open("rb" if verify else "xb") as paired:
        if not verify:
            os.fchmod(paired.fileno(), 0o600)
        for index, t in enumerate(grid["trials"]):
            sample = grid["samples"][t["sample"]]
            for rotation in (0, 3):
                for reverse in (False, True):
                    arms = {
                        arm: _checked(
                            next(observed, None),
                            (index, rotation, reverse, arm),
                            grid,
                            links,
                            raw,
                        )
                        for arm in score.ARMS
                    }
                    record = results.add(sample, t, arms)
                    payload = cache.canonical(record)
                    digest.update(payload)
                    if verify:
                        require(paired.readline() == payload, "pair_changed")
                    else:
                        paired.write(payload)
        require(
            next(observed, None) is None and (not verify or not paired.read(1)),
            "extra_row",
        )
    require(len(grid["trials"]) == 288, "incomplete_grid")
    rows = {
        "observed.jsonl": files["observed.jsonl"],
        "paired.jsonl": digest.hexdigest(),
    }
    if verify:
        rows["run.json"] = files["run.json"]
    require(_inventory(out, rows) == rows, "rows_changed")
    return dict(
        schema="nexa-synthetic-array-tempo-matrix-v1",
        preregistration=PROTOCOL,
        source=source,
        producer=parent,
        files={k: v for k, v in rows.items() if k != "run.json"},
        rooms=lab.ROOMS,
        verifier="always_approve_padded_secondary",
        cpu_inference=False,
        asr_measured=False,
        actions_measured=False,
        rollout_eligible=False,
        summary=results.report(),
    )


def run(root: Path, out: Path, origin):
    state = _input(root, out, origin)
    require(not out.exists() and not out.is_symlink(), "new_output_required")
    out.mkdir(mode=0o700)
    _launch(root, out, state[2])
    report = _inspect(root, out, state, False)
    require(state == _input(root, out, origin), "input_changed")
    cache._write(out / "run.json", report)
    return exp.digest(cache._regular(out / "run.json"))


def load_verified(root: Path, out: Path, origin, seal: str):
    cache._paths(root, out)
    report = out / "run.json"
    require(cache._sha(seal) and exp.digest(cache._regular(report)) == seal, "seal")
    state = _input(root, out, origin)
    replay = _inspect(root, out, state, True)
    require(
        state == _input(root, out, origin)
        and hashlib.sha256(cache.canonical(replay)).hexdigest() == seal
        and exp.digest(report) == seal,
        "stale_run",
    )
    return replay


def main(argv=None):
    parser = exp.Parser(description=__doc__, allow_abbrev=False)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--input", nargs=2, metavar=("CACHE", "SHA256"), required=True)
    parser.add_argument("--verify", metavar="SHA256")
    args = parser.parse_args(argv)
    try:
        if args.verify is None:
            print(run(args.root, args.out, args.input))
        else:
            load_verified(args.root, args.out, args.input, args.verify)
    except (
        exp.Invalid,
        OSError,
        ValueError,
        KeyError,
        TypeError,
        IndexError,
        subprocess.SubprocessError,
    ):
        print("PR5-B: invalid evidence or incomplete run", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
