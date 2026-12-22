"""AR228. Could a non-triggered room have challenged a clear winner?

Frozen synthetic streams only. A first crossing is an analysis clock.
A bit changes neither capture nor authorization. No estimated destination.
"""

from collections import Counter
import os
from pathlib import Path
import subprocess
import sys

import array_listen as lab
import array_objection as rule
import experiment as exp
from experiment import require
import hybrid_run
from hybrid_run import encode, sha
import name_cover
import wake_onset_gate

a = lab.capture
PLAN = "7b809bbce227cd43d2b04269277b041268393225e11ecc6a13eb5072ae75d847"
OUT = "ar228-rival"
LEVELS = ("clear_source", "clear_other", "clear_tie")


def _stream(root, grid, body):
    trace = a._records(body["trajectories.jsonl"], 2784)
    a.engine.traces(trace)
    cache = {
        r["pcm_sha256"]: (
            [
                i
                for i, b in enumerate(r["primary"])
                if a.engine.probability(b) >= name_cover.native_score(0.40)
            ],
            [a.engine.probability(b) for b in r["vad"]],
        )
        for r in trace
    }
    observed = a._records(body["observed.jsonl"], 1392)
    for i, (trial, r) in enumerate(zip(grid["trials"], observed, strict=True)):
        sample = grid["samples"][trial["sample"]]
        if i % 8 == 0:
            source = a.load_wave(root / "tune" / (sample["id"] + ".wav"), sample)
        if i % 2 == 0:
            mixes = [
                a.array_rebuild.synthesize(
                    sample, source, trial["profile"], n, trial["seed"]
                )
                for n in range(4)
            ]
            hashes = [sha(x.tobytes()) for x in mixes]
            hits, vads = zip(*(cache[k] for k in hashes), strict=True)
        counts = r["observed"]["counts"]
        require(
            r["hashes"] == hashes
            and all(
                counts[room]["detected"] == int(bool(h))
                for room, h in zip(a.lab.ROOMS, hits, strict=True)
            ),
            "ar228_trigger",
        )
        yield trial, sample, mixes, hits, vads


def _observe(slot, mixes, hits, vads):
    events = slot["events"]
    active = slot["detected"]
    require([bool(v) for v in hits] == active, "ar228_hit")
    if not events:
        return "unpublished", None
    if len(events) != 1:
        return "multiple", None
    e = events[0]
    if e["ambiguous"]:
        return "ambiguous", None
    if e["recovered"] or e["clipped"]:
        return "protected", None
    winner = e["winner"]
    require(
        type(winner) is int and 0 <= winner < 4 and len(active) == 4 and active[winner],
        "ar228_winner",
    )
    at = hits[winner][0]
    # Never derive the analysis time from the scripted onset or window.
    require(e["start"] <= at * a.FRAME < e["start"] + e["samples"], "ar228_time")
    result = rule.objection(mixes, vads, active, winner, at)
    require(
        result.keys() == {"eligible", "relative", "joint"}
        and all(type(v) is bool for v in result.values())
        and result["joint"] <= result["relative"] <= result["eligible"],
        "ar228_flags",
    )
    key = (
        "clear_tie"
        if slot["profile"] == "tie"
        else "clear_source"
        if winner == 0
        else "clear_other"
    )
    return key, result


def _classify(slot, case, mixes, hits, vads):
    label, r = _observe(slot, mixes, hits, vads)
    row = Counter(
        cases=1,
        published=int(bool(slot["events"])),
        detected=int(any(slot["detected"])),
    )
    row[label] = 1
    names = (
        ["request"]
        if case["request"]
        else ["control", "negated" if case["named"] else "without_name"]
    )
    if case["text"] == "Nexa, apagá la luz":
        require(case["request"] and slot["id"].split("-")[2] == "001", "ar228_literal")
        names.append("literal_off")
    if r is not None:
        alone = sum(slot["detected"]) == 1
        row[label + "_single"] = int(alone)
        for k, b in r.items():
            row[label + "_" + k] = int(b)
            row[label + "_single_" + k] = int(alone and b)
    return names, row


def _summarize(root, data, body):
    cases, slots, _ = data
    groups = {o: {} for o in a.ORDERS}
    seq = _stream(root, a.plan(cases), body)
    seen = 0
    for i, (slot, (trial, sample, mixes, hits, vads)) in enumerate(
        zip(slots, seq, strict=True)
    ):
        require(
            slot["id"] == sample["id"]
            and slot["profile"] == trial["profile"]
            and slot["order"] == a.ORDERS[i % 2],
            "ar228_pair",
        )
        names, row = _classify(slot, cases[slot["id"]], mixes, hits, vads)
        for name in names:
            group = groups[slot["order"]].setdefault(name, {})
            for profile in ("all", slot["profile"]):
                group.setdefault(profile, Counter()).update(row)
        seen += 1
    require(seen == 1392, "ar228_size")
    for order, values in groups.items():
        for k, n in (
            ("request", 204),
            ("literal_off", 12),
            ("control", 492),
            ("without_name", 468),
            ("negated", 24),
        ):
            r = values[k]["all"]
            require(
                r["cases"] == n
                and n
                == sum(
                    r[tag]
                    for tag in (
                        *LEVELS,
                        "ambiguous",
                        "unpublished",
                        "multiple",
                        "protected",
                    )
                ),
                "ar228_partition",
            )
    return groups


def build(root):
    full = lab._inventory(root)
    (stamp, prior, *_), _, info, data = full
    folder = root / a.OUTPUT
    pins = lab.STORE.record(prior, "ar228_prior")["files"]
    body = {k: lab.STORE.locked(folder / k, pins[k]) for k in a.ARTIFACTS}
    paths = [
        Path(m.__file__)
        for m in (
            sys.modules[__name__],
            rule,
            wake_onset_gate,
            name_cover,
            exp,
            lab,
            hybrid_run,
            a,
            a.array_rebuild,
            a.engine,
        )
    ]
    protocol = exp.LAB / "ARRAY_OBJECTION.md"
    require(
        protocol.resolve(strict=True) == protocol
        and all(p.parent == exp.LAB and p.resolve(strict=True) == p for p in paths)
        and rule._floor is wake_onset_gate._floor
        and rule.f32 is name_cover.native_score,
        "ar228_method",
    )
    files = {p.name: p for p in [*paths, protocol]}
    snap = exp.stamps(files)
    method = {k: exp.digest(p) for k, p in files.items()}
    require(method[protocol.name] == PLAN, "ar228_plan")
    stats = _summarize(root, data, body)
    report = encode(
        dict(
            schema="nexa-synthetic-ar228-v1",
            **a.FLAGS,
            clock="first_primary_crossing",
            destination_changed=False,
            source=info,
            method=method,
            groups=stats,
        )
    )
    require(
        lab._source(root) == full[:3]
        and a.bank._snapshot(folder) == stamp
        and method == {k: exp.digest(p) for k, p in files.items()}
        and exp.stamps(files) == snap,
        "ar228_drift",
    )
    return report


def run(root, verify=None):
    lab.STORE.private(root, folder=True)
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "ar228_cpu")
    out = root / OUT
    if verify is None:
        require(not os.path.lexists(out), "ar228_exists")
    else:
        old = lab.SEALED(out, a.bank._pin(verify))
    raw = build(root)
    pin = sha(raw)
    if verify is None:
        lab.STORE.store_new(root, out, {"summary.json": raw})
        require(lab.SEALED(out, pin)[1] == raw, "ar228_write")
    else:
        require(
            pin == verify and old == lab.SEALED(out, pin) and old[1] == raw,
            "ar228_verify",
        )
    return pin


def main(argv=None):
    p = exp.Parser(description=__doc__, allow_abbrev=False)
    p.add_argument("root", type=Path)
    p.add_argument("--verify", action="append")
    args = p.parse_args(argv)
    try:
        require(not args.verify or len(args.verify) == 1, "ar228_option")
        pin = run(args.root, args.verify[0] if args.verify else None)
    except (
        exp.Invalid,
        ValueError,
        TypeError,
        OSError,
        KeyError,
        IndexError,
        OverflowError,
        subprocess.SubprocessError,
    ):
        print("ar228_invalid", file=sys.stderr)
        return 1
    print(pin)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
