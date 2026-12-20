"""FT104-X. Compare synthetic BA1 publications and per-invocation receipts.

The launcher binds each event/log pair. Receipt ordinals restart in each
partition. Reverse runs submit guard first but keep file-internal order.
Reasons explain only these observations. FT97 has no reason witnesses and
cannot establish causes for a different run, including FT97-X.
"""

from collections import Counter
import os
from pathlib import Path
import sys

import drop_compare as drop
import drop_receipts
import experiment as exp
from experiment import Invalid, require
from hybrid_run import encode, sha
import secondary_contrast as comparison

SUITE = "ba1"
SPLITS = comparison.prefix.SPLITS
RUNS = comparison.RUNS
NAMES = tuple(
    f"{arm}-{split}.{ext}"
    for arm in RUNS
    for split in SPLITS
    for ext in ("jsonl", "log")
)
bank, store, onset = comparison.bank, comparison.store, comparison.onset


def _parts(attempt, seals):
    # Input pins are positional. A changed launcher contract must be
    # reviewed before it can consume the same flat list of 24 digests.
    require(
        RUNS == ("af", "bf", "br", "ar")
        and SPLITS == ("tune", "holdout", "guard")
        and comparison.capture.TIMER_FIELDS
        == ("max_wake_ms", "trace[*][2]", "clips[*].shadow_ms"),
        "ft104_contract",
    )
    require(type(attempt) is int and 1 <= attempt <= 4, "ft104_attempt")
    require(type(seals) is list and len(seals) == len(NAMES), "ft104_seals")
    name = SUITE if attempt == 1 else f"{SUITE}-{attempt}"
    return name, dict(zip(NAMES, map(bank._pin, seals), strict=True))


def _snapshot(folder):
    before = bank._snapshot(folder)
    require(before[1].keys() == {"build", *NAMES}, "ft104_files")
    require(
        store.locked(folder / "build")
        == f"{drop.TARGET} {bank._pin(drop.BINARY)}\n".encode(),
        "ft104_build",
    )
    return before, comparison._source() | {
        n: exp.digest(exp.LAB / (n + ".py"))
        for n in ("drop_ba1", "drop_compare", "drop_receipts")
    }


def _partitions(slots):
    orders = list(onset._schedule(SUITE, slots))
    require(
        len(slots) == 1204
        and tuple(map(len, orders)) == (348, 280, 576)
        and [i for part in orders for i, _ in part] == list(range(len(slots)))
        and len({key for part in orders for _, key in part}) == len(slots)
        and all(
            slots[i][0]["split"] == split and slots[i][0]["id"] == key
            for split, part in zip(SPLITS, orders, strict=True)
            for i, key in part
        )
        and all(
            pcm is not None and type(case["request"]) is bool for case, pcm, _ in slots
        ),
        "ft104_slots",
    )
    return list(zip(SPLITS, orders, strict=True))


def _stream(folder, pins, arm, slots, parts):
    def take(name):
        path = folder / name
        store.private(path)
        raw = comparison.read(path, comparison.fresh.LIMIT)
        require(sha(raw) == pins[name], "ft104_stream")
        return raw

    # _stream validates each WAV, ID and crop and restores global BA1 order.
    # Feed parse exactly one invocation at a time in its original order.
    events = comparison._stream(SUITE, slots, arm, take, {})
    result = [None] * len(slots)
    for split, order in reversed(parts) if arm.endswith("r") else parts:
        name = f"{arm}-{split}.log"
        batch = [events[i] for i, _ in order]
        drops = drop_receipts.parse(store.locked(folder / name, pins[name]), batch)
        for (i, key), event, reasons in zip(order, batch, drops, strict=True):
            require(event["id"] == key and result[i] is None, "ft104_ordinal")
            result[i] = event, reasons
    require(all(pair is not None for pair in result), "ft104_count")
    return result


def _tally(rows, positions):
    require(
        all(
            type(rows[i][0]["dropped"]) is int
            and rows[i][0]["dropped"] == len(rows[i][1])
            for i in positions
        ),
        "ft104_tally",
    )
    counts = Counter(
        f"{stage}/{cause}" for i in positions for stage, cause in rows[i][1]
    )
    return dict(
        waves=len(positions),
        with_drop=sum(bool(rows[i][1]) for i in positions),
        counts=counts,
    )


def _group(positions, runs, details):
    pairs = {}
    for tag, changes in details.items():
        rows = [row for row in changes if row["position"] in positions]
        pairs[tag] = dict(
            waves=len(positions),
            disagreements=len(rows),
            content_changed=sum(row["content_changed"] for row in rows),
            detector_changed=sum(row["detector_changed"] for row in rows),
            receipt_changed=None
            if tag.startswith("native_")
            else sum(row["receipt_changed"] for row in rows),
        )
    return dict(
        waves=len(positions),
        per_arm={arm: _tally(rows, positions) for arm, rows in runs.items()},
        pairs=pairs,
    )


def _report(slots, native, runs):
    require(
        list(runs) == list(RUNS)
        and all(len(rows) == len(native) == len(slots) for rows in runs.values()),
        "ft104_count",
    )
    details = {tag: [] for tag in ("aa", "bb", "native_af", "native_ar")}
    for i, (case, _, _) in enumerate(slots):
        old = native[i], None
        af, ar = runs["af"][i], runs["ar"][i]
        bf, br = runs["bf"][i], runs["br"][i]
        # BA1 has no generation aliases. Never normalize a different identity.
        require(
            all(
                row is not None
                and row["id"] == case["id"]
                and row["sha256"] == case["sha256"]
                for row, _ in (old, af, bf, br, ar)
            ),
            "ft104_identity",
        )
        for tag, a, b in (
            ("aa", af, ar),
            ("bb", bf, br),
            ("native_af", old, af),
            ("native_ar", old, ar),
        ):
            change = drop._contrast(a, b)
            if change is not None:
                require(
                    change.keys()
                    == {
                        "content_changed",
                        "detector_changed",
                        "receipt_changed",
                        "left",
                        "right",
                    }
                    and all(
                        change[side].keys()
                        == {
                            "dropped",
                            "reasons",
                            "selected",
                            "detected",
                            "kinds",
                            "content",
                        }
                        for side in ("left", "right")
                    ),
                    "ft104_fields",
                )
                details[tag].append(
                    dict(
                        position=i,
                        split=case["split"],
                        request=case["request"],
                        **change,
                    )
                )
    groups = {}
    for split in (None, *SPLITS):
        for label, request in (("all", None), ("request", True), ("control", False)):
            name = label if split is None else f"split/{split}/{label}"
            positions = {
                i
                for i, (case, _, _) in enumerate(slots)
                if (split is None or case["split"] == split)
                and (request is None or case["request"] is request)
            }
            groups[name] = _group(positions, runs, details)
    return dict(
        readable=list(range(len(slots))),
        per_arm=groups["all"]["per_arm"],
        pairs={tag: len(slots) for tag in details},
        disagreements={tag: len(rows) for tag, rows in details.items()},
        details=details,
        groups=groups,
    )


def run(root: Path, baseline, attempt, seals, verify=None):
    name, pins = _parts(attempt, seals)
    bank._pin(baseline)
    parent = store.private(root, folder=True)
    folder, out = root / ("ft104d-" + name), root / ("ft104x-" + name)
    if verify is None:
        require(not os.path.lexists(out), "ft104_exists")
    else:
        prior = onset._sealed(out, bank._pin(verify))
    before, sources = _snapshot(folder)
    slots, native, _, proof = comparison._reference(root, SUITE, baseline)
    parts = _partitions(slots)
    runs = {arm: _stream(folder, pins, arm, slots, parts) for arm in RUNS}
    raw = encode(
        dict(
            schema="nexa-synthetic-ft104x-v1",
            suite=SUITE,
            attempt=attempt,
            synthetic_only=True,
            diagnostic_only=True,
            independent_validation=False,
            production_authorized_by_report=False,
            physical_actions_measured=False,
            functional_success_measured=False,
            historical_causes_attributed=False,
            native_receipts_available=False,
            baseline=baseline,
            streams=pins,
            executable_declared_by_launcher=dict(
                revision=drop.TARGET, sha256=drop.BINARY
            ),
            ignored_for_content=["id", *comparison.capture.TIMER_FIELDS],
            content_alias="left",
            source=sources,
            result=_report(slots, native, runs),
        )
    )
    require(
        len(raw) < store.LIMIT
        and os.path.samestat(parent, store.private(root, folder=True))
        and (before, sources) == _snapshot(folder)
        and proof == bank._snapshot(root / ("ft97-" + SUITE)),
        "ft104_binding",
    )
    seal = sha(raw)
    if verify is not None:
        require(verify == seal and prior == onset._sealed(out, verify), "ft104_verify")
    else:
        store.store_new(root, out, {onset.SUMMARY: raw})
    require(onset._sealed(out, seal)[1] == raw, "ft104_output")
    return seal


def main(argv=None):
    try:
        p = exp.Parser(description=__doc__, allow_abbrev=False)
        p.add_argument("root", type=Path)
        p.add_argument("baseline")
        p.add_argument("attempt", type=int, choices=(1, 2, 3, 4))
        p.add_argument("seals", nargs=len(NAMES))
        p.add_argument("--verify", action="append")
        args = p.parse_args(argv)
        [args.verify] = args.verify or [None]
        print(run(**vars(args)))
        return 0
    except (Invalid, OSError, *comparison.capture.BAD):
        print("ft104_invalid", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
