"""BA1 only. Preserve the failed SS98 control and bind both diagnostic repeats.

The original trial remains ineligible. Report its losses and the paired changes
against the full reference only when two extra controls reproduce that complete
reference. Results cannot establish why an individual publication was absent.
"""

import os
from pathlib import Path
import sys

from experiment import Invalid, require
from hybrid_run import encode, sha
import separation_measure as base

SPLITS = base.prefix.SPLITS
ORDERS = base.adapter.ORDERS
CONTROLS = dict(
    first="ss98-ba1-reference",
    forward="ss114-ba1-reference-f",
    reverse="ss114-ba1-reference-r",
)
SUITE = "ba1"


def _plan(pins):
    require(type(pins) in (list, tuple) and len(pins) == 11, "ss114_pins")
    pins = list(map(base.bank._pin, pins))
    # A control replay means a distinct read of every partition. Raw
    # durations can differ, no clock value counts towards event equivalence.
    require(len(set(pins)) == 11, "ss114_copied_stream")
    return {
        name: dict(zip(keys, chunk, strict=True))
        for name, keys, chunk in (
            ("candidate", ORDERS, pins[:2]),
            ("first", SPLITS, pins[2:5]),
            ("forward", SPLITS, pins[5:8]),
            ("reverse", SPLITS, pins[8:]),
        )
    }


def _snapshot(root, baseline, source, folder):
    return (
        base._snapshot(root, SUITE, baseline, source, folder),
        *(
            base._capture_stamp(root / name, SPLITS)
            for tag, name in CONTROLS.items()
            if tag != "first"
        ),
        dict(
            **base._sources(),
            separation_repeat=base.exp.digest(base.exp.LAB / "separation_repeat.py"),
        ),
    )


def _events(folder, slots, pins):
    rows = []
    for split in SPLITS:
        group = {c["id"]: c for c, _, _ in slots if c["split"] == split}
        signals = {c["id"]: x for c, x, _ in slots if c["split"] == split}
        raw = base._stream(folder, split, pins[split])
        rows.extend(base.prefix._events(raw, group, signals))
    require(
        len(rows) == len(slots) == 1204
        and all(
            row["id"] == c["id"] and row["sha256"] == c["sha256"]
            for row, (c, _, _) in zip(rows, slots, strict=True)
        ),
        "ss114_alignment",
    )
    return rows


def _totals(events):
    return dict(
        scheduled=len(events),
        published=sum(bool(r["clips"]) for r in events),
        clips=sum(len(r["clips"]) for r in events),
        dropped=sum(r["dropped"] for r in events),
        **base.cross._keys(events),
    )


def _controls(root, slots, baseline, pins):
    require(len(baseline) == len(slots) == 1204, "ss114_size")
    native = _totals(baseline)
    out = {"reference": native}
    for tag, name in CONTROLS.items():
        events = _events(root / name, slots, pins[tag])
        observed = _totals(events)
        if tag == "first":
            # Keep all differences. Do not retrospectively drop discordant cases.
            different = [
                i
                for i, (a, b) in enumerate(zip(baseline, events, strict=True))
                if base.cross._keys([a]) != base.cross._keys([b])
            ]
            require(bool(different) and observed != native, "ss114_initial_match")
            observed["changed_positions"] = different
            observed["lost_publications"] = [
                i for i in different if baseline[i]["clips"] and not events[i]["clips"]
            ]
            observed["new_publications"] = [
                i for i in different if events[i]["clips"] and not baseline[i]["clips"]
            ]
            observed["by_split"] = {
                split: sum(slots[i][0]["split"] == split for i in different)
                for split in SPLITS
            }
        else:
            require(observed == native, "ss114_unstable_control")
        out[tag] = observed
    return out


def verified(root, arm, baseline, filtered, streams, verify=None):
    source = base.adapter._out(root, SUITE, arm, baseline)
    target = root / ("ss114-ba1-" + arm)
    folder = root / (source.name + "-capture")
    pins = _plan(streams)
    base.bank._pin(filtered)
    if verify is not None:
        prior = base.onset._sealed(target, base.bank._pin(verify))
    before = _snapshot(root, baseline, source, folder)
    slots, events, views, index = base.adapter.verified(
        root, SUITE, arm, baseline, filtered
    )
    controls = _controls(root, slots, events, pins)
    rows, result = base.cross.validated(
        SUITE,
        slots,
        events,
        views,
        *(base._stream(folder, name, pins["candidate"][name]) for name in ORDERS),
    )
    data = dict(
        schema="nexa-synthetic-ss114-v1",
        synthetic_only=True,
        independent_validation=False,
        production_authorized_by_report=False,
        historical_causes_attributed=False,
        initial_trial_eligible=False,
        diagnostic_only=True,
        suite=SUITE,
        arm=arm,
        input_plan=base.adapter.PLAN,
        inputs=dict(baseline=baseline, filtered=filtered, streams=pins),
        executable_declared_by_launcher=dict(
            revision=base.native.REVISION, sha256=base.native.BINARY
        ),
        source=before[-1],
        identical_wave_positions=base._identity(events, rows),
        controls=controls,
        decisions=index["counts"],
        result=result,
    )
    require(before == _snapshot(root, baseline, source, folder), "ss114_changed")
    if verify is not None:
        require(
            prior == base.onset._sealed(target, verify) and prior[1] == encode(data),
            "ss114_verify",
        )
    return data


def evaluate(root, arm, baseline, filtered, streams, verify=None):
    data = verified(root, arm, baseline, filtered, streams, verify)
    if verify is not None:
        return verify
    folder = root / ("ss114-ba1-" + arm)
    raw = encode(data)
    ticket = sha(raw)
    require(len(raw) < base.store.LIMIT, "ss114_size")
    base.store.store_new(root, folder, {base.onset.SUMMARY: raw})
    require(base.onset._sealed(folder, ticket)[1] == raw, "ss114_publish")
    return ticket


def main(argv=None):
    mask = os.umask(0o077)
    try:
        parser = base.exp.Parser(description=__doc__, allow_abbrev=False)
        parser.add_argument("root", type=Path)
        parser.add_argument("arm", choices=base.adapter.model.WEIGHTS)
        parser.add_argument("baseline")
        parser.add_argument("filtered")
        parser.add_argument("streams", nargs=11)
        parser.add_argument("--verify", action="append")
        a = parser.parse_args(argv)
        [a.verify] = a.verify or [None]
        print(evaluate(**vars(a)))
        return 0
    except (
        Invalid,
        OSError,
        TypeError,
        ValueError,
        KeyError,
        IndexError,
        ArithmeticError,
    ):
        print("ss114_failed", file=sys.stderr)
        return 1
    finally:
        os.umask(mask)


if __name__ == "__main__":
    raise SystemExit(main())
