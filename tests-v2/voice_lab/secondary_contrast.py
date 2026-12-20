"""FT97-X. Compare synthetic deliveries from the same four sealed replays.

A position is one scheduled wave, including holes. A recovery here means a
first secondary publication where FT97-V found an opportunity and no delivery.
It says nothing about recognition, authorization or actions. Never choose a
replica on disagreement. Keep only closed diagnostics in a blocked report.
"""

from collections import Counter, defaultdict
import os
from pathlib import Path
import sys

from boundary_audit import read
from bridge_proof_inputs import COUNTERS
import experiment as exp
from experiment import Invalid, require
import fresh_measure as fresh
from hybrid_run import encode, sha
import onset_evidence as onset
import prefix_geometry as geometry
import prefix_measure as prefix
import profile_stage as store
import voice_design_bank as bank
import voice_design_capture as capture

TARGET = "360c26cacbac80887db0651dd9aa22542593e246"
HASH = "d16bc34c7cbfbc439ac3390c04f00e44806c95f2ef11a03798d3f5e113e0b5fd"
RUNS = prefix.RUNS
SUMMARY = onset.SUMMARY


def _paths(suite):
    if suite == "ba1":
        return prefix._paths(suite)
    return [arm + ".jsonl" for arm in RUNS]


def _source():
    return onset._source() | {
        name: exp.digest(exp.LAB / (name + ".py"))
        for name in (
            "secondary_contrast",
            "prefix_geometry",
            "voice_design_capture",
            "voice_design_intervals",
            "fresh_detection",
            "dual_phase_events",
            "boundary_trace",
            "boundary_audit",
            "bridge_proof_inputs",
            "phase_repeat_inputs",
            "measure",
            "experiment",
        )
    }


def _snapshot(root, state, folder, pins):
    require(os.path.samestat(store.private(root, folder=True), state), "ft97x_root")
    snap = bank._snapshot(folder)
    require(snap[1].keys() == {"build", *pins}, "ft97x_inventory")
    require(
        store.locked(folder / "build") == f"{TARGET} {bank._pin(HASH)}\n".encode(),
        "ft97x_build",
    )
    return snap, _source()


def _reference(root, suite, baseline):
    folder = root / ("ft97-" + suite)
    before, raw = onset._sealed(folder, baseline)
    index = store.record(raw, "ft97x_index")
    pins = [index["activity"][k + ".jsonl"] for k in onset.SUITES[suite][1]]
    slots, events, _, summary = onset.verified(
        root, suite, index["seal"], pins, verify=baseline
    )
    return slots, events, summary, before


def _stream(suite, slots, arm, take, blocks):
    # BA1 reverses the order of partitions, never the rows within a partition.
    # VD54 submits both generation aliases, VD86 one per readable position.
    orders = list(onset._schedule(suite, slots))
    reverse = arm.endswith("r")
    if suite == "vd86":
        grid = [(c, m, x) for c, x, m in slots]
        indices = [i for i, _ in orders[int(reverse)]]
        return fresh.detection._stream(grid, indices, take(arm + ".jsonl"))[0]
    if suite == "ba1":
        parts = list(zip(prefix.SPLITS, orders, strict=True))
        if reverse:
            parts.reverse()
        batches = [(f"{arm}-{split}.jsonl", order) for split, order in parts]
    else:
        batches = [(arm + ".jsonl", orders[int(reverse)])]
    result = [None] * len(slots)
    for path, order in batches:
        cases = {key: slots[i][2] for i, key in order}
        pcm = {key: slots[i][1] for i, key in order}
        events = prefix._events(take(path), cases, pcm)
        if suite == "vd54" and reverse:
            order, events = order[::-1], events[::-1]
        for (i, _), e in zip(order, events, strict=True):
            first = result[i]
            if first is None:
                result[i] = e
            elif geometry._key(first) != geometry._key(dict(e, id=first["id"])):
                blocks["twins_" + arm].append(i)
    return result


def _primary(event):
    return encode(
        [
            (i, {k: v for k, v in c.items() if k != "shadow_ms"})
            for i, c in enumerate(event["clips"])
            if c["kind"] == 1
        ]
    )


def _metrics(marks, event):
    clips = event["clips"]
    first = clips[0] if clips else None
    span = geometry._geometry(first, marks) if first else {}
    return dict(
        detected=int(bool(event["detected"])),
        selected=int(bool(event["selected"])),
        dropped=int(bool(event["dropped"])),
        **{"total_" + name: event[name] for name in COUNTERS},
        published=int(bool(first)),
        multiple=int(len(clips) > 1),
        publications=len(clips),
        primary=sum(c["kind"] == 1 for c in clips),
        secondary=sum(c["kind"] == 5 for c in clips),
        first_primary=int(bool(first and first["kind"] == 1)),
        first_secondary=int(bool(first and first["kind"] == 5)),
        first_cut=int(bool(first and first["leading_speech_cut"])),
        first_quiet_uncut=int(bool(first and capture.trace._quiet(first))),
        first_complete_quiet_uncut=int(
            bool(span.get("complete") and capture.trace._quiet(first))
        ),
        first_continued=int(bool(first and first["command_tail"] == "continued")),
        first_unknown=int(bool(first and first["command_tail"] == "unknown")),
        first_onset=int(span.get("onset_covered", False)),
        first_end=int(bool(first and first["start"] < marks["end"] <= first["end"])),
        first_early_end=int(span.get("early_end", False)),
        first_complete=int(span.get("complete", False)),
        first_marked_samples=span.get("marked_samples", 0),
        first_covered_samples=span.get("covered_samples", 0),
        first_lost_start_samples=span.get("lost_start_samples", 0),
        first_lost_end_samples=span.get("lost_end_samples", 0),
    )


def _first(event):
    if not event["clips"]:
        return None
    c = event["clips"][0]
    return {
        k: c[k]
        for k in ("kind", "start", "end", "leading_speech_cut", "command_tail", "solo")
    }


def _paired(marks, a, b, changed, opportunity):
    left, right = _metrics(marks, a), _metrics(marks, b)
    delta = dict(
        changed=changed,
        changed_outside=changed and not opportunity,
        opportunities=opportunity,
        recovered=opportunity and bool(right["first_secondary"]),
        unrecovered=opportunity and not right["first_secondary"],
        primary_changed=changed and _primary(a) != _primary(b),
        primary_lost=left["primary"] > right["primary"],
        primary_added=left["primary"] < right["primary"],
        displaced_primary=bool(left["first_primary"] and right["first_secondary"]),
        new_secondary_outside=not opportunity
        and right["secondary"] > left["secondary"],
    )
    for k in (
        "detected",
        "published",
        "multiple",
        "first_primary",
        "first_secondary",
        "first_quiet_uncut",
        "first_complete_quiet_uncut",
        "first_onset",
        "first_end",
        "first_complete",
        "first_cut",
    ):
        delta["gained_" + k] = left[k] < right[k]
        delta["lost_" + k] = left[k] > right[k]
    for edge in ("start", "end"):
        x = a["clips"][0][edge] if a["clips"] else None
        y = b["clips"][0][edge] if b["clips"] else None
        delta["earlier_" + edge] = x is not None and y is not None and y < x
        delta["later_" + edge] = x is not None and y is not None and y > x
    return left, right, {k: int(v) for k, v in delta.items()}


def _scores(row):
    return encode(
        [row["threshold"], row["peak"], row["secondary"], [t[:2] for t in row["trace"]]]
    )


def _report(suite, slots, native, runs, reference, blocks):
    opportunities = set(reference["groups"]["all"]["opportunity_positions"])
    shifts = set()
    for i, (_, pcm, _) in enumerate(slots):
        events = [native[i], *(runs[k][i] for k in RUNS)]
        require(all((e is None) == (pcm is None) for e in events), "ft97x_hole")
        if pcm is None:
            continue
        old, a, b, br, ar = map(geometry._key, events)
        for name, x, y in (
            ("native_af", old, a),
            ("native_ar", old, ar),
            ("aa", a, ar),
            ("bb", b, br),
        ):
            if x != y:
                blocks[name].append(i)
        if a != b:
            shifts.add(i)
            # FT97-N has no reason to change either detector's score.
            if _scores(events[1]) != _scores(events[2]):
                blocks["detector"].append(i)
    if blocks:
        return None

    def group():
        return dict(slots=0, unavailable=0, a=Counter(), b=Counter(), changes=Counter())

    groups = defaultdict(group, opportunity=group(), outside=group())
    positions = []
    for i, slot in enumerate(slots):
        case, pcm, marks = slot
        opportunity = i in opportunities
        if pcm is not None:
            a, b = runs["af"][i], runs["bf"][i]
            left, right, delta = _paired(marks, a, b, i in shifts, opportunity)
            if opportunity or i in shifts:
                positions.append(
                    dict(
                        position=i,
                        split=case["split"],
                        profile=marks["profile"],
                        cohort=case["cohort"],
                        request=case["request"],
                        f02=case["request"] and case["goal"] == "f02",
                        opportunity=opportunity,
                        a=left,
                        b=right,
                        first_a=_first(a),
                        first_b=_first(b),
                        changed_counters=[k for k in COUNTERS if a[k] != b[k]],
                        changes=[k for k, v in delta.items() if v],
                    )
                )
        for name in (
            *onset._groups(suite, i, slot),
            "opportunity" if opportunity else "outside",
        ):
            cell = groups[name]
            cell["slots"] += 1
            if pcm is None:
                cell["unavailable"] += 1
            else:
                cell["a"].update(left)
                cell["b"].update(right)
                cell["changes"].update(delta)
    require(
        groups["all"]["changes"]["opportunities"] == len(opportunities)
        and groups["all"]["changes"]["changed"] == len(shifts),
        "ft97x_accounting",
    )
    return dict(groups=dict(groups), positions=positions)


def verified(root: Path, suite: str, baseline: str, streams, verify=None):
    """Rebuild (slots, runs, summary) in slot order. Inspect blocked before reuse."""
    try:
        require(
            isinstance(root, Path) and type(suite) is str and suite in onset.SUITES,
            "ft97x_suite",
        )
        bank._pin(baseline)
        paths = _paths(suite)
        require(
            type(streams) in (list, tuple) and len(streams) == len(paths), "ft97x_pins"
        )
        pins = dict(zip(paths, map(bank._pin, streams), strict=True))
        state = store.private(root, folder=True)
        folder = root / ("ft97n-" + suite)
        out = root / ("ft97x-" + suite)
        if verify is not None:
            prior = onset._sealed(out, bank._pin(verify))
        before = _snapshot(root, state, folder, pins)
        slots, native, reference, stamp = _reference(root, suite, baseline)
        todo = pins.copy()

        def take(name):
            path = folder / name
            raw = read(path, fresh.LIMIT) if store.private(path).st_size else b""
            require(sha(raw) == todo.pop(name), "ft97x_stream")
            return raw

        blocks = defaultdict(list)
        runs = {k: _stream(suite, slots, k, take, blocks) for k in RUNS}
        result = _report(suite, slots, native, runs, reference, blocks)
        summary = dict(
            schema="nexa-synthetic-ft97x-v1",
            suite=suite,
            synthetic_only=True,
            functional_success_measured=False,
            physical_actions_measured=False,
            production_authorized_by_report=False,
            independent_validation=False,
            executable_declared_by_launcher=dict(revision=TARGET, sha256=HASH),
            baseline=baseline,
            streams=pins,
            ignored_for_content=list(capture.TIMER_FIELDS),
            source=before[1],
            slots=len(slots),
            readable=sum(e is not None for e in native),
            blocked=bool(blocks),
            discrepancies=dict(blocks),
            result=result,
        )
        require(
            not todo
            and before == _snapshot(root, state, folder, pins)
            and stamp == bank._snapshot(root / ("ft97-" + suite)),
            "ft97x_changed",
        )
        if verify is not None:
            require(
                prior == onset._sealed(out, verify) and prior[1] == encode(summary),
                "ft97x_report",
            )
        return slots, runs, summary
    except capture.BAD:
        raise Invalid("ft97x_input") from None


def evaluate(root, suite, baseline, streams, verify=None):
    data = encode(verified(root, suite, baseline, streams, verify)[2])
    if verify is not None:
        return verify
    folder = root / ("ft97x-" + suite)
    store.store_new(root, folder, {SUMMARY: data})
    pin = sha(data)
    require(onset._sealed(folder, pin)[1] == data, "ft97x_publish")
    return pin


def main(argv=None):
    p = exp.Parser(description=__doc__, allow_abbrev=False)
    p.add_argument("root", type=Path)
    p.add_argument("suite", choices=onset.SUITES)
    p.add_argument("--baseline", required=True, action="append")
    p.add_argument("--streams", required=True, nargs="+", action="append")
    p.add_argument("--verify", action="append")
    args = p.parse_args(argv)
    try:
        [baseline], [streams], [verify] = (
            args.baseline,
            args.streams,
            args.verify or [None],
        )
        print(evaluate(args.root, args.suite, baseline, streams, verify))
        return 0
    except (Invalid, OSError, ValueError):
        print("FT97-X invalid", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
