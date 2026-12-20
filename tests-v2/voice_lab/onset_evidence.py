"""FT97-V. Idle secondary crossings on sealed synthetic FT85 and VD86 traces.

Positions are zero-based scheduled slots, with one vote per VD54 replica pair.
A high frame during an existing wait cannot open another candidate. Count
each candidate once per snapshot, keeping simultaneous reasons together.
An acoustic pass cannot explain a native miss or predict a delivery.
"""

from collections import Counter
import math
import os
from pathlib import Path
import sys

import numpy as np

import experiment as exp
from experiment import Invalid, require
from fresh_bank import to_wave
import fresh_measure as fresh
from hybrid_run import encode, sha
import prefix_measure as prefix
import profile_stage as store
from signal_views import pcm_units
import voice_design_adapter as adapter
import voice_design_bank as bank
import wake_onset_gate as gate

SUITES = {
    "ba1": ("rc97a1", prefix.SPLITS),
    "vd54": ("rc97a1", ("vd54-adapter-forward", "vd54-adapter-reverse")),
    "vd86": ("rc97v1", ("vd86-adapter-forward", "vd86-adapter-reverse")),
}
BUILD = f"{prefix.TARGET} {prefix.BINARY}\n".encode()
SUMMARY = "summary.json"
PROFILES = ("near", "far", "pause", "overlap", "music")
COUNTS = dict(ba1=1204, vd54=240, vd86=1536)


def _input(root, suite, seal):
    folder = root / (fresh.OUT if suite == "vd86" else "ft85r-" + suite)
    before = bank._snapshot(folder)
    require(before[1].keys() == {SUMMARY}, "ft97_inventory")
    raw = store.locked(folder / SUMMARY, seal)
    data = store.record(raw, "ft97_summary")
    if suite == "vd86":
        sources = data["inputs"]
        pins = [
            *(sources["native"][k] for k in fresh.ORDERS),
            sources["adapter"],
            *(sources["captures"][k] for k in fresh.ORDERS),
        ]
        fresh._inputs(pins)
    else:
        pins = [data["streams"][name] for name in prefix._paths(suite)]
        prefix._schedule(suite, pins)
    require(before == bank._snapshot(folder), "ft97_changed")
    return folder, before, raw, pins


def _source():
    return {
        name: exp.digest(exp.LAB / (name + ".py"))
        for name in (
            "onset_evidence",
            "wake_onset_gate",
            "rearm_proof_inputs",
            "name_cover",
            "rebind_reads",
            "signal_views",
            "fresh_bank",
            "fresh_measure",
            "prefix_measure",
            "profile_stage",
            "voice_design_adapter",
            "voice_design_bank",
            "hybrid_run",
        )
    }


def _snapshot(root, suite, state, pins):
    require(os.path.samestat(store.private(root, folder=True), state), "ft97_root")
    folder, paths = SUITES[suite]
    directory = root / folder
    activity = bank._snapshot(directory)
    names = {
        name + ext
        for base, stems in SUITES.values()
        if base == folder
        for name in stems
        for ext in (".jsonl", ".time", ".sha256")
    }
    require(
        {"build", *(p + ".jsonl" for p in paths)}
        <= activity[1].keys()
        <= names | {"build"}
        and store.locked(directory / "build") == BUILD,
        "ft97_build",
    )
    if suite == "vd86":
        sources = fresh._snapshot(root, state, fresh._inputs(pins)["native"])
    else:
        capture = (
            bank._snapshot(root / prefix.FOLDERS[suite]),
            prefix._identity(suite, prefix._schedule(suite, pins)),
        )
        if suite == "vd54":
            sources = (
                capture,
                adapter._snapshot(root / adapter.FOLDER),
                bank._snapshot(root / bank.FOLDER),
                *(bank._snapshot(bank.native._path(root, k)) for k in adapter.ORDERS),
            )
        else:
            # BA1 uses the SM1 WAV reader, including its original file modes.
            sources = [capture]
            for group in prefix.SPLITS:
                path = root / group
                require(path.resolve() == path and path.is_dir(), "ft97_split")
                files = list(path.iterdir())
                require(not any(p.is_symlink() for p in files), "ft97_split")
                sources.append(exp.stamps({p.name: p for p in [path, *files]}))
    return activity, sources, _source()


def _capture(root, suite, raw, pins):
    if suite == "vd86":
        grid, events, summary = fresh._read(root, pins)
        slots = [(case, pcm, marks) for case, marks, pcm in grid]
    else:
        slots, runs, summary = prefix._read(root, suite, pins)
        events = runs["af"]
    require(
        encode(summary) == raw and len(slots) == len(events) == COUNTS[suite],
        "ft97_rebuild",
    )
    return slots, events


def _schedule(suite, slots):
    if suite == "ba1":
        for split in prefix.SPLITS:
            yield [
                (i, c["id"]) for i, (c, _, _) in enumerate(slots) if c["split"] == split
            ]
    else:
        # FT85-R already checked both VD54 generations and retained the
        # first. The original activity manifests still contain both aliases.
        readable = [i for i, (_, pcm, _) in enumerate(slots) if pcm is not None]
        if suite == "vd54":
            order = [
                (i, adapter.label(i + offset)) for offset in (0, 240) for i in readable
            ]
        else:
            order = [(i, fresh.audio.label(i)) for i in readable]
        yield order
        yield order[::-1]


def _activities(root, suite, slots, files):
    results = [None] * len(slots)
    folder = root / SUITES[suite][0]
    for (name, pin), order in zip(files.items(), _schedule(suite, slots), strict=True):
        raw = store.locked(folder / name, pin)
        lines = raw.splitlines()
        require(
            len(lines) == len(order) and b"\n".join(lines) + b"\n" == raw, "ft97_lines"
        )
        for (i, key), line in zip(order, lines, strict=True):
            row = store.record(line, "ft97_row")
            require(
                type(row) is dict
                and row.keys() == {"id", "sha256", "activity"}
                and row["id"] == key
                and row["sha256"] == slots[i][2]["sha256"],
                "ft97_alias",
            )
            prior = results[i]
            if prior is None:
                results[i] = row
            else:
                # The only permitted difference is the second generation's
                # validated alias. Keep the first slot's actual id and digest.
                require(
                    encode(prior) == encode(dict(row, id=prior["id"])), "ft97_replica"
                )
    return results


def _levels(pcm, marks, event, activity):
    units = pcm_units(pcm).astype("<i2")
    require(
        not np.any(pcm.view("<u4") == 0x80000000)
        and pcm.size == marks["samples"] == event["frames"] * gate.FRAME
        and sha(to_wave(units.tobytes()))
        == marks["sha256"]
        == event["sha256"]
        == activity["sha256"]
        and ("pcm_sha256" not in marks or sha(units) == marks["pcm_sha256"])
        and event["id"] == activity["id"]
        and type(activity["activity"]) is list
        and len(activity["activity"]) == len(event["trace"]) == event["frames"],
        "ft97_pcm",
    )
    # S16 squared sums are exact in i64 and the native f64 accumulator.
    powers = np.square(units.reshape(-1, gate.FRAME), dtype=np.int64).sum(axis=1)
    for pair, power in zip(activity["activity"], powers, strict=True):
        require(
            type(pair) is list
            and len(pair) == 2
            and all(type(x) is float and 0 <= x <= 1 and gate.f32(x) == x for x in pair)
            and math.copysign(1, pair[1]) > 0
            and pair[1] == gate.f32(math.sqrt(int(power) / gate.FRAME) / 32768),
            "ft97_level",
        )
    pcm.setflags(write=False)
    return powers


def _opportunity(ticks, candidate):
    before, after = candidate["at_cross"], candidate["at_fire"]
    cross, fire = candidate["cross"], candidate["fire"]
    start = before["start"]
    return (
        before["ok"]
        and cross - start == gate.PREROLL
        and candidate["due"] == cross + 3
        and fire == candidate["due"]
        and after is not None
        and after["end"] == fire
        and fire - after["start"] == gate.PREROLL
        and after["reject"] == ["short_lead"]
        and 2 <= after["first_voiced"] - after["start"] < 4
        and all(
            t.vad < gate.VOICE
            and t.rms < before["quiet_limit"]
            and t.rms < after["quiet_limit"]
            for t in ticks[start : start + 5]
        )
    )


def _inspect(slot, event, activity):
    _, pcm, marks = slot
    if pcm is None:
        require(event is None and activity is None, "ft97_hole")
        return "unavailable", "unavailable", 0, []
    require(type(event) is type(activity) is dict, "ft97_missing")
    powers = _levels(pcm, marks, event, activity)
    primary = any(gate.f32(p) >= gate.THRESHOLD for p, _, _ in event["trace"])
    bank_hit = any(gate.f32(b) >= gate.BANK_MIN for _, b, _ in event["trace"])
    crossing = ("neither", "secondary_only", "primary_only", "both")[
        2 * primary + bank_hit
    ]
    vetoes = [k for k in ("guard", "dropped", "incomplete", "no_speech") if event[k]]
    if vetoes:
        return crossing, "+".join(vetoes), 0, []
    if event["detected"] or event["selected"] or event["clips"]:
        return crossing, "detected", 0, []
    if primary or not bank_hit:
        return crossing, "ineligible", 0, []
    # The third trace field is elapsed time. No probe score was measured.
    ticks = [
        gate.Tick(gate.f32(p), gate.f32(b), None, vad, rms, int(power))
        for (p, b, _), (vad, rms), power in zip(
            event["trace"], activity["activity"], powers, strict=True
        )
    ]
    data = gate.describe(ticks, event)
    candidates = []
    for c in data["candidates"]:
        before, after = c["at_cross"], c["at_fire"]
        start = "+".join(before["reject"]) or "ok"
        finish = "+".join(after["reject"]) if after is not None else ""
        candidates.append((start, finish or c["status"], _opportunity(ticks, c)))
    return crossing, "eligible", len(data["bank_crossings"]), candidates


def _groups(suite, i, slot):
    case, _, marks = slot
    profile = ("near", "far")[i % 2] if suite == "vd54" else marks["profile"]
    split = case["split"]
    cohort = case["cohort"]
    require(
        profile in PROFILES
        and (marks is None or marks["profile"] == profile)
        and split in ("tune", "holdout", "guard", "design", "evaluation")
        and cohort in ("reference", "variant", "control")
        and case["request"] is (cohort != "control"),
        "ft97_group",
    )
    kinds = ["all", "request" if case["request"] else "control"]
    if case["request"]:
        kinds.append(cohort)
        if case["goal"] == "f02":
            kinds.extend(
                ("f02", "off_literal" if cohort == "reference" else "off_variant")
            )
    for k in kinds:
        yield k
        yield f"profile/{profile}/{k}"
        yield f"split/{split}/{k}"


def _cell(indices, rows):
    crossing, state, secondary = Counter(), Counter(), Counter()
    before, after, signatures = Counter(), Counter(), Counter()
    high = extra = 0
    positions = []
    for i in indices:
        hit, reason, n, candidates = rows[i]
        crossing[hit] += 1
        state[reason] += 1
        if hit == "secondary_only":
            secondary[reason] += 1
        if candidates:
            high += n
            signatures["|".join(sorted({end for _, end, _ in candidates}))] += 1
            gains = sum(ok for _, _, ok in candidates)
            extra += gains
            if gains:
                positions.append(i)
            for start, finish, _ in candidates:
                before[start] += 1
                after[finish] += 1
    return dict(
        slots=len(indices),
        readable=len(indices) - state["unavailable"],
        crossing=crossing,
        disposition=state,
        secondary_only=secondary,
        eligible=state["eligible"],
        high_frames=high,
        candidates=after.total(),
        at_cross=before,
        outcome=after,
        eligible_wave_outcomes=signatures,
        opportunity_candidates=extra,
        opportunities=len(positions),
        opportunity_positions=positions,
    )


def _report(suite, slots, events, activities):
    groups, rows = {}, []
    for i, (slot, event, act) in enumerate(zip(slots, events, activities, strict=True)):
        rows.append(_inspect(slot, event, act))
        for name in _groups(suite, i, slot):
            groups.setdefault(name, []).append(i)
    return dict(
        groups={k: _cell(indices, rows) for k, indices in groups.items()},
        eligible_positions=[
            dict(
                position=i,
                candidates=[
                    dict(at_cross=start, outcome=end, opportunity=extra)
                    for start, end, extra in candidates
                ],
            )
            for i, (_, _, _, candidates) in enumerate(rows)
            if candidates
        ],
    )


def _sealed(folder, pin):
    before = bank._snapshot(folder)
    require(before[1].keys() == {SUMMARY}, "ft97_files")
    raw = store.locked(folder / SUMMARY, pin)
    require(before == bank._snapshot(folder), "ft97_changed")
    return before, raw


def verified(root: Path, suite: str, seal: str, activity, verify=None):
    """Return all (case, PCM, marks) slots, events, activity rows and FT97 summary.

    Only the first VD54 replica survives after checking both orders and both
    generations. Unavailable positions retain their original slot and two
    None observations. Pass the FT97 digest to also authenticate its output.
    """
    try:
        require(
            isinstance(root, Path) and type(suite) is str and suite in SUITES,
            "ft97_suite",
        )
        bank._pin(seal)
        names = SUITES[suite][1]
        require(
            type(activity) in (list, tuple) and len(activity) == len(names), "ft97_pins"
        )
        files = {
            k + ".jsonl": bank._pin(pin) for k, pin in zip(names, activity, strict=True)
        }
        state = store.private(root, folder=True)
        out = root / ("ft97-" + suite)
        if verify is not None:
            prior = _sealed(out, bank._pin(verify))
        folder, stamp, raw, pins = _input(root, suite, seal)
        before = _snapshot(root, suite, state, pins)
        slots, events = _capture(root, suite, raw, pins)
        activities = _activities(root, suite, slots, files)
        report = _report(suite, slots, events, activities)
        summary = dict(
            schema="nexa-synthetic-ft97-v1",
            suite=suite,
            synthetic_only=True,
            physical_actions_measured=False,
            functional_success_measured=False,
            independent_validation=False,
            production_authorized_by_report=False,
            executable_declared_by_launcher=dict(
                revision=prefix.TARGET, sha256=prefix.BINARY
            ),
            seal=seal,
            activity=files,
            source=before[-1],
            **report,
        )
        require(
            before == _snapshot(root, suite, state, pins)
            and (stamp, raw) == _sealed(folder, seal),
            "ft97_changed",
        )
        if verify is not None:
            require(
                prior == _sealed(out, verify) and prior[1] == encode(summary),
                "ft97_report",
            )
        return slots, events, activities, summary
    except prefix.capture.BAD:
        raise Invalid("ft97_input") from None


def evaluate(root, suite, seal, activity, verify=None):
    if verify is not None:
        verified(root, suite, seal, activity, verify)
        return verify
    data = encode(verified(root, suite, seal, activity)[3])
    out = root / ("ft97-" + suite)
    store.store_new(root, out, {SUMMARY: data})
    pin = sha(data)
    require(_sealed(out, pin)[1] == data, "ft97_report")
    return pin


def main(argv=None):
    parser = exp.Parser(description=__doc__, allow_abbrev=False)
    parser.add_argument("root", type=Path)
    parser.add_argument("suite", choices=SUITES)
    parser.add_argument("--seal", required=True, action="append")
    parser.add_argument("--activity", required=True, action="append", nargs="+")
    parser.add_argument("--verify", action="append")
    args = parser.parse_args(argv)
    try:
        [seal], [activity], [verify] = args.seal, args.activity, args.verify or [None]
        pin = evaluate(args.root, args.suite, seal, activity, verify)
    except (Invalid, ValueError, OSError):
        print("FT97-V invalid", file=sys.stderr)
        return 2
    print(pin)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
