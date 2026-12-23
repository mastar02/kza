"""HX885. Audit both orders of the full temporal endpoint experiment.

Synthetic BA1 only. Aggregate reports deliberately retain vetoes, never
verifier text. Identical observations across clocks are an experimental
result, not a prerequisite for accepting a capture as measured.
"""

from collections import Counter
import json
from pathlib import Path
import re

import closing_inputs
import experiment as exp
from experiment import Invalid, require
from guard_pressure_score import observation
from hybrid_run import encode, sha
import ssl_guard
import ssl_temporal_compare as ks
import temporal_endpoint_events as events
import temporal_endpoint_files as files
import temporal_endpoint_masks as masks
import temporal_endpoint_receipts as receipts
import temporal_endpoint_score as scoring

PLAN = "23f937a76eb5126121374bce1ebe1a0ee267ab6e3619fd2503c6a0ad39ee4455"
PRIOR = "6676a4a5be4c6ea4bb41331ecfe006fa1649c6d572a6b9c49f5ba38bb07be2a8"
SOURCE = "f5f58395b963c40b57b4bcf10ddfb47da82399bca3c62a1e41788573ab872dbd"
MODES = {"normal": 0, "strict": 3, "cooldown": 9}
ARMS = ("silent", "geometry", "instant", "budget", "delayed")
DIRECTIONS = ("forward", "inverse")
SPLITS = {"tune": 348, "guard": 576, "holdout": 280}


def _read(path, pin, limit=16 * 1024**2):
    require(
        path.resolve() == path
        and path.is_file()
        and path.stat().st_nlink == 1
        and 0 < path.stat().st_size <= limit,
        "hx885_file",
    )
    data = path.read_bytes()
    require(sha(data) == pin, "hx885_digest")
    return data


def _origin():
    names = [
        "TEMPORAL_ENDPOINT.md",
        "temporal_endpoint_compare.py",
        "temporal_endpoint_files.py",
        "temporal_endpoint_events.py",
        "temporal_endpoint_masks.py",
        "temporal_endpoint_receipts.py",
        "temporal_endpoint_score.py",
        "ssl_guard.py",
        "ssl_temporal_compare.py",
        "guard_pressure_score.py",
        "closing_inputs.py",
    ]
    code = {k: exp.digest(exp.LAB / k) for k in names}
    require(code["TEMPORAL_ENDPOINT.md"] == PLAN, "hx885_plan")
    return code


def _json_input(reader, *args):
    # Restrict recursion and numeric conversion failures to the JSON readers.
    # Recursion in the aggregators, for example, is a programming error.
    try:
        return reader(*args)
    except (ValueError, RecursionError):
        raise Invalid("hx885_input") from None


def _prior(root):
    artifact = ks.run.banks.grid.sc2.artifact
    old = _json_input(artifact, root / "rc849mh1.json", PRIOR)
    pins = old["pins"]
    known = {
        root / "rc840mh1.done": SOURCE,
        root / "rc861mask1.done": receipts._SOURCE,
        root / "rc849mh1.json": PRIOR,
    }
    seal = _read(root / "rc840mh1.done", SOURCE).splitlines()
    for path, pin in ks.transfer._paths(root, "rc840mh1", pins).items():
        require(seal.count(f"{pin}  {path}".encode()) == 1, "hx885_ks840")
        known[path] = pin
    prior = ks.compare(root, "rc840mh1", pins)
    require(encode(prior) == encode(old) and prior["veto"], "hx885_ks849")
    trace = _json_input(
        artifact, root / "rc840mh1-forward.json", pins["forward"]["json"]
    )["trace"]
    table = masks.make(root, prior, trace)
    seal = _read(root / "rc861mask1.done", receipts._SOURCE).splitlines()
    require(table.keys() == SPLITS.keys(), "hx885_table")
    plans = {}
    for split in SPLITS:
        p = root / f"rc861mask1-{split}.json"
        digest = receipts._PLANS[split]
        plans[split] = _read(p, digest)
        require(
            seal.count(f"{digest}  {p}".encode()) == 1
            and encode(table[split]) == plans[split],
            "hx885_mask",
        )
        known[p] = digest
    return known, plans, prior["veto"]


def _cost(log, raw, *, diagnostic=False):
    # libtest emits an optional progress line after 60 seconds. The
    # ignored test, measured count and terminal line are part of HX869.
    method, filtered = (
        (b"temporal_diagnostics", b"120")
        if diagnostic
        else (b"temporal_capture", b"119")
    )
    native = re.fullmatch(
        rb"\nrunning 1 test\n"
        rb"(test inference_cache::late_tick::"
        + method
        + rb" has been running for over 60 seconds\n)?"
        rb"test inference_cache::late_tick::" + method + rb" \.\.\. ok\n\n"
        rb"test result: ok\. 1 passed; 0 failed; 0 ignored; 0 measured; "
        + filtered
        + rb" filtered out; finished in ([0-9]+\.[0-9][0-9])s\n\n",
        log,
    )
    require(native is not None, "hx885_test")
    match = re.fullmatch(rb"(\d+\.\d\d) (\d+\.\d\d) (\d+\.\d\d) ([1-9]\d*)\n", raw)
    require(match is not None, "hx885_time")
    progress, elapsed = native.groups()
    try:
        rust, wall, user, system, rss = (
            int(x.replace(b".", b"")) for x in (elapsed, *match.groups())
        )
    except ValueError:
        raise Invalid("hx885_time") from None
    # The outer process includes libtest. Its two-decimal display can
    # truncate where libtest rounds up, at most one centisecond apart.
    require(
        wall > 0
        and user > 0
        and rust <= wall + 1
        and (progress is None or min(rust, wall) >= 6000),
        "hx885_cost",
    )
    return dict(
        wall_ms=10 * wall, user_ms=10 * user, system_ms=10 * system, rss_kib=rss
    )


def _waveforms(root, split, cases, digests):
    raw = {}
    for k, case in cases.items():
        wave = closing_inputs.pcm(root, split, k, case["sha256"])
        require(
            sha(wave) == digests[k] and len(wave) == 2 * case["samples"], "hx885_pcm"
        )
        raw[k] = wave
    return raw


def _capture(folder, inv, stem, split, arm, count, reverse, plan, cases, base):
    def fetch(name):
        path = folder / name
        return _read(path, inv[path])

    path = folder.parent / f"{folder.name}-{stem}.log"
    cost = _cost(_read(path, inv[path]), fetch(stem + ".time"))
    raw = fetch(stem + ".jsonl")
    pulses = receipts.verify(
        raw, fetch(stem + ".jsonl.cache.json"), plan, split, arm, count, reverse
    )
    run = events.read(raw, cases, base, pulses, count, reverse)
    return run, pulses, cost


def _paired(data, split, arm, count, plan, cases, base, waves):
    stem = f"{arm}-{split}-g{count}"
    costs = {}
    for direction in DIRECTIONS:
        folder, inv = data[direction]
        run, ticks, costs[direction] = _capture(
            folder,
            inv,
            stem,
            split,
            arm,
            count,
            direction == "inverse",
            plan,
            cases,
            base,
        )
        observations = {k: observation(e) for k, e in run.items()}
        if direction == "forward":
            trial, pulses, stable = run, ticks, observations
            for k, event in trial.items():
                for c in event["clips"]:
                    closing_inputs.unique(waves[k], c["start"], c["end"])
        else:
            require(
                encode(ticks) == encode(pulses)
                and encode(observations) == encode(stable),
                "hx885_repeat",
            )
    report = scoring.report(cases, base, trial, pulses)
    if arm == "silent":
        require(
            report["all"]["changed"] == report["all"]["pulsed"] == 0
            and not report["all"]["veto"],
            "hx885_silent",
        )
    return (
        report,
        stable,
        pulses,
        dict(observation=sha(encode(stable)), resources=costs),
    )


def _sum(items):
    """The only sparse field is the nonexclusive veto map."""
    first = items[0]
    if type(first) is int:
        require(all(type(n) is int and n >= 0 for n in items), "hx885_totals")
        return sum(items)
    require(
        type(first) is dict
        and all(type(r) is dict and r.keys() == first.keys() for r in items),
        "hx885_groups",
    )
    result = {}
    for name in first:
        parts = [r[name] for r in items]
        if name == "veto":
            veto = Counter()
            for counts in parts:
                require(
                    type(counts) is dict
                    and all(type(n) is int and n > 0 for n in counts.values()),
                    "hx885_veto",
                )
                veto.update(counts)
            result[name] = dict(veto)
        else:
            result[name] = _sum(parts)
    return result


def _sensitivity(cases, stable, ticks):
    """Separate a real clock shift from a difference in downstream events."""

    def diff(a, b, k):
        return stable[a][k] != stable[b][k]

    result = {}
    for k, case in cases.items():
        t = ticks["budget"][k]
        other = [ticks[d][k] for d in ("instant", "delayed")]
        # In this BA1 grid there is room for both additional frames.
        require(
            ticks["silent"][k] is None
            and (
                (t is None and other == [None, None])
                or (
                    t is not None
                    and other == [t - 1, t + 1]
                    and t == ticks["geometry"][k]
                )
            ),
            "hx885_shift",
        )
        base = stable["silent"][k]
        trial = stable["budget"][k]
        matched = "geometry" if t is not None else "silent"
        require(not diff("budget", matched, k), "hx885_matched_clock")
        values = dict(
            n=1,
            shifts=t is not None,
            shift_changes=diff("instant", "budget", k) or diff("budget", "delayed", k),
            instant_change=diff("instant", "budget", k),
            delayed_change=diff("delayed", "budget", k),
            shift_publications=len(
                {stable[a][k]["clips_sha256"] for a in ("instant", "budget", "delayed")}
            )
            > 1,
            missing=not base["geometry"],
            pulsed_missing=t is not None and not base["geometry"],
            pulsed_still_missing=t is not None
            and not base["geometry"]
            and not trial["geometry"],
            geometry_only=not base["geometry"]
            and t is None
            and bool(stable["geometry"][k]["geometry"]),
        )
        # An empty Counter copies mapping values verbatim, even for a
        # singleton group whose flags must serialize as integer counts.
        counts = {key: int(value) for key, value in values.items()}
        for name in scoring._groups(k, case):
            result.setdefault(name, Counter()).update(counts)
    fields = dict.fromkeys(values, 0)
    return {name: fields | dict(result.get(name, {})) for name in scoring._GROUPS}


def _gates(reports):
    reasons = []
    for mode in MODES:
        groups = reports[mode]["budget"]["total"]
        reasons.extend(f"{mode}_{reason}" for reason in groups["all"]["veto"])
        if mode in ("normal", "strict"):
            for label in ("requests", "f02"):
                if not groups[label]["gained_full"]:
                    reasons.append(f"{mode}_no_complete_{label}")
    return reasons


def _panels(root, data, plans, prepared, progress):
    reports = {mode: {arm: {} for arm in ARMS} for mode in MODES}
    shifts = {mode: {} for mode in MODES}
    proof = {}
    require(
        dict(prepared.splits).keys() == SPLITS.keys()
        and len(prepared.splits) == len(SPLITS),
        "hx885_splits",
    )
    for split, snapshot in prepared.splits:
        rows = _json_input(json.loads, snapshot)
        require(
            type(rows) is list
            and len(rows) == 3
            and all(type(row) is dict for row in rows),
            "hx885_split",
        )
        cases, baseline, digests = rows
        require(
            len(cases) == SPLITS[split] and list(cases) == list(digests), "hx885_split"
        )
        waves = _waveforms(root, split, cases, digests)
        for mode, count in MODES.items():
            base = baseline[mode]
            stable, ticks = {}, {}
            for arm in ARMS:
                stem = f"{arm}-{split}-g{count}"
                report, stable[arm], ticks[arm], proof[stem] = _paired(
                    data, split, arm, count, plans[split], cases, base, waves
                )
                reports[mode][arm][split] = report
                if progress:
                    progress(stem, report["all"]["n"])
            shifts[mode][split] = _sensitivity(cases, stable, ticks)
    for result in reports.values():
        for panels in result.values():
            panels["total"] = _sum(list(panels.values()))
    for panels in shifts.values():
        panels["total"] = _sum(list(panels.values()))
    require(len(proof) == 45, "hx885_incomplete")
    return reports, shifts, proof


def _inventories(root, campaigns, pins):
    require(
        type(campaigns) is type(pins) is dict
        and campaigns.keys() == pins.keys() == set(DIRECTIONS)
        and all(type(k) is str for k in (*pins.values(), *campaigns.values()))
        and len(set(pins.values())) == len(set(campaigns.values())) == 2,
        "hx885_campaigns",
    )
    result = {}
    for d in DIRECTIONS:
        inv = files.inventory(root, campaigns[d], pins[d])
        result[d] = (root / campaigns[d], inv)
    return result


def compare(root: Path, campaigns: dict, pins: dict, *, progress=None):
    """Consume two sealed campaigns. Count each waveform once in each mode."""
    require(
        isinstance(root, Path)
        and root.is_absolute()
        and root == exp.outside(root)
        and root.is_dir(),
        "hx885_root",
    )
    try:
        source = _origin()
        data = _inventories(root, campaigns, pins)
        known, plans, external = _prior(root)
        prepared = ssl_guard.prepare(root)
        panels, shifts, proof = _panels(root, data, plans, prepared, progress)
        require(
            source == _origin()
            and prepared == ssl_guard.prepare(root)
            and data == _inventories(root, campaigns, pins)
            and all(
                exp.digest(p) == pin and p.resolve() == p and p.stat().st_nlink == 1
                for p, pin in known.items()
            ),
            "hx885_drift",
        )
        return dict(
            schema="nexa-synthetic-hx885-v1",
            synthetic_only=True,
            physical_actions_measured=False,
            production_authorized_by_report=False,
            independent_validation=False,
            campaigns=campaigns,
            pins=pins,
            source=source,
            ks840=SOURCE,
            ks849=PRIOR,
            masks=receipts._SOURCE,
            baseline=ssl_guard._DONE,
            captures=proof,
            panels=panels,
            sensitivity=shifts,
            veto=dict(budget=_gates(panels), ks840=external),
        )
    except (OSError, json.JSONDecodeError, UnicodeError):
        raise Invalid("hx885_input") from None
