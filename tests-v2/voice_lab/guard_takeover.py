"""GP787. Compare sealed synthetic GP1 and BA14 captures without ASR or actions."""

from collections import Counter
import json
from pathlib import Path

import function_journey as fj
import guard_pressure as gp
from guard_pressure_score import observation
import live_inputs as live
import rebind_reads as binder
from experiment import Invalid, require
from name_cover import native_score

_ARMS = ("normal", "strict", "cooldown")
_GROUPS = ("all", "requests", "f02", "controls", "unnamed")
_LIMIT = 5


def _side(path, pin, count, info, key, cache, events):
    side = json.loads(gp.sidecar(path).read_bytes(), object_pairs_hook=gp.unique)
    require(
        type(side) is dict
        and side.keys() == gp.SIDECAR
        and side["cache_sha256"] == cache
        and binder.same(side["stored"], key)
        and type(side["policy"]) is dict,
        "gp787_sidecar",
    )
    policy = side["policy"].copy()
    if count:
        require(
            binder.same(policy.pop("guard_rejections", None), count), "pressure_marker"
        )
    # The cache contains P12. Neither version requests it for this contrast.
    recipe = dict(
        bank=info,
        dependencies=dict(arch=key["arch"]),
        models=dict(onnxruntime=dict(sha256=key["ort"]), vad=dict(sha256=key["vad"])),
        capture=dict(
            threshold=0.4, primary_only=False, custom_wake=False, probe_min=None
        ),
    )
    source = dict(runners=dict(zip(binder.ADAPTERS, key["adapter"], strict=True)))
    binder.check_cache(side | {"policy": policy}, recipe, source, events, pin)


def load(
    root: Path,
    split: str,
    captures: dict[str, Path],
    pins: dict[Path, str],
    parity: dict,
) -> tuple[dict, dict]:
    """Read one split and version. Pass parity from live_inputs.basis(root)[1][split].

    The caller checks the acquisition binaries, independent runs and BA14 basis
    before and after the campaign. Each capture keeps its own recorded clock.
    """
    try:
        require(
            split in gp.ORIGINAL and captures.keys() == gp.ARMS.keys(), "gp787_grid"
        )
        paths = {p for path in captures.values() for p in (path, gp.sidecar(path))}
        require(
            len(paths) == 2 * len(gp.ARMS)
            and paths == pins.keys()
            and all(p.is_absolute() for p in paths),
            "gp787_files",
        )
        original = captures["original"]
        require(
            (pins[original], pins[gp.sidecar(original)]) == gp.ORIGINAL[split],
            "unregistered_original",
        )
        gp.verify(pins)
        cases, info = gp.inputs.bank(root / split)
        proof = json.loads(
            live.cache.read(root, "rc51ba14proof1.json", live.PROOF, 8192),
            object_pairs_hook=gp.unique,
        )
        require(
            proof["inputs"] == live.NATIVE_SEAL
            and binder.same(parity, proof["cache_parity"][split])
            and parity["previous"] == gp.CACHES[split]
            and parity["current"] != parity["previous"]
            and parity["scores_identical"] is True,
            "gp787_basis",
        )
        previous, current, key = live.clocks(root, split, parity)
        adapters = live.cache.format_v1
        require(key["adapter"] == adapters.NEW_ADAPTERS, "gp787_adapter")
        old = key | {"adapter": adapters.OLD_ADAPTERS}
        streams = {}
        for arm, count in gp.ARMS.items():
            path = captures[arm]
            events = gp.read_events(path, cases, count)
            prior = arm == "original"
            clock = previous if prior else current
            require(
                list(clock) == list(events)
                and all(binder.same(e["trace"], clock[k]) for k, e in events.items()),
                "gp787_trace",
            )
            cache = parity["previous" if prior else "current"]
            _side(path, pins[path], count, info, old if prior else key, cache, events)
            streams[arm] = events
        gp.verify(pins)
        return cases, streams
    except (OSError, ValueError, KeyError, TypeError, AttributeError, OverflowError):
        raise Invalid("gp787_input") from None


def _supported(event, clip):
    # Necessary evidence only. The trace does not timestamp the reservation,
    # distinguish individual blocked frames or prove why the prior clip failed.
    size = gp.inputs.FRAME
    lo, hi = clip["start"] // size, (clip["end"] + size - 1) // size
    seen = False
    for primary, secondary, _ in event["trace"][lo:hi]:
        if seen and gp.FLOOR[0] <= native_score(primary) < gp.FLOOR[3]:
            return True
        seen |= secondary == clip["score"]
    return False


def _keys(event):
    return [
        (c["kind"], gp.fingerprint({k: v for k, v in c.items() if k != "shadow_ms"}))
        for c in event["clips"]
    ]


def _delta(a, b):
    left, right = _keys(a), _keys(b)
    remaining = Counter(left)
    retained, added = [], []
    for key, clip in zip(right, b["clips"], strict=True):
        if remaining[key]:
            retained.append(key)
            remaining[key] -= 1
        else:
            added.append(clip)
    lost = remaining.total()
    intervals = Counter((c["start"], c["end"]) for c in b["clips"])
    return dict(
        n=1,
        published_before=int(bool(left)),
        published_after=int(bool(right)),
        gained=int(not left and bool(right)),
        lost=int(bool(left) and not right),
        added_clips=len(added),
        lost_clips=lost,
        added_secondary=sum(c["kind"] == 5 for c in added),
        added_cut=sum(c["leading_speech_cut"] for c in added),
        added_quiet=sum(c["command_tail"] == "quiet" for c in added),
        added_continued=sum(c["command_tail"] == "continued" for c in added),
        added_unknown=sum(c["command_tail"] == "unknown" for c in added),
        reused_interval=int(any(intervals[c["start"], c["end"]] > 1 for c in added)),
        unsupported=sum(
            c["kind"] != 5 or not b["guard"] or not _supported(b, c) for c in added
        ),
        multiple_before=int(len(left) > 1),
        multiple_after=int(len(right) > 1),
        primary_changed=int(
            [k for k in left if k[0] == 1] != [k for k in right if k[0] == 1]
        ),
        reordered=int(not lost and retained != left),
        changed=int(left != right or any(a[k] != b[k] for k in gp.inputs.COUNTERS)),
        detected_lost=int(a["detected"] > b["detected"]),
        selected_lost=int(a["selected"] > b["selected"]),
        **{f"{k}_changed": int(a[k] != b[k]) for k in gp.inputs.COUNTERS},
        **{f"{k}_before": a[k] for k in gp.inputs.COUNTERS},
        **{f"{k}_after": b[k] for k in gp.inputs.COUNTERS},
    )


def _takeover_balance(delta):
    # Detected was counted when the provisional opened. A publication
    # replaces one provisional drop with one selection on that same wave.
    return (
        delta["added_clips"] == delta["added_secondary"] == 1
        and delta["selected_after"] == delta["selected_before"] + 1
        and delta["dropped_after"] == delta["dropped_before"] - 1
        and not any(
            delta[f"{k}_changed"]
            for k in ("detected", "guard", "no_speech", "incomplete")
        )
    )


def _check(cases, base, run):
    require(
        type(run) is dict
        and run.keys() == gp.ARMS.keys()
        and binder.same(gp.ARMS, dict(original=0, normal=0, strict=3, cooldown=9)),
        "gp787_arms",
    )
    # The original supplies the common trace, regardless of insertion order.
    for arm in ("original", *_ARMS):
        events = run[arm]
        require(type(events) is dict, "gp787_input")
        gp.inputs.validate_events(events, cases)
        for k, e in events.items():
            require(e["id"] == k == cases[k]["id"], "gp787_id")
            # Each GP1 wave has its own single RoomPipeline. A terminal
            # drop consumes one detection, sometimes before selection.
            require(e["dropped"] <= e["detected"], "gp815_dropped")
            trace = base["original"][k]["trace"]
            require(
                binder.same([t[:2] for t in e["trace"]], [t[:2] for t in trace]),
                "gp787_scores",
            )
            if arm == "original":
                require(observation(e) == observation(base[arm][k]), "gp787_original")


def _drift(before, after):
    keys = [k for k in before if observation(before[k]) != observation(after[k])]
    return dict(changed=len(keys), first=keys[:_LIMIT])


def report(
    cases: dict, base: dict, candidate: dict, replica: dict | None = None
) -> dict:
    """Compare one split after load(). The optional replica repeats the candidate.

    The caller verifies sources, pins and independence of the runs.
    synthetic_only describes the scope of the study. A self-comparison is
    valid for testing and supplies no independent replication evidence.

    Counters count waves, except *_clips, added_* and unsupported (clips)
    and GP1 counter totals (*_before, *_after, in their original units).
    A repeated interval cannot establish an independent new publication.
    The Rust recorder uses the first matching PCM slice, so this is a
    comparability veto, not proof of a duplicate in the microphone.
    strict_unexplained flags changes without a more specific debit unless
    exactly one supported secondary replaces one provisional drop.
    Vetoes count affected waves independently. Historical GP1 drift blocks
    attribution to that historical control, separate from the two-version test.
    Only the first five synthetic IDs per discrepancy are returned.
    """
    runs = dict(base=base, candidate=candidate)
    if replica is not None:
        runs["replica"] = replica
    try:
        require(
            type(cases) is dict and len({c["split"] for c in cases.values()}) == 1,
            "gp787_split",
        )
        for run in runs.values():
            _check(cases, base, run)
        annotations = {k: fj._annotation(c) for k, c in cases.items()}
    except (ValueError, KeyError, TypeError, AttributeError, OverflowError, IndexError):
        raise Invalid("gp787_input") from None
    historical = {k: _drift(r["original"], r["normal"]) for k, r in runs.items()}
    repeat = (
        {}
        if replica is None
        else {arm: _drift(candidate[arm], replica[arm]) for arm in _ARMS}
    )
    veto = Counter(
        {f"replica_{arm}": v["changed"] for arm, v in repeat.items() if v["changed"]}
    )
    panels = {arm: {name: Counter() for name in _GROUPS} for arm in _ARMS}
    first = {}
    for k, case in cases.items():
        annotation = annotations[k]
        request = annotation["cohort"] != "control"
        require(
            case.get("request") is request and type(case.get("named")) is bool,
            "gp787_class",
        )
        groups = ["all", "requests" if request else "controls"]
        if annotation["goal"] == "f02":
            groups.append("f02")
        if not case["named"]:
            groups.append("unnamed")
        for arm in _ARMS:
            delta = _delta(base[arm][k], candidate[arm][k])
            for name, panel in panels[arm].items():
                if not panel:
                    panel.update(dict.fromkeys(delta, 0))
                if name in groups:
                    panel.update(delta)
            if not delta["changed"]:
                continue
            reasons = [f"{arm}_changed"]
            if arm == "strict":
                reasons = [
                    "strict_" + flag
                    for flag in (
                        "primary_changed",
                        "guard_changed",
                        "lost_clips",
                        "reordered",
                        "unsupported",
                        "reused_interval",
                        "detected_lost",
                        "selected_lost",
                    )
                    if delta[flag]
                ]
                if not request:
                    reasons.append("strict_control_changed")
                if not reasons and not _takeover_balance(delta):
                    reasons.append("strict_unexplained")
            veto.update(reasons)
            for reason in dict.fromkeys(reasons + [f"{arm}_changed"]):
                keys = first.setdefault(reason, [])
                if len(keys) < _LIMIT:
                    keys.append(k)
    return dict(
        groups={arm: {g: dict(p) for g, p in panels[arm].items()} for arm in _ARMS},
        historical=historical,
        historical_drift=any(r["changed"] for r in historical.values()),
        replica=repeat,
        first=first,
        veto=dict(veto),
        synthetic_only=True,
        production_authorized_by_report=False,
    )
