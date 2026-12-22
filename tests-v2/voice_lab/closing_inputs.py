"""WK300. Bind two ordinary and two subordinate runs to BA1, BA14 and FJ2."""

from collections import Counter
from dataclasses import asdict
from itertools import product
import io
import json
import wave

import bridge_front as front
import bridge_proof_inputs as capture
import closing_ceiling as ceiling
import experiment as exp
from experiment import require
import guard_pressure as guard
from hybrid_run import encode, sha
import journey_run as journey
import live_cache as cache
import live_compare
import live_inputs as live
import p12_increment_inputs as stream
import prompt_pair as pp
import rebind_reads as binder

PRODUCER = "33e5a8a4e3add2cd213fc9e5c4d95d944edd9f17"
BINARY = "78fe09b2516385daaae3d910e87a30b75dc521f5d279b40a36a5465c27b209b1"
ACQUISITION = "rc300nw2"
PLAN = "651f10d9d08ddd7046fab522aa66eadd4662f2930475315ac8701e831f82784a"
FJ = "1b0e07506c9d84dde8110321d0f978be4bfc3ea6"
JOURNEYS = {
    "forward": (
        "fj1-ref279f",
        "4556452e0d005cb43198b3355625820aa9e66f3d62c0b330aee1dc310f8df889",
    ),
    "reverse": (
        "fj1-ref279r",
        "f399da2ae90bed96deb76a3734240f95865fa2e2d88e73de6e3242126a37c7ea",
    ),
}
ARMS = ("current", "endpoint")
CLOCK = "p12_endpoint"


def paths():
    grid = list(product(cache.BANKS, ARMS))
    for label, rows in zip(live.PASSES, (grid, reversed(grid)), strict=True):
        for split, arm in rows:
            for ext in cache.RUN:
                yield f"{label}-{split}-{arm}{ext}"


def _references(root, order):
    folder, pin = JOURNEYS[order]
    cases, rows, asr, index = journey.verified(root, root / folder, pin)
    registrar, batch = pp._origin(index, asr)
    require(
        registrar["binary"] == FJ
        and registrar["options"]
        == dict(
            order=order,
            arm="reference",
            fault="none",
            initial="primary",
            model="silent",
            scene="solo",
        )
        and batch == 0,
        "wk300_journey",
    )
    ref = {}
    for item in pp.prompt.analyze(root, cases, rows, asr):
        x = item["case"]
        detected = item["bits"]["detected"]
        require(
            x["cohort"] == "reference"
            and x["request"] is True
            and x.get("goal") in ceiling.GOALS
            and x["id"] not in ref
            and type(detected) is bool,
            "wk300_reference",
        )
        if x["goal"] == "f02":
            require(
                x["expected"] == "off"
                and x["room"] == "escritorio"
                and x["text"] == "Nexa, apagá la luz",
                "wk300_local",
            )
        ref[x["id"]] = (x, not detected)
    require(
        len(ref) == 80
        and sum(m for _, m in ref.values()) == 36
        and sum(x["goal"] == "f02" for x, _ in ref.values()) == 6,
        "wk300_count",
    )
    return ref


def _decode(raw, cases, arm):
    require(arm in ARMS, "wk300_arm")
    events = stream.mapping(raw)
    clocks = {}
    for key, event in events.items():
        require(
            type(event) is dict
            and event.get("id") == key
            and event.keys()
            == capture.EVENT | ({CLOCK} if arm == "endpoint" else set()),
            "wk300_fields",
        )
        if arm == "endpoint":
            clocks[key] = ceiling.endpoint(event.pop(CLOCK), event["frames"])
    capture.validate_events(events, cases)
    return events, clocks


def _policy(side, arm):
    require(
        arm in ARMS
        and type(side) is dict
        and side.keys() == guard.SIDECAR
        and type(side["policy"]) is dict,
        "wk300_sidecar",
    )
    policy = side["policy"].copy()
    if arm == "endpoint":
        require(policy.pop("probe_subordinate", None) is True, "wk300_missing_probe")
    require("probe_subordinate" not in policy, "wk300_primary")
    return side | {"policy": policy}


def _load(folder, pins, label, arm, source, cases, info, key, pin):
    def read(ext):
        name = label + ext
        return cache.read(folder, name, pins[name])

    resources = live.costs(read(".time"))
    events, clocks = _decode(read(".jsonl"), cases, arm)
    side = _policy(
        json.loads(read(".jsonl.cache.json"), object_pairs_hook=guard.unique), arm
    )
    require(
        side["cache_sha256"] == pin
        and binder.same(side["stored"], key)
        and all(binder.same(e["threshold"], binder.THRESHOLD) for e in events.values()),
        "wk300_evidence",
    )
    recipe = dict(
        bank=info,
        dependencies=dict(arch="x86_64"),
        models=dict(onnxruntime=dict(sha256=key["ort"]), vad=dict(sha256=key["vad"])),
        capture=dict(
            threshold=0.4,
            primary_only=False,
            custom_wake=False,
            probe_min=0.9 if arm == "endpoint" else None,
        ),
    )
    binder.check_cache(side, recipe, source, events, pins[label + ".jsonl"])
    resources.update(
        frames=side["frames"],
        pipeline_wall_sum_ms=side["pipeline_wall_sum_ms"],
        replay_lookup_sum_ms=side["replay_lookup_sum_ms"],
    )
    return events, clocks, resources


def _evidence(key, runs, window):
    return (
        *(live_compare._evidence(key, runs[a][key], None) for a in ARMS),
        window,
    )


def pcm(root, split, key, digest):
    require(
        split in cache.BANKS and key.startswith(split + "-") and "/" not in key,
        "wk300_name",
    )
    raw = stream.read(root, f"{split}/{key}.wav", digest)
    with wave.open(io.BytesIO(raw), "rb") as audio:
        size = audio.getnframes()
        require(
            (audio.getnchannels(), audio.getsampwidth(), audio.getframerate())
            == (1, 2, 16000)
            and size > 0
            and size % ceiling.STEP == 0,
            "wk300_wave",
        )
        data = audio.readframes(size)
    require(len(data) == 2 * size, "wk300_pcm")
    return data


def unique(raw, start, end):
    """The synthetic harness locates the first matching sample at a frame boundary."""
    require(
        0 <= start < end <= len(raw) // 2 and start % ceiling.STEP == 0,
        "wk300_range",
    )
    clip = raw[start * 2 : end * 2]
    require(
        sum(raw.startswith(clip, j) for j in range(0, len(raw), 2 * ceiling.STEP)) == 1,
        "wk300_ambiguous_pcm",
    )


def _bank(root, split, pins, source, parity):
    cases, info = capture.bank(root / split)
    require(len(cases) == cache.BANKS[split], "wk300_split")
    previous, now, key = live.clocks(root, split, parity)
    runs, windows, costs = {}, {}, {}
    for order in live.PASSES:
        runs[order] = {}
        for arm in ARMS:
            label = f"{order}-{split}-{arm}"
            events, clocks, costs[label] = _load(
                root / ACQUISITION,
                pins,
                label,
                arm,
                source,
                cases,
                info,
                key,
                parity["current"],
            )
            # Includes original wake and secondary scores and recorded time
            # on every single frame, regardless of the publication outcome.
            live.align(events, now, previous)
            runs[order][arm] = events
            if arm == "endpoint":
                windows[order] = clocks
    for k, case in cases.items():
        spans = {
            (clip["start"], clip["end"])
            for run in runs.values()
            for arm in ARMS
            for clip in run[arm][k]["clips"]
        }
        if spans:
            raw = pcm(root, split, k, case["sha256"])
            for start, end in spans:
                unique(raw, start, end)
    drifts = sum(
        _evidence(k, runs["forward"], windows["forward"][k])
        != _evidence(k, runs["reverse"], windows["reverse"][k])
        for k in cases
    )
    return cases, runs, windows, costs, drifts


def _identity(case, old, reference):
    require(
        old["sha256"] == case["sha256"]
        and old["id"] == case["id"]
        and old["bank"] == case["split"]
        and old["expected"] == case["expected"]
        and old["cohort"]
        == (
            "control"
            if not case["request"]
            else "action"
            if case["action"]
            else "query"
        ),
        "wk300_position",
    )
    if reference is None:
        return None
    x, missed = reference
    require(
        binder.same({k: x[k] for k in case}, case) and case["request"] is True,
        "wk300_reference_wave",
    )
    return x["goal"], missed


def _population(rows):
    require(
        len(rows) == len({r.key for r in rows}) == 1204
        and sum(r.goal in ceiling.GOALS for r in rows) == 80
        and all(r.goal in ceiling.GOALS for r in rows if r.missed)
        and Counter(r.origin for r in rows)
        == {"ordinary": 312, "new": 117, "unpublished": 775}
        and Counter(r.origin for r in rows if r.goal and not r.missed)
        == {"ordinary": 44}
        and Counter(r.origin for r in rows if r.missed)
        == {"new": 25, "unpublished": 11}
        and sum(r.goal == "f02" and r.missed and r.origin == "new" for r in rows) == 2,
        "wk300_population",
    )


def _source(root, seal):
    require(exp.digest(exp.LAB / "CLOSING_VETO.md") == PLAN, "wk300_plan")
    pins = cache.inventory(root / ACQUISITION, seal, paths(), PRODUCER, BINARY)
    live.check_assets(root, root / ACQUISITION)
    source = capture.source()
    return source, pins


def verify(root, seal):
    """Reopen immutable inputs. No path to production, an ASR or a device."""
    require(root == exp.outside(root) and root.is_dir(), "wk300_root")
    source, pins = _source(root, seal)
    frozen = front._frozen(root)["result"]["rows"]
    _, parity = live.basis(root)
    fwd, rev = (_references(root, order) for order in live.PASSES)
    require(binder.same(fwd, rev), "wk300_reference_drift")
    rows, costs, drift = {order: [] for order in live.PASSES}, {}, 0
    for split in cache.BANKS:
        cases, runs, clocks, usage, changes = _bank(
            root, split, pins, source, parity[split]
        )
        drift += changes
        costs.update(usage)
        for (key, case), old in zip(cases.items(), frozen[split], strict=True):
            ref = _identity(case, old, fwd.get(key))
            for order in live.PASSES:
                rows[order].append(
                    ceiling.sample(
                        case,
                        old,
                        ref,
                        runs[order]["current"][key],
                        runs[order]["endpoint"][key],
                        clocks[order][key],
                    )
                )
    for items in rows.values():
        _population(items)
    require((source, pins) == _source(root, seal), "wk300_changed")
    summaries = {order: ceiling.ceiling(items, drift) for order, items in rows.items()}
    report = dict(
        schema="nexa-wk300-ceiling-v1",
        synthetic_only=True,
        independent_validation=False,
        physical_actions_measured=False,
        production_authorized_by_report=False,
        source=source["git"],
        plan=PLAN,
        binary=BINARY,
        producer=PRODUCER,
        seal=seal,
        native=live.NATIVE_SEAL,
        baseline=front.SUMMARY,
        journeys=JOURNEYS,
        rows={
            order: sha(encode([asdict(r) for r in items]))
            for order, items in rows.items()
        },
        drift=drift,
        costs=costs,
        summaries=summaries,
        training_permitted=all(s["training_permitted"] for s in summaries.values()),
    )
    return rows, report
