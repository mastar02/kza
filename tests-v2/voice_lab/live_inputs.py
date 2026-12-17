"""BA14 inputs. Only synthetic activations and two complete ordered replays."""

import itertools
import json
import math
import re

import bridge_proof_inputs as capture
import experiment as exp
import guard_pressure as guard
import live_admission as home
import live_cache as cache
import live_compare
import p12_increment_inputs as stream
import rebind_reads as binder
from causal_cover_cache import probability
from experiment import require

NATIVE_SEAL = "1b6fcac71de2ae88e2d7f22dece4e4bb4b7c6da8e28c232e7d13eacb6674dc2f"
PROOF = "1aaf01132f1056d666d0b2cf09000c0238f8e804cd66872199704852583fe9e2"
PRODUCER = "183a5a272ce23cdbe7dbfa1e697bc41b7f4f806f"
BINARY = "c1fcceb5129acc8628280bee806dba3f69bbf920ede049b1737e2120dc6dabfc"
CAMPAIGN = "rc51ba14r2"
PASSES = ("forward", "reverse")
REPORT = "probe_screen_report"


def paths():
    grid = list(itertools.product(cache.BANKS, home.ARMS))
    for label, rows in zip(PASSES, (grid, reversed(grid)), strict=True):
        for split, arm in rows:
            for ext in cache.RUN:
                yield f"{label}-{split}-{arm}{ext}"


def check_assets(root, run):
    # The manifest itself is pinned before its paths are used.
    raw = cache.read(run, "inputs", cache.ASSETS, 4096)
    for line in raw.decode("ascii").splitlines():
        pin, name = line.split("  ")
        path = root / name
        require(
            name.startswith("assets/")
            and path == path.resolve()
            and path.is_relative_to(root)
            and path.is_file()
            and exp.digest(path) == pin,
            "asset_identity",
        )


def basis(root):
    pins, proof = cache.proof(root, NATIVE_SEAL)
    data = cache.read(root, "rc51ba14proof1.json", PROOF, 8192)
    require(
        binder.same(
            json.loads(data, object_pairs_hook=guard.unique),
            dict(inputs=NATIVE_SEAL, cache_parity=proof),
        ),
        "cache_proof",
    )
    return pins, proof


def snapshots(root, seal):
    folder = root / CAMPAIGN
    pins = cache.inventory(folder, seal, paths(), PRODUCER, BINARY)
    check_assets(root, folder)
    return pins


def costs(raw):
    parts = raw.decode("ascii").split()
    require(
        len(parts) == 4
        and all(re.fullmatch(r"[0-9]{1,7}\.[0-9]{2}", x) for x in parts[:3])
        and re.fullmatch(r"[1-9][0-9]{0,9}", parts[-1]),
        "resource_fields",
    )
    wall, user, system = map(float, parts[:3])
    require(0 < wall <= 1800 and user > 0, "resource_bounds")
    return dict(wall_s=wall, user_s=user, system_s=system, max_rss_kib=int(parts[3]))


def _sidecar(side, arm, native):
    require((not native and arm in home.ARMS) or (native and arm == "observe"), "arm")
    screened = not native and arm != "current"
    expected = guard.SIDECAR | ({REPORT} if screened else set())
    require(
        type(side) is dict and side.keys() == expected and type(side["policy"]) is dict,
        "report_fields",
    )
    normalized = side.copy()
    policy = side["policy"].copy()
    meter = None
    if arm != "current":
        require(policy.pop("probe_subordinate", None) is True, "probe_not_subordinate")
    if screened:
        report = normalized.pop(REPORT)
        require(
            policy.pop("probe_screen", None) == arm
            and type(report) is dict
            and report.keys() == {"schema", "cases", "production_authorized_by_report"}
            and report["production_authorized_by_report"] is False
            and report["schema"] == "nexa-ba14-synthetic-v1",
            "probe_header",
        )
        meter = report["cases"]
    normalized["policy"] = policy
    if native:
        # The common binder checks replay fields. Validate the incompatible
        # native fields before projecting this copy for the shared checks.
        require(
            side["mode"] == "write"
            and side["trace_wake_timing"] == "native_ms"
            and side["replay_lookup_sum_ms"] is None,
            "native_timing",
        )
        normalized.update(
            mode="read", trace_wake_timing="recorded_native_ms", replay_lookup_sum_ms=0
        )
    return normalized, meter


def _clock(archive):
    result = {}
    for wave in archive["waves"]:
        # P12 is subordinate in both experimental arms. Its score may
        # propose a separate check. It must never modify trace[][1].
        key = wave["signal"]["id"]
        require(key not in result, "duplicate_trace")
        result[key] = [
            [
                probability(s["primary"]),
                probability(s["bank"]),
                cache.format_v1._ms(s["native_wake_ms"]),
            ]
            for s in wave["scores"]
        ]
    return result


def clocks(root, split, parity):
    original = cache._archive(
        root, f"rc24b-cache-{split}/inference.json", parity["previous"]
    )
    current = cache._archive(root / cache.NATIVE, f"{split}.json", parity["current"])
    return _clock(original), _clock(current), current["key"]


def align(events, now, before):
    """Only map the two verified timing columns to BA1, without editing the evidence."""
    require(list(events) == list(now) == list(before), "trace_inventory")
    adjusted = {}
    for key, event in events.items():
        old, actual = before[key], now[key]
        require(
            bool(actual)
            and type(event["frames"]) is int
            and len(actual) == len(old) == event["frames"]
            and binder.same(event["trace"], actual)
            and binder.same(event["max_wake_ms"], max(row[2] for row in actual))
            and all(
                binder.same(a[:2], b[:2])
                and all(
                    type(x) is float and math.isfinite(x) and x >= 0
                    for x in (a[2], b[2])
                )
                for a, b in zip(old, actual, strict=True)
            ),
            "trace_mismatch",
        )
        adjusted[key] = event | dict(
            trace=[[*t[:2], a[2]] for t, a in zip(event["trace"], old, strict=True)],
            max_wake_ms=max(row[2] for row in old),
        )
    return adjusted


def load(folder, pins, label, arm, source, cases, info, key, pin, *, native=False):
    def read(extension):
        name = label + extension
        return cache.read(folder, name, pins[name])

    resources = costs(read(".time"))
    raw = read(".jsonl")
    events = stream.mapping(raw)
    capture.validate_events(events, cases)
    side = json.loads(read(".jsonl.cache.json"), object_pairs_hook=guard.unique)
    projected, meter = _sidecar(side, arm, native)
    require(
        side["cache_sha256"] == pin
        and binder.same(side["stored"], key)
        and all(binder.same(e["threshold"], binder.THRESHOLD) for e in events.values()),
        "capture_identity",
    )
    recipe = dict(
        bank=info,
        dependencies=dict(arch="x86_64"),
        models=dict(onnxruntime=dict(sha256=key["ort"]), vad=dict(sha256=key["vad"])),
        capture=dict(
            threshold=0.4,
            primary_only=False,
            custom_wake=False,
            probe_min=None if arm == "current" else 0.9,
        ),
    )
    binder.check_cache(projected, recipe, source, events, pins[label + ".jsonl"])
    resources.update(
        policy=side["policy"],
        frames=side["frames"],
        pipeline_wall_sum_ms=side["pipeline_wall_sum_ms"],
        replay_lookup_sum_ms=side["replay_lookup_sum_ms"],
        recorded_wake_sum_ms=side["recorded_wake_sum_ms"],
    )
    return events, meter, resources


def bank(root, split, source, pins, native_pins, parity):
    cases, info = capture.bank(root / split)
    previous, current, key = clocks(root, split, parity)
    original, _, native_cost = load(
        root / cache.NATIVE,
        native_pins,
        "native-" + split,
        "observe",
        source,
        cases,
        info,
        key,
        parity["current"],
        native=True,
    )
    align(original, current, previous)
    runs, meters, costs_by_pass, against_native = [], [], {}, {}
    aligned = {}
    for label in PASSES:
        run, checked, measured = {}, {}, {}
        for arm in home.ARMS:
            events, meter, usage = load(
                root / CAMPAIGN,
                pins,
                f"{label}-{split}-{arm}",
                arm,
                source,
                cases,
                info,
                key,
                parity["current"],
            )
            run[arm] = events
            adjusted = align(events, current, previous)
            if label == PASSES[0]:
                aligned[arm] = adjusted
            if arm != "current":
                checked[arm] = meter
            measured[arm] = usage
        runs.append(run)
        meters.append(checked)
        costs_by_pass[label] = measured
        against_native[label] = home._parity(cases, original, run["observe"])
    report = live_compare.compare(cases, tuple(runs), tuple(meters))
    return (
        dict(
            native_observe=against_native,
            native_cost=native_cost,
            replay_cost=costs_by_pass,
            comparison=report,
        ),
        runs[0],
        aligned,
    )
