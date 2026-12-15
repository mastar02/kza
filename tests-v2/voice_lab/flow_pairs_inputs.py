"""Verify the paired native bank, three policy captures and one inference archive."""

import json
import math
import re
import struct
import wave
from pathlib import Path

import bridge_proof as bridge
import bridge_proof_inputs as proof
import causal_cover_cache as cache
import experiment as exp
import flow_pairs_bank as bank
import measure
import rebind_reads as binder
import recognize
from experiment import require

MANIFEST = "5930dbdbfdc5f50a59f46c4714118ee02ec8456f81a00785e71203ab90fa0dfb"
ZONES = "c1293dcf5475c0d15cd4d586874ca9485a8a7d3fae0ae2b96c3fed1000b23d53"
PERIOD_US = 80_000


def source():
    src = proof.source()
    for name in (
        "flow_pairs.py",
        "flow_pairs_bank.py",
        "flow_pairs_inputs.py",
        "flow_pairs_analysis.py",
        "flow_pairs_score.py",
        "FLOW_PAIRS.md",
        "causal_cover_cache.py",
        "name_cover.py",
    ):
        src["runners"]["tests-v2/voice_lab/" + name] = exp.digest(exp.LAB / name)
    cadence = "crates/nexa-audiod/tests/voice_lab/cadence.rs"
    src["runners"][cadence] = exp.digest(exp.ROOT / cadence)
    return src


def read_side(path, pins):
    def unique_fields(items):
        data = dict(items)
        require(len(items) == len(data), "duplicate_field")
        return data

    side = Path(str(path) + ".cache.json")
    raw = side.read_bytes()
    require(bank.digest(raw) == pins[side], "invalid_pin")
    return json.loads(raw.decode("utf8"), object_pairs_hook=unique_fields)


def source_clock(side, events):
    """Validate synthetic enqueue times against their own WAV and absolute deadlines."""
    if "source_clock" not in side:
        return None
    clock = side["source_clock"]
    require(
        side["mode"] == "read"
        and type(clock) is dict
        and clock.keys() == {"period_us", "cases"}
        and binder.same(clock["period_us"], PERIOD_US)
        and type(clock["cases"]) is list
        and len(clock["cases"]) == len(events) > 0,
        "bad_clock",
    )
    lags = []
    overrun_wavs = minimum_us = 0
    for row, (key, event) in zip(clock["cases"], events.items(), strict=True):
        require(
            type(row) is dict
            and row.keys() == {"id", "late_us"}
            and row["id"] == key == event["id"]
            and type(row["late_us"]) is list
            and type(event["frames"]) is int
            and len(row["late_us"]) == event["frames"] > 0,
            "bad_clock_wave",
        )
        previous = 0
        for number, late in enumerate(row["late_us"], 1):
            require(type(late) is int and 0 <= late < 2**64, "invalid_source_lag")
            published = number * PERIOD_US + late
            # Catch-up may reduce lag, but cannot reverse publication order.
            require(published >= previous, "regressive_source_clock")
            previous = published
        minimum_us += previous
        lags.extend(row["late_us"])
        overrun_wavs += max(row["late_us"]) >= PERIOD_US
    # Cache::finish reports only the aggregate over sequential WAVs.
    # The sum of their last observed publications gives its lower bound.
    wall = side["pipeline_wall_sum_ms"]
    require(
        binder.timing(wall) and wall >= minimum_us / 1000, "impossible_pipeline_time"
    )
    return dict(
        period_us=PERIOD_US,
        late_us=measure.percentiles(lags) | {"max": max(lags)},
        frames_late_ge_period=sum(x >= PERIOD_US for x in lags),
        wavs_late_ge_period=overrun_wavs,
        min_pipeline_wall_us=minimum_us,
        pipeline_wall_sum_ms=wall,
    )


def locate(args):
    root = Path(args.bank[0])
    archive = Path(args.cache[0])
    pins = {
        root / "run.json": args.bank[1],
        root / "manifest.jsonl": MANIFEST,
        root / "zones.jsonl": ZONES,
        archive: args.cache[1],
    }
    captures = {}
    for method in proof.METHODS:
        path, sha, report = getattr(args, method)
        captures[method] = Path(path)
        pins[Path(path)] = sha
        pins[Path(path + ".cache.json")] = report
    require(
        len({path.resolve() for path in pins}) == 10 and not root.is_symlink(),
        "overlapping_proofs",
    )
    proof.check_pins(pins)
    return root, archive, captures, pins


def regenerate(root, args):
    run = exp.read_json(root / "run.json")
    require(
        run["schema"] == "nexa-synthetic-flow-generate-v1"
        and run["scope"] == "synthetic_pairs_only"
        and run["state"] == "complete"
        and run["actions_measured"] is False
        and run["service_latency_measured"] is False
        and run["production_authorized_by_report"] is False
        and run["source"]["dirty"] is False
        and re.fullmatch("[a-f0-9]{40}", run["source"]["git"])
        and all(
            run["source"]["runners"][name] == sha
            for name, sha in bank.source()["runners"].items()
            if name.startswith("tests-v2/voice_lab/")
        ),
        "wrong_generator",
    )
    regenerated = bank.build(args.tune, args.guard, root, compare=True)
    require(
        all(binder.same(run[k], v) for k, v in regenerated.items()), "changed_recipe"
    )
    cases = recognize.indexed(root / "manifest.jsonl")
    zones = recognize.indexed(root / "zones.jsonl")
    require(len(cases) == bank.TOTAL and list(cases) == list(zones), "pair_order")
    return cases, zones, run["protocol"]


def load_h90(path, pins, cases, core):
    """The run that wrote the archive has no replay lookup time."""
    side = read_side(path, pins)
    events = recognize.indexed(path)
    proof.validate_events(events, cases)
    rule = core["subordinate"]["policy"].copy()
    require(rule.pop("probe_subordinate") is True, "subordinate_policy")
    write = side["mode"] == "write"
    elapsed = math.fsum(t[2] for row in events.values() for t in row["trace"])
    require(
        side["schema"] == binder.CACHE
        and side["mode"] in ("read", "write")
        and side["parakeet"] == "live"
        and side["capture_sha256"] == pins[path]
        and side["cache_sha256"] == core["cache_sha256"]
        and binder.same(side["stored"], core["stored"])
        and binder.same(side["requested"], core["stored"])
        and binder.same(side["policy"], rule)
        and binder.same(side["cases"], len(events))
        and binder.same(side["frames"], sum(row["frames"] for row in events.values()))
        and binder.timing(side["pipeline_wall_sum_ms"])
        and binder.timing(side["recorded_wake_sum_ms"])
        and math.isclose(side["recorded_wake_sum_ms"], elapsed, rel_tol=1e-9)
        and side["trace_wake_timing"]
        == ("native_ms" if write else "recorded_native_ms")
        and (
            side["replay_lookup_sum_ms"] is None
            if write
            else binder.timing(side["replay_lookup_sum_ms"])
        ),
        "unbound_h90",
    )
    return events, side


def unique(pcm, clip):
    # Exactly the aligned search used in voice_lab.rs, on S16 before the
    # lossless conversion to f32. Partial last blocks are deliberately kept.
    sample = pcm[bank.WIDTH * clip["start"] : bank.WIDTH * clip["end"]]
    positions = range(0, len(pcm) - len(sample) + 1, bank.BLOCK)
    require(
        len(sample) == bank.WIDTH * (clip["end"] - clip["start"])
        and clip["start"] % bank.FRAME == 0
        and sum(pcm.startswith(sample, i) for i in positions) == 1,
        "ambiguous_clip_location",
    )


def check_wave(path, record, streams, key):
    cur, h90, sub = (streams[k][key] for k in proof.METHODS)
    issues = []
    bridge.compare_traces(cur["trace"], h90["trace"], sub["trace"], issues)
    require(not issues, "different_policy_trace")
    cache.observe(path, record, cur, h90)
    for score, tick in zip(record["scores"], cur["trace"], strict=True):
        bits = score["native_wake_ms"]
        require(
            type(bits) is int
            and bits == struct.unpack("<I", struct.pack("<f", tick[2]))[0],
            "different_native_timing",
        )
    with wave.open(str(path), "rb") as wav:
        pcm = wav.readframes(wav.getnframes())
    for event in (cur, h90, sub):
        for c in event["clips"]:
            unique(pcm, c)
    require(exp.digest(path) == cur["sha256"], "changed_input")


def load(args, src):
    root, archive, paths, pins = locate(args)
    cases, labels, recipe = regenerate(root, args)
    streams, core = proof.load(
        {m: paths[m] for m in ("current", "subordinate")}, pins, src, cases, recipe
    )
    require(core["cache_sha256"] == pins[archive], "wrong_archive")
    path = paths["h90"]
    streams["h90"], side = load_h90(path, pins, cases, core)
    clocks = {
        method: source_clock(
            side if method == "h90" else read_side(paths[method], pins), streams[method]
        )
        for method in proof.METHODS
    }
    require(len({c is None for c in clocks.values()}) == 1, "mixed_source_clocks")
    records = cache.envelope(archive, side)
    for key, record in zip(cases, records, strict=True):
        wave_path = root / (key + ".wav")
        check_wave(wave_path, record, streams, key)
        pins[wave_path] = cases[key]["sha256"]
    core["h90"] = dict(
        mode=side["mode"],
        policy=side["policy"],
        capture_sha256=pins[path],
        sidecar_sha256=pins[Path(str(path) + ".cache.json")],
        **measure.capture_keys(streams["h90"]),
    )
    for method, clock in clocks.items():
        core[method]["source_clock"] = clock
    core["clock"] = "accelerated" if clocks["h90"] is None else "paced"
    return (
        streams,
        labels,
        pins,
        dict(bank=recipe, bank_run_sha256=args.bank[1], **core),
    )
