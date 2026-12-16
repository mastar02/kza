"""Replay the registered delay schedules through the unmodified native array test."""

from __future__ import annotations

import json
from itertools import groupby, permutations
from pathlib import Path

import array_lab as lab
import array_onnx as engine
import array_onnx_p12 as probe
import array_onnx_score as metrics
import array_validation_plan as grid
import experiment as exp
from experiment import require

LEVELS = ("clear", "gain")
CONTROLS = ("quiet", "tie", "disconnected")
ORIGINAL = "0121"
INVERTED = "2101"
SYNC = "1111"
BALANCED = tuple(sorted({"".join(p) for p in permutations(ORIGINAL)}))
SCHEDULES = (*BALANCED, SYNC)


def design(near: dict) -> dict:
    """Only delay changes inside each matched block. IDs still refer to holdout."""
    profiles = {name: lab.PROFILES[name] for name in CONTROLS}
    for name in LEVELS:
        for code in SCHEDULES:
            profiles[name + "_" + code] = lab.PROFILES[name] | dict(
                delay=list(map(int, code))
            )
        require(
            profiles[name + "_" + ORIGINAL] == lab.PROFILES[name], "wrong_reference"
        )
    trials = []
    for (n, name), group in groupby(
        near["trials"], key=lambda t: (t["sample"], t["profile"])
    ):
        block = list(group)
        key = near["samples"][n]["id"]
        require(
            len(block) == 8 and all(t["seed"] == lab.fixed(key) for t in block),
            "invalid_block",
        )
        if name in CONTROLS:
            trials.extend(block)
        elif name in LEVELS:
            for code in sorted(
                SCHEDULES, key=lambda c: (lab.fixed(f"{key}/{name}/{c}"), c)
            ):
                trials.extend(t | dict(profile=name + "_" + code) for t in block)
    require(
        len(near["samples"]) == len(grid.SLOTS)
        and len(trials) == 232 * len(grid.SLOTS),
        "incomplete_design",
    )
    return dict(samples=near["samples"], trials=trials, profiles=profiles)


def capture(
    directory: Path, bank: Path, native: dict, paths: tuple[Path, ...], paired: bool
) -> None:
    """The frozen ONNX launcher also parses fixed profiles, so launch its test directly."""
    models, ort, head = paths
    directory.mkdir(mode=0o700)
    config = directory / "plan.json"
    config.write_text(
        json.dumps(native, sort_keys=True, allow_nan=False), encoding="utf8"
    )
    env = exp.environment()
    env.update(
        NEXA_ARRAY_BANK=str(bank),
        NEXA_ARRAY_PLAN=str(config),
        NEXA_ARRAY_RESULTS=str(directory / "observed.jsonl"),
        NEXA_ARRAY_TRACES=str(directory / "trace.jsonl"),
        NEXA_ARRAY_MODELS=str(models),
        NEXA_ARRAY_RECOVERY="pair",
        ORT_DYLIB_PATH=str(ort),
    )
    if paired:
        env["NEXA_ARRAY_PROBE"] = str(head)
    command = lab.CARGO.copy()
    pos = command.index("--test")
    command[pos:pos] = ["--features", "hardware"]
    command[command.index("synthetic_array_election")] = "synthetic_array_onnx"
    require(exp.invoke(command, env) == 0, "array_onnx_runner_failed")


def unique(pairs: list) -> dict:
    data = dict(pairs)
    require(len(data) == len(pairs), "duplicate_json_field")
    return data


def records(path: Path):
    with path.open(encoding="utf8") as f:
        for line in f:
            yield json.loads(line, object_pairs_hook=unique)


def _inputs(profile, trial, sample, signals, keys, traces, mixtures, shifted):
    """Validate actual per-role delay without changing the frozen global profile table."""
    require(type(signals) is dict and set(signals) == set(lab.ROOMS), "missing_channel")
    for r, (key, trace) in enumerate(zip(keys, traces, strict=True)):
        s = signals[lab.ROOMS[(trial["rotation"] + r) % 4]]
        delay = profile["delay"][r]
        trigger = sample["onset"] // lab.FRAME + delay + profile["wake"][r]
        frames = trigger + 5 if profile["loss"] == r else sample["samples"] // lab.FRAME
        require(
            type(s) is dict
            and set(s) == lab.SIGNALS
            and all(type(v) is int and v >= 0 for v in s.values())
            and s["trigger"] == trigger
            and s["frames"] == frames == trace["frames"]
            and s["voice_frames"] <= frames
            and bool(s["voice_frames"]) == bool(profile["signal"][r])
            and 0 < s["background_rms_ppm"] <= s["peak_rms_ppm"] <= 1_000_000
            and s["voice_rms_ppm"] <= s["peak_rms_ppm"],
            "invalid_signal",
        )
        slot = engine.identity(trial, r, frames)
        require(slot[-1] is None, "unexpected_impact")
        if profile["signal"][r]:
            slot = (*slot[:5], delay, None)
            # For a fixed source every delay must change its non-silent PCM.
            require(shifted.setdefault(key, slot) == slot, "delay_not_applied")
        require(mixtures.setdefault(slot, (key, s)) == (key, s), "mixture_changed")
    if profile["shared_noise"]:
        require(len(set(keys)) == 1, "unequal_tie")


def analyze(plan: dict, directory: Path, primary: dict | None = None) -> dict:
    """Read native traces and actual publications, keeping onset and delay distinct."""
    paired = primary is not None
    names = probe.ARMS if paired else metrics.ARMS
    cache = engine.traces(records(directory / "trace.jsonl"), paired)
    rows, mixtures, shifted = [], {}, {}
    native = records(directory / "observed.jsonl")
    for i, (t, report) in enumerate(zip(plan["trials"], native, strict=True)):
        raw = report["observed"]
        keys = raw["pcm"]
        require(
            set(report) == {"index", "observed"}
            and type(report["index"]) is int
            and report["index"] == i
            and set(raw) == {"arms", "pcm"}
            and set(raw["arms"]) == set(names)
            and type(keys) is list
            and len(keys) == 4
            and all(k in cache for k in keys),
            "wrong_observation",
        )
        traces = [cache[k] for k in keys]
        sample = plan["samples"][t["sample"]]
        profile = plan["profiles"][t["profile"]]
        trial = t | dict(profile=t["profile"].split("_")[0])
        common = raw["arms"]["primary"]["signals"]
        _inputs(profile, trial, sample, common, keys, traces, mixtures, shifted)
        arms = {}
        for name in names:
            obs = raw["arms"][name]
            served = probe.applied(t, name, traces, obs) if paired else traces
            require(
                set(obs) == {"counts", "signals", "publications"}
                and type(obs["counts"]) is dict
                and all(type(c) is dict for c in obs["counts"].values())
                and obs["signals"] == common
                and all(
                    type(v) is int for s in obs["signals"].values() for v in s.values()
                ),
                "arm_changed_mixture",
            )
            lab.validate_publications(obs["counts"], obs["publications"])
            row = metrics.annotate(trial, sample, name, obs, served)
            # The frozen helper uses nominal delays for this one derived field.
            # Discard it. Use only actual threshold times from the applied traces.
            row.pop("winner_local_ms", None)
            if paired or name == "primary":
                arms[name] = row | dict(
                    crossings=[trace["first_frame"] for trace in served]
                )
        rows.append(dict(index=i, pcm_sha256=keys, reference_levels=common, arms=arms))
    require({k for k, _ in mixtures.values()} == set(cache), "unused_trace")
    if paired:
        probe.check_primary(primary, rows, cache)
    return dict(results=rows, trace_summary=dict(observations=cache))
