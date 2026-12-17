"""PR8. Run a sealed synthetic four-channel delay and room-selection contrast."""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import wave
from pathlib import Path

import numpy as np

import array_arrival_score as score
import array_arrival_signals as synth
import array_contrast as prior
import array_lab as lab
import array_noise
import array_tempo as cache
import array_tempo_matrix as matrix
import experiment as exp
from array_delay_native import records, unique
from experiment import require

PROTOCOL = "e7b27822aa4e09dcad14f9e0989ef0cedcda0c95"
AMENDMENT = "d4c7362904ea5d6aa9edc7c1a52afc1f36b41a0e"
TEST = "measured::tempo::run::pipeline::arrival::synthetic_array_arrival"
REPEAT = "rc50pr5a1"
NATIVE = ("trace.jsonl", "links.jsonl", "observed.jsonl")
SEALED = (*NATIVE, "paired.jsonl", "run.json")


def _compare(original, repeat):
    # A fresh PR5-A must be indistinguishable except for the two identities
    # and the explicitly reviewed change in the session factory.
    path = "crates/nexa-audiod/src/hw/onnx/mod.rs"
    old = original["source"]
    new = repeat["source"]
    require(
        old["git"] == "f2b817f2176a48a0d7bf36ce125b68d46e52e5e3"
        and new["git"] == PROTOCOL
        and old["files"][path]
        == "a2737f3e74ccdc50e12c4a61a3991f0c65490fb2f978baaabeb928955598deec"
        and new["files"][path]
        == "afc5f38d54953563480b7c60974899b927ddcff44af12852246aa5162da0f59b",
        "session_source",
    )
    expected = dict(
        original,
        source=dict(old, git=PROTOCOL, files=old["files"] | {path: new["files"][path]}),
    )
    require(cache.canonical(expected) == cache.canonical(repeat), "pr5_drift")


def _input(root, out, pin):
    require(
        out.parent == root
        and re.fullmatch("rc[0-9]+pr8[a-z0-9-]+", out.name)
        and exp.outside(out) == out,
        "location",
    )
    name, seal = prior.CACHE
    old = root / name
    grid, _, links, report = cache.load_verified(root, root / REPEAT, pin)
    require(cache._inventory(old, True) == report["files"], "history_files")
    data = cache._regular(old / "run.json").read_bytes()
    require(hashlib.sha256(data).hexdigest() == seal, "history_pin")
    _compare(json.loads(data, object_pairs_hook=unique), report)
    source = matrix._source()
    for p in (
        Path(__file__),
        Path(score.__file__),
        Path(synth.__file__),
        Path(synth.arrival_estimate.__file__),
        Path(prior.__file__),
        Path(array_noise.__file__),
        lab.RUST.with_suffix("") / "verified.rs",
        exp.LAB / "ARRAY_ARRIVAL.md",
    ):
        source["runners"][p.relative_to(exp.ROOT).as_posix()] = exp.digest(p)
    return (
        grid,
        links,
        dict(
            source=source,
            history=dict(directory=name, sha256=seal),
            producer=dict(
                directory=REPEAT, sha256=pin, git=PROTOCOL, files=report["files"]
            ),
            models=report["models"],
            bank=report["bank"],
            numpy=np.__version__,
            primary_f32=cache.THRESHOLD,
            extra_f32=cache.EXTRA,
        ),
    )


def _launch(root, out, producer):
    cmd = lab.CARGO.copy()
    i = cmd.index("--test")
    cmd[i:i] = ["--features", "hardware,voice-lab"]
    cmd[cmd.index("synthetic_array_election")] = TEST
    env = exp.environment()
    env.update(
        NEXA_TEMPO_ROOT=str(root),
        NEXA_TEMPO_OUT=str(out),
        NEXA_TEMPO_CACHE=str(root / producer["directory"]),
        ORT_DYLIB_PATH=str(root / "assets/lib/libonnxruntime.so"),
        NEXA_TEMPO_PLAN_SHA256=producer["files"]["plan.json"],
        NEXA_TEMPO_LINKS_SHA256=producer["files"]["links.jsonl"],
        NEXA_TEMPO_TRACE_SHA256=producer["files"]["trace.jsonl"],
    )
    require(exp.invoke(cmd, env) == 0, "native_failed")


def _motions(keys, mix, n, traces, raw, control):
    for key in keys:
        if key not in raw:
            row = next(traces, None)
            require(type(row) is dict and row.get("pcm_sha256") == key, "trace_order")
            cache.analyze(row)
            raw[key] = row
        require(len(raw[key]["vad"]) * lab.FRAME == n, "trace_length")
        if mix == "frames":
            require(raw[key] == control[key], "control_drift")


def _rows(observed, grid, link, raw, signals):
    index = link["index"]
    for rotation in range(4):
        for reverse in (False, True):
            row = next(observed, None)
            require(type(row) is dict and row.pop("mix", None) == link["mix"], "mix")
            expected = (index, rotation, reverse, "desk")
            matrix._checked(row, expected, grid, {index: link}, raw)
            synth.verify_crops(row, signals)
            yield row


def _scenes(root, out, grid, links):
    control = {r["pcm_sha256"]: r for r in records(root / REPEAT / "trace.jsonl")}
    observed = iter(records(out / "observed.jsonl"))
    traces = iter(records(out / "trace.jsonl"))
    mixtures = iter(records(out / "links.jsonl"))
    raw = {}
    n = max(s["samples"] for s in grid["samples"])
    masks = np.fromiter(array_noise._masks(n), dtype=np.uint32, count=n)
    for i, s in enumerate(grid["samples"]):
        index = i * 4 + 1
        t = grid["trials"][index]
        x = synth.source(root, s)
        scenes = {}
        for mix in synth.MIXES:
            signals = synth.channels(x, s["end"], t["seed"], masks, mix)
            keys = [synth.digest(y) for y in signals]
            link = dict(index=index, mix=mix, pcm_sha256=keys)
            require(
                cache.canonical(next(mixtures, None)) == cache.canonical(link),
                "mix_or_order",
            )
            if mix == "frames":
                require(keys == links[index]["pcm_sha256"], "control_mixture")
            _motions(keys, mix, s["samples"], traces, raw, control)
            rows = list(_rows(observed, grid, link, raw, signals))
            scenes[mix] = (synth.blind(signals, t["order"]), rows)
        yield s, t, i, scenes
    require(
        len(raw) == 1296
        and all(
            not any(True for _ in stream) for stream in (observed, traces, mixtures)
        ),
        "inventory",
    )


def _restore_costs(scenes, data):
    previous = json.loads(data, object_pairs_hook=unique)
    for mix, (probe, _) in scenes.items():
        cost = previous["scenes"][mix]["probe"]["elapsed_ns"]
        require(type(cost) is int and 0 < cost < 2**63, "cost")
        probe["elapsed_ns"] = cost


def _inspect(root, out, state, verify):
    files = matrix._inventory(out, SEALED if verify else NATIVE)
    result = score.Results()
    digest = hashlib.sha256()
    with (out / "paired.jsonl").open("rb" if verify else "xb") as f:
        if not verify:
            os.fchmod(f.fileno(), 0o600)
        for s, t, i, scenes in _scenes(root, out, *state[:2]):
            if verify:
                data = f.readline()
                _restore_costs(scenes, data)
            payload = cache.canonical(result.add(s, t, i, scenes))
            digest.update(payload)
            if verify:
                require(data == payload, "pair_changed")
            else:
                f.write(payload)
        require(not verify or not f.read(1), "extra_pair")
    files["paired.jsonl"] = digest.hexdigest()
    require(matrix._inventory(out, files) == files, "rows_changed")
    return dict(
        schema="nexa-synthetic-array-arrival-v1",
        preregistration=PROTOCOL,
        amendment=AMENDMENT,
        **state[2],
        files={k: v for k, v in files.items() if k != "run.json"},
        rooms=lab.ROOMS,
        verifier="always_approve_padded_secondary",
        cpu_inference=True,
        asr_measured=False,
        actions_measured=False,
        rollout_eligible=False,
        summary=result.report(),
    )


def run(root: Path, out: Path, pin: str):
    require(not out.exists() and not out.is_symlink(), "new_output_required")
    state = _input(root, out, pin)
    out.mkdir(mode=0o700)
    _launch(root, out, state[2]["producer"])
    report = _inspect(root, out, state, False)
    require(state == _input(root, out, pin), "input_changed")
    cache._write(out / "run.json", report)
    return exp.digest(cache._regular(out / "run.json"))


def load_verified(root: Path, out: Path, pin: str, seal: str):
    state = _input(root, out, pin)
    path = cache._regular(out / "run.json")
    require(cache._sha(seal) and exp.digest(path) == seal, "seal")
    report = _inspect(root, out, state, True)
    require(
        state == _input(root, out, pin)
        and hashlib.sha256(cache.canonical(report)).hexdigest() == seal
        and exp.digest(path) == seal,
        "stale_run",
    )
    return report


def main(argv=None):
    parser = exp.Parser(description=__doc__, allow_abbrev=False)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("cache_pin")
    parser.add_argument("--verify", metavar="SHA256")
    args = parser.parse_args(argv)
    try:
        if args.verify is None:
            print(run(args.root, args.out, args.cache_pin))
        else:
            load_verified(args.root, args.out, args.cache_pin, args.verify)
    except (
        exp.Invalid,
        OSError,
        ValueError,
        KeyError,
        TypeError,
        IndexError,
        EOFError,
        OverflowError,
        wave.Error,
        subprocess.SubprocessError,
    ):
        print("PR8: invalid evidence or incomplete run", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
