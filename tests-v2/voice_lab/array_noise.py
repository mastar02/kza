"""PR7. Change only synthetic background amplitude on the fixed gain scenes."""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
import subprocess
import sys
import wave
from pathlib import Path

import numpy as np

import array_contrast as prior
import array_lab as lab
import array_noise_score as score
import array_tempo as cache
import array_tempo_matrix as matrix
import experiment as exp
from array_delay_native import records, unique
from experiment import require

PROTOCOL = "bf9b98e701c33c15f1e5f251933203adc3f8a29f"
TEST = "measured::tempo::run::pipeline::noise::synthetic_array_noise"
NATIVE = ("trace.jsonl", "links.jsonl", "observed.jsonl")
SEALED = (*NATIVE, "paired.jsonl", "run.json")


def rotation(i):
    return 3 * ((i + i // 24) % 2)


def _masks(count):
    # Back-propagate the low bit through the transpose of xorshift32,
    # once per position. Parity against a seed gives each individual sign.
    bit = 1
    for _ in range(count):
        bit ^= bit >> 5
        bit ^= (bit << 17) & 0xFFFFFFFF
        bit ^= bit >> 13
        yield bit


def channels(source, seed, masks):
    """Independent f32 oracle, including original PCM delay and rounding order."""
    keys = {p: [] for p in score.PROFILES}
    gains = np.array([0.55, 1.95, 1.10, 1.0], dtype=np.float32)
    unit = np.float32(0.002)
    for r, (gain, delay, voice) in enumerate(
        zip(gains, (0, 1, 2, 1), (1, 0.47, 0.27, 0.15), strict=True)
    ):
        rng = np.uint32(max(1, (seed + r) & 0xFFFFFFFF))
        parity = np.bitwise_count(masks[: source.size] & rng) & 1
        sign = np.float32(1) - np.float32(2) * parity.astype(np.float32)
        x = np.zeros_like(source)
        start = delay * lab.FRAME
        x[start:] = source[: source.size - start] * np.float32(voice)
        for name, multiplier in zip(
            score.PROFILES, (gain, np.float32(1), gains[[1, 0, 2, 3][r]]), strict=True
        ):
            y = gain * (x + sign * (unit * multiplier / gain))
            require(np.all(np.abs(y) <= 1), "clipped")
            keys[name].append(hashlib.sha256(y.astype("<f4", copy=False)).hexdigest())
    return keys


def _mixtures(root, grid, links):
    n = max(s["samples"] for s in grid["samples"])
    masks = np.fromiter(_masks(n), dtype=np.uint32, count=n)
    rows = []
    for i, s in enumerate(grid["samples"]):
        index = 4 * i + 1
        t = grid["trials"][index]
        path = root / "tune" / (s["id"] + ".wav")
        require(not path.is_symlink(), "wave_link")
        data = path.read_bytes()
        require(hashlib.sha256(data).hexdigest() == s["sha256"], "wave_changed")
        with wave.open(io.BytesIO(data), "rb") as f:
            source = np.frombuffer(f.readframes(s["samples"]), dtype="<i2").astype(
                np.float32
            ) / np.float32(32768)
        require(source.size == s["samples"], "samples")
        keys = channels(source, t["seed"], masks)
        require(keys["gain"] == links[index]["pcm_sha256"], "control_mixture")
        for name, group in keys.items():
            rows.append(dict(index=index, noise=name, pcm_sha256=group))
    return rows


def _input(root, out):
    require(
        out.parent == root
        and re.fullmatch("rc[0-9]+pr7[a-z0-9-]+", out.name)
        and exp.outside(out) == out,
        "location",
    )
    name, pin = prior.HISTORY
    directory = root / name
    grid, links, producer, source = matrix._input(root, directory, prior.CACHE)
    inventory = matrix._inventory(directory, prior.SEALED)
    require(inventory["run.json"] == pin, "history_pin")
    stored = json.loads((directory / "run.json").read_bytes(), object_pairs_hook=unique)
    restored = matrix._inspect(
        root, directory, (grid, links, producer, stored["source"]), True
    )
    require(
        hashlib.sha256(cache.canonical(restored)).hexdigest() == pin
        and inventory == matrix._inventory(directory, prior.SEALED),
        "history_drift",
    )
    for path in (
        Path(__file__),
        Path(score.__file__),
        Path(prior.__file__),
        Path(prior.score.__file__),
        exp.LAB / "ARRAY_NOISE.md",
    ):
        source["runners"][path.relative_to(exp.ROOT).as_posix()] = exp.digest(path)
    return (
        grid,
        _mixtures(root, grid, links),
        dict(
            source=source,
            producer=producer,
            history=dict(directory=name, sha256=pin, git=stored["source"]["git"]),
            numpy=np.__version__,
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


def _motions(root, out, grid, links, meta):
    require(
        cache.canonical(list(records(out / "links.jsonl"))) == cache.canonical(links),
        "mix_or_order",
    )
    control = {
        t["pcm_sha256"]: t
        for t in records(root / meta["producer"]["directory"] / "trace.jsonl")
    }
    raw = {}
    it = iter(records(out / "trace.jsonl"))
    for link in links:
        n = grid["samples"][grid["trials"][link["index"]]["sample"]]["samples"]
        for key in link["pcm_sha256"]:
            if key not in raw:
                row = next(it, None)
                require(
                    type(row) is dict and row.get("pcm_sha256") == key, "trace_order"
                )
                cache.analyze(row)
                raw[key] = row
            require(len(raw[key]["vad"]) * lab.FRAME == n, "trace_length")
            if link["noise"] == "gain":
                require(raw[key] == control[key], "control_drift")
    require(next(it, None) is None and len(raw) == 648, "trace_inventory")
    return raw


def _cases(root, out, grid, links, meta):
    raw = _motions(root, out, grid, links, meta)
    history = {
        (r["index"], r["reverse"]): r
        for r in records(root / meta["history"]["directory"] / prior.OBSERVED)
        if r["index"] % 4 == 1
        and r["arm"] == "all_pr4"
        and r["rotation"] == rotation(r["index"] // 4)
    }
    require(len(history) == 144, "missing_reference")
    observed = iter(records(out / prior.OBSERVED))
    for i, sample in enumerate(grid["samples"]):
        index = i * 4 + 1
        rows = {}
        signals = {}
        for j, p in enumerate(score.PROFILES):
            link = links[3 * i + j]
            signals[p] = [raw[key] for key in link["pcm_sha256"]]
            for reverse in (False, True):
                arms = rows[p, reverse] = {}
                for arm in reversed(prior.score.ARMS) if reverse else prior.score.ARMS:
                    row = next(observed, None)
                    require(
                        type(row) is dict and row.pop("noise", None) == p, "profile"
                    )
                    expected = (index, rotation(i), reverse, arm)
                    arms[arm] = prior._fresh(row, expected, grid, {index: link}, raw)
        old = {order: history[index, order] for order in (False, True)}
        yield sample, grid["trials"][index], signals, rows, old
    require(next(observed, None) is None, "extra_record")


def _inspect(root, out, state, verify):
    files = matrix._inventory(out, SEALED if verify else NATIVE)
    results = score.Results()
    digest = hashlib.sha256()
    with (out / "paired.jsonl").open("rb" if verify else "xb") as f:
        if not verify:
            os.fchmod(f.fileno(), 0o600)
        for args in _cases(root, out, *state):
            payload = cache.canonical(results.add(*args))
            digest.update(payload)
            if verify:
                require(f.readline() == payload, "pair_changed")
            else:
                f.write(payload)
        require(not verify or not f.read(1), "extra_pair")
    files["paired.jsonl"] = digest.hexdigest()
    require(matrix._inventory(out, files) == files, "rows_changed")
    return dict(
        schema="nexa-synthetic-array-noise-v1",
        preregistration=PROTOCOL,
        **state[2],
        files={k: v for k, v in files.items() if k != "run.json"},
        rooms=lab.ROOMS,
        verifier="always_approve_padded_secondary",
        cpu_inference=True,
        asr_measured=False,
        actions_measured=False,
        rollout_eligible=False,
        summary=results.report(),
    )


def run(root: Path, out: Path):
    require(not out.exists() and not out.is_symlink(), "new_output_required")
    state = _input(root, out)
    out.mkdir(mode=0o700)
    _launch(root, out, state[2]["producer"])
    report = _inspect(root, out, state, False)
    require(state == _input(root, out), "input_changed")
    cache._write(out / "run.json", report)
    return exp.digest(cache._regular(out / "run.json"))


def load_verified(root: Path, out: Path, seal: str):
    state = _input(root, out)
    path = cache._regular(out / "run.json")
    require(cache._sha(seal) and exp.digest(path) == seal, "seal")
    report = _inspect(root, out, state, True)
    require(
        state == _input(root, out)
        and hashlib.sha256(cache.canonical(report)).hexdigest() == seal
        and exp.digest(path) == seal,
        "stale_run",
    )
    return report


def main(argv=None):
    parser = exp.Parser(description=__doc__, allow_abbrev=False)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--verify", metavar="SHA256")
    args = parser.parse_args(argv)
    try:
        if args.verify is None:
            print(run(args.root, args.out))
        else:
            load_verified(args.root, args.out, args.verify)
    except (
        exp.Invalid,
        OSError,
        ValueError,
        KeyError,
        TypeError,
        IndexError,
        EOFError,
        wave.Error,
        subprocess.SubprocessError,
    ):
        print("PR7: invalid evidence or incomplete run", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
