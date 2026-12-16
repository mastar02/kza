"""KS1. Freeze one uninterrupted, unprompted synthetic utterance per case."""

from __future__ import annotations

import json
import os
import re
import stat
from collections.abc import Callable
from itertools import product
from pathlib import Path

import numpy as np

import experiment as exp
import fresh_bank as io
import fresh_wake as fw
import measure
import recognize
from experiment import Invalid, require
from hybrid_run import encode, sha

PROTOCOL = "4d24d83290a6bdb9b8c759a7b710e82e592e1465f4c6e2f25873de3264d3edf9"
RECIPE = "683e00f9da7888c8819b3ffa0314153325425b151db49d30aabfbcf82e42a4e0"
VOICES = ("ef_dora", "em_alex", "em_santa")
# Kokoro speed, direct gain after normalization, background RMS, reflections.
PROFILES = {
    "normal": (1.00, 1.00, 0.0005, False),
    "brisk": (1.10, 0.70, 0.0012, True),
    "far": (0.93, 0.40, 0.0022, True),
}
RMS, PEAK, MIX_LIMIT, TAIL_FRAMES = 0.040, 0.40, 0.94, 66
COLS = ("source_start", "source_end", "end", "samples", "clipped")
DIGEST = re.compile("[a-f0-9]{64}")


def _coordinates(v, k, p):
    seed = 2026121605000 + 1000 * v + 10 * k + p
    onset = 32 * fw.FRAME + (113 + 71 * v + 277 * k + 320 * p) % fw.FRAME
    return seed, onset


def recipe():
    return dict(
        protocol=PROTOCOL,
        suite="ks1",
        voices=VOICES,
        profiles=list(PROFILES.items()),
        cells=[_coordinates(*cell) for cell in product(range(3), range(12), range(3))],
        hz=fw.HZ,
        frame=fw.FRAME,
        edge=fw.EDGE,
        fir=fw.FIR,
        echoes=fw.ECHOES,
        rms=RMS,
        peak=PEAK,
        max_mix=MIX_LIMIT,
        tail_frames=TAIL_FRAMES,
    )


def grid():
    """Read the literal scripts directly from the sealed protocol table."""
    doc = (exp.LAB / "SPEAKER_RESERVE.md").read_bytes()
    require(sha(doc) == PROTOCOL and sha(encode(recipe())) == RECIPE, "ks1_recipe")
    pairs = [
        tuple(cell.strip() for cell in line.split("|")[1:-1])
        for line in doc.decode().splitlines()
        if line.startswith("| ") and line[2].isdigit()
    ]
    require([r[0] for r in pairs] == list(map(str, range(12))), "ks1_pairs")
    for v, item, p in product(range(3), range(24), range(3)):
        k, request = item % 12, item < 12
        _, label, positive, category, negative = pairs[k]
        text = positive if request else negative
        expected = label if request else "none"
        seed, onset = _coordinates(v, k, p)
        profile = tuple(PROFILES)[p]
        yield dict(
            schema="nexa-synthetic-v1",
            suite="ks1",
            split="blind",
            id=f"blind-1-{900 + v * 24 + item:03d}-{p}",
            item=item,
            pair=k,
            category="request" if request else category,
            room="escritorio",
            text=text,
            expected=expected,
            request=request,
            action=bool(measure.expected_posts(expected)),
            named=measure.words(text)[:1] == ["nexa"],
            voice=VOICES[v],
            voice_index=v,
            speed=PROFILES[profile][0],
            profile=profile,
            seed=seed,
            onset=onset,
            recipe_sha256=RECIPE,
        )


def _samples(stop, wet):
    room_end = stop + (16 * fw.ECHOES[-1][0] if wet else 0)
    return ((room_end + fw.FRAME - 1) // fw.FRAME + TAIL_FRAMES) * fw.FRAME


def _mix(case, raw):
    require(
        type(raw) is np.ndarray
        and raw.ndim == 1
        and raw.dtype == np.float32
        and 320 <= raw.size <= 256000
        and np.isfinite(raw).all(),
        "ks1_synthesis",
    )
    # Retain both quiet edges and never modify the producer's scratch buffer.
    source = sha(raw.astype("<f4", copy=False).tobytes())
    left, right = fw._edges(raw)
    direct = raw.astype(np.float64, copy=True)
    start = case["onset"] - left
    require(start >= 0, "ks1_lead")
    stop = start + direct.size
    _, scale, noise, wet = PROFILES[case["profile"]]
    direct *= fw._gain([direct], RMS, PEAK) * scale
    n = _samples(stop, wet)
    mixed = fw._noise(case["seed"], n, noise)
    mixed[start:stop] += direct
    if wet:
        for delay, coefficient in fw.ECHOES:
            shift = delay * 16
            mixed[start + shift : stop + shift] += coefficient * direct
    require(np.max(np.abs(mixed)) < MIX_LIMIT, "ks1_peak")
    pcm = np.rint(mixed * 32768).astype("<i2")
    require(np.any(pcm.reshape(-1, fw.FRAME), axis=1).all(), "ks1_blank")
    wav = io.to_wave(pcm.tobytes())
    return dict(
        case,
        source_sha256=source,
        source_start=start,
        source_end=stop,
        end=start + right,
        samples=n,
        clipped=0,
        sha256=sha(wav),
    ), wav


def _paths(root, out):
    require(
        root == exp.outside(root)
        and root.is_dir()
        and out.parent == root
        and re.fullmatch(r"ks1-[a-z0-9-]+", out.name)
        and not out.is_symlink()
        and out == exp.outside(out),
        "ks1_path",
    )


def _directory(out):
    s = out.lstat()
    require(
        out.resolve() == out
        and stat.S_ISDIR(s.st_mode)
        and stat.S_IMODE(s.st_mode) == 0o700,
        "ks1_directory",
    )
    return s.st_dev, s.st_ino


def _private(path):
    s = path.lstat()
    require(
        stat.S_ISREG(s.st_mode)
        and stat.S_IMODE(s.st_mode) == 0o600
        and s.st_nlink == 1
        and 0 < s.st_size <= 2**20,
        "ks1_file",
    )
    return path.read_bytes()


def _check(out, rows, sealed):
    cases = list(grid())
    names = {r["id"] + ".wav" for r in cases}
    require(len(cases) == len(rows) == len(names) == 216, "ks1_grid")
    if sealed:
        names.add("manifest.jsonl")

    def snapshot():
        paths = {p.name: p for p in out.iterdir()}
        require(
            paths.keys() == names and not any(p.is_symlink() for p in paths.values()),
            "ks1_listing",
        )
        return exp.stamps(paths)

    before = snapshot()
    sources, waves = set(), set()
    for case, row in zip(cases, rows, strict=True):
        key = case["id"]
        require(
            type(row) is dict
            and row.keys() == {*case, *COLS, "source_sha256", "sha256"}
            and recognize.ID.fullmatch(key)
            and encode({k: row[k] for k in case}) == encode(case)
            and all(type(row[k]) is int for k in COLS)
            and all(
                type(row[k]) is str and DIGEST.fullmatch(row[k])
                for k in ("source_sha256", "sha256")
            ),
            "ks1_case",
        )
        start, stop = row["source_start"], row["source_end"]
        require(
            0 <= start <= row["onset"] < row["end"] <= stop
            and 320 <= stop - start <= 256000
            and row["clipped"] == 0
            and row["samples"] == _samples(stop, PROFILES[row["profile"]][3]),
            "ks1_interval",
        )
        measure.check_case(key, row)
        wav = _private(out / (key + ".wav"))
        require(
            sha(wav) == row["sha256"]
            and len(wav) == 44 + 2 * row["samples"]
            and wav == io.to_wave(wav[44:]),
            "ks1_wav",
        )
        pcm = np.frombuffer(wav, "<i2", offset=44)
        limit = round(32768 * MIX_LIMIT)
        require(
            -limit <= pcm.min()
            and pcm.max() <= limit
            and np.any(pcm.reshape(-1, fw.FRAME), axis=1).all(),
            "ks1_pcm",
        )
        sources.add(row["source_sha256"])
        waves.add(row["sha256"])
    require(len(sources) == len(waves) == 216, "ks1_reuse")
    require(snapshot() == before, "ks1_changed")


def freeze(
    root: Path, out: Path, synth: Callable[[str, str, float], np.ndarray]
) -> str:
    """Synthesize each cell once. Publish the private manifest last."""
    _paths(root, out)
    require(not os.path.lexists(out) and callable(synth), "ks1_target")
    cases = list(grid())
    require(
        len({c["id"] for c in cases}) == len(cases) == 216
        and all(recognize.ID.fullmatch(c["id"]) for c in cases),
        "ks1_grid",
    )
    state = exp.source()
    out.mkdir(mode=0o700)
    identity = _directory(out)
    rows, seen = [], set()
    for case in cases:
        try:
            raw = synth(case["voice"], case["text"], case["speed"])
        except Exception:
            raise Invalid("ks1_callback") from None
        row, wav = _mix(case, raw)
        require(row["source_sha256"] not in seen, "ks1_reuse")
        seen.add(row["source_sha256"])
        require(identity == _directory(out), "ks1_replaced")
        io.publish(out / (case["id"] + ".wav"), wav)
        rows.append(row)
    _check(out, rows, False)
    require(state == exp.source() and identity == _directory(out), "ks1_drift")
    body = b"".join(map(encode, rows))
    manifest = out / "manifest.jsonl"
    io.publish(manifest, body)
    require(_private(manifest) == body, "ks1_manifest")
    return sha(body)


def verify(root: Path, out: Path, pin: str) -> str:
    """Reopen only a complete, externally sealed KS1 bank, without synthesis."""
    _paths(root, out)
    identity = _directory(out)
    path = out / "manifest.jsonl"
    body = _private(path)
    require(type(pin) is str and sha(body) == pin, "ks1_pin")
    rows = [json.loads(line) for line in body.splitlines()]
    require(b"".join(map(encode, rows)) == body, "ks1_encoding")
    _check(out, rows, True)
    require(identity == _directory(out) and body == _private(path), "ks1_drift")
    return pin
