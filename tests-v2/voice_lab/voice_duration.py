"""VQ1. Paired synthetic duration and recurrence, independent of recognition."""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from itertools import product
from pathlib import Path
from statistics import fmean, median

import numpy as np

import boundary_bank as ea
import corpus
import experiment as exp
import fresh_run
import fresh_score
import fresh_wake as hf
from experiment import require
from hybrid_run import encode, sample, sha

BANKS = {
    "ea2": ("ea2-bank-a/manifest.jsonl", 1296, 48),
    "hf2": ("rc36hf2bank1/bank/manifest.json", 512, 128),
    "guard": ("guard/manifest.jsonl", 576, 144),
}
PINS = {
    "ea2": "3c7843af9034d703beec3a9002f87f2566b193e9f6c20e833568a149a2603ba4",
    "hf2": "cadc9492e9891a40a5838af03d57ea81cf983348545aa686d65f6c58232b81da",
    "guard": "c1b3df9278ca225cbcd10097857fd03c091d2142f2427bb300ac518f861dbf07",
}
PLAN = "19f03f6ac56fb27a78010b83b8d7b88ff22b6ba0b6dc7347da8726d002f290da"
BLOCK = 320
LEVELS = (60, 48)


def _runs(mask):
    """Half-open indices of true runs."""
    return np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2)


def _energy(rms, edges, db):
    active = rms >= 10 ** (-db / 20)
    voice = _runs(active)
    sound = edges[voice[:, 1]] - edges[voice[:, 0]]
    inside = edges[voice[1:, 0]] - edges[voice[:-1, 1]]
    return {
        "active": int(sound.sum()),
        "inside": int(inside.sum()),
        "edge": int(edges[-1] - sound.sum() - inside.sum()),
        "longest_active": int(sound.max(initial=0)),
        "longest_inside": int(inside.max(initial=0)),
        "gaps500": int(np.sum(inside >= 8000)),
    }


def _spectral(x, rms):
    """Return the longest stable run (ms) and best non-overlapping match."""
    n = len(x) // BLOCK
    if not n:
        return 0, None
    active = rms[:n] >= 10 ** (-48 / 20)
    z = np.fft.rfft(x[: n * BLOCK].reshape(n, BLOCK) * np.hanning(BLOCK))[:, 1:]
    bands = np.linalg.norm(z.reshape(n, 16, 10), axis=2)
    unit = bands / np.maximum(np.linalg.norm(bands, axis=1, keepdims=True), 1e-15)
    adjacent = np.sum(unit[1:] * unit[:-1], axis=1)
    ratio = np.minimum(rms[1:n], rms[: n - 1]) >= 0.9 * np.maximum(
        rms[1:n], rms[: n - 1]
    )
    same = _runs(active[1:] & active[:-1] & ratio & (adjacent >= 0.995))
    longest = int((same[:, 1] - same[:, 0]).max(initial=0)) + int(active.any())
    if n < 50:
        return 20 * longest, None

    windows = np.lib.stride_tricks.sliding_window_view(bands, 25, axis=0)
    centered = windows - windows.mean(axis=2, keepdims=True)
    norm = np.linalg.norm(centered, axis=(1, 2))
    loud = np.convolve(active, np.ones(25, dtype=int), mode="valid") >= 20
    indices = np.flatnonzero(
        loud & (norm >= 0.30 * np.linalg.norm(windows, axis=(1, 2))) & (norm > 0)
    )
    peak = None
    if len(indices):
        vectors = centered[indices].reshape(len(indices), -1) / norm[indices, None]
        starts = np.flatnonzero(indices % 5 == 0)
        # Bound scratch memory even when a synthesized sentence lasts unusually long.
        for pos in range(0, len(starts), 64):
            sel = starts[pos : pos + 64]
            pairs = np.abs(indices[sel, None] - indices) >= 25
            if pairs.any():
                best = float((vectors[sel] @ vectors.T)[pairs].max())
                peak = max(peak, best) if peak is not None else best
    return 20 * longest, peak


def _features(parts):
    levels = {db: [] for db in LEVELS}
    stable, matches = [], []
    for part in parts:
        x = np.asarray(part, dtype=np.float64)
        require(x.ndim == 1 and x.size and np.isfinite(x).all(), "vq1_signal")
        edges = np.r_[np.arange(0, len(x), BLOCK), len(x)]
        rms = np.sqrt(np.add.reduceat(x * x, edges[:-1]) / np.diff(edges))
        for db in LEVELS:
            levels[db].append(_energy(rms, edges, db))
        ms, match = _spectral(x, rms)
        stable.append(ms)
        if match is not None:
            matches.append(match)
    n = sum(map(len, parts))
    metrics = dict(
        ms=n / 16, stable_ms=max(stable), repeat_cos=max(matches, default=None)
    )
    for db, rows in levels.items():
        for k in rows[0]:
            reduce = max if k.startswith("longest") else sum
            value = reduce(r[k] for r in rows)
            if k == "gaps500":
                metrics[f"{k}_{db}"] = value
            else:
                metrics[f"{k}{db}_ms"] = value / 16
        metrics[f"low{db}_pct"] = 100 * (1 - 16 * metrics[f"active{db}_ms"] / n)
    return metrics


def _item(parts, letters, scale):
    metrics = _features(parts)
    require(letters > 0 and 0 < scale < 2, "vq1_label")
    for name in (
        "ms",
        *(f"{kind}{db}_ms" for kind in ("active", "inside", "edge") for db in LEVELS),
    ):
        adjusted = metrics[name] / letters
        if name == "ms" or name.startswith("active"):
            metrics[name + "_letter"] = adjusted
        metrics[name + "_adjusted"] = adjusted / scale
    return metrics


def _middle(values):
    return round(float(median(values)), 4) if values else None


def _panel(items, voices):
    require(
        items and all(set(row) == set(range(voices)) for row in items.values()),
        "vq1_pairs",
    )
    by_voice = {}
    for v in range(voices):
        rows = [row[v] for row in items.values()]
        comparable = [r["repeat_cos"] for r in rows if r["repeat_cos"] is not None]
        by_voice[str(v)] = dict(
            n=len(rows),
            median={
                k: _middle([r[k] for r in rows if r[k] is not None]) for k in rows[0]
            },
            repeat_pairs_available=len(comparable),
            repeat_097=sum(score >= 0.97 for score in comparable),
            stable_500ms=sum(r["stable_ms"] >= 500 for r in rows),
            **{
                f"with_gap500_{db}": sum(r[f"gaps500_{db}"] > 0 for r in rows)
                for db in LEVELS
            },
        )
    ratios, excess = {}, {}
    for k in by_voice["0"]["median"]:
        if not k.endswith("_adjusted"):
            continue
        comps = [(r[0][k], [r[v][k] for v in range(1, voices)]) for r in items.values()]
        excess[k] = round(fmean(a - fmean(b) for a, b in comps), 4)
        if k == "ms_adjusted" or k.startswith("active"):
            ratio = [a / median(b) for a, b in comps if median(b) > 0]
            ratios[k] = dict(
                n=len(ratio), median=_middle(ratio), ge_1_5=sum(v >= 1.5 for v in ratio)
            )
    return dict(by_voice=by_voice, v0_ratio=ratios, v0_mean_extra_ms_letter=excess)


def _clean(kind, voice, row, pcm):
    if kind == "guard":
        seed = row["seed"]
        # corpus.mix applies the first-order filter [1] / [1,-0.82].
        colored = np.random.default_rng(seed).normal(size=len(pcm))
        state = 0.0
        for j, value in enumerate(colored):
            state = value + 0.82 * state
            colored[j] = state
        noise = colored * (0.00055 / np.std(colored))
    elif kind == "hf2":
        noise = hf._noise(row["seed"], len(pcm), 0.00065) * row["mix_gain"]
    else:
        noise = hf._noise([20261216, 3, voice], len(pcm), 0.0005)
    x = pcm - noise
    residual = float(np.max(np.abs(np.r_[x[:1600], x[-1600:]])) * 32768)
    require(residual < 2, "vq1_floor")
    a, b = row["onset"], row["end"]
    parts = (
        (x[a : row["first_end"]], x[row["second_start"] : b])
        if kind == "ea2"
        else (x[a:b],)
    )
    return parts, residual


def _entries(kind, raw):
    if kind == "hf2":
        data = json.loads(raw)
        recipe = hf.recipe()
        require(
            data["schema"] == "nexa-fresh-bank-v1"
            and data["synthetic_only"] is True
            and data["production_authorized_by_report"] is False
            and data["recipe"] == recipe
            and set(data["waves"]) == {c.key for c in hf.grid()},
            "vq1_hf2",
        )
        for c in hf.grid():
            entry = data["waves"][c.key]
            r = entry["metadata"]
            fresh_score._case(c, r, recipe)
            yield r, c.voice, c.item, (r["text"],), r["length_scale"], (c, entry)
        return
    rows = map(json.loads, raw.splitlines())
    if kind == "ea2":
        for r, case in zip(rows, ea.grid(), strict=True):
            v, item = case["voice"], case["item"]
            require(
                encode({k: r[k] for k in case}) == encode(case)
                and r["onset"] == 32 * 1280 + 113 + 320 * v
                and r["onset"] < r["first_end"] <= r["second_start"] < r["end"]
                and r["second_start"] - r["first_end"] == 16 * r["pause_ms"],
                "vq1_ea2",
            )
            yield r, v, item, ea.ITEMS[item][:2], hf.VOICES[v][2], None
        return
    profiles = ("near", "far", "pause", "overlap")
    phrases = corpus.phrases("guard")
    for r, (v, i, p) in zip(rows, product(range(3), range(48), range(4)), strict=True):
        name, _, scale = corpus.VOICES["guard"][v]
        require(
            r["schema"] == "nexa-synthetic-v1"
            and r["split"] == "guard"
            and r["id"] == f"guard-{v}-{i:03d}-{p}"
            and r["request"] is False
            and r["text"] == phrases[i][0]
            and r["profile"] == profiles[p]
            and r["voice"] == name == hf.VOICES[v][0]
            and r["length_scale"] == scale,
            "vq1_guard",
        )
        yield r, v, i, (r["text"],), scale, None


def _geometry(rows, pulse):
    answer = {}
    for (role, profile, voice), group in rows.items():
        result = dict(
            n=len(group),
            median_ms=_middle([x[0] for x in group]),
            median_adjusted_ms_letter=_middle([x[1] for x in group]),
        )
        if pulse:
            result["beyond_5s"] = sum(x[2] for x in group)
        answer.setdefault(role, {}).setdefault(profile, {})[str(voice)] = result
    return answer


def _letters(text):
    return sum(c.isalpha() for c in text)


def _bank(kind, path, raw):
    _, count, dry = BANKS[kind]
    entries = list(_entries(kind, raw))
    files = {r["id"]: path.parent / (r["id"] + ".wav") for r, *_ in entries}
    require(
        len(files) == len(entries) == count
        and set(path.parent.iterdir()) == {path, *files.values()}
        and all(
            not f.is_symlink() and f.is_file() and f.stat().st_nlink == 1
            for f in files.values()
        ),
        "vq1_files",
    )
    before = exp.stamps(files)
    geometry = defaultdict(list)
    panels = defaultdict(lambda: defaultdict(dict))
    residuals = []
    for r, v, i, texts, scale, hf_pair in entries:
        file = files[r["id"]]
        pcm = fresh_run.signal(file, *hf_pair) if hf_pair else sample(file, r)
        start, end = r["onset"], r["end"]
        duration = (end - start) / 16 - r["pause_ms"]
        letters = sum(map(_letters, texts))
        require(
            1600 <= start < end <= len(pcm) - 1600 and duration > 0 and letters,
            "vq1_bounds",
        )
        group = "request" if r["request"] else "control"
        limit = ((start + 6400 + 1279) // 1280) * 1280 + 80000
        geometry[group, r["profile"], v].append(
            (duration, duration / (scale * letters), end > limit)
        )
        if (
            r["profile"] != {"ea2": "natural", "hf2": "brisk", "guard": "near"}[kind]
            or r["pause_ms"]
        ):
            continue
        parts, err = _clean(kind, v, r, pcm)
        residuals.append(err)
        panels[group][i][v] = _item(parts, letters, scale)
        if kind == "ea2":
            for part, text in zip(parts, texts, strict=True):
                fragments = panels["fragments"][text]
                if v not in fragments:
                    fragments[v] = _item([part], _letters(text), scale)
                require(fragments[v]["ms"] == len(part) / 16, "vq1_reuse")
            if r["request"]:
                panels["name"][0][v] = panels["fragments"][texts[0]][v]
                panels["request_body"][i][v] = panels["fragments"][texts[1]][v]
    require(len(residuals) == dry and exp.stamps(files) == before, "vq1_source_drift")
    voices = 3 if kind == "guard" else 4
    return dict(
        waves=count,
        dry_waves=dry,
        max_margin_s16=round(max(residuals), 6),
        geometry=_geometry(geometry, kind == "ea2"),
        panels={name: _panel(rows, voices) for name, rows in panels.items()},
    )


def _sealed(root, kind):
    path = root / BANKS[kind][0]
    require(
        path == path.resolve()
        and path.is_file()
        and path.stat().st_nlink == 1
        and 0 < path.stat().st_size < 2**20,
        "vq1_manifest",
    )
    raw = path.read_bytes()
    require(sha(raw) == PINS[kind], "vq1_pin")
    return path, raw


def run(root):
    require(exp.outside(root) == root and root.is_dir(), "vq1_root")
    require(exp.digest(exp.LAB / "VOICE_DURATION.md") == PLAN, "vq1_plan")
    inputs = {kind: _sealed(root, kind) for kind in BANKS}
    banks = {kind: _bank(kind, *args) for kind, args in inputs.items()}
    require(all(_sealed(root, k) == entry for k, entry in inputs.items()), "vq1_drift")
    return dict(
        schema="nexa-synthetic-voice-duration-v1",
        synthetic_only=True,
        production_authorized_by_report=False,
        opens_reserve=False,
        uses_asr=False,
        protocol=PLAN,
        source=exp.digest(Path(__file__)),
        manifests=PINS,
        numpy=np.__version__,
        banks=banks,
    )


def main(argv=None):
    parser = exp.Parser(description=__doc__, allow_abbrev=False)
    parser.add_argument("root", type=Path)
    args = parser.parse_args(argv)
    try:
        print(encode(run(args.root)).decode().rstrip())
    except Exception:
        print("vq1_failed", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
