"""NV700. Replay only the sealed BA1 synthetic bank, in both orders.

The reference runs from PCM on every pass. The separate native cache never
supplies a proposal or replaces a missed crossing. Labels enter after replay.
"""

import hashlib
from pathlib import Path
import struct

import numpy as np

import experiment as exp
from experiment import Invalid, require
from hybrid_run import encode, sha
import segmental_ba1 as ba
import transfer_acoustics as native
import weak_ideal
import weak_window as weak

CACHE = "0f3c9cdbaf5e2b0af8cb40c7ed31b1dcd8da820b42052bbfb783c3815d8204e4"
PLAN = "6c49614d464b66f1863ad6200e87a159f85b3280d90122ba9dab47d8ce4b53b8"
wake = ba.grid.wake


def _cache(root, cases):
    data = native.load(root)
    require(list(data) == list(cases), "nv700_order")
    digest = hashlib.sha256()
    frames = 0
    for key, rows in data.items():
        digest.update(key.encode() + b"\0")
        require(len(rows) * 1280 == cases[key]["samples"], "nv700_length")
        for row in rows:
            digest.update(struct.pack("<ffff", *row))
        frames += len(rows)
    require(
        digest.hexdigest() == CACHE and (len(data), frames) == (1204, 156963),
        "nv700_cache",
    )
    return data


def _assets(root):
    assets = root / "assets"
    plan = exp.LAB / "WEAK_PHONETIC.md"
    vad = assets / "models/vad/silero_vad.onnx"
    require(
        (ba.grid.HZ, ba.grid.FRAME, ba.grid.TAIL, wake.fit.WINDOW)
        == (16000, 1280, 12800, 12)
        and wake.P12 == native.binder.PROBE[0]
        and wake.GATE_F32 == native.binder.PROBE_MIN == float(np.float32(0.90))
        and weak.front.ORT == "1.24.3"
        and vad.resolve() == vad
        and exp.digest(vad) == weak.front.hf.VAD
        and plan.resolve() == plan
        and exp.digest(plan) == PLAN,
        "nv700_contract",
    )
    return wake.fixed_inputs(assets, False), exp.stamps(dict(plan=plan, vad=vad))


def _one(raw, cached, stream, head, vad):
    require(
        type(raw) is bytes and len(raw) == 2 * 1280 * len(cached) and len(cached) >= 12,
        "nv700_pcm",
    )
    scores = [0.0] * 11
    clip_sha = None

    def tap(vectors):
        score = head(vectors)
        require(
            type(score) is float
            and 0 <= score <= 1
            and float(np.float32(score)) == score,
            "nv700_score",
        )
        scores.append(score)
        return score

    def observe(pcm):
        nonlocal clip_sha
        require(len(scores) == len(cached), "nv700_scores")
        window = weak.candidate(pcm, tuple(scores), vad)
        if window is None:
            return None
        tick, clip = window
        require(
            type(tick) is int
            and 16 <= tick <= len(scores)
            and type(clip) is bytes
            and len(clip) == 19 * 2560
            and clip
            == raw[max(0, tick - 19) * 2560 : tick * 2560].rjust(19 * 2560, b"\0"),
            "nv700_window",
        )
        clip_sha = sha(clip)
        return weak.completion(tick, 0, len(scores))

    hits = ba._pair(raw, observe, stream, tap)
    ticks = [i for i, s in enumerate(scores, 1) if s >= wake.GATE_F32]
    require(
        hits["p12"] == next(iter(ticks), None)
        and (hits["segmental"] is None) == (clip_sha is None)
        and (
            None in (hits["segmental"], hits["p12"]) or hits["segmental"] < hits["p12"]
        ),
        "nv700_first",
    )
    cached_first = next(
        (i for i, s in enumerate(cached, 1) if s.probe >= wake.GATE_F32), None
    )
    differences = sum(
        struct.pack("<f", s) != struct.pack("<f", row.probe)
        for s, row in zip(scores, cached, strict=True)
    )
    return dict(
        pcm=sha(raw),
        scores=sha(struct.pack(f"<{len(scores)}f", *scores)),
        first=hits,
        window=clip_sha,
        changed_scores=differences,
        native_first=cached_first,
    )


def _pass(root, cases, cache, paths, reverse):
    stream = wake.Stream(paths)
    head = wake.detector(paths[wake.REFERENCE])
    vad = weak.front.engine(root)
    files = ba.journey.fj.files._Files()
    rows = {}
    for key in reversed(cases) if reverse else cases:
        raw = ba.journey._pcm(root, cases[key], files)
        rows[key] = _one(raw, cache[key], stream, head, vad)
    files.verify()
    return rows


def _measure(root):
    assets = _assets(root)
    cases = ba.journey._bank(root)
    before = sha(encode(list(cases.items())))
    cache = _cache(root, cases)
    runs, seals = [], []
    for reverse in (False, True):
        rows = _pass(root, cases, cache, assets[0][0], reverse)
        require(
            list(rows) == (list(reversed(cases)) if reverse else list(cases)),
            "nv700_schedule",
        )
        runs.append(rows)
        seals.append(sha(encode(list(rows.items()))))
        require(
            _assets(root) == assets
            and before
            == sha(encode(list(cases.items())))
            == sha(encode(list(ba.journey._bank(root).items()))),
            "nv700_drift",
        )
    require(encode(runs[0]) == encode(runs[1]), "nv700_unstable")
    require(_cache(root, cases) == cache, "nv700_cache_drift")
    rows = runs[0]
    comparison = weak_ideal.summarize(
        cases,
        {k: r["first"] for k, r in rows.items()},
        {k: r["pcm"] for k, r in rows.items()},
    )
    return dict(
        schema="nexa-synthetic-nv700-v1",
        plan=PLAN,
        ort=weak.front.ORT,
        cache=CACHE,
        bank=before,
        schedule_sha256=seals,
        passes=2,
        scores_source="wk266_pcm",
        score_differences=sum(r["changed_scores"] for r in rows.values()),
        first_differences=sum(
            r["native_first"] != r["first"]["p12"] for r in rows.values()
        ),
        windows=sum(r["window"] is not None for r in rows.values()),
        **comparison,
    )


def evaluate(root: Path):
    """Measure the ideal bound. Never run the verifier or dispatch an action."""
    try:
        require(
            isinstance(root, Path) and root.is_absolute() and exp.outside(root) == root,
            "nv700_root",
        )
        return _measure(root)
    except Invalid:
        raise
    except Exception:
        raise Invalid("nv700_failed") from None
