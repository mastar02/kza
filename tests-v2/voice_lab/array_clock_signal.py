"""AR420. Rebuild synthetic AR369 frame evidence in role order.

The caller seals the plan, sample selection and trajectory inventory. Trial
dispatch order never permutes the four roles. An observation at W+3 only
checks signal agreement, independent of arbitration or publication.
"""

from hashlib import sha256
from pathlib import Path
import re

import numpy as np

import array_objection as ar
from array_onnx import probability
import array_rebuild
import array_rivals
from experiment import Invalid, require
from journey_crops import _decode
from sherpa_inputs import _Files

_THRESHOLD = ar.f32(0.4)


def _source(bank, sample):
    # Check the filename before any lookup. AR226 checks the remaining marks
    # against this very waveform, decoded from one authenticated BA1 snapshot.
    require(
        isinstance(bank, Path)
        and type(sample) is dict
        and type(sample.get("id")) is str
        and re.fullmatch(r"tune-[012]-[0-9]{3}-0", sample["id"])
        and type(sample.get("sha256")) is str
        and re.fullmatch(r"[a-fA-F0-9]{64}", sample["sha256"])
        and type(sample.get("samples")) is int
        and sample["samples"] > 0,
        "ar420_sample",
    )
    path = bank / (sample["id"] + ".wav")
    try:
        raw = _Files().read(path.absolute(), sample["sha256"].lower())
    except (OSError, ValueError):
        raise Invalid("ar420_wave") from None
    n = sample["samples"]
    require(len(raw) == 44 + 2 * n, "ar420_wave")
    source = _decode(raw, n, "solo")["escritorio"][0]
    source.flags.writeable = False
    return source


def _tracks(streams, hashes, n):
    tracks, vads = [], []
    for key in hashes:
        row = streams.get(key)
        require(
            type(row) is dict
            and row.keys() == {"pcm_sha256", "primary", "vad"}
            and type(row["pcm_sha256"]) is str
            and row["pcm_sha256"] == key
            and type(row["primary"]) is type(row["vad"]) is list
            and len(row["primary"]) == len(row["vad"]) == n,
            "ar420_trace",
        )
        tracks.append(
            [i for i, b in enumerate(row["primary"]) if probability(b) >= _THRESHOLD]
        )
        vads.append([probability(b) for b in row["vad"]])
    return tracks, vads


def _masks(mixes, tracks, vads, n):
    masks = [[0] * n for _ in range(4)]
    for role, hits in enumerate(tracks):
        if not hits:
            continue
        at = hits[0]
        end = at + ar._AFTER
        # Never substitute a later hit, pad a short trace or shift the edge.
        if at < ar._PRIOR or end >= n:
            continue
        if not any(ar._triples(mixes[role], vads[role], at)):
            continue
        one, two = array_rivals._rivals(mixes, tracks, vads, role, at)
        masks[role][end] = 1 | (one << 1) | (two << 2)
    return masks


def expected(
    bank: Path, sample: dict, trial: dict, hashes: list[str], streams: dict[str, dict]
) -> dict:
    """Return immutable f32le mixes, u32 RMS bits, all crossings and first-hit masks."""
    require(
        type(trial) is dict
        and trial.keys() == {"sample", "rotation", "profile", "order", "seed"}
        and type(trial["sample"]) is int
        and trial["sample"] >= 0
        and type(trial["seed"]) is int
        and 0 <= trial["seed"] <= 0xFFFFFFFF
        and type(trial["rotation"]) is int
        and trial["rotation"] == 0
        and type(trial["profile"]) is str
        and trial["profile"] in ("clear", "gain", "impact")
        and type(trial["order"]) is list
        and all(type(i) is int for i in trial["order"])
        and sorted(trial["order"]) == [0, 1, 2, 3],
        "ar420_trial",
    )
    source = _source(bank, sample)
    mixes = [
        array_rebuild.synthesize(sample, source, trial["profile"], r, trial["seed"])
        for r in range(4)
    ]
    require(
        type(hashes) is list
        and len(hashes) == 4
        and all(
            type(h) is str and h == sha256(x).hexdigest()
            for h, x in zip(hashes, mixes, strict=True)
        ),
        "ar420_hashes",
    )
    require(type(streams) is dict, "ar420_trace")
    n = source.size // ar.FRAME
    tracks, vads = _tracks(streams, hashes, n)
    levels = [
        np.array([ar._rms(frame) for frame in x.reshape(n, ar.FRAME)], dtype="<f4")
        .view("<u4")
        .tolist()
        for x in mixes
    ]
    return dict(
        mixes=mixes, levels=levels, tracks=tracks, masks=_masks(mixes, tracks, vads, n)
    )
