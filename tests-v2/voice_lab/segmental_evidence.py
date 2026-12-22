"""WK265. Verify causal decisions without sharing labels with the detector."""

from __future__ import annotations

from collections import Counter
from itertools import combinations
import time

import numpy as np

from experiment import require
from hybrid_run import encode, sha
import wake_sequence_decode as tokens

FRAME = 1280
PREFIX = 12 * FRAME
HOLD = (0, 7, 14, 21, 28, 35)
SIZES = dict(reserve=324, ba1=1204, hf2=512, wn4=384)
NEGATIVE = ("rival", "bare", "quote")
ROLES = (*NEGATIVE, "payment", "negative", "retract_on", "retract_off", "on", "off")


def _marks(raw):
    require(type(raw) is bytes and len(raw) > 0 and len(raw) % 2 == 0, "wk265_raw")
    signal = np.frombuffer(raw, dtype="<i2")
    onset = np.flatnonzero((signal >= 32) | (signal <= -32))
    prefix = None
    if onset.size and onset[0] + PREFIX <= signal.size:
        start = int(onset[0]) * 2
        prefix = sha(raw[start : start + 2 * PREFIX])
    return sha(raw), prefix


def overlap(inventories):
    """Count distinct common keys. Never remove a wave if a prefix repeats."""
    names = ("train", *SIZES)
    require(set(inventories) == set(names), "wk265_sets")
    result = {}
    for name, n in dict(train=2916, **SIZES).items():
        rows = inventories[name]
        require(len(rows) == n, "wk265_population")
        result[name] = dict(
            n=n,
            no_prefix=sum(p is None for _, p in rows),
            distinct_pcm=len({a for a, _ in rows}),
            distinct_prefix=len({p for _, p in rows if p is not None}),
            digest=sha(encode(sorted(rows, key=lambda r: r[0]))),
        )
    common = {}
    for x, y in combinations(names, 2):

        def count(i):
            a, b = (set(k[i] for k in inventories[z]) for z in (x, y))
            return len((a & b) - {None})

        common[x + "/" + y] = dict(pcm=count(0), prefix=count(1))
    return dict(
        banks=result,
        exact=common,
        veto=any(v["pcm"] or v["prefix"] for v in common.values()),
    )


def _checked(output, frames):
    scores, first = output
    require(
        type(scores) is np.ndarray
        and scores.dtype == np.float64
        and scores.shape == (frames,)
        and np.isfinite(scores).all(),
        "wk265_scores",
    )
    hits = np.flatnonzero(scores > 0)
    require(
        (first is None and not hits.size)
        or (type(first) is int and hits.size and first == int(hits[0]) + 1),
        "wk265_first",
    )
    return scores.astype("<f8", copy=False).tobytes(), first


def _clock(values):
    require(
        len(values) >= 2 and all(type(t) is int and 0 < t < 2**63 for t in values),
        "wk265_clock",
    )
    warm = sorted(values[1:])
    return dict(
        first_ns=values[0],
        warm_ns={str(k): warm[(k * len(warm) - 1) // 100] for k in (50, 95, 99)},
        max_ns=max(values),
    )


class Observer:
    """One fresh scan per input. Probe prefixes separately, outside its clock."""

    def __init__(self, model, *, reserve=False):
        require(type(reserve) is bool, "wk265_cohort")
        self._model = model
        self._reserve = reserve
        self._by_pcm = {}
        self._wave_ns, self._block_ns = [], []
        self._scores = []
        self.inventory = []

    def _scan(self, pcm, clocks):
        start = time.perf_counter_ns()
        out = self._model.scan(pcm)
        elapsed = time.perf_counter_ns() - start
        if clocks is not None:
            clocks.append(elapsed)
        return _checked(out, len(pcm) // FRAME)

    def __call__(self, pcm, *, unpadded=None):
        require(
            type(pcm) is np.ndarray
            and pcm.dtype == np.float32
            and not pcm.flags.writeable
            and pcm.flags.c_contiguous
            and pcm.ndim == 1
            and pcm.size > 0
            and not pcm.size % FRAME
            and np.isfinite(pcm).all(),
            "wk265_input",
        )
        integer = pcm * np.float32(32768)
        require(
            np.all((integer >= -32768) & (integer <= 32767))
            and np.array_equal(integer, np.rint(integer)),
            "wk265_s16",
        )
        raw = integer.astype("<i2").tobytes()
        require(self._reserve is (unpadded is not None), "wk265_cohort")
        if unpadded is not None:
            require(
                type(unpadded) is int
                and 0 < unpadded <= len(raw)
                and unpadded % 2 == 0
                and len(raw) - unpadded < 2 * FRAME
                and not any(raw[unpadded:]),
                "wk265_padding",
            )
            raw = raw[:unpadded]
        # Inference never sees the source, role, cut index, or terminal padding count.
        fixed = np.frombuffer(pcm.tobytes(), dtype=np.float32)
        scores, first = self._scan(fixed, self._wave_ns)
        half = max(1, len(fixed) // (2 * FRAME))
        partial, _ = self._scan(fixed[: half * FRAME], None)
        initial, _ = self._scan(fixed[:FRAME], self._block_ns)
        require(
            partial == scores[: 8 * half] and initial == scores[:8],
            "wk265_noncausal",
        )
        mark = _marks(raw)
        record = (sha(scores), first)
        require(
            self._by_pcm.setdefault(mark[0], record) == record,
            "wk265_duplicate_scores",
        )
        self.inventory.append(mark)
        self._scores.append((mark[0], *record))
        return first

    def finish(self, name):
        require(
            name in SIZES
            and self._reserve is (name == "reserve")
            and len(self._scores) == len(self.inventory) == SIZES[name],
            "wk265_count",
        )
        wave = _clock(self._wave_ns)
        block = _clock(self._block_ns)
        return (
            sha(encode(sorted(self._scores, key=lambda row: row[0]))),
            dict(
                wave=wave,
                first_block=block,
                slow=any(x["warm_ns"]["95"] > 80_000_000 for x in (wave, block)),
            ),
        )


def _stamp(example, raw):
    return (
        example.line.group,
        example.line.role,
        example.voice,
        example.profile,
        sha(raw),
    )


def partition(bank, spans):
    require(len(bank) == len(spans) == 3240, "wk265_alignment")
    train, held, seen = [], [], set()
    for (example, raw), parts in zip(bank, spans, strict=True):
        cell = _stamp(example, raw)
        require(cell[:-1] not in seen and cell[1] in ROLES and parts, "wk265_cell")
        seen.add(cell[:-1])
        if cell[0] in HOLD:
            held.append((cell, raw, tuple(parts[0])))
        else:
            train.append(_marks(raw))
    require(
        len(train) == 2916 and Counter(x[0][1] for x in held) == {r: 36 for r in ROLES},
        "wk265_split",
    )
    return train, held


def _stage(position, start, stop):
    if position is None:
        return "miss"
    end = position * FRAME
    if end < stop:
        return "before_onset" if end <= start else "inside_token"
    return "timely" if end <= stop + 12800 else "late"


def reserve(held, observe, reverse):
    counts = {role: Counter() for role in ROLES}
    rows = []
    for key, raw, part in reversed(held) if reverse else held:
        role = key[1]
        token, start, stop = part
        require(
            type(token) is int
            and 0 < token < len(tokens.TOKENS)
            and ((tokens.TOKENS[token] == "name") == (role not in NEGATIVE))
            and type(start) is type(stop) is int
            and 0 <= start < stop <= len(raw) // 2,
            "wk265_span",
        )
        padded = raw + bytes(-len(raw) % (2 * FRAME))
        samples = np.frombuffer(padded, dtype="<i2").astype(np.float32) / np.float32(
            32768
        )
        samples.flags.writeable = False
        first = observe(samples, unpadded=len(raw))
        tag = _stage(first, start, stop)
        rows.append((key, part, first, tag))
        counts[role][tag] += 1
    stages = ("miss", "before_onset", "inside_token", "timely", "late")
    panels = {
        r: dict(n=sum(v.values()), **{k: v[k] for k in stages})
        for r, v in counts.items()
    }
    require(all(v["n"] == 36 for v in panels.values()), "wk265_roles")
    no = dict(
        control=any(panels[r]["miss"] != 36 for r in NEGATIVE),
        early=any(
            v["before_onset"] or v["inside_token"]
            for r, v in panels.items()
            if r not in NEGATIVE
        ),
        missed_on=not panels["on"]["timely"],
        missed_off=not panels["off"]["timely"],
    )
    return dict(
        cases=len(rows),
        by_role=panels,
        results_sha256=sha(encode(sorted(rows))),
        blockers=[k for k, v in no.items() if v],
        synthetic_only=True,
        production_authorized_by_report=False,
    )
