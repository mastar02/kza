"""Locate one vowel boundary using only the original PCM and the frozen IPA model."""

import hashlib
import json
import time
from itertools import groupby

import ctc_crops as crops
import initial_ctc as ctc
import rate_views as rate
import signal_views
from experiment import require
from time_origin import HZ, MAX_SAMPLES

INSERT = 2560
RULE = crops.Rule(0.025, 6, 1)
MIN_PEAK = 0.25
VIEWS = ("neutral", "prefix", "gap")
assert MAX_SAMPLES + INSERT < HZ * 30


def timed(fn, *args):
    start, cpu = time.perf_counter(), time.process_time()
    result = fn(*args)
    return (
        result,
        round((time.perf_counter() - start) * 1000, 3),
        round((time.process_time() - cpu) * 1000, 3),
    )


def events(path):
    """Runs, inclusive. A repeat after even one blank is a new emission."""
    index = 0
    for token, run in groupby(path):
        end = index + sum(1 for _ in run)
        if token != ctc.BLANK:
            yield token, index, end - 1
        index = end


def valley(pcm, first, second):
    """Search between two CTC receptive-field centers using exact S16 powers."""
    import numpy as np

    left, right = first * 320 + 200, second * 320 + 200
    require(
        0 <= first < second < ctc.steps(len(pcm)) and second - first >= 2,
        "invalid_centers",
    )
    start, stop = left + 160, right - 160
    x = np.asarray(pcm, dtype=np.int64)

    def energy(at):
        block = x[at - 80 : at + 80]
        return int(block @ block)

    smaller = min(energy(left), energy(right))
    bounds = dict(search=[start, stop], weaker_sum_squares=smaller)
    if smaller < 160 * 64**2:
        return dict(bounds, reason="weak_marks")
    candidates = [
        (energy(i), abs(2 * i - left - right), i) for i in range(start, stop + 1, 16)
    ]
    minimum, _, point = min(candidates)
    result = dict(
        bounds,
        minimum_ratio=minimum / smaller,
        plausible_centers=sum(4 * s <= smaller for s, _, _ in candidates),
    )
    if 4 * minimum > smaller:
        return dict(result, reason="no_valley")
    return dict(result, reason="insert", at=point)


class Locator(crops.Boundary):
    """Keep the original full CTC softmax, cadence and first-gap rule."""

    def posterior(self, frames):
        rows = list(frames)
        return super().posterior(rows), rows

    def greedy(self, path):
        # Preserve the token clock until both checks have run.
        return path

    def decide(self, pcm, evidence, frames, path):
        require(len(path) == len(frames) == ctc.steps(len(pcm)), "invalid_frame_count")
        coda = evidence.coda[crops.GAPS.index(RULE.gap)]
        info = dict(
            anchored=evidence.anchored,
            rival=evidence.rival,
            coda=coda,
            limit=self.limit,
        )
        if not RULE(evidence):
            return dict(info, reason="name_posterior")
        units = list(events(path))
        info["emissions_up_to_six"] = min(len(units), 6)
        if not super().greedy(path) or units[0][1] >= self.limit:
            return dict(info, reason="initial_alignment")
        info["vowel_end"] = units[4][2]
        info["second_vowel"] = len(units) >= 6 and units[5][0] in self.vowels
        if not info["second_vowel"]:
            return dict(info, reason="no_second_vowel")
        a, b = units[4:6]
        first, second = a[2], b[1]
        peaks = [max(frames[i][t] for i in range(j, k + 1)) for t, j, k in (a, b)]
        info.update(marks=[first, second], blanks=second - first - 1, peaks=peaks)
        if not 1 <= info["blanks"] <= 10:
            return dict(info, reason="blank_count")
        if min(peaks) < MIN_PEAK:
            return dict(info, reason="uncertain_vowels")
        return info | valley(pcm, first, second)


class Engine:
    def __init__(self, paths, run):
        self.engine = ctc.Engine("ipa", paths, 2, run)
        vocab = json.loads(
            ctc.checked_bytes(paths["vocab.json"], crops.PINS["vocab.json"])
        )
        self.engine.prefix = Locator(vocab)

    def __call__(self, pcm):
        np = self.engine.np
        x = signal_views.pcm_units(pcm).astype("<i2")
        if len(x) < 400:
            return {"reason": "too_short"}
        power = np.square(
            x[: len(x) // 320 * 320].reshape(-1, 320), dtype=np.float64
        ).mean(axis=1)
        prefix = self.engine.prefix
        prefix.limit = crops.first_gap(power.tolist())
        (evidence, rows), path = self.engine(x.tobytes())
        return prefix.decide(x, evidence, rows, path)


def digest(pcm):
    return hashlib.sha256(pcm.astype("<f4", copy=False).tobytes()).hexdigest()


def interval(view, at, length):
    require(view in VIEWS and 0 < length <= MAX_SAMPLES, "invalid_view")
    if view == "neutral":
        return 0, 0
    require(type(at) is int and 0 < at < length, "invalid_boundary")
    return (at if view == "gap" else 0), INSERT


def prepare(pcm, view, at):
    import numpy as np

    signal_views.pcm_units(pcm)
    i, n = interval(view, at, len(pcm))
    output = np.zeros(len(pcm) + n, dtype=np.float32)
    output[:i], output[i + n :] = pcm[:i], pcm[i:]
    return output


def proof(pcm, audio, view, at, expected):
    import numpy as np

    i, n = interval(view, at, len(pcm))
    require(
        audio.shape == (len(pcm) + n,)
        and audio.dtype == pcm.dtype == np.float32
        and not np.shares_memory(pcm, audio)
        and digest(pcm) == expected,
        "changed_source",
    )
    raw = audio.astype("<f4", copy=False).tobytes()
    require(raw[4 * i : 4 * (i + n)] == bytes(4 * n), "invalid_insert")
    rebuilt = raw[: 4 * i] + raw[4 * (i + n) :]
    require(rebuilt == pcm.astype("<f4", copy=False).tobytes(), "changed_samples")
    return dict(
        samples=len(audio),
        inserted=n,
        offset=i if n else None,
        pcm_f32le_sha256=hashlib.sha256(raw).hexdigest(),
        recomposed_f32le_sha256=hashlib.sha256(rebuilt).hexdigest(),
    )


def infer(pcm, view, at, expected, decode):
    audio, prep, cpu = timed(prepare, pcm, view, at)
    evidence = proof(pcm, audio, view, at, expected)
    read, elapsed, worker = timed(decode, audio)
    require(proof(pcm, audio, view, at, expected) == evidence, "decoder_changed_pcm")
    result = dict(
        evidence,
        read=read,
        inherited=False,
        prepare_ms=prep,
        decode_ms=elapsed,
        latency_ms=round(prep + elapsed, 3),
        cpu_ms=round(cpu + worker, 3),
    )
    rate.check_read(result)
    return result


def inherited(neutral):
    # No observations for these timings. Only the transcript is carried over.
    return dict(
        neutral,
        inherited=True,
        prepare_ms=None,
        decode_ms=None,
        latency_ms=None,
        cpu_ms=None,
    )
