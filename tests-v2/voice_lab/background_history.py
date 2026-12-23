"""CM1019. How much of a VAD difference can the saved window explain?

Use evaluate(root) on the same sealed synthetic BA1 bank as AC991. Its
normal arm contains 312 full, unambiguous publications. The uninterrupted
CPU reader must agree with FT58 on every score of every waveform, even
when no clip appeared. Compare trial_voice on exactly the published PCM
with replay at the original 512-sample phase, with the original edge and
with limited history. No recognition or permission decision is simulated.

The initial diagnostic already found that 195/312 voiced counts agreed
and that neither side ever had zero votes. This is attribution on known
material, not a held-out estimate. Count changes do not imply different
words. Each synthetic wave starts cold, unlike a running microphone.
"""

from collections import Counter
from pathlib import Path

import numpy as np

import background_run as bg
import causal_voice as causal
from experiment import require
from hybrid_run import encode, sha

_FRAME = causal.FRAME
_PRE = {"phase": 0, "edge": 0, **{f"pre{k}": k for k in (1, 2, 4, 8, 16)}}
_POLICIES = ("cold", *_PRE)
_BANK = "d35d5cb6a74db129e6ed7aa3792d28dc5d41dd35d99e12e34694a19055b6abb9"
_N = 312
_WAVES = 1204
_FRAMES = 156963


def _history(reader, pcm, start, end, arm):
    """Warm up to start, scoring only windows *ending* inside the clip.

    The original wave is on a 512 grid. Keep the 256 pending samples at
    an odd frame boundary plus the previous 64-sample context. In phase
    alone, zero these and keep only the original schedule. A recurrent
    reset at that grid point is the only approximation for edge and preK.
    """
    require(
        type(start) is type(end) is int
        and 0 <= start < end <= pcm.size
        and not start % _FRAME
        and not end % _FRAME
        and type(arm) is str
        and arm in _PRE,
        "cm1019_window",
    )
    first = max(0, start - _FRAME * _PRE[arm])
    pos = first - first % 512
    state = np.zeros((2, 1, 128), np.float32)
    audio = np.zeros((1, 576), np.float32)
    inputs = dict(
        input=audio,
        state=state,
        sr=np.array(16000 if reader._scalar else [16000], np.int64),
    )
    # Each step receives original context, never the end of an unrelated clip.
    floor = start if arm == "phase" else 0
    peaks = []
    for limit in range(first + _FRAME, end + 1, _FRAME):
        peak = 0.0
        while pos + 512 <= limit:
            begin = max(pos - 64, floor)
            audio.fill(0)
            audio[0, begin - pos + 64 :] = pcm[begin : pos + 512]
            # trial_voice._step rejects non-finite or out-of-range scores.
            peak = max(
                peak, reader._voice._step(reader._session, inputs, causal._never_stop)
            )
            pos += 512
        if limit > start:
            peaks.append(peak)
    return tuple(peaks)


def _votes(pcm, scores):
    require(len(scores) > 0 and pcm.size == len(scores) * _FRAME, "cm1019_size")
    voiced = tuple(x >= 0.5 for x in causal._scores(scores))
    squares = np.square(pcm.reshape(-1, _FRAME), dtype=np.float64)
    high = np.sqrt(squares.mean(axis=1)).astype(np.float32) >= np.float32(0.006)
    strong = run = longest = 0
    for v, loud in zip(voiced, high, strict=True):
        if v and loud:
            strong += 1
            run += 1
            longest = max(longest, run)
        else:
            run = 0
    return voiced, strong, longest


def _contrast(actual, trial):
    left, _, a = actual
    right, _, b = trial
    x, y = sum(left), sum(right)
    return dict(
        clips=1,
        frames=len(left),
        flips=sum(z != w for z, w in zip(left, right, strict=True)),
        different_mask=int(left != right),
        different_count=int(x != y),
        changed_zero=int(bool(x) != bool(y)),
        fewer=int(y < x),
        more=int(y > x),
        changed_sustained=int((a >= 3) != (b >= 3)),
        delta=abs(x - y),
    )


def _ordered(items, reverse):
    return reversed(items) if reverse else iter(items)


def _measure(reader, pcm, native, start, end, reverse):
    local = pcm[start:end]
    live = native[start // _FRAME : end // _FRAME]
    cold = reader.peaks(local)
    base = _votes(local, live)
    mask, strong, longest = _votes(local, cold)
    check = reader._voice._measure(
        reader._session, reader._scalar, local, causal._never_stop
    )
    require(
        (check.frames, check.voiced, check.strong, check.longest)
        == (len(mask), sum(mask), strong, longest),
        "cm1019_trial",
    )
    scores = {}
    for arm in _ordered(_POLICIES, reverse):
        observed = cold if arm == "cold" else _history(reader, pcm, start, end, arm)
        # History reaching the original wave origin cannot be approximate.
        # Even starts with only phase knowledge are the cold cursor.
        if arm != "cold" and _PRE[arm] * _FRAME >= start:
            require(observed == live, "cm1019_parity")
        if arm == "phase" and not start % 512:
            require(observed == cold, "cm1019_phase")
        scores[arm] = observed
    pairs = {arm: _contrast(base, _votes(local, scores[arm])) for arm in _POLICIES}
    return pairs, sha(encode([start, end, live, [scores[k] for k in _POLICIES]]))


def _source(root):
    bank = bg.inputs.prepare(root)
    require(type(bank) is bg.inputs.Bank and bank.binding() == _BANK, "cm1019_source")
    return bank


def _pass(root, reverse):
    bank = _source(root)
    reader = causal.Reader(root / "assets" / "models")
    groups = {}
    receipts = {}
    total = 0
    for key in _ordered(bank.cases, reverse):
        wave = bank.waves[key]
        pcm = np.frombuffer(wave, "<i2").astype(np.float32) / np.float32(32768)
        native = tuple(f.vad for f in bank.frames[key])
        total += len(native)
        require(reader.peaks(pcm) == native, "cm1019_native")
        clips = bank.events["normal"][key]["clips"]
        for i in _ordered(range(len(clips)), reverse):
            clip = clips[i]
            # measure checks the native clip shape, start, end and kind.
            census = bg.frames.measure(wave, bank.frames[key], clip)
            require(not census["partial"] and not census["ambiguous"], "cm1019_clip")
            a, b = clip["start"], clip["end"]
            report, proof = _measure(reader, pcm, native, a, b, reverse)
            labels = (
                *bg.panel._groups(key, bank.cases[key]),
                "odd" if a % 512 else "even",
                "primary" if clip["kind"] == 1 else "multirate",
            )
            require(
                labels[0] == "all" and len(set(labels)) == len(labels), "cm1019_groups"
            )
            for label in labels:
                table = groups.setdefault(label, {k: Counter() for k in _POLICIES})
                for arm, result in report.items():
                    table[arm].update(result)
            receipts[key, i] = sha(encode([key, i, clip, labels, proof, report]))
        require(
            np.array_equal(pcm * np.float32(32768), np.frombuffer(wave, "<i2")),
            "cm1019_pcm",
        )
    require(
        len(bank.cases) == _WAVES
        and total == _FRAMES
        and len(receipts) == _N
        and groups["all"]["cold"]["clips"] == _N
        and bank.binding() == _BANK,
        "cm1019_inventory",
    )
    return dict(
        groups=groups, observations_sha256=sha(encode(sorted(receipts.items())))
    )


def evaluate(root: Path) -> dict:
    """Bind both traversal orders, then reopen inputs once more."""
    first = _pass(root, False)
    second = _pass(root, True)
    require(encode(first) == encode(second), "cm1019_order")
    _source(root)
    return dict(
        schema="nexa-synthetic-vad-history-v1",
        bank_sha256=_BANK,
        synthetic_only=True,
        independent_validation=False,
        reverse_equal=True,
        physical_actions_measured=False,
        production_authorized_by_report=False,
        waves=_WAVES,
        frames=_FRAMES,
        **first,
    )
