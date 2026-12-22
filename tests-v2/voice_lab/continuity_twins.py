"""HF402. Fixed synthetic sources and session boundaries for the real ONNX scores."""

import copy
import itertools
import re

import numpy as np
from experiment import require
from hybrid_run import sha
import quiet_follow as f
import quiet_onsets as q
import quiet_twins as twin
from corpus import FRAME

BANK = "b9371f635e92c09b9bbe563366414621e595bf9e0b21ecae1322cfe5b0c1a3d2"
TYPES = ("fixed", "moving")
FREQS = (1000, 3000, 7050, 1037, 3037, 7087)
COUNTS = {"primary": 15, "probe": 11}


def _low(hz):
    # The shifted controls are discontinuous at frame boundaries. Here even
    # non-zero positions 8 are forced to zero as specified for the 22 arm.
    raw = q.t.waveform(q.t.Scene(hz, 22, "steady", 0))[:FRAME]
    pair = np.tile(raw, (2, 1))
    pair[:, [0, 8]] = 0
    pair[[0, 1], [0, 8]] = 1
    x = twin._checked(pair)
    return (np.tile(x[0], 160), np.tile(x.ravel(), 80))


def _tones():
    full = twin.bank()
    require(
        twin.FREQUENCIES == FREQS
        and twin.FRAMES == 160
        and FRAME == 1280
        and list(full) == [f"f{h}-{k}" for h, k in itertools.product(FREQS, TYPES)]
        and sha(b"".join(x.tobytes() for x in full.values())) == BANK,
        "hf402_bank",
    )
    full = {(64, h, k): full[f"f{h}-{k}"] for h, k in itertools.product(FREQS, TYPES)}
    for hz in FREQS:
        for mode, pcm in zip(TYPES, _low(hz), strict=True):
            full[22, hz, mode] = pcm
    require(len({sha(x) for x in full.values()}) == len(full) == 24, "hf402_levels")
    return full


def segments(voice, n, reset):
    require(
        type(n) is int
        and type(reset) is bool
        and (n == 160 if voice is None else voice in f.CLIPS and n >= 102),
        "hf402_size",
    )
    if not reset:
        return ((0, n),)
    return ((0, 75), (76, n)) if voice is not None else ((0, 75), (76, 151), (152, 160))


def waves(voices):
    require(
        len(voices) == 10
        and {v.row["id"]: v.row["expected"] for v in voices} == f.CLIPS,
        "hf402_voices",
    )
    for (amp, hz, t), x in _tones().items():
        require(x.shape == (160 * FRAME,) and x.dtype == np.dtype("<f4"), "hf402_wave")
        x.flags.writeable = False
        yield (amp, hz, t, None, None), x
        if hz != 1000:
            continue
        for v, gap in itertools.product(voices, (0, 26)):
            i = v.row["onset"] // FRAME * FRAME
            samples = v.samples
            require(
                i == 30 * FRAME
                and samples.dtype == np.dtype("<i2")
                and len(samples) == v.row["samples"]
                and len(samples) % FRAME == 0
                and i <= v.row["onset"] < v.row["end"] <= len(samples) - 66 * FRAME,
                "hf402_voice",
            )
            tail = samples[i:].astype("<f4") / np.float32(32768)
            off = (76 + gap) * FRAME
            wave = np.concatenate([x[:off], tail])
            require(
                wave[off:].tobytes() == tail.tobytes()
                and (wave[off:] * 32768).astype("<i2").tobytes()
                == samples[i:].tobytes(),
                "hf402_join",
            )
            wave.flags.writeable = False
            yield (amp, hz, t, v.row["id"], gap), wave


def validate(voices):
    rows = dict(waves(voices))
    require(
        len(rows) == 104 and len({sha(p) for p in rows.values()}) == 104, "hf402_inputs"
    )
    for (amp, hz, t, v, g), src in rows.items():
        if t != "fixed":
            continue
        other = rows[amp, hz, "moving", v, g]

        def energy(x):
            return np.square(x.reshape(-1, FRAME), dtype=np.float64).sum(axis=1)

        require(
            src.shape == other.shape
            and src.tobytes() != other.tobytes()
            and np.array_equal(energy(src), energy(other))
            and q.t.native(src).tobytes() == q.t.native(other).tobytes(),
            "hf402_source",
        )
    return rows


def _view(pcm, workers):
    """One fresh Silero and OWW history. The last 8-frame tail has no ready head."""
    session, stream, heads = workers
    n = pcm.size // FRAME
    require(n == 8 or n >= 16, "hf402_length")
    vad = q.t.vad.silero(session, pcm)
    result = {"vad": np.asarray(vad, dtype="<u4").tobytes().hex()}
    if n == 8:
        return dict(**result, primary="", probe="")
    baseline = q.t.native(pcm)
    lane = copy.copy(stream)
    lane.mel = q.t.MelInput(stream.mel, baseline, baseline)
    heads_out = q.t.q.qf.scan(pcm, lane, heads)
    require(
        lane.mel.start == pcm.size and heads_out.keys() == COUNTS.keys(),
        "hf402_mel_clock",
    )
    for name, k in COUNTS.items():
        values = heads_out[name]
        require(
            values[:k] == [None] * k
            and len(values) == n
            and heads[name].window == k + 1,
            "hf402_head",
        )
        result[name] = np.asarray(values[k:], dtype="<f4").tobytes().hex()
    return result


def _unpack(blob, n):
    require(
        type(blob) is str and len(blob) == 8 * n and re.fullmatch("[0-9a-f]*", blob),
        "hf402_bytes",
    )
    v = np.frombuffer(bytes.fromhex(blob), dtype="<f4")
    require(np.all((0 <= v) & (v <= 1)), "hf402_score")
    return v.tolist()


def reconstruct(spans, n, records):
    require(type(records) is list and len(records) == len(spans), "hf402_readings")
    state = {k: [None] * n for k in ("vad", *COUNTS)}
    for (start, stop), record in zip(spans, records, strict=True):
        require(type(record) is dict and record.keys() == state.keys(), "hf402_fields")
        for k, column in state.items():
            lo = min(stop, start + COUNTS.get(k, 0))
            column[lo:stop] = _unpack(record[k], stop - lo)
    return state


def measure(cases, reverse, *, workers=None, saved=None):
    require(
        type(reverse) is bool
        and ((workers is None) != (saved is None))
        and (saved is None or type(saved) is list and len(saved) == len(cases)),
        "hf402_input",
    )
    receipts = []
    order = list(enumerate(cases.items()))
    if reverse:
        order.reverse()
    by_index = {}
    for sequence, (i, (key, pcm)) in enumerate(order):
        amp, hz, t, voice, gap = key
        n = pcm.size // FRAME
        h = sha(pcm)
        entry = dict(level=amp, hz=hz, twin=t, voice=voice, gap=gap)
        info = dict(**entry, samples=pcm.size, pcm=h)
        record = info.copy()
        old = None if saved is None else saved[sequence]
        for part in ("reset", "keep") if reverse else ("keep", "reset"):
            spans = segments(voice, n, part == "reset")
            if saved is None:
                record[part] = [
                    _view(pcm[a * FRAME : b * FRAME], workers) for a, b in spans
                ]
            else:
                require(type(old) is dict and part in old, "hf402_saved")
                record[part] = old[part]
            entry[part] = reconstruct(spans, n, record[part])
        require(
            sha(pcm) == h
            and (saved is None or q.sealed.encode(old) == q.sealed.encode(record)),
            "hf402_match",
        )
        receipts.append(record)
        by_index[i] = entry
    cells = [by_index[i] for i in range(len(cases))]
    return cells, receipts
