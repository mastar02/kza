"""HF415. Test fresh ONNX histories after synthetic gaps, with no VAD prefill."""

from copy import copy, deepcopy

import numpy as np
from experiment import require
from hybrid_run import sha, encode
import continuity_twins as c
import quiet_tones as t

F = c.FRAME
ARMS = ("0", "26", "15")


def observe(pcm, prefix, workers):
    stream, heads = workers
    require(
        type(prefix) is int
        and prefix in (0, 15, 26)
        and pcm.ndim == 1
        and pcm.dtype == np.dtype("<f4")
        and pcm.size % F == 0
        and pcm.size >= 8 * F
        and np.isfinite(pcm).all()
        and heads.keys() == c.COUNTS.keys()
        and all(heads[h].window == k + 1 for h, k in c.COUNTS.items()),
        "hf415_input",
    )
    n = pcm.size // F + prefix
    require(n == 8 or n >= 16, "hf415_length")
    if n == 8:
        return {key: "" for key in c.COUNTS}
    wave = np.pad(pcm, (prefix * F, 0))
    wave.flags.writeable = False
    require(
        wave.dtype == np.dtype("<f4")
        and wave.size == n * F
        and wave[prefix * F :].tobytes() == pcm.tobytes()
        and wave[: prefix * F].tobytes() == bytes(prefix * F * 4),
        "hf415_input",
    )
    baseline = t.native(wave)
    lane = copy(stream)
    lane.mel = t.MelInput(stream.mel, baseline, baseline)
    scores = t.q.qf.scan(wave, lane, heads)
    require(
        lane.mel.start == wave.size and scores.keys() == c.COUNTS.keys(), "hf415_front"
    )
    result = {}
    for head, k in c.COUNTS.items():
        v = scores[head]
        require(
            len(v) == n
            and v[:k] == [None] * k
            and heads[head].window == k + 1
            and all(
                type(x) is float and 0 <= x <= 1 and float(np.float32(x)) == x
                for x in v[k:]
            ),
            "hf415_probability",
        )
        result[head] = np.asarray(v[k:], dtype="<f4").tobytes().hex()
    return result


def apply(cell, prefix, spans, records, prior, counts):
    require(
        type(records) is list
        and len(records) == len(spans) == len(prior)
        and str(prefix) not in cell
        and all(0 <= a < b <= len(cell["reset"]["vad"]) for a, b in spans),
        "hf415_sessions",
    )
    traces = {h: cell["reset"][h].copy() for h in c.COUNTS}
    for (start, stop), rec, ref in zip(spans, records, prior, strict=True):
        require(type(rec) is dict and rec.keys() == c.COUNTS.keys(), "hf415_head")
        for h, k in c.COUNTS.items():
            data = c._unpack(rec[h], max(0, prefix + stop - start - k))
            if not prefix:
                require(rec[h] == ref[h], "hf415_cold")
            else:
                require(prefix >= k, "hf415_prefix")
                only = data[: prefix - k]
                counts[h]["scored"] += len(only)
                counts[h]["crossed"] += sum(x >= t.GATES[h] for x in only)
                traces[h][start:stop] = data[prefix - k :]
    if prefix:
        cell[str(prefix)] = traces


def traverse(cases, base, rows, reverse, *, workers=None, saved=None):
    require(
        type(reverse) is bool
        and ((saved is None) != (workers is None))
        and len(cases) == len(base) == len(rows)
        and (saved is None or type(saved) is list and len(saved) == len(cases)),
        "hf415_mode",
    )
    cells = deepcopy(base)
    normalized = []
    counts = {a: {h: dict(scored=0, crossed=0) for h in c.COUNTS} for a in ARMS[1:]}
    order = list(enumerate(cases.values()))
    if reverse:
        order.reverse()
    for sequence, (index, pcm) in enumerate(order):
        cell, row = cells[index], rows[index]
        digest = sha(pcm)
        n = pcm.size // F
        require(
            digest == row["pcm"]
            and n == len(cell["keep"]["vad"])
            and not pcm.flags.writeable,
            "hf415_source",
        )
        spans = c.segments(cell["voice"], n, True)[1:]
        record = dict(index=index, pcm=digest)
        old = None if saved is None else saved[sequence]
        for arm in ARMS[::-1] if reverse else ARMS:
            if saved is None:
                record[arm] = [
                    observe(pcm[a * F : b * F], int(arm), workers) for a, b in spans
                ]
            else:
                require(type(old) is dict and arm in old, "hf415_saved")
                record[arm] = old[arm]
            apply(cell, int(arm), spans, record[arm], row["reset"][1:], counts.get(arm))
        require(
            sha(pcm) == digest and (saved is None or encode(old) == encode(record)),
            "hf415_replay",
        )
        normalized.append(record)
    return cells, normalized, counts
