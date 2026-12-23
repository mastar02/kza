"""KS840. Replay the sealed KS824 windows through a temporal head, CPU only.

No temporal vector, label sequence, phrase, waveform or trained weight is
written. A digest of every full window and of its six means is retained.
The older observation is compared outside the timed region, never passed
to the scorer. The fit is committed before opening the transfer files.
"""

import os
from pathlib import Path
import resource
import time

import numpy as np

import experiment as exp
from experiment import require
from hybrid_run import encode, sha
import ssl_acquire as acq
import ssl_temporal_model as model
import ssl_transfer as transfer
import template_prefix_run as banks

SCHEMA = "nexa-synthetic-ks840-v1"
_PLAN = "8d070d007e68adc866a1bc02f78e8b7b0089c22232570a34f9d4488dd325c12d"
_BASE = "rc824mh1"
_FIT = "4ab9a406da878e1d3fc48fba183f92acd99ed75a31d53dfaa5d7219fcf64256c"
_RUN = {
    "forward": "d0d88fceaabf3a829ec6ad430575b045b9da6f5ae38991e22af17a6926620f8a",
    "inverse": "692825a13c5b623b01e8e53c82b386d5689ab08d21e045617601a2596b788f79",
}


def _source():
    source = acq._source("mh")
    names = (
        "SSL_TEMPORAL.md",
        "ssl_temporal_run.py",
        "ssl_temporal_model.py",
        "ssl_temporal_inputs.py",
        "ssl_temporal_cuts.py",
        "ssl_temporal_targets.py",
        "whisper_contrast_text.py",
        "wake_sequence_decode.py",
        "ssl_transfer.py",
    )
    files = {k: exp.digest(exp.LAB / k) for k in names}
    require(files["SSL_TEMPORAL.md"] == _PLAN, "ks840_protocol")
    return dict(**source, temporal=files, reference=dict(fit=_FIT, runs=dict(_RUN)))


def _reference(root, corpus):
    old = banks.grid.sc2.artifact(root / f"{_BASE}-forward.fit", _FIT)
    transfer._fit(old, acq._source("mh"), corpus)
    return old


def _measure(vad, encoder, raw, *, probe=None):
    start, cpu = time.perf_counter_ns(), time.process_time_ns()
    f, tick, pcm = acq.ssl_window.window(vad, raw, training=probe is None)
    values = encoder._forward(pcm, full=False) if tick is not None else None
    score = None if values is None or probe is None else probe.score(values[0])
    cost = acq._durations(start, cpu)
    # Reductions and audits are not part of live inference.
    pooled = None if values is None else acq._hash(acq.net._pool(values, 768))
    return f, tick, values, score, cost, pooled


def _training(training, vad, encoder, ref, progress):
    require(len(training) == 2916, "ks840_training")
    x = np.empty((2916, 63, 768), dtype=np.float32)
    order, firsts, times, pins = [], [], [], []
    for i, (_, raw, _) in enumerate(training):
        f, tick, values, _, cost, pooled = _measure(vad, encoder, raw)
        require(tick is not None and values is not None, "ks840_missing")
        x[i] = values[0]
        order.append((sha(raw), f, tick, pooled))
        firsts.append(f)
        times.append(cost)
        pins.append(acq._hash(x[i]))
        if progress and (i + 1) % 250 == 0:
            progress("training", i + 1)
    require(sha(encode(order)) == ref["feature_order"], "ks840_features")
    x.setflags(write=False)
    probe, fitted, labels = model.fit(training, x, firsts, progress)
    require(
        not x.flags.writeable
        and pins == [acq._hash(row) for row in x]
        and probe.digest() == fitted["model_sha256"],
        "ks840_training_drift",
    )
    return probe, dict(fitted=fitted, labels=labels, steps=sha(encode(pins))), times


def _one(raw, target, seen, vad, encoder, probe, reference):
    p, p12 = target
    require(
        type(raw) is bytes
        and sha(raw) == p
        and p not in seen
        and (p12 is None or type(p12) is int and 12 <= p12 <= len(raw) // 2560),
        "ks840_wave",
    )
    f, tick, values, score, cost, pooled = _measure(vad, encoder, raw, probe=probe)
    row = dict(pcm=p, p12=p12, vad=f, tick=tick, features=pooled, score=score)
    require(
        encode(dict(row, score=reference["score"])) == encode(reference)
        and (
            (score is None and tick is None)
            or (tick is not None and type(score) is float and np.isfinite(score))
        ),
        "ks840_window",
    )
    seen.add(p)
    row["features"] = None if values is None else acq._hash(values)
    return row, cost


def _transfer(root, targets, reverse, vad, encoder, probe, progress):
    d = "inverse" if reverse else "forward"
    previous = banks.grid.sc2.artifact(root / f"{_BASE}-{d}.json", _RUN[d])
    seen = set()
    trace, order, timing = {}, {}, {}
    for bank in acq.BANKS[::-1] if reverse else acq.BANKS:
        cases, audio = banks._waves(root, bank, reverse)
        reference = previous["trace"][bank]
        require(
            cases.keys() == audio.keys() == targets[bank].keys() == reference.keys()
            and list(audio) == banks._order(cases, reverse),
            "ks840_bank",
        )
        rows, costs = {}, {}
        for key, raw in audio.items():
            rows[key], costs[key] = _one(
                raw, targets[bank][key], seen, vad, encoder, probe, reference[key]
            )
            if progress and len(rows) % 200 == 0:
                progress(bank, len(rows))
        trace[bank] = rows
        timing[bank] = costs
        order[bank] = sha(encode(list(rows)))
        del audio
    require(len(seen) == 2100 and order == previous["order"], "ks840_order")
    return trace, order, timing


def acquire(root: Path, reverse: bool, receipt: Path, *, progress=None):
    require(
        type(reverse) is bool
        and isinstance(root, Path)
        and root.is_absolute()
        and exp.outside(root) == root
        and isinstance(receipt, Path)
        and receipt.parent == root
        and receipt.suffix == ".fit"
        and not os.path.lexists(receipt),
        "ks840_inputs",
    )
    source = _source()
    corpus = transfer._corpus(root)
    ref = _reference(root, corpus)
    encoder = acq.net.Encoder(root, "mh")
    vad = acq.ssl_window.front.engine(root)
    training, exposures = banks._learn(root)
    require(encoder.tones == ref["tones"] and exposures == corpus[0], "ks840_source")
    start, cpu = time.perf_counter_ns(), time.process_time_ns()
    probe, learned, times = _training(training, vad, encoder, ref, progress)
    fit_time = acq._durations(start, cpu)
    del training
    encoder.check()
    fit = dict(
        schema=SCHEMA,
        **acq.FLAGS,
        source=source,
        tones=encoder.tones,
        exposures=ref["exposures"],
        feature_order=ref["feature_order"],
        **learned,
    )
    fit_pin = acq._write(receipt, fit)
    if progress:
        progress("fit", fit_pin)
    targets = acq._targets(root, exposures)
    trace, order, timing = _transfer(
        root, targets, reverse, vad, encoder, probe, progress
    )
    encoder.check()
    require(
        source == _source()
        and corpus == transfer._corpus(root)
        and ref == _reference(root, corpus)
        and targets == acq._targets(root, exposures)
        and probe.digest() == fit["fitted"]["model_sha256"]
        and exp.digest(receipt) == fit_pin == sha(encode(fit)),
        "ks840_drift",
    )
    return dict(
        schema=SCHEMA,
        **acq.FLAGS,
        arm="mh",
        reverse=reverse,
        fit=fit_pin,
        order=order,
        trace=trace,
        resources=dict(
            evaluation=timing,
            fitting=fit_time,
            training=times,
            load_ns=encoder.load_ns,
            prepare_ns=encoder.prepare_ns,
            rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        ),
    )
