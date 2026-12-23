"""KS824. One sealed fit and a full synthetic transfer for a frozen encoder.

Write the fit before reading evaluation audio. Acquisition never includes
the waveform, hidden states, internal weights, transcripts or user data.
"""

from dataclasses import asdict
import os
from pathlib import Path
import resource
import time

import numpy as np

import experiment as exp
from experiment import require
from hybrid_run import encode, sha
import ssl_encoder as net
import ssl_probe
import ssl_window
import template_prefix_run as banks

SCHEMA = "nexa-synthetic-ks824-v1"
ARMS = ("mh", "dh", "wb")
BANKS = ("ba1", "hf2", "wn4")
FLAGS = dict(
    synthetic_only=True,
    physical_actions_measured=False,
    production_authorized_by_report=False,
    independent_validation=False,
)


def _durations(start, cpu):
    dt = time.perf_counter_ns() - start
    work = time.process_time_ns() - cpu
    require(dt > 0 and work >= 0, "ks824_time")
    return dt, work


def _features(vad, encoder, raw, *, training):
    start, cpu = time.perf_counter_ns(), time.process_time_ns()
    f, tick, pcm = ssl_window.window(vad, raw, training=training)
    x = None if tick is None else encoder.extract(pcm)
    return f, tick, x, _durations(start, cpu)


def _hash(x):
    return sha(x.astype("<f4", copy=False).tobytes())


def _training(training, vad, encoder, progress):
    require(len(training) == 2916, "ks824_train")
    x = np.empty((2916, 6, encoder.spec.width), dtype=np.float32)
    order = []
    times = []
    for i, (_, raw, _) in enumerate(training):
        f, tick, features, elapsed = _features(vad, encoder, raw, training=True)
        require(tick is not None and features is not None, "ks824_no_training_window")
        x[i] = features
        order.append((sha(raw), f, tick, _hash(features)))
        times.append(elapsed)
        if progress and (i + 1) % 250 == 0:
            progress("training", i + 1)
    x.setflags(write=False)
    probe, fitted = ssl_probe.fit(training, x)
    require(
        fitted["model_sha256"] == probe.digest() and 0 <= probe.loose <= probe.cut,
        "ks824_fit",
    )
    return probe, dict(fitted=fitted, feature_order=sha(encode(order))), times


def _targets(root, exposures):
    targets = banks._sealed(root)
    pins = [p for bank in targets.values() for p, _ in bank.values()]
    require(
        set(targets) == set(BANKS)
        and len(set(pins)) == len(pins) == 2100
        and not exposures.intersection(pins),
        "ks824_leakage",
    )
    return targets


def _one(raw, target, seen, vad, encoder, probe):
    p, p12 = target
    require(
        type(raw) is bytes
        and len(raw) % (2 * ssl_window.FRAME) == 0
        and p == sha(raw)
        and p not in seen
        and (p12 is None or type(p12) is int and 12 <= p12 <= len(raw) // 2560),
        "ks824_transfer",
    )
    start, cpu = time.perf_counter_ns(), time.process_time_ns()
    f, tick, features, _ = _features(vad, encoder, raw, training=False)
    score = probe.score(features) if tick is not None else None
    elapsed = _durations(start, cpu)
    require(score is None or type(score) is float and np.isfinite(score), "ks824_score")
    seen.add(p)
    return dict(
        pcm=p,
        p12=p12,
        vad=f,
        tick=tick,
        score=score,
        features=None if features is None else _hash(features),
    ), elapsed


def _write(path, body):
    data = encode(body)
    with path.open("xb") as stream:
        require(stream.write(data) == len(data), "ks824_short")
        stream.flush()
        os.fsync(stream.fileno())
    require(path.read_bytes() == data, "ks824_receipt")
    return sha(data)


def _source(arm):
    files = (
        "ssl_acquire.py",
        "ssl_encoder.py",
        "ssl_window.py",
        "ssl_probe.py",
        "template_prefix_run.py",
        "wake_address_front.py",
        "segmental_name.py",
        "wake_alignment_store.py",
        "SSL_PREFIX.md",
    )
    return dict(
        arm=arm,
        model=asdict(net.MODELS[arm]),
        files={k: exp.digest(exp.LAB / k) for k in files},
        corpus=banks._SPANS,
        p12=banks._BASE,
    )


def acquire(root: Path, arm: str, reverse: bool, receipt: Path, *, progress=None):
    """Use a fresh CPU process per invocation, with a new fit receipt under root."""
    require(
        type(arm) is str
        and arm in ARMS
        and type(reverse) is bool
        and isinstance(root, Path)
        and root.is_absolute()
        and exp.outside(root) == root
        and isinstance(receipt, Path)
        and receipt.parent == root
        and receipt.suffix == ".fit"
        and not os.path.lexists(receipt),
        "ks824_inputs",
    )
    source = _source(arm)
    encoder = net.Encoder(root, arm)
    vad = ssl_window.front.engine(root)
    training, exposures = banks._learn(root)
    exposure = sha(encode(sorted(exposures)))
    start, cpu = time.perf_counter_ns(), time.process_time_ns()
    probe, learned, fit_rows = _training(training, vad, encoder, progress)
    fit_time = _durations(start, cpu)
    del training
    encoder.check()
    fit = dict(
        schema=SCHEMA,
        **FLAGS,
        source=source,
        tones=encoder.tones,
        exposures=exposure,
        **learned,
    )
    fit_pin = _write(receipt, fit)
    if progress:
        progress("fit", fit_pin)
    targets = _targets(root, exposures)
    seen = set()
    trace, order, timing = {}, {}, {}
    for name in BANKS[::-1] if reverse else BANKS:
        cases, audio = banks._waves(root, name, reverse)
        require(
            cases.keys() == audio.keys() == targets[name].keys()
            and list(audio) == banks._order(cases, reverse),
            "ks824_cases",
        )
        rows, costs = {}, {}
        for key, raw in audio.items():
            rows[key], costs[key] = _one(
                raw, targets[name][key], seen, vad, encoder, probe
            )
            if progress and len(rows) % 200 == 0:
                progress(name, len(rows))
        trace[name] = rows
        timing[name] = costs
        order[name] = sha(encode(list(rows)))
        del audio
    encoder.check()
    require(
        len(seen) == 2100
        and source == _source(arm)
        and sha(encode(sorted(banks._learn(root)[1]))) == exposure
        and _targets(root, exposures) == targets
        and probe.digest() == fit["fitted"]["model_sha256"]
        and exp.digest(receipt) == fit_pin == sha(encode(fit)),
        "ks824_drift",
    )
    return dict(
        schema=SCHEMA,
        **FLAGS,
        arm=arm,
        reverse=reverse,
        fit=fit_pin,
        order=order,
        trace=trace,
        resources=dict(
            evaluation=timing,
            fitting=fit_time,
            training=fit_rows,
            load_ns=encoder.load_ns,
            prepare_ns=encoder.prepare_ns,
            rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        ),
    )
