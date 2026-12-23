"""HX875. Replay an unchanged temporal name detector on BA15.

This harness only handles digests and synthetic waveforms inside the lab.
The fit is recomputed and authenticated before the evaluation files open.
"""

from pathlib import Path
import re
import resource
import time

import experiment as exp
from experiment import Invalid, require
from hybrid_run import encode, sha
import ssl_temporal_run as ks
import ssl_timing as timing
import ssl_traces
import temporal_addressed_inputs as inputs
import temporal_addressed_score as score


PLAN = "0c167f3bb5742b7205f561052150f17fbeb64c557259549e8e7bbe8dd2b4fbb4"
FIT = "182ed8bf0e157e5f4d770db0490525fe2e057a77c8260bb3a824f7c44d890d01"
PRIOR = "6676a4a5be4c6ea4bb41331ecfe006fa1649c6d572a6b9c49f5ba38bb07be2a8"
SCHEMA = "nexa-synthetic-hx875-v1"
N = 1152
_FIELDS = {"pcm", "vad", "tick", "features", "score"}


def _source():
    files = {}
    for name in (
        "TEMPORAL_ADDRESSED.md",
        "temporal_addressed_run.py",
        "temporal_addressed_inputs.py",
        "temporal_addressed_score.py",
        "addressed_bank.py",
        "addressed_inputs.py",
        "addressed_run.py",
        "rearm_proof_inputs.py",
        "rebind_reads.py",
        "addressed_effects.py",
        "ssl_traces.py",
        "ssl_timing.py",
    ):
        file = exp.LAB / name
        require(file.resolve() == file, "hx875_source")
        files[name] = exp.digest(file)
    require(files["TEMPORAL_ADDRESSED.md"] == PLAN, "hx875_plan")
    return files


def _check(root, reverse):
    require(
        isinstance(root, Path)
        and root.is_absolute()
        and exp.outside(root) == root
        and root.is_dir()
        and type(reverse) is bool,
        "hx875_root",
    )


def _prior(root):
    read = ks.banks.grid.sc2.artifact
    frozen = read(root / "rc840mh1-forward.fit", FIT)
    other = read(root / "rc840mh1-inverse.fit", FIT)
    prior = read(root / "rc849mh1.json", PRIOR)
    require(
        encode(other) == encode(frozen) == encode(prior["fit"])
        and sha(encode(frozen)) == FIT
        and prior["veto"]
        and encode(frozen["source"]) == encode(ks._source()),
        "hx875_prior",
    )
    return frozen, prior["veto"]


def _fit(root, progress):
    frozen, _ = _prior(root)
    source = ks._source()
    corpus = ks.transfer._corpus(root)
    ref = ks._reference(root, corpus)
    encoder = ks.acq.net.Encoder(root, "mh")
    vad = ks.acq.ssl_window.front.engine(root)
    training, exposures = ks.banks._learn(root)
    require(encoder.tones == ref["tones"] and exposures == corpus[0], "hx875_reference")
    start, cpu = time.perf_counter_ns(), time.process_time_ns()
    probe, learned, _ = ks._training(training, vad, encoder, ref, progress)
    elapsed = ks.acq._durations(start, cpu)
    rebuilt = dict(
        schema=ks.SCHEMA,
        **ks.acq.FLAGS,
        source=source,
        tones=encoder.tones,
        exposures=ref["exposures"],
        feature_order=ref["feature_order"],
        **learned,
    )
    encoder.check()
    require(
        encode(rebuilt) == encode(frozen)
        and probe.digest() == frozen["fitted"]["model_sha256"]
        and source == ks._source(),
        "hx875_rebuilt",
    )
    if progress:
        progress("fit", FIT)
    return encoder, vad, probe, exposures, frozen, elapsed


def _record(raw, pin, vad, encoder, probe):
    require(type(raw) is bytes and sha(raw) == pin, "hx875_pcm")
    first, tick, values, margin, cost, _ = ks._measure(vad, encoder, raw, probe=probe)
    return dict(
        pcm=pin,
        vad=first,
        tick=tick,
        score=margin,
        features=None if values is None else ks.acq._hash(values),
    ), cost


def _timing(metrics, trace, facts):
    require(
        type(metrics) is dict
        and metrics.keys()
        == {"fitting", "load_ns", "prepare_ns", "rss_kib", "evaluation"}
        and all(
            type(metrics[k]) is int and metrics[k] > 0
            for k in ("load_ns", "prepare_ns", "rss_kib")
        ),
        "hx875_resources",
    )
    timing._elapsed(metrics["fitting"])
    rows = {k: dict(t, p12=facts[k]["p12"]) for k, t in trace.items()}
    bank = timing._bank(metrics["evaluation"], rows, N)
    veto = [
        part + "_p95"
        for part in ("all", "complete")
        if not bank[part]["n"] or bank[part]["wall_ns"]["p95"] > 80_000_000
    ]
    return dict(
        **{k: metrics[k] for k in ("fitting", "load_ns", "prepare_ns", "rss_kib")},
        evaluation=bank,
        veto=veto,
    )


def _validate(trace, facts, waves, vad):
    require(
        type(trace) is type(facts) is type(waves) is dict
        and len(trace) == N
        and trace.keys() == facts.keys() == waves.keys(),
        "hx875_inventory",
    )
    seen = set()
    for k, row in trace.items():
        require(type(row) is dict and row.keys() == _FIELDS, "hx875_row")
        p12 = facts[k]["p12"]
        ssl_traces._check_wave(
            vad, waves[k], (facts[k]["pcm"], p12), dict(row, p12=p12), seen
        )
    require(len(seen) == N, "hx875_population")


def _basis(cases, facts):
    return sha(encode([[k, facts[k]] for k in cases]))


def acquire(root: Path, reverse: bool, *, progress=None):
    _check(root, reverse)
    source = _source()
    encoder, vad, probe, exposures, fit, elapsed = _fit(root, progress)
    cases, waves, facts = inputs.load(root, exposures)
    basis = _basis(cases, facts)
    order = ks.banks._order(cases, reverse)
    trace, resources = {}, {}
    for i, key in enumerate(order, 1):
        trace[key], resources[key] = _record(
            waves[key], facts[key]["pcm"], vad, encoder, probe
        )
        if progress and i % 192 == 0:
            progress("ba15", i)
    require(list(trace) == order, "hx875_order")
    _validate(trace, facts, waves, vad)
    encoder.check()
    require(
        probe.digest() == fit["fitted"]["model_sha256"]
        and source == _source()
        and encode(fit["source"]) == encode(ks._source())
        and _basis(cases, facts) == basis,
        "hx875_drift",
    )
    return dict(
        schema=SCHEMA,
        **ks.acq.FLAGS,
        source=source,
        fit=FIT,
        basis=basis,
        order=sha(encode(list(trace))),
        reverse=reverse,
        trace=trace,
        resources=dict(
            fitting=elapsed,
            load_ns=encoder.load_ns,
            prepare_ns=encoder.prepare_ns,
            rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            evaluation=resources,
        ),
    )


def _paths(root, campaign, pins):
    require(
        type(campaign) is str
        and re.fullmatch("[a-z][a-z0-9]{1,48}", campaign)
        and type(pins) is dict
        and pins.keys() == {"forward", "inverse"}
        and all(ks.transfer._hash(pin) for pin in pins.values())
        and len(set(pins.values())) == 2,
        "hx875_pins",
    )
    return {d: root / f"{campaign}-{d}.json" for d in ("forward", "inverse")}


def _run(row, source, basis, order, reverse):
    header = dict(
        schema=SCHEMA,
        **ks.acq.FLAGS,
        source=source,
        fit=FIT,
        basis=basis,
        order=sha(encode(order)),
        reverse=reverse,
    )
    require(
        type(row) is dict
        and row.keys() == header.keys() | {"trace", "resources"}
        and encode({key: row[key] for key in header}) == encode(header),
        "hx875_header",
    )
    return row["trace"], row["resources"]


def _compare(root, campaign, pins):
    paths = _paths(root, campaign, pins)
    source = _source()
    model = ks.acq.net.inventory(root, "mh")
    fit, external = _prior(root)
    corpus = ks.transfer._corpus(root)
    exposures = corpus[0]
    require(sha(encode(sorted(exposures))) == fit["exposures"], "hx875_training")
    cases, waves, facts = inputs.load(root, exposures)
    basis = _basis(cases, facts)
    vad = ks.acq.ssl_window.front.engine(root)
    times, orders = {}, {}
    first = None
    for d, path in paths.items():
        row = ks.banks.grid.sc2.artifact(path, pins[d])
        reverse = d == "inverse"
        trace, resources = _run(
            row, source, basis, ks.banks._order(cases, reverse), reverse
        )
        orders[d] = row["order"]
        if first is None:
            _validate(trace, facts, waves, vad)
            first = trace
        else:
            require(
                encode(trace) == encode(first) and row["order"] != orders["forward"],
                "hx875_repeat",
            )
        times[d] = _timing(resources, trace, facts)
    cut = fit["fitted"]["cut"]
    result = score.report(cases, facts, first, cut)
    require(
        source == _source()
        and model == ks.acq.net.inventory(root, "mh")
        and corpus == ks.transfer._corpus(root)
        and (fit, external) == _prior(root)
        and (cases, waves, facts) == inputs.load(root, exposures)
        and basis == _basis(cases, facts)
        and all(
            p.resolve() == p and p.stat().st_nlink == 1 and exp.digest(p) == pins[d]
            for d, p in paths.items()
        ),
        "hx875_drift",
    )
    return dict(
        schema="nexa-synthetic-hx875-report-v1",
        **ks.acq.FLAGS,
        campaign=campaign,
        source=source,
        pins=pins,
        basis=basis,
        order=orders,
        trace_sha256=sha(encode(first)),
        fit=FIT,
        cut=cut,
        prior=PRIOR,
        external_veto=dict(ks840=external, hx856=["pilot_added_prohibition"]),
        timings=times,
        timing_veto=[f"{d}_{k}" for d, t in times.items() for k in t["veto"]],
        **result,
    )


def compare(root: Path, campaign: str, pins: dict):
    """Recheck BA15, the frozen fit, Silero and agreement of two pinned runs.

    Positions refer to consumed frames. Timings come from the sealed processes
    and are not reconstructed from audio. Earlier vetoes stand independently.
    """
    _check(root, False)
    try:
        return _compare(root, campaign, pins)
    except (OSError, KeyError, ValueError, TypeError, OverflowError, RecursionError):
        raise Invalid("hx875_file") from None
