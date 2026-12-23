"""KS849. Read back two synthetic temporal trials and pair them with KS824.

The unit is one waveform. Reversing the traversal checks reproducibility
and never doubles the sample count. Only the primary cut can pass a gate.
"""

from pathlib import Path

import experiment as exp
from experiment import Invalid, require
from hybrid_run import encode, sha
import ssl_temporal_cuts as cuts
import ssl_temporal_deltas as deltas
import ssl_temporal_phases as phases
import ssl_temporal_run as run
import ssl_temporal_seals as seals
import ssl_transfer as transfer

_REPORT = "e9061cd9a9f5edc1bd06bf9e7c2f9c0372ac5d43994da3f5f8d5714b09cbf133"


def _previous(root, reference):
    pins = {k: dict(fit=run._FIT, json=v) for k, v in run._RUN.items()}
    report = run.banks.grid.sc2.artifact(root / "rc832mh1.json", _REPORT)
    fit, observations = transfer._read(root, run._BASE, pins, "mh")
    require(
        report["pins"] == pins
        and report["campaign"] == run._BASE
        and encode(fit) == encode(reference) == encode(report["fit"])
        and report["trace_sha256"] == sha(encode(observations["forward"]["trace"])),
        "ks849_reference",
    )
    return report, observations


def _crosscheck(old, new, pairs):
    # An extra F02 slice is permitted, but the original masks are obligatory.
    require(old.keys() == new.keys() == pairs.keys(), "ks849_banks")
    for bank, groups in old.items():
        require(groups.keys() == new[bank].keys() <= pairs[bank].keys(), "ks849_groups")
        for group, a in groups.items():
            b, p = new[bank][group], pairs[bank][group]
            require(
                a["n"]
                == b["n"]
                == p["n"]
                == sum(p[k] for k in ("both", "lost", "gained", "neither"))
                and a["reference"] == b["reference"]
                and a["union"] == p["both"] + p["lost"]
                and b["union"] == p["both"] + p["gained"],
                "ks849_counts",
            )


def _panel(root, prior, obs, fit, old, targets, guard):
    cases = transfer.ssl_traces.validate(
        root, targets, obs["trace"], obs["order"], obs["reverse"]
    )
    require(prior["order"] == obs["order"], "ks849_order")
    base_cut = old["threshold"]
    reference = transfer._score(cases, prior["trace"], base_cut, guard)
    require(encode(reference) == encode(old), "ks849_previous")
    results = {
        label: transfer._score(cases, obs["trace"], fit["fitted"][k], guard)
        for label, k in (("strict", "cut"), ("diagnostic", "loose"))
    }
    primary = results["strict"]
    pairs = deltas.compare(
        cases, prior["trace"], obs["trace"], base_cut, primary["threshold"]
    )
    _crosscheck(reference["coverage"], primary["coverage"], pairs)
    return dict(**results, paired=pairs)


def _compare(root, campaign, pins):
    source = run._source()
    model = run.acq.net.inventory(root, "mh")
    corpus = transfer._corpus(root)
    ref = run._reference(root, corpus)
    fit, runs = seals.read(root, campaign, pins, source, corpus, ref)
    labels = phases.verify(root, fit)
    meets = cuts.passes(fit["fitted"])
    old, previous = _previous(root, ref)
    guard = transfer.ssl_guard.prepare(root)
    targets = run.acq._targets(root, corpus[0])
    times, panels = {}, {}
    for d, obs in runs.items():
        times[d] = transfer.ssl_timing.report(obs["resources"], obs["trace"])
        panels[d] = _panel(root, previous[d], obs, fit, old["strict"], targets, guard)
    require(encode(panels["forward"]) == encode(panels["inverse"]), "ks849_repeat")
    paths = transfer._paths(root, campaign, pins)
    paths.update(transfer._paths(root, run._BASE, old["pins"]))
    paths[root / "rc832mh1.json"] = _REPORT
    require(
        source == run._source()
        and model == run.acq.net.inventory(root, "mh")
        and corpus == transfer._corpus(root)
        and guard == transfer.ssl_guard.prepare(root)
        and targets == run.acq._targets(root, corpus[0])
        and all(
            p.resolve() == p and p.stat().st_nlink == 1 and exp.digest(p) == pin
            for p, pin in paths.items()
        ),
        "ks849_drift",
    )
    veto = [] if meets else ["internal_coverage"]
    veto.extend(panels["forward"]["strict"]["veto"])
    for d, row in times.items():
        veto.extend(f"{d}_{k}" for k in row["veto"])
    return dict(
        schema="nexa-synthetic-ks849-v1",
        **transfer._FLAGS,
        arm="mh",
        campaign=campaign,
        pins=pins,
        fit=fit,
        baseline=_REPORT,
        training=labels,
        internal_pass=meets,
        order={d: obs["order"] for d, obs in runs.items()},
        trace_sha256=sha(encode(runs["forward"]["trace"])),
        timings=times,
        **panels["forward"],
        veto=veto,
    )


def compare(root: Path, campaign: str, pins: dict):
    """Verify clocks, labels and replay parity even on a negative result."""
    require(
        isinstance(root, Path)
        and root.is_absolute()
        and exp.outside(root) == root
        and campaign != run._BASE,
        "ks849_inputs",
    )
    try:
        return _compare(root, campaign, pins)
    except (OSError, ValueError, RecursionError):
        raise Invalid("ks849_file") from None
