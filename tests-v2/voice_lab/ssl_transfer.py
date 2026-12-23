"""KS825. Reconcile two cold synthetic transfers from KS824.

Use externally pinned bytes for the two fit receipts and both recordings.
Recheck the corpus, exposures, fold identities, PCM, VAD and clocks. Compare
the numeric and feature digests across processes. Agreement of the sealed
receipts does not reproduce the fitted weights or predictions from PCM,
or authenticate a historical measurement of resource use.
"""

import math
from pathlib import Path
import re
from types import MappingProxyType

import experiment as exp
from experiment import Invalid, require
from hybrid_run import encode, sha
import ssl_acquire as acq
import ssl_guard
import ssl_timing
import ssl_traces
import template_prefix_run as banks

_DIRECTIONS = ("forward", "inverse")
_FLAGS = MappingProxyType(
    dict(
        synthetic_only=True,
        physical_actions_measured=False,
        production_authorized_by_report=False,
        independent_validation=False,
    )
)
_FIT_KEYS = {
    "schema",
    *_FLAGS,
    "source",
    "tones",
    "exposures",
    "fitted",
    "feature_order",
}
_RUN_KEYS = {
    "schema",
    *_FLAGS,
    "arm",
    "reverse",
    "fit",
    "order",
    "trace",
    "resources",
}


def _hash(value):
    return type(value) is str and re.fullmatch("[0-9a-f]{64}", value) is not None


def _header(data, keys):
    require(
        type(data) is dict
        and data.keys() == keys
        and data["schema"] == acq.SCHEMA
        and all(data[k] is v for k, v in _FLAGS.items()),
        "ks825_header",
    )


def _corpus(root):
    training, exposures = banks._learn(root)
    roles, _, folds, fold_pin = acq.ssl_probe._partition(training)
    reference = acq.ssl_probe.reference
    seen = set()
    for _, raw, _ in training:
        pins = reference.dec.pairs._hashes(raw)
        require(pins <= exposures and seen.isdisjoint(pins), "ks825_exposures")
        seen.update(pins)
    # _learn authenticates all 3,240 rows. Each of the 324 held rows
    # contributes one distinct pin, or two if a frame pad changes the PCM.
    require(
        2916 <= len(seen) <= 2 * 2916 and 324 <= len(exposures) - len(seen) <= 2 * 324,
        "ks825_count",
    )
    return (
        exposures,
        folds,
        fold_pin,
        {r: int((roles == r).sum()) for r in reference._ROLES},
    )


def _fit(data, source, corpus):
    _header(data, _FIT_KEYS)
    exposures, folds, fold_pin, sizes = corpus
    tones = data["tones"]
    require(
        encode(data["source"]) == encode(source)
        and data["exposures"] == sha(encode(sorted(exposures)))
        and _hash(data["feature_order"])
        and type(tones) is list
        and len(tones) == 2
        and all(map(_hash, tones))
        and tones[0] != tones[1],
        "ks825_fit",
    )
    f = data["fitted"]
    require(
        type(f) is dict
        and f.keys()
        == {
            "n",
            "width",
            "positives",
            "controls",
            "cut",
            "loose",
            "folds",
            "by_role",
            "partitions_sha256",
            "oof_sha256",
            "model_sha256",
        }
        and all(
            type(f[k]) is int and f[k] == v
            for k, v in dict(
                n=2916, width=source["model"]["width"], positives=1944, controls=972
            ).items()
        )
        and all(type(f[k]) is float and math.isfinite(f[k]) for k in ("cut", "loose"))
        and 0.0 <= f["loose"] <= f["cut"]
        and _hash(f["model_sha256"])
        and _hash(f["oof_sha256"])
        and f["partitions_sha256"] == fold_pin
        and type(f["folds"]) is list
        and len(f["folds"]) == len(folds) == 9,
        "ks825_probe",
    )
    for actual, expected in zip(f["folds"], folds, strict=True):
        require(
            type(actual) is dict
            and _hash(actual.get("model_sha256"))
            and encode(actual)
            == encode(dict(**expected, model_sha256=actual["model_sha256"])),
            "ks825_folds",
        )
    by = f["by_role"]
    reference = acq.ssl_probe.reference
    # _partition proves the full voice x group x profile grid for each role.
    require(
        type(by) is dict
        and by.keys() == sizes.keys() == set(reference._ROLES)
        and all(type(n) is int and n == 324 for n in sizes.values()),
        "ks825_roles",
    )
    for role, n in sizes.items():
        row = by[role]
        require(
            type(row) is dict
            and row.keys() == {"n", "strict", "loose"}
            and all(type(v) is int for v in row.values())
            and 0 <= row["strict"] <= row["loose"] <= row["n"] == n,
            "ks825_oof",
        )
    controls = [by[r] for r in reference._NEGATIVE]
    require(
        sum(r["n"] for r in controls) == f["controls"]
        and sum(by[r]["n"] for r in by if r not in reference._NEGATIVE)
        == f["positives"]
        and not any(r["strict"] for r in controls)
        and sum(r["loose"] for r in controls) <= 9
        and (
            f["loose"] != f["cut"]
            or all(r["strict"] == r["loose"] for r in by.values())
        ),
        "ks825_calibration",
    )


def _paths(root, campaign, pins):
    require(
        type(campaign) is str
        and re.fullmatch("[a-z][a-z0-9]{1,48}", campaign)
        and type(pins) is dict
        and pins.keys() == set(_DIRECTIONS)
        and all(
            type(x) is dict
            and x.keys() == {"fit", "json"}
            and all(map(_hash, x.values()))
            for x in pins.values()
        ),
        "ks825_pins",
    )
    paths = {}
    for direction, values in pins.items():
        for ext, pin in values.items():
            paths[root / f"{campaign}-{direction}.{ext}"] = pin
    return paths


def _read(root, campaign, pins, arm):
    paths = _paths(root, campaign, pins)
    docs = {p.name: banks.grid.sc2.artifact(p, pin) for p, pin in paths.items()}
    runs = {}
    receipt = None
    for rev, d in enumerate(_DIRECTIONS):
        fit = docs[f"{campaign}-{d}.fit"]
        r = docs[f"{campaign}-{d}.json"]
        _header(r, _RUN_KEYS)
        require(
            r["arm"] == arm
            and r["reverse"] is bool(rev)
            and r["fit"] == pins[d]["fit"] == sha(encode(fit)),
            "ks825_identity",
        )
        if rev:
            require(
                encode(fit) == encode(receipt)
                and encode(r["trace"]) == encode(runs["forward"]["trace"]),
                "ks825_repeat",
            )
        receipt = fit
        runs[d] = r
    return receipt, runs


def _score(cases, trace, threshold, guard):
    reports, coverage = {}, {}
    for name in acq.BANKS:
        bank = cases[name]
        rows = trace[name]
        first = {}
        for key, r in rows.items():
            alert = (
                r["tick"] if r["score"] is not None and r["score"] > threshold else None
            )
            first[key] = banks.grid._first(r["p12"], alert)
        reports[name] = (
            banks.ba._summarize(bank, first, {k: r["pcm"] for k, r in rows.items()})
            if name == "ba1"
            else banks.grid._report(name, bank, first)
        )
        coverage[name] = banks._boundaries(name, bank, first, rows)
    pressure = ssl_guard.report(guard, trace["ba1"], threshold)
    return dict(
        threshold=threshold,
        reports=reports,
        coverage=coverage,
        guard=pressure,
        veto=banks.policy.blockers(reports) + [f"gp_{x}" for x in pressure["veto"]],
    )


def compare(root: Path, arm: str, campaign: str, pins: dict):
    """Require two pairs of externally pinned .fit / .json files under root.

    The keys of pins are forward and inverse, each mapping fit and json to
    the SHA-256 of <campaign>-<direction>.<extension>. Reports use the
    historical field segmental for the frozen probe alone. Only the strict
    threshold can contribute to the result. Neither outcome is a promotion.
    """
    require(
        isinstance(root, Path)
        and root.is_absolute()
        and exp.outside(root) == root
        and type(arm) is str
        and arm in acq.ARMS,
        "ks825_inputs",
    )
    try:
        fit, runs = _read(root, campaign, pins, arm)
    except (OSError, ValueError, RecursionError):
        raise Invalid("ks825_file") from None
    source = acq._source(arm)
    model = acq.net.inventory(root, arm)
    corpus = _corpus(root)
    _fit(fit, source, corpus)
    targets = acq._targets(root, corpus[0])
    guard = ssl_guard.prepare(root)
    times = {}
    panels = {}
    for d, r in runs.items():
        cases = ssl_traces.validate(root, targets, r["trace"], r["order"], r["reverse"])
        times[d] = ssl_timing.report(r["resources"], r["trace"])
        panels[d] = {
            tag: _score(cases, r["trace"], fit["fitted"][k], guard)
            for tag, k in (("strict", "cut"), ("diagnostic", "loose"))
        }
    require(encode(panels["forward"]) == encode(panels["inverse"]), "ks825_panels")
    try:
        require(
            acq._source(arm) == source
            and model == acq.net.inventory(root, arm)
            and corpus == _corpus(root)
            and targets == acq._targets(root, corpus[0])
            and guard == ssl_guard.prepare(root)
            and all(
                exp.digest(p) == v for p, v in _paths(root, campaign, pins).items()
            ),
            "ks825_drift",
        )
    except OSError:
        raise Invalid("ks825_drift") from None
    veto = list(panels["forward"]["strict"]["veto"])
    for d, t in times.items():
        veto.extend(f"{d}_{item}" for item in t["veto"])
    return dict(
        schema="nexa-synthetic-ks825-v1",
        **_FLAGS,
        arm=arm,
        campaign=campaign,
        pins=pins,
        fit=fit,
        order={d: r["order"] for d, r in runs.items()},
        trace_sha256=sha(encode(runs["forward"]["trace"])),
        timings=times,
        **panels["forward"],
        veto=veto,
    )
