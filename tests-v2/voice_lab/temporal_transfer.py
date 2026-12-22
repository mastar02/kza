"""WK233. Two independently fitted traversals of five sealed, synthetic corpora."""

from pathlib import Path
import os
import re
import sys
import time

import numpy as np

import adapt_eval as sc2
import adapt_grid
import experiment as exp
from experiment import require
from hybrid_run import encode, sha
import measure
import profile_stage as stage
import temporal_held
import temporal_name

SIZES = dict(tune=348, guard=576, holdout=280, hf2=512, wn4=384)
PLANS = {
    "TEMPORAL_TRANSFER.md": "81fa78730808cdc67bb7a940ce5269194975887e479afb701992bbc95db8b85a",
    "TEMPORAL_NAME.md": "b733cc00a6d80eea158c1292a771fdbf0bfa51d98cc357ed91b2a227e3a1c0d9",
    "temporal_name.py": "28a60b9f2fabe5935c20d3f2faf15599304b7a800f786e9360b56515eeabbe9b",
}
SC2_TRAIN = "e98997bf23715ae860845fc5c6c261b6fbb87009e318c376d5516bb6d115ae8c"
SC2_RESULTS = "d99b41855a6df6de1b2438fb54318536fc35ef9219313e539cafeed8878a615f"
ARMS = sc2.ARMS
FILES = ("training.json", "summary.json")
OUT = ("wk233-forward", "wk233-reverse")


def _scope(root):
    stage.private(root, folder=True)
    require(
        Path.cwd() == exp.ROOT
        and os.environ.get("CUDA_VISIBLE_DEVICES") == ""
        and all(
            os.environ.get(k) == "1"
            for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
        )
        and tuple(SIZES) == (*sc2.SPLITS, "wn4")
        and all(exp.digest(exp.LAB / k) == v for k, v in PLANS.items()),
        "wk233_scope",
    )
    origin = root / "sc2-rc38sc2b1"
    training = sc2.artifact(origin / sc2.TRAIN, SC2_TRAIN)
    require(
        training["activations_sha256"] == sc2.FEATURES
        and training["encoder"]["graph"] == sc2.GRAPH
        and training["training"]["sha256"] == sc2.window.TRAINING
        and training["synthetic_only"] is True,
        "wk233_reference",
    )
    return dict(
        source=sc2.identity(),
        protocol=PLANS,
        sc2_training=SC2_TRAIN,
        sc2_report=SC2_RESULTS,
    ), training


def _check_model(model):
    # The sealed recipe is the only source of parameters. Even an
    # unscored bank must not hide an invalid fitted model.
    require(
        type(model) is temporal_name.Model
        and type(model._weights) is np.ndarray
        and model._weights.shape == (temporal_name.WIDTH,)
        and model._weights.dtype == np.float64
        and not model._weights.flags.writeable
        and np.isfinite(model._weights).all()
        and all(
            type(x) in (float, np.float64) and np.isfinite(x)
            for x in (model._bias, model._cut)
        ),
        "wk233_parameters",
    )


def _fit(root, prior, setup):
    w = sc2.window
    encoder = setup.run("load", w.Encoder, root)
    require(encode(encoder.verify()) == encode(prior["encoder"]), "wk233_encoder")
    x, valid, tracks, identity = setup.run(
        "features", w.training, root / "assets", encoder
    )
    require(
        len(tracks) == 1548
        and encode(identity) == encode(prior["training"])
        and x.dtype == np.float32
        and x.shape == (1548, *w.SHAPE)
        and x.flags.c_contiguous
        and sha(x.astype("<f4", copy=False).tobytes()) == sc2.FEATURES
        and int(np.count_nonzero(valid)) == prior["valid"],
        "wk233_training",
    )
    x.flags.writeable = valid.flags.writeable = False
    model, report = setup.run("fit", temporal_name.fit, x, valid, tracks)
    _check_model(model)
    require(
        model.fingerprint() == report["model"]["sha256"]
        and report["synthetic_only"] is True
        and report["production_authorized_by_report"] is False,
        "wk233_fit",
    )
    return (
        encoder,
        model,
        dict(
            graph=encoder.verify(),
            training=identity,
            features=sc2.FEATURES,
            valid=int(np.count_nonzero(valid)),
            report=report,
        ),
    )


def _timing(samples, n):
    require(
        len(samples) == n
        and all(
            type(x) is int and 0 < x < 2**63 and type(y) is bool for x, y in samples
        ),
        "wk233_time",
    )
    valid = [x for x, y in samples if y]
    require(len(valid) >= 2, "wk233_warm")
    warm = sorted(valid[1:])
    # Retain the exact nearest-rank value for the veto, even at 80 ms + 1 ns.
    return dict(
        first_ns=samples[0][0],
        first_valid_ns=valid[0],
        all_ms=measure.percentiles([x / 1e6 for x, _ in samples]),
        warm_valid_ms=measure.percentiles([x / 1e6 for x in warm]),
        warm_p95_ns=warm[(95 * len(warm) - 1) // 100],
    )


def _evaluate(root, encoder, model, name, reverse):
    samples = []

    def process(pcm):
        started = time.perf_counter_ns()
        row = sc2.observe(encoder, model, pcm)
        samples.append((time.perf_counter_ns() - started, row["decision"] is not None))
        return row

    if name == "hf2":
        report = sc2.fresh(root, process, reverse)
    elif name == "wn4":
        report = temporal_held.evaluate(root, process, reverse)
    else:
        report = adapt_grid.evaluate(root, name, process, reverse)
    n = report["cases"] if name in ("hf2", "wn4") else report["groups"]["all"]["n"]
    require(
        n == SIZES[name] and re.fullmatch("[0-9a-f]{64}", report["results_sha256"]),
        "wk233_group",
    )
    return report, _timing(samples, SIZES[name])


def _panel(group, name, arm):
    if name == "hf2":
        k = "adapt" if arm == "adapted" else arm
        return group["summary"]["full"]["arms"][k]["timely_requests"]
    key = "direct" if name == "wn4" else "requests"
    return group["groups"][key][arm]["timely"]


def _reference(groups, previous):
    require(
        set(previous) == set(sc2.SPLITS) and set(groups) == set(SIZES), "wk233_sets"
    )
    table = {}
    for name in sc2.SPLITS:
        left, right = previous[name], groups[name]
        if name == "hf2":

            def base(g):
                return (
                    g["cases"],
                    g["original_sha256"],
                    g["manifest_sha256"],
                    g["summary"]["full"]["arms"]["p12"],
                )
        else:

            def base(g):
                return (
                    g["bank"],
                    {k: r["p12"] for k, r in g["groups"].items()},
                    {
                        p: {k: r["p12"] for k, r in v.items()}
                        for p, v in g["profiles"].items()
                    },
                )

        require(encode(base(left)) == encode(base(right)), "wk233_p12")
        table[name] = {arm: _panel(left, name, arm) for arm in ("p12", *ARMS)}
    return table


def _verdict(groups):
    # Keep every historical veto. No label or level is selected by these results.
    deny = sc2.verdict({k: groups[k] for k in sc2.SPLITS})
    deny = {a: {k: v.copy() for k, v in cases.items()} for a, cases in deny.items()}
    late = groups["wn4"]["blockers"]
    require(late.keys() == set(ARMS), "wk233_arms")
    for arm in ARMS:
        gain = _panel(groups["hf2"], "hf2", arm) - _panel(groups["hf2"], "hf2", "p12")
        if gain < 5:
            deny[arm].setdefault("hf2", []).append("fewer_than_five_new")
        reasons = late[arm]
        require(
            type(reasons) is list and all(type(x) is str and x for x in reasons),
            "wk233_reasons",
        )
        if reasons:
            deny[arm]["wn4"] = reasons.copy()
    return deny


def _evidence(root, training_pin, groups):
    baseline = sc2.artifact(root / "sc2-rc38sc2b1" / sc2.REPORT, SC2_RESULTS)[
        "evidence"
    ]
    require(baseline["training_sha256"] == SC2_TRAIN, "wk233_fit_parent")
    return dict(
        training_sha256=training_pin,
        groups=groups,
        reference=_reference(groups, baseline["groups"]),
        blockers=_verdict(groups),
    )


def _budget(cost):
    times = cost["groups"]
    require(
        times.keys() == SIZES.keys()
        and all(
            type(d["warm_p95_ns"]) is int
            and 0 < d["warm_p95_ns"] < 2**63
            and d["all_ms"]["n"] == SIZES[k]
            and 1 <= d["warm_valid_ms"]["n"] < SIZES[k]
            and d["warm_valid_ms"]["p95"] == round(d["warm_p95_ns"] / 1e6, 2)
            for k, d in times.items()
        ),
        "wk233_budget",
    )
    return sorted(k for k, d in times.items() if d["warm_p95_ns"] > 80_000_000)


def _read(folder, pin):
    stage.private(folder, folder=True)
    require(
        type(pin) is str
        and re.fullmatch("[0-9a-f]{64}", pin)
        and {f.name for f in folder.iterdir()} == set(FILES),
        "wk233_names",
    )
    result = stage.record(stage.locked(folder / FILES[1], pin), "wk233_json")
    fit = stage.locked(folder / FILES[0], result["evidence"]["training_sha256"])
    return fit, result


def _summary(evidence, performance, parent, prev):
    slow = _budget(performance)
    reverse = parent is not None
    if reverse:
        require(
            prev["order"] == "forward"
            and prev["forward_sha256"] is None
            and encode(evidence) == encode(prev["evidence"])
            and _budget(prev["cost"]) == prev["slow"],
            "wk233_order",
        )
    return dict(
        **sc2.BASE,
        schema="nexa-temporal-transfer-v1",
        order="reverse" if reverse else "forward",
        forward_sha256=parent,
        signal_wait_ms=1200,
        independent_validation=False,
        physical_actions_measured=False,
        evidence=evidence,
        cost=performance,
        slow=slow,
        union_discard=bool(
            evidence["blockers"]["union"] or slow or (reverse and prev["slow"])
        ),
        repeated=reverse,
    )


def verify(root, forward, reverse):
    identity, _ = _scope(root)
    original, a = _read(root / OUT[0], forward)
    rerun, b = _read(root / OUT[1], reverse)
    require(
        original == rerun
        and stage.record(original, "wk233_json")["identity"] == identity,
        "wk233_source",
    )
    evidence = _evidence(root, sha(original), a["evidence"]["groups"])
    require(
        encode(a) == encode(_summary(evidence, a["cost"], None, None))
        and encode(b) == encode(_summary(evidence, b["cost"], forward, a))
        and _read(root / OUT[0], forward) == (original, a)
        and _read(root / OUT[1], reverse) == (rerun, b),
        "wk233_rebuild",
    )
    return reverse


def run(root, forward=None):
    stamp, prior = _scope(root)
    reverse = forward is not None
    target = root / OUT[int(reverse)]
    require(not os.path.lexists(target), "wk233_exists")
    if reverse:
        ref, prev = _read(root / OUT[0], forward)
        require(stage.record(ref, "wk233_json")["identity"] == stamp, "wk233_sources")
    else:
        prev = None
    with stage.pending(root, target) as tmp:
        setup = sc2.Timings()
        encoder, model, train = _fit(root, prior, setup)
        raw = encode(dict(identity=stamp, **train))
        pin = sha(raw)
        stage.publish(tmp / FILES[0], raw)
        require(
            stage.locked(tmp / FILES[0], pin) == raw and (not reverse or ref == raw),
            "wk233_refit",
        )
        print("fit", pin, flush=True)
        groups, times = {}, {}
        for name in reversed(SIZES) if reverse else SIZES:
            groups[name], times[name] = _evaluate(root, encoder, model, name, reverse)
            print("checked", name, flush=True)
        require(
            model.fingerprint() == train["report"]["model"]["sha256"]
            and encode(encoder.verify()) == encode(prior["encoder"])
            and _scope(root) == (stamp, prior)
            and stage.locked(tmp / FILES[0], pin) == raw,
            "wk233_drift",
        )
        cost = dict(setup=setup.stats(), groups=times, max_rss_kib=sc2.peak_kib())
        result = encode(_summary(_evidence(root, pin, groups), cost, forward, prev))
        final = sha(result)
        stage.publish(tmp / FILES[1], result)
        require(_read(tmp, final)[0] == raw, "wk233_output")
        if reverse:
            require(_read(root / OUT[0], forward) == (ref, prev), "wk233_prior")
    require(_read(target, final)[0] == raw, "wk233_commit")
    return final


def main(argv=None):
    p = exp.Parser(allow_abbrev=False, description=__doc__)
    p.add_argument("root", type=Path)
    opts = p.add_mutually_exclusive_group()
    opts.add_argument("--reverse", action="append")
    opts.add_argument("--verify", nargs=2, action="append")
    a = p.parse_args(argv)
    try:
        require(all(not v or len(v) == 1 for v in (a.reverse, a.verify)), "wk233_args")
        pin = (
            verify(a.root, *a.verify[0])
            if a.verify
            else run(a.root, a.reverse[0] if a.reverse else None)
        )
    except (
        exp.Invalid,
        OSError,
        KeyError,
        ValueError,
        TypeError,
        RuntimeError,
        IndexError,
        OverflowError,
    ) as err:
        print(
            str(err)
            if type(err) is exp.Invalid and re.fullmatch("wk233_[a-z_]+", str(err))
            else "wk233_invalid",
            file=sys.stderr,
        )
        return 1
    print(pin)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
