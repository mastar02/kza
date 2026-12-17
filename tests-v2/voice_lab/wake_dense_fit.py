"""Train the WN3 lab model from two sealed banks and two aligned timing tables."""

from __future__ import annotations

import math
import os
from pathlib import Path
import re
import signal
import sys

import experiment as exp
from experiment import require
from hybrid_run import encode, sha
import profile_stage as store
import wake_alignment_store as times
import wake_sequence_fit as fit
import wake_dense_model as model
import wake_dense_targets as target

PLAN = "23d44b15b534228a8058307c70ff596a62d48f95bd5c3e055aef75a266628e0e"
TIMING_GIT = "892e17c23135e1613eaf7e24185400c4f927f12b"
REPLICAS = ("wn3-fit1", "wn3-fit2")
BLOB, REPORT = fit.BLOB, fit.REPORT


def source():
    require(exp.digest(exp.LAB / "WAKE_DENSE.md") == PLAN, "wn3_plan")
    return dict(
        protocol=PLAN,
        frontend=fit.source(),
        align=times.source(),
        files={
            n: exp.digest(exp.LAB / (n + ".py"))
            for n in ("wake_dense_fit", "wake_dense_model", "wake_dense_targets")
        },
    )


def data(root, pin):
    bank, spans, r = times.load(root, pin, TIMING_GIT)
    require(r["aligned"] == 3240 and all(s is not None for s in spans), "wn3_alignment")
    train, held = target.partition(bank, spans)
    require(len(train) == 2916 and len(held) == 324, "wn3_coverage")
    return train, held


def report(producer, runner, timing, raw, history, internal):
    base = model.base
    require(
        type(producer) is str
        and re.fullmatch(r"[a-f0-9]{40}", producer)
        and type(timing) is str
        and re.fullmatch("[a-f0-9]{64}", timing)
        and type(history) is list
        and len(history) == base.EPOCHS
        and all(
            type(v) is list
            and len(v) == 2
            and all(type(f) is float and math.isfinite(f) and f >= 0 for f in v)
            for v in history
        ),
        "wn3_history",
    )
    return encode(
        dict(
            schema="nexa-synthetic-wn3-fit-v1",
            production_authorized=False,
            independent_validation=False,
            synthetic_only=True,
            producer=producer,
            source=runner,
            versions=fit.VERSIONS,
            wla2=fit.pairs.WLA2,
            wn2=fit.PCM,
            timing_sha256=timing,
            timing_git=TIMING_GIT,
            seed=base.SEED,
            held_groups=base.HOLD,
            train=2916,
            held=324,
            epochs=base.EPOCHS,
            batch=base.BATCH,
            threads=2,
            objective=history,
            held_final=internal,
            weights=dict(sha256=sha(raw), bytes=len(raw)),
        )
    )


def files(root, idx, pin):
    require(
        type(idx) is int
        and idx in (1, 2)
        and type(pin) is str
        and re.fullmatch("[a-f0-9]{64}", pin),
        "wn3_fit_id",
    )
    out = root / REPLICAS[idx - 1]
    store.private(root, folder=True)
    store.private(out, folder=True)
    require({p.name for p in out.iterdir()} == {BLOB, REPORT}, "wn3_files")
    proof = store.locked(out / REPORT, pin)
    r = store.record(proof, "wn3_fit_report")
    weights = r["weights"]["sha256"]
    require(
        type(weights) is str and re.fullmatch("[a-f0-9]{64}", weights),
        "wn3_weight_digest",
    )
    return proof, store.locked(out / BLOB, weights)


def verified(torch, root, pin, producer, timing, *, replica=1):
    require(type(replica) is int and replica in (1, 2), "wn3_replica")
    runner = source()
    snapshots = [files(root, i, pin) for i in (1, 2)]
    require(snapshots[0] == snapshots[1], "wn3_repeat")
    proof, raw = snapshots[replica - 1]
    r = store.record(proof, "wn3_fit_report")
    params, net = model.base.restore(torch, raw)
    _, held = data(root, timing)
    internal = model.internal(torch, net, params, held)
    require(
        report(producer, runner, timing, raw, r["objective"], internal) == proof
        and source() == runner
        and snapshots == [files(root, i, pin) for i in (1, 2)],
        "wn3_changed",
    )
    return params, net


def run(torch, root, idx, timing):
    require(type(idx) is int and idx in (1, 2), "wn3_replica")
    store.private(root, folder=True)
    out = root / REPLICAS[idx - 1]
    require(not os.path.lexists(out), "wn3_new")
    identity = exp.source()
    runner = source()
    train, held = data(root, timing)
    raw, history = model.learn(torch, train, held, progress=fit.progress)
    params, net = model.base.restore(torch, raw)
    internal = model.internal(torch, net, params, held)
    proof = report(identity["git"], runner, timing, raw, history, internal)
    times.load(root, timing, TIMING_GIT)
    require(identity == exp.source() and runner == source(), "wn3_sources")
    store.store_new(root, out, {BLOB: raw, REPORT: proof})
    require(files(root, idx, sha(proof)) == (proof, raw), "wn3_publish")
    return sha(proof)


def main(argv=None):
    p = exp.Parser(description=__doc__, allow_abbrev=False)
    p.add_argument("root", type=Path)
    p.add_argument("--timing", required=True)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--replica", type=int, choices=(1, 2))
    mode.add_argument("--verify")
    mode.add_argument("--preflight", action="store_true")
    p.add_argument("--producer")
    a = p.parse_args(argv)
    os.umask(0o077)
    try:
        require((a.verify is None) == (a.producer is None), "wn3_args")
        torch = fit.runtime()
        if a.preflight:
            data(a.root, a.timing)
            print(sha(encode(source())))
        elif a.verify is not None:
            verified(torch, a.root, a.verify, a.producer, a.timing)
            print(a.verify)
        else:
            print(run(torch, a.root, a.replica, a.timing))
    except (Exception, KeyboardInterrupt) as exc:
        code = (
            str(exc)
            if isinstance(exc, exp.Invalid)
            and re.fullmatch("wn3_[a-z0-9_]{1,40}", str(exc))
            else "wn3_failure"
        )
        print(code, file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, exp.terminate)
    sys.exit(main())
