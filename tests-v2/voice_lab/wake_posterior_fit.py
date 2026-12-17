"""WN6. Two independent fixed fits on frozen Spanish posterior streams."""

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
import wake_posterior_cache as cache
import wake_posterior_model as model

CACHED_BY = "f7c2b400b459ab3ca4e4291a771f5d0d5e7c42ab"
PLAN = "6840dff50da0fd8f0fbd4e03dfa10c1bed169128c3d583da60b9da3620e5dc31"
NET = "29ee50b165bab5a83b91a6cf5448ae65fcf19d3cdd2711384fd9decb1de1e644"
REPORT, BLOB = "fit.json", "posterior.f32le"
OUTPUTS = ("wn6-fit1", "wn6-fit2")


def source():
    require(
        exp.digest(exp.LAB / "WAKE_POSTERIOR_MODEL.md") == PLAN
        and exp.digest(exp.LAB / "wake_posterior_model.py") == NET
        and (model.SEED, model.BATCH, model.EPOCHS, model.SIZE)
        == (2026121706, 64, 18, 237196)
        and model.LABELS == cache.old.model.LABELS == ("on", "off", "reject")
        and cache.old.data.CUT == 0.99,
        "wn6f_plan",
    )
    return dict(
        plan=PLAN,
        network=NET,
        cache=cache.source(),
        fit=exp.digest(exp.LAB / "wake_posterior_fit.py"),
    )


def pins(values):
    require(
        type(values) in (tuple, list) and len(values) == 2 and values[0] != values[1],
        "wn6f_pins",
    )
    return tuple(cache.old.pin(v) for v in values)


def _index(idx):
    require(type(idx) is int and idx in (1, 2), "wn6f_replica")
    return OUTPUTS[idx - 1]


def _inputs(root, receipts, idx):
    _index(idx)
    split, signature = cache.verified(root, pins(receipts), CACHED_BY, replica=idx)
    require(
        sha(encode(split.inventory)) == cache.INVENTORY
        and (len(split.train), len(split.held), len(split.diagnostics))
        == (7344, 540, 540),
        "wn6f_coverage",
    )
    return split, cache.old.pin(signature)


def files(root, idx, digest):
    store.private(root, folder=True)
    folder = root / _index(idx)
    store.private(folder, folder=True)
    require({p.name for p in folder.iterdir()} == {REPORT, BLOB}, "wn6f_files")
    record = store.locked(folder / REPORT, cache.old.pin(digest))
    row = store.record(record, "wn6f_record")
    raw = store.locked(folder / BLOB, cache.old.pin(row["weights"]))
    require(len(raw) == model.SIZE, "wn6f_shape")
    return {REPORT: record, BLOB: raw}


def _report(producer, runner, receipts, signature, raw, objective, diag):
    require(
        type(producer) is str
        and re.fullmatch("[a-f0-9]{40}", producer)
        and type(raw) is bytes
        and len(raw) == model.SIZE
        and type(objective) is list
        and len(objective) == model.EPOCHS
        and all(
            type(pair) is list
            and len(pair) == 2
            and all(type(v) is float and math.isfinite(v) and v >= 0 for v in pair)
            for pair in objective
        ),
        "wn6f_history",
    )
    return encode(
        dict(
            schema="nexa-synthetic-wn6-fit-v1",
            production_authorized=False,
            independent_validation=False,
            synthetic_only=True,
            producer=producer,
            source=runner,
            versions=cache.old.base.VERSIONS,
            threads=2,
            inputs=dict(
                posteriors=pins(receipts),
                produced_by=CACHED_BY,
                bank=cache.BANK,
                inventory=cache.INVENTORY,
                semantic_sha256=cache.old.pin(signature),
            ),
            seed=model.SEED,
            batch=model.BATCH,
            epochs=model.EPOCHS,
            labels=model.LABELS,
            threshold=cache.old.data.CUT,
            weights=sha(raw),
            objective=objective,
            diagnostic=diag,
        )
    )


def _restore(torch, split, raw):
    net, params = model.restore(torch, raw)
    require(model.dump(params, net) == raw, "wn6f_reload")
    diagnosis = cache.old.data.diagnostic(
        split, lambda x: model.classify(torch, net, params, x)
    )
    return (net, params), diagnosis


def _unchanged(root, receipts, runner):
    cache.upstream(root)
    cache.paths(root)
    for directory, pin in zip(cache.BINS, pins(receipts), strict=True):
        store.locked(root / directory / cache.REPORT, pin)
    require(runner == source(), "wn6f_changed")


def verified(torch, root, receipts, digest, producer, *, replica=1):
    _index(replica)
    runner = source()
    first, second = (files(root, i, digest) for i in (1, 2))
    require(first == second, "wn6f_difference")
    raw = first[BLOB]
    history = store.record(first[REPORT], "wn6f_report")["objective"]
    split, signature = _inputs(root, receipts, replica)
    pair, diag = _restore(torch, split, raw)
    require(
        first[REPORT]
        == _report(producer, runner, receipts, signature, raw, history, diag),
        "wn6f_mismatch",
    )
    _unchanged(root, receipts, runner)
    require(first == files(root, 1, digest) == files(root, 2, digest), "wn6f_drift")
    return pair, split.exposures, split.windows


def run(torch, root, receipts, idx):
    store.private(root, folder=True)
    out = root / _index(idx)
    require(not os.path.lexists(out), "wn6f_occupied")
    git = exp.source()
    runner = source()
    split, signature = _inputs(root, receipts, idx)
    print("WN6 usable", len(split.train), len(split.held), file=sys.stderr, flush=True)
    raw, history = model.learn(
        torch, split.train, split.held, progress=cache.old.base.progress
    )
    _, diag = _restore(torch, split, raw)
    record = _report(git["git"], runner, receipts, signature, raw, history, diag)
    _unchanged(root, receipts, runner)
    require(git == exp.source(), "wn6f_revision")
    digest = sha(record)
    pack = {REPORT: record, BLOB: raw}
    store.store_new(root, out, pack)
    require(files(root, idx, digest) == pack, "wn6f_published")
    return digest


def main(argv=None):
    p = exp.Parser(description=__doc__, allow_abbrev=False)
    p.add_argument("root", type=Path)
    p.add_argument("--cache", required=True, nargs=2)
    p.add_argument("--producer")
    m = p.add_mutually_exclusive_group(required=True)
    m.add_argument("--replica", type=int, choices=(1, 2))
    m.add_argument("--verify")
    args = p.parse_args(argv)
    os.umask(0o077)
    try:
        require((args.verify is None) == (args.producer is None), "wn6f_args")
        c = pins(args.cache)
        torch = cache.old.base.runtime()
        if args.verify is None:
            print(run(torch, args.root, c, args.replica))
        else:
            verified(torch, args.root, c, args.verify, args.producer)
            print(args.verify)
    except (Exception, KeyboardInterrupt) as e:
        safe = isinstance(e, exp.Invalid) and re.fullmatch(
            r"wn6[a-z]?_[a-z0-9_]{1,32}", str(e)
        )
        print(str(e) if safe else "wn6f_failed", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, exp.terminate)
    sys.exit(main())
