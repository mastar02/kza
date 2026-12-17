"""WN8-F. Two fixed CPU fits on the authenticated synthetic Turbo windows."""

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
import wake_encoder_cache as cache
import wake_encoder_model as model

front = cache.inputs.front
base = front.old
pins = cache.inputs.journey.wn6.fit.pins
CACHED_BY = "f9cabeeea947fa771cbeaf87297b4ebdb02eeb9c"
AGENDA = "e2b54a08b6a51dac6e650e301ac62a5cf3af1f43ed0a51138d91d974342f6bf2"
NETWORK = "76634695a34431dc13320541e0f91f112bd0b7a40eaf223ca1e354222a1229df"
REPORT, BLOB = "fit.json", "turbo.f32le"


def source():
    require(
        exp.digest(exp.LAB / "wake_encoder_model.py") == NETWORK
        and (model.SEED, model.BATCH, model.EPOCHS, model.SIZE)
        == (2026121708, 32, 18, 517588)
        and model.BANDS == cache.CHANNELS == 1280
        and model.LABELS == base.model.LABELS == ("on", "off", "reject")
        and base.data.CUT == 0.99,
        "wn8f_plan",
    )
    return dict(
        network=NETWORK,
        cache=cache.source(),
        fit=exp.digest(exp.LAB / "wake_encoder_fit.py"),
    )


def directory(root, i):
    require(type(i) is int and i in (1, 2), "wn8f_replica")
    store.private(root, folder=True)
    return root / f"wn8-fit{i}"


def files(root, i, digest):
    folder = directory(root, i)
    store.private(folder, folder=True)
    require({p.name for p in folder.iterdir()} == {REPORT, BLOB}, "wn8f_files")
    record = store.locked(folder / REPORT, base.pin(digest))
    row = store.record(record, "wn8f_record")
    raw = store.locked(folder / BLOB, base.pin(row["weights"]))
    require(len(raw) == model.SIZE, "wn8f_shape")
    return {REPORT: record, BLOB: raw}


def _inputs(root, receipts, i):
    directory(root, i)
    bank, values, seal = cache.verified(
        root, "fit", AGENDA, pins(receipts), CACHED_BY, keep=i
    )
    # Never feed the transfer matrices into the fit, even for normalization.
    require(
        bank.before is bank.cases is bank.journey_rows is None
        and sha(encode(bank.inventory())) == AGENDA
        and sha(encode(bank.split.inventory)) == front.INVENTORY
        and len(values) == len(bank.slots) == 7884
        and (len(bank.split.train), len(bank.split.held), len(bank.split.diagnostics))
        == (7344, 540, 540),
        "wn8f_population",
    )
    split = front._bind(bank.split, bank.slots, values)
    return split, base.pin(seal)


def _record(producer, runner, receipts, seal, raw, history, diag):
    require(
        type(producer) is str
        and re.fullmatch("[a-f0-9]{40}", producer)
        and type(raw) is bytes
        and len(raw) == model.SIZE
        and type(history) is list
        and len(history) == model.EPOCHS
        and all(
            type(pair) is list
            and len(pair) == 2
            and all(type(v) is float and math.isfinite(v) and v >= 0 for v in pair)
            for pair in history
        ),
        "wn8f_parameters",
    )
    return encode(
        dict(
            schema="nexa-synthetic-wn8-fit-v1",
            production_authorized=False,
            independent_validation=False,
            synthetic_only=True,
            producer=producer,
            source=runner,
            versions=base.base.VERSIONS,
            threads=2,
            inputs=dict(
                purpose="fit",
                agenda=AGENDA,
                encoder=pins(receipts),
                produced_by=CACHED_BY,
                bank=front.BANK,
                inventory=front.INVENTORY,
                semantic_sha256=base.pin(seal),
            ),
            seed=model.SEED,
            batch=model.BATCH,
            epochs=model.EPOCHS,
            labels=model.LABELS,
            threshold=base.data.CUT,
            weights=sha(raw),
            objective=history,
            diagnostic=diag,
        )
    )


def _restore(torch, split, raw):
    pair = model.restore(torch, raw)
    require(model.dump(pair[1], pair[0]) == raw, "wn8f_reload")
    diag = base.data.diagnostic(split, lambda x: model.classify(torch, *pair, x))
    require(diag["total"]["closed"] == diag["total"]["n"] == 540, "wn8f_diagnostic")
    return pair, diag


def _unchanged(root, receipts, runner):
    cache.inputs.unchanged(root)
    cache.fa.si.weights(root)
    cache.runtime(root)
    for i, pin in enumerate(pins(receipts), 1):
        store.locked(cache._folder(root, "fit", i) / cache.REPORT, pin)
    require(runner == source(), "wn8f_changed")


def verified(torch, root, receipts, digest, producer, *, replica=1):
    directory(root, replica)
    runner = source()
    first, second = (files(root, i, digest) for i in (1, 2))
    require(first == second, "wn8f_difference")
    split, seal = _inputs(root, receipts, replica)
    pair, diag = _restore(torch, split, first[BLOB])
    history = store.record(first[REPORT], "wn8f_report")["objective"]
    require(
        first[REPORT]
        == _record(producer, runner, receipts, seal, first[BLOB], history, diag),
        "wn8f_mismatch",
    )
    _unchanged(root, receipts, runner)
    require(first == files(root, 1, digest) == files(root, 2, digest), "wn8f_drift")
    return pair, split.exposures, split.windows


def run(torch, root, receipts, i):
    folder = directory(root, i)
    require(not os.path.lexists(folder), "wn8f_occupied")
    git, runner = exp.source(), source()
    split, seal = _inputs(root, receipts, i)
    print("WN8 usable", len(split.train), len(split.held), file=sys.stderr, flush=True)
    raw, history = model.learn(
        torch, split.train, split.held, progress=base.base.progress
    )
    _, diag = _restore(torch, split, raw)
    record = _record(git["git"], runner, receipts, seal, raw, history, diag)
    _unchanged(root, receipts, runner)
    require(git == exp.source(), "wn8f_revision")
    pack = {REPORT: record, BLOB: raw}
    digest = sha(record)
    store.store_new(root, folder, pack)
    require(files(root, i, digest) == pack, "wn8f_published")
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
        require((args.verify is None) == (args.producer is None), "wn8f_args")
        receipts = pins(args.cache)
        torch = base.base.runtime()
        if args.verify is None:
            print(run(torch, args.root, receipts, args.replica))
        else:
            verified(torch, args.root, receipts, args.verify, args.producer)
            print(args.verify)
    except KeyboardInterrupt:
        print("wn8f_interrupted", file=sys.stderr)
        return 130
    except Exception as error:
        safe = isinstance(error, exp.Invalid) and re.fullmatch(
            r"wn8[a-z]?_[a-z0-9_]{1,32}", str(error)
        )
        print(str(error) if safe else "wn8f_failed", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, exp.terminate)
    sys.exit(main())
