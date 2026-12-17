"""WN12-F. Repeated CPU CTC fits on WN8's authenticated synthetic fit matrices."""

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
import wake_encoder_fit as wn8
import wake_events_labels as labels
import wake_events_model as model

cache, front, base, pins = wn8.cache, wn8.front, wn8.base, wn8.pins
AGENDA, CACHED_BY = wn8.AGENDA, wn8.CACHED_BY
REPORT, BLOB = wn8.REPORT, wn8.BLOB
WN8 = "a0f76e203323c8b56f5486a67645438e235e99f196ce54392ca065f87cdd1368"
PLAN = "26932cd648b807cf8c472769445a3adc8ca3060c74d90bb23825495a0ffab5ab"
EVENTS = "a20cdce0dabe0f8d6d4abc79c50a4082190e927ec392b0ac76e9e78f62d02b60"
TARGETS = "1e5a6de2046049f8b41d232db719370432ffe12c1ba5345ff371e312b4062e63"
# Ordered (source, role, WN5 label) triples from the two WN12-L held groups.
DIAGNOSTICS = "8cc9d3b3288813f6c0328c1a1674bf488942c9b1a4d8fa9dd470ae5fd632809b"
NETWORK = "284af39b028b11faf5aaa75ab43404aabb64737f844e3def6c0ffbee1a69c88f"
SIZE = 371252


def source():
    upstream = wn8.source()
    require(
        sha(encode(upstream)) == WN8
        and exp.digest(exp.LAB / "WAKE_EVENTS_MODEL.md") == PLAN
        and exp.digest(exp.LAB / "WAKE_EVENTS_LABELS.md") == EVENTS
        and exp.digest(exp.LAB / "wake_events_labels.py") == TARGETS
        and exp.digest(exp.LAB / "wake_events_model.py") == NETWORK
        and (model.SEED, model.BATCH, model.EPOCHS, model.SIZE)
        == (2026121708, 32, 18, SIZE)
        and model.BANDS == cache.CHANNELS
        and model.LABELS == wn8.model.LABELS
        and model.TOKENS == labels.TOKENS
        and len(model.TOKENS) == 13,
        "wn12f_plan",
    )
    return dict(
        wn8=upstream,
        plan=PLAN,
        events=EVENTS,
        targets=TARGETS,
        network=NETWORK,
        fit=exp.digest(exp.LAB / "wake_events_fit.py"),
    )


def directory(root, i):
    require(type(i) is int and i in (1, 2), "wn12f_replica")
    store.private(root, folder=True)
    return root / f"wn12-fit{i}"


def files(root, i, digest):
    folder = directory(root, i)
    store.private(folder, folder=True)
    require({p.name for p in folder.iterdir()} == {REPORT, BLOB}, "wn12f_files")
    record = store.locked(folder / REPORT, base.pin(digest))
    row = store.record(record, "wn12f_record")
    require(type(row) is dict and "objective" in row, "wn12f_record")
    raw = store.locked(folder / BLOB, base.pin(row.get("weights")))
    require(len(raw) == model.SIZE, "wn12f_shape")
    return {REPORT: record, BLOB: raw}


def _targets(split):
    # WN8 authenticates the exact feature order in each partition. Bind the
    # ordered CTC sequence at that offset, preserving the original diagnostics.
    train, held = labels.build()
    require(
        len(split.train) == len(train) == 7344
        and len(split.held) == len(held) == len(split.diagnostics) == 540,
        "wn12f_count",
    )
    groups = []
    for rows, sequences in ((split.train, train), (split.held, held)):
        groups.append(
            [
                (x, labels._checked(sequence, label))
                for (x, label), sequence in zip(rows, sequences, strict=True)
            ]
        )
    require(sha(encode([train, held])) == labels.SEQUENCES, "wn12f_sequences")
    metadata = []
    for (x, truth), (src, role, actual, feature) in zip(
        split.held, split.diagnostics, strict=True
    ):
        require(x is feature and x is not None and truth == actual, "wn12f_held")
        metadata.append((src, role, actual))
    require(sha(encode(metadata)) == DIAGNOSTICS, "wn12f_roles")
    return groups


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
        "wn12f_parameters",
    )
    return encode(
        dict(
            schema="nexa-synthetic-wn12-fit-v1",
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
                sequences_sha256=labels.SEQUENCES,
                diagnostics_sha256=DIAGNOSTICS,
            ),
            seed=model.SEED,
            batch=model.BATCH,
            epochs=model.EPOCHS,
            labels=model.LABELS,
            tokens=model.TOKENS,
            threshold=base.data.CUT,
            weights=sha(raw),
            objective=history,
            diagnostic=diag,
        )
    )


def _restore(torch, split, raw):
    pair = model.restore(torch, raw)
    require(model.dump(pair[1], pair[0]) == raw, "wn12f_reload")
    diag = base.data.diagnostic(split, lambda x: model.classify(torch, *pair, x))
    require(diag["total"]["closed"] == diag["total"]["n"] == 540, "wn12f_diagnostic")
    return pair, diag


def _unchanged(root, receipts, runner):
    wn8._unchanged(root, receipts, runner["wn8"])
    require(runner == source(), "wn12f_changed")


def verified(torch, root, receipts, digest, producer, *, replica=1):
    directory(root, replica)
    runner = source()
    first, second = (files(root, i, digest) for i in (1, 2))
    require(first == second, "wn12f_difference")
    split, seal = wn8._inputs(root, receipts, replica)
    _targets(split)
    pair, diag = _restore(torch, split, first[BLOB])
    history = store.record(first[REPORT], "wn12f_report")["objective"]
    require(
        first[REPORT]
        == _record(producer, runner, receipts, seal, first[BLOB], history, diag),
        "wn12f_mismatch",
    )
    _unchanged(root, receipts, runner)
    require(first == files(root, 1, digest) == files(root, 2, digest), "wn12f_drift")
    return pair, split.exposures, split.windows


def run(torch, root, receipts, i):
    folder = directory(root, i)
    require(not os.path.lexists(folder), "wn12f_occupied")
    git, runner = exp.source(), source()
    split, seal = wn8._inputs(root, receipts, i)
    train, held = _targets(split)
    print("WN12 usable", len(train), len(held), file=sys.stderr, flush=True)
    raw, history = model.learn(torch, train, held, progress=base.base.progress)
    _, diag = _restore(torch, split, raw)
    record = _record(git["git"], runner, receipts, seal, raw, history, diag)
    _unchanged(root, receipts, runner)
    require(git == exp.source(), "wn12f_revision")
    pack = {REPORT: record, BLOB: raw}
    digest = sha(record)
    store.store_new(root, folder, pack)
    require(files(root, i, digest) == pack, "wn12f_published")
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
        require((args.verify is None) == (args.producer is None), "wn12f_args")
        receipts = pins(args.cache)
        torch = base.base.runtime()
        if args.verify is None:
            print(run(torch, args.root, receipts, args.replica))
        else:
            verified(torch, args.root, receipts, args.verify, args.producer)
            print(args.verify)
    except KeyboardInterrupt:
        print("wn12f_interrupted", file=sys.stderr)
        return 130
    except Exception as error:
        safe = isinstance(error, exp.Invalid) and re.fullmatch(
            r"wn(?:8|12)[a-z]?_[a-z0-9_]{1,32}", str(error)
        )
        print(str(error) if safe else "wn12f_failed", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, exp.terminate)
    sys.exit(main())
