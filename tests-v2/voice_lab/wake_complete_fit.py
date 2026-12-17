"""WN5. Fit the frozen synthetic endpoint verifier twice, without service access."""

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
import wake_address_fit as old
import wake_complete_bank as bank
import wake_complete_data as data
import wake_complete_model as model
import wake_sequence_fit as base

GENERATOR = "98394d37392ca036613c2880a8180c1b54b17ed8"
PLANS = {
    "WAKE_COMPLETE.md": "f5a4d1a03b9e57baff9490399e8484025194b7f9ebcc9e67ffb27888043ecbba",
    "WAKE_COMPLETE_WINDOW.md": "c6718880f6637c0611738dabc1a5ce93a880ba580af1015e5e0d2ba7b1601afd",
    "WAKE_COMPLETE_MODEL.md": "873d3e3229401eb2300bb0728848f1e7e45017487e127f497de0892dc74962dd",
    "WAKE_COMPLETE_BANK.md": "5c56d257c05afd73c251e6c2b38202f8ce156f27ab2a64f4b4b53d4b73ba9d3b",
}
PARTS = ("fit", "data", "model", "window")
REPORT, BLOB = "fit.json", "complete.f32le"


def source():
    require(
        all(exp.digest(exp.LAB / k) == v for k, v in PLANS.items())
        and data.XROLES == bank.text.ROLES
        and model.LABELS == ("on", "off", "reject")
        and base.model.HOLD == (0, 7, 14, 21, 28, 35)
        and data.endpoint.CROSS >= data.endpoint.ACTIVE,
        "wn5_protocol",
    )
    return dict(
        plans=PLANS,
        files={
            name: exp.digest(exp.LAB / ("wake_complete_" + name + ".py"))
            for name in PARTS
        },
        base=old.source(),
        extra=bank._source(),
    )


def pin(value):
    require(type(value) is str and re.fullmatch("[0-9a-f]{64}", value), "wn5_pin")
    return value


def directory(root, idx):
    require(type(idx) is int and idx in (1, 2), "wn5_index")
    store.private(root, folder=True)
    return root / f"wn5-fit{idx}"


def files(root, idx, digest):
    folder = directory(root, idx)
    store.private(folder, folder=True)
    require({p.name for p in folder.iterdir()} == {REPORT, BLOB}, "wn5_layout")
    raw = store.locked(folder / REPORT, pin(digest))
    r = store.record(raw, "wn5_record")
    weights = store.locked(folder / BLOB, pin(r["weights"]))
    require(len(weights) == model.SIZE, "wn5_size")
    return {REPORT: raw, BLOB: weights}


def _report(git, runner, samples, inventory, raw, history, summary):
    require(
        type(git) is str
        and re.fullmatch("[a-f0-9]{40}", git)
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
        "wn5_fit",
    )
    return encode(
        dict(
            schema="nexa-synthetic-wn5-fit-v1",
            synthetic_only=True,
            production_authorized=False,
            independent_validation=False,
            producer=git,
            source=runner,
            versions=base.VERSIONS,
            threads=2,
            inputs=dict(
                wn5x=pin(samples),
                wn5x_git=GENERATOR,
                wn2=base.PCM,
                wn2_git=base.BANK_GIT,
                wla2=base.pairs.WLA2,
                wla2_git=base.pairs.ORIGIN,
            ),
            hold=dict(base=base.model.HOLD, extra=data.HOLD),
            labels=model.LABELS,
            threshold=data.CUT,
            epochs=model.EPOCHS,
            batch=model.BATCH,
            seed=model.SEED,
            inventory=inventory,
            weights=sha(raw),
            objective=history,
            diagnostic=summary,
        )
    )


def _diagnose(torch, split, raw):
    net, params = model.restore(torch, raw)
    require(model.dump(params, net) == raw, "wn5_restore")
    return (net, params), data.diagnostic(
        split, lambda x: model.classify(torch, net, params, x)
    )


def _unchanged(root, runner):
    require(
        source() == runner
        and exp.digest(root / "assets/models/vad/silero_vad.onnx")
        == runner["base"]["vad"],
        "wn5_changed",
    )


def verified(torch, root, digest, producer, samples, *, replica=1):
    directory(root, replica)
    before = source()
    packs = [files(root, i, digest) for i in (1, 2)]
    require(packs[0] == packs[1], "wn5_replication")
    pack = packs[replica - 1]
    history = store.record(pack[REPORT], "wn5_read")["objective"]
    split = data.prepare(root, pin(samples), GENERATOR)
    pair, summary = _diagnose(torch, split, pack[BLOB])
    require(
        pack[REPORT]
        == _report(
            producer, before, samples, split.inventory, pack[BLOB], history, summary
        )
        and packs == [files(root, i, digest) for i in (1, 2)],
        "wn5_mismatch",
    )
    _unchanged(root, before)
    return pair, split.exposures, split.windows


def run(torch, root, idx, samples):
    folder = directory(root, idx)
    require(not os.path.lexists(folder), "wn5_occupied")
    runner = source()
    git = exp.source()
    split = data.prepare(root, pin(samples), GENERATOR)
    print("WN5 usable", len(split.train), len(split.held), file=sys.stderr, flush=True)
    raw, history = model.learn(torch, split.train, split.held, progress=base.progress)
    _, summary = _diagnose(torch, split, raw)
    report = _report(
        git["git"], runner, samples, split.inventory, raw, history, summary
    )
    base.bank(root)
    bank.verified(root, samples, GENERATOR)
    _unchanged(root, runner)
    require(exp.source() == git, "wn5_source")
    digest = sha(report)
    pack = {REPORT: report, BLOB: raw}
    store.store_new(root, folder, pack)
    require(files(root, idx, digest) == pack, "wn5_publish")
    return digest


def main(argv=None):
    p = exp.Parser(description=__doc__, allow_abbrev=False)
    p.add_argument("root", type=Path)
    p.add_argument("--bank", required=True)
    p.add_argument("--producer")
    modes = p.add_mutually_exclusive_group(required=True)
    modes.add_argument("--replica", type=int, choices=(1, 2))
    modes.add_argument("--verify")
    modes.add_argument("--preflight", action="store_true")
    args = p.parse_args(argv)
    os.umask(0o077)
    try:
        require((args.verify is None) == (args.producer is None), "wn5_args")
        pin(args.bank)
        torch = base.runtime()
        if args.preflight:
            before = source()
            split = data.prepare(args.root, args.bank, GENERATOR)
            _unchanged(args.root, before)
            print(sha(encode(before)), sha(encode(split.inventory)))
        elif args.verify is not None:
            verified(torch, args.root, args.verify, args.producer, args.bank)
            print(args.verify)
        else:
            print(run(torch, args.root, args.replica, args.bank))
    except (Exception, KeyboardInterrupt) as e:
        safe = isinstance(e, exp.Invalid) and re.fullmatch(
            r"wn5[a-z]?_[a-z0-9_]{1,32}", str(e)
        )
        print(str(e) if safe else "wn5_failed", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, exp.terminate)
    sys.exit(main())
