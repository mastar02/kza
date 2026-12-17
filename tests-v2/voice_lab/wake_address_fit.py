"""WN4. Two local arms, two independent fits and a fixed internal diagnostic."""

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
import wake_address_data as data
import wake_address_model as model
import wake_sequence_fit as base

PLANS = {
    "WAKE_ADDRESS.md": "c3691cff6e089d3b5ba0ae9faa0f16db5a9aca925f2c8a5535efd77f8c8a403c",
    "WAKE_ADDRESS_AUGMENT.md": "b608c08e5f78df5d9068a48be07baffb47574cf6be9af692f47bcf0d0e0fa76a",
}
FILES = (
    "wake_address_fit",
    "wake_address_data",
    "wake_address_model",
    "wake_address_augment",
    "wake_address_front",
    "wake_contrast",
    "peer_voice",
    "adapt_window",
)
REPORT = "fit.json"
BLOBS = {arm: arm + ".f32le" for arm in data.ARMS}


def source():
    require(all(exp.digest(exp.LAB / k) == v for k, v in PLANS.items()), "wn4_plans")
    return dict(
        plans=PLANS,
        inputs=base.source(),
        files={n: exp.digest(exp.LAB / (n + ".py")) for n in FILES},
        vad=data.front.hf.VAD,
        ort=data.front.ORT,
    )


def _dir(root, idx):
    require(type(idx) is int and idx in (1, 2), "wn4_replica")
    store.private(root, folder=True)
    return root / f"wn4-fit{idx}"


def files(root, idx, pin):
    require(type(pin) is str and re.fullmatch("[a-f0-9]{64}", pin), "wn4_fit_id")
    folder = _dir(root, idx)
    store.private(folder, folder=True)
    require(
        {p.name for p in folder.iterdir()} == {REPORT, *BLOBS.values()}, "wn4_files"
    )
    proof = store.locked(folder / REPORT, pin)
    doc = store.record(proof, "wn4_report")
    raw = {REPORT: proof}
    for arm, name in BLOBS.items():
        digest = doc["arms"][arm]["weights"]
        require(
            type(digest) is str and re.fullmatch("[a-f0-9]{64}", digest),
            "wn4_weight_id",
        )
        raw[name] = store.locked(folder / name, digest)
        require(len(raw[name]) == model.SIZE, "wn4_size")
    return raw


def _report(git, runner, inventory, records):
    require(type(git) is str and re.fullmatch("[0-9a-f]{40}", git), "wn4_git")
    require(set(records) == set(data.ARMS), "wn4_arms")
    for arm in records.values():
        history = arm["objective"]
        require(
            type(history) is list
            and len(history) == model.EPOCHS
            and all(
                type(row) is list
                and len(row) == 2
                and all(type(x) is float and math.isfinite(x) and x >= 0 for x in row)
                for row in history
            ),
            "wn4_history",
        )
    return encode(
        dict(
            schema="nexa-synthetic-wn4-fit-v1",
            synthetic_only=True,
            production_authorized=False,
            independent_validation=False,
            producer=git,
            runner=runner,
            versions=base.VERSIONS,
            wla2=base.pairs.WLA2,
            wn2=base.PCM,
            seed=model.SEED,
            held_groups=base.model.HOLD,
            epochs=model.EPOCHS,
            batch=model.BATCH,
            threshold=data.CUT,
            threads=2,
            labels=data.DIRECT,
            inventory=inventory,
            arms=records,
        )
    )


def _inspect(torch, split, raw, history):
    params, net = model.restore(torch, raw)
    internal = data.internal(split, lambda x: model.classify(torch, net, params, x))
    return (params, net), dict(weights=sha(raw), objective=history, diagnostic=internal)


def verified(torch, root, pin, producer, *, replica=1):
    _dir(root, replica)
    runner = source()
    packs = [files(root, i, pin) for i in (1, 2)]
    require(packs[0] == packs[1], "wn4_replication")
    pack = packs[replica - 1]
    r = store.record(pack[REPORT], "wn4_report")
    split = data.prepare(root)
    records = {}
    nets = {}
    for arm, name in BLOBS.items():
        nets[arm], records[arm] = _inspect(
            torch, split, pack[name], r["arms"][arm]["objective"]
        )
    require(
        _report(producer, runner, split.inventory, records) == pack[REPORT]
        and source() == runner
        and packs == [files(root, i, pin) for i in (1, 2)],
        "wn4_changed",
    )
    return nets, split.exposures


def run(torch, root, idx):
    out = _dir(root, idx)
    require(not os.path.lexists(out), "wn4_new")
    identity = exp.source()
    runner = source()
    split = data.prepare(root)
    records = {}
    pack = {}
    for arm, name in BLOBS.items():
        print(
            "WN4",
            arm,
            "usable",
            len(split.train[arm]),
            len(split.held),
            file=sys.stderr,
            flush=True,
        )
        raw, history = model.learn(
            torch, split.train[arm], split.held, progress=base.progress
        )
        _, records[arm] = _inspect(torch, split, raw, history)
        pack[name] = raw
    pack[REPORT] = _report(identity["git"], runner, split.inventory, records)
    base.bank(root)
    require(
        exp.digest(root / "assets/models/vad/silero_vad.onnx") == runner["vad"]
        and exp.source() == identity
        and source() == runner,
        "wn4_sources",
    )
    pin = sha(pack[REPORT])
    store.store_new(root, out, pack)
    require(files(root, idx, pin) == pack, "wn4_publish")
    return pin


def main(argv=None):
    p = exp.Parser(description=__doc__, allow_abbrev=False)
    p.add_argument("root", type=Path)
    modes = p.add_mutually_exclusive_group(required=True)
    modes.add_argument("--replica", type=int, choices=(1, 2))
    modes.add_argument("--verify")
    modes.add_argument("--preflight", action="store_true")
    p.add_argument("--producer")
    a = p.parse_args(argv)
    os.umask(0o077)
    try:
        require((a.verify is None) == (a.producer is None), "wn4_args")
        torch = base.runtime()
        if a.preflight:
            print(sha(encode(source())), sha(encode(data.prepare(a.root).inventory)))
        elif a.verify is not None:
            verified(torch, a.root, a.verify, a.producer)
            print(a.verify)
        else:
            print(run(torch, a.root, a.replica))
    except (Exception, KeyboardInterrupt) as exc:
        msg = (
            str(exc)
            if isinstance(exc, exp.Invalid)
            and re.fullmatch("wn4[a-z]?_[a-z0-9_]{1,40}", str(exc))
            else "wn4_failure"
        )
        print(msg, file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, exp.terminate)
    sys.exit(main())
