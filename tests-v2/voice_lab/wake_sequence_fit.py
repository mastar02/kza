"""WN2. Fit a fixed CPU-only CTC model twice on sealed synthetic inputs."""

from __future__ import annotations

import math
import os
from pathlib import Path
import re
import signal
import sys

import numpy as np

import experiment as exp
from experiment import require
from hybrid_run import encode, sha
import profile_stage as store
import wake_sequence_model as model
import wake_sequence_pairs as pairs

PLAN = "dadcb47f036296b48a7f832d7a3a9a0960a63dbf927120d6fc2da7583e5c9aa3"
PCM = "2a8b9531bb8e5ed29c7d34b27a4675ddf87db77cbb7f6524b77213e836d4f5cc"
BANK_GIT = "51e8dc59ef9d949ae82df86d21e5b28485feb18e"
BLOB, REPORT = "parameters.f32le", "fit.json"
REPLICAS = ("wn2-fit1", "wn2-fit2")
VERSIONS = {"numpy": "2.5.5", "torch": "2.15.0+cpu"}


def runtime():
    require(
        os.environ.get("CUDA_VISIBLE_DEVICES") == ""
        and os.environ.get("HF_HUB_OFFLINE") == "1",
        "wn2_offline",
    )
    import torch

    require(
        np.__version__ == VERSIONS["numpy"]
        and str(torch.__version__) == VERSIONS["torch"]
        and torch.version.cuda is None,
        "wn2_runtime",
    )
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    require(
        torch.get_default_dtype() == torch.float32
        and torch.empty(0).device.type == "cpu",
        "wn2_precision",
    )
    return torch


def source():
    require(exp.digest(exp.LAB / "WAKE_SEQUENCE_CTC.md") == PLAN, "wn2_protocol")
    files = (
        "wake_sequence_model",
        "wake_sequence_decode",
        "wake_sequence_fit",
        "mel_causal",
    )
    return dict(
        protocol=PLAN,
        inputs=pairs._source(),
        files={f: exp.digest(exp.LAB / (f + ".py")) for f in files},
    )


def bank(root):
    extra = pairs.verified(root, PCM, BANK_GIT)
    base = pairs.base
    initial = base.verified(root, root / base.OUTPUTS[0], pairs.WLA2, pairs.ORIGIN)
    require(len(extra) == 1080 and len(initial) == 2160, "wn2_rows")
    return (*initial, *extra)


def data(root):
    train, held = model.partition(bank(root))
    require(len(train) == 2916 and len(held) == 324, "wn2_split")
    return train, held


def report(producer, runner, raw, history, internal):
    require(
        re.fullmatch(r"[0-9a-f]{40}", producer)
        and type(history) is list
        and len(history) == model.EPOCHS
        and all(
            type(v) is list
            and len(v) == 2
            and all(type(x) is float and math.isfinite(x) and x >= 0 for x in v)
            for v in history
        ),
        "wn2_history",
    )
    return encode(
        dict(
            schema="nexa-synthetic-wn2-fit-v1",
            production_authorized=False,
            producer=producer,
            versions=VERSIONS,
            source=runner,
            wla2=pairs.WLA2,
            wn2=PCM,
            bank_git=BANK_GIT,
            seed=model.SEED,
            alphabet=model.dec.TOKENS,
            held_groups=model.HOLD,
            train=2916,
            held=324,
            epochs=model.EPOCHS,
            batch=model.BATCH,
            threads=2,
            weights=dict(sha256=sha(raw), bytes=len(raw)),
            objective=history,
            held_final=internal,
        )
    )


def files(root, idx, pin):
    require(type(idx) is int and idx in (1, 2), "wn2_replica")
    require(type(pin) is str and re.fullmatch("[0-9a-f]{64}", pin), "wn2_fit_pin")
    out = root / REPLICAS[idx - 1]
    store.private(root, folder=True)
    store.private(out, folder=True)
    require({f.name for f in out.iterdir()} == {BLOB, REPORT}, "wn2_files")
    proof = store.locked(out / REPORT, pin)
    r = store.record(proof, "wn2_fit_report")
    return proof, store.locked(out / BLOB, r["weights"]["sha256"])


def verified(torch, root, pin, producer, replicas=(1, 2)):
    require(replicas in ((1,), (2,), (1, 2)), "wn2_replicas")
    runner = source()
    snapshot = [files(root, i, pin) for i in replicas]
    proof, raw = snapshot[0]
    require(all(p == (proof, raw) for p in snapshot), "wn2_drift")
    record = store.record(proof, "wn2_fit_report")
    # Internal predictions are re-measured. Losses are authenticated by
    # the external pin and proved repeatable only by the second fit.
    params, net = model.restore(torch, raw)
    _, held = data(root)
    internal = model.internal(torch, net, params, held)
    require(
        report(producer, runner, raw, record["objective"], internal) == proof
        and source() == runner
        and [files(root, i, pin) for i in replicas] == snapshot,
        "wn2_fit_changed",
    )
    return params, net


def progress(epoch, train, check):
    print(
        f"epoch {epoch:02} train={train:.6f} held={check:.6f}",
        file=sys.stderr,
        flush=True,
    )


def run(torch, root, idx):
    require(type(idx) is int and idx in (1, 2), "wn2_replica")
    store.private(root, folder=True)
    out = root / REPLICAS[idx - 1]
    require(not os.path.lexists(out), "wn2_new")
    identity = exp.source()
    runner = source()
    train, held = data(root)
    raw, history = model.learn(torch, train, held, progress=progress)
    params, net = model.restore(torch, raw)
    internal = model.internal(torch, net, params, held)
    proof = report(identity["git"], runner, raw, history, internal)
    bank(root)
    require(identity == exp.source() and runner == source(), "wn2_source_changed")
    store.store_new(root, out, {BLOB: raw, REPORT: proof})
    require(files(root, idx, sha(proof)) == (proof, raw), "wn2_publish")
    return sha(proof)


def main(argv=None):
    p = exp.Parser(description=__doc__, allow_abbrev=False)
    p.add_argument("root", type=Path)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--replica", type=int, choices=(1, 2))
    mode.add_argument("--verify")
    mode.add_argument("--preflight", action="store_true")
    p.add_argument("--producer")
    args = p.parse_args(argv)
    os.umask(0o077)
    try:
        require((args.verify is None) == (args.producer is None), "wn2_args")
        torch = runtime()
        if args.preflight:
            data(args.root)
            print(sha(encode(source())))
        elif args.verify is not None:
            verified(torch, args.root, args.verify, args.producer)
            print(args.verify)
        else:
            print(run(torch, args.root, args.replica))
    except (Exception, KeyboardInterrupt) as exc:
        code = (
            str(exc)
            if isinstance(exc, exp.Invalid)
            and re.fullmatch("wn2_[a-z0-9_]{1,40}", str(exc))
            else "wn2_failure"
        )
        print(code, file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, exp.terminate)
    sys.exit(main())
