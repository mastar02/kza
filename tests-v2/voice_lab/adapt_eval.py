"""SC2. Fit on sealed synthetic audio before reading any of four test banks."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import resource
import sys
import tempfile
from importlib import metadata
from pathlib import Path

import adapt_score
import adapt_window as window
import experiment as exp
import fresh_run as hf2
import spanish_frontend as front
from experiment import Invalid, require
from hybrid_run import encode, sha
from spanish_posterior import Timings

PLAN = "3c1805254e5474018d2a0ec4f9cc59da2ceed265"
GRAPH = "7538a9bd8140112c92c79f6c3b23da9ff5e5a900fd95e548d3924e019f82beb4"
FEATURES = "2642739433ccc4d4212db2be72eb56b1ae23ff6ddc792c341b82cfe701170f45"
BANK = "cadc9492e9891a40a5838af03d57ea81cf983348545aa686d65f6c58232b81da"
ORIGINAL = "b20e554471c186ecd73ccc5b1324313c6241b33d33731d5e3f3fa8c774de9205"
SPLITS = ("tune", "guard", "holdout", "hf2")
ARMS = ("adapted", "union", "intersection")
TRAIN = "training.json"
REPORT = "report.json"
BASE = dict(
    synthetic_only=True, opens_reserve=False, production_authorized_by_report=False
)


def identity():
    files = sorted(
        f
        for suffix in ("*.py", "ADAPT_*.md")
        for f in exp.LAB.glob(suffix)
        if not f.name.startswith("test_")
    )
    return dict(
        checkout=exp.source(),
        program=sha(encode({f.name: exp.digest(f) for f in files})),
        runtime=front.identity(),
        onnx=metadata.version("onnx"),
    )


def artifact(path, pin):
    require(
        path.resolve() == path
        and path.is_file()
        and path.stat().st_nlink == 1
        and 0 < path.stat().st_size < 16 * 2**20,
        "sc2_read",
    )
    raw = path.read_bytes()
    require(sha(raw) == pin, "sc2_pin")
    data = json.loads(raw)
    require(type(data) is dict and encode(data) == raw, "sc2_json")
    return data


def publish(path, data):
    raw = encode(data)
    pin = sha(raw)
    with tempfile.TemporaryDirectory(dir=path.parent) as d:
        staged = Path(d) / "record"
        with staged.open("xb") as f:
            os.fchmod(f.fileno(), 0o600)
            f.write(raw)
            f.flush()
            os.fsync(f.fileno())
        os.link(staged, path)
    parent = os.open(path.parent, os.O_DIRECTORY)
    try:
        os.fsync(parent)
    finally:
        os.close(parent)
    require(encode(artifact(path, pin)) == raw, "sc2_publish")
    return pin


def prepare(root, folder, pin):
    require(
        root.is_absolute()
        and root == exp.outside(root)
        and root.is_dir()
        and folder.parent == root
        and folder == exp.outside(folder)
        and re.fullmatch(r"sc2-[a-z0-9-]{1,48}", folder.name),
        "sc2_locations",
    )
    if pin is None:
        require(not folder.exists() and not folder.is_symlink(), "sc2_exists")
        folder.mkdir(mode=0o700)
        return None
    require(
        re.fullmatch(r"[a-f0-9]{64}", pin)
        and folder.is_dir()
        and set(folder.iterdir()) == {folder / TRAIN, folder / REPORT},
        "sc2_incomplete",
    )
    previous = artifact(folder / REPORT, pin)
    prior = previous["evidence"]
    artifact(folder / TRAIN, prior["training_sha256"])
    return prior


def train(root, clock):
    import adapt_name
    import numpy as np

    src = identity()
    encoder = clock.run("load", window.Encoder, root)
    require(encoder.verify()["graph"] == GRAPH, "sc2_graph")
    x, valid, tracks, inventory = clock.run(
        "activations", window.training, root / "assets", encoder
    )
    require(
        hashlib.sha256(x.astype("<f4", copy=False)).hexdigest() == FEATURES,
        "sc2_features",
    )
    x.flags.writeable = valid.flags.writeable = False
    model, report = clock.run("fit", adapt_name.fit, x, valid, tracks)
    require(model.fingerprint() == report["model"]["sha256"], "sc2_model")
    evidence = dict(
        **BASE,
        schema="sc2-training-v1",
        preregistration=PLAN,
        source=src,
        training=inventory,
        encoder=encoder.verify(),
        activations_sha256=FEATURES,
        valid=int(np.count_nonzero(valid)),
        fit=report,
    )
    require(identity() == src, "sc2_sources")
    return encoder, model, evidence


def observe(encoder, model, pcm):
    import numpy as np

    require(not pcm.flags.writeable, "sc2_mutable_input")
    t, x = encoder.window(pcm)
    value = None
    if t.valid:
        value = float(model.predict(x[None], np.array([True]))[0])
        require(math.isfinite(value), "sc2_nonfinite")
    return dict(anchor=t.anchor, decision=t.decision, margin=value)


def fresh(root, process, reverse):
    original = root / "rc36hf2eval1/compare.json"
    reference = artifact(original, ORIGINAL)
    require(
        reference["bank"] == dict(manifest_sha256=BANK, waves_sha256=hf2.WAVES)
        and reference["cases"] == 512,
        "sc2_hf_baseline",
    )
    bank = root / "rc36hf2bank1/bank"
    inputs = (
        root / "assets",
        root / "rc35lma/mel.weights",
        bank,
        BANK,
    )
    state = hf2.inventory(*inputs)
    cases, rows = {}, {}
    sequence = list(hf2.fw.grid())
    for case in reversed(sequence) if reverse else sequence:
        k = case.key
        entry = state[2][k]
        pcm = hf2.signal(bank / (k + ".wav"), case, entry)
        before = hashlib.sha256(pcm).digest()
        rows[k] = process(pcm)
        require(
            not pcm.flags.writeable and hashlib.sha256(pcm).digest() == before,
            "sc2_hf_pcm",
        )
        cases[k] = entry["metadata"]
    scores = adapt_score.summarize(cases, reference["rows"], rows)
    require(
        artifact(original, ORIGINAL) == reference and hf2.inventory(*inputs) == state,
        "sc2_hf_changed",
    )
    return dict(
        **scores,
        original_sha256=ORIGINAL,
        manifest_sha256=BANK,
        results_sha256=sha(encode(rows)),
    )


def evaluate(root, split, encoder, model, reverse):
    import adapt_grid

    clock = Timings()

    def process(pcm):
        return clock.run("window", observe, encoder, model, pcm)

    if split == "hf2":
        group = fresh(root, process, reverse)
    else:
        group = adapt_grid.evaluate(root, split, process, reverse)
    n = len(clock.pairs["window"])
    require(n == dict(tune=348, guard=576, holdout=280, hf2=512)[split], "sc2_coverage")
    return group, clock.stats()


def verdict(groups):
    require(groups.keys() == set(SPLITS), "sc2_banks")
    blocked = {a: {} for a in ARMS}
    for bank, data in groups.items():
        names = {a: "adapt" if a == "adapted" and bank == "hf2" else a for a in ARMS}
        require(
            re.fullmatch("[0-9a-f]{64}", data["results_sha256"])
            and set(data["blockers"]) == set(names.values()),
            "sc2_candidates",
        )
        for arm, alias in names.items():
            reasons = data["blockers"][alias]
            require(
                type(reasons) is list and all(type(r) is str and r for r in reasons),
                "sc2_reason",
            )
            if reasons:
                blocked[arm][bank] = reasons
    return blocked


def peak_kib():
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return (peak + 1023) // 1024 if sys.platform == "darwin" else peak


def run(root, folder, expected):
    reverse = expected is not None
    prior = prepare(root, folder, expected)
    setup = Timings()
    encoder, model, training = train(root, setup)
    training_pin = sha(encode(training))
    if reverse:
        require(training_pin == prior["training_sha256"], "sc2_refit")
    else:
        require(publish(folder / TRAIN, training) == training_pin, "sc2_precommit")
    print("training", training_pin, flush=True)
    groups, performance = {}, {}
    for split in reversed(SPLITS) if reverse else SPLITS:
        groups[split], performance[split] = evaluate(
            root, split, encoder, model, reverse
        )
        print("checked", split, flush=True)
    evidence = dict(
        **BASE,
        schema="sc2-transfer-v1",
        preregistration=PLAN,
        training_sha256=training_pin,
        groups=groups,
        blockers=verdict(groups),
    )
    require(
        model.fingerprint() == training["fit"]["model"]["sha256"]
        and encoder.verify() == training["encoder"]
        and identity() == training["source"]
        and encode(artifact(folder / TRAIN, training_pin)) == encode(training),
        "sc2_changed",
    )
    if reverse:
        require(
            encode(evidence) == encode(prior)
            and prepare(root, folder, expected) == prior,
            "sc2_order_drift",
        )
    else:
        expected = publish(
            folder / REPORT,
            dict(
                evidence=evidence,
                performance=dict(
                    setup=setup.stats(),
                    groups=performance,
                    max_rss_kib=peak_kib(),
                ),
            ),
        )
    print("report", expected)
    return expected


def main(argv=None):
    parser = exp.Parser(description=__doc__, allow_abbrev=False)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--verify", metavar="SHA256")
    args = parser.parse_args(argv)
    try:
        run(args.root, args.out, args.verify)
    except Invalid as exc:
        k = exc.args[0] if len(exc.args) == 1 else None
        print(
            k
            if type(k) is str and re.fullmatch(r"sc2_[a-z_]{1,42}", k)
            else "invalid evidence"
        )
        return 2
    except Exception:
        print("failed comparison")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
