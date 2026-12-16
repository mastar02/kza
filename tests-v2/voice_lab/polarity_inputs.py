"""VP1. Frozen, synthetic-only inventory shared by extraction and verification."""

import platform
from importlib.metadata import version

import contrast_names
import experiment as exp
import nbest
import phase_repeat_inputs as inv
import polarity_encoder as enc
import polarity_fit as fit
from experiment import require
from nbest import fingerprint

PINS = nbest.PINS | {"scikit-learn": "1.10.0"}
STUDY = (
    "polarity_inputs.py",
    "polarity_fit.py",
    "polarity_encoder.py",
    "polarity_probe.py",
    "polarity_score.py",
    "POLARITY_PROBE.md",
    "POLARITY_SCORE.md",
    "third_vote_report.py",
)
COUNT = fit.TRAIN + sum(inv.COUNTS.values())


def snapshot():
    import polarity_corpus

    src = inv.source()
    for file in STUDY:
        src["runners"]["tests-v2/voice_lab/" + file] = exp.digest(exp.LAB / file)
    packages = {
        k: version(k)
        for k in (*PINS, "numpy", "scipy", "threadpoolctl", "soundfile", "psutil")
    }
    require(all(packages[k] == v for k, v in PINS.items()), "vp_packages")
    return dict(
        source=src,
        producer=polarity_corpus.source(),
        packages=packages,
        python=platform.python_version(),
        cpu=platform.machine(),
    )


def files(root, split):
    require(split in inv.COUNTS, "vp_split")
    if split == "controls":
        return root / "ctc-controls", root / "rc24cn-plain/run.json", inv.PINS[split]
    return root / split, root / f"h90-native-{split}/run.json", inv.PINS[split]


def clean(path):
    require(
        path.is_absolute() and path == exp.outside(path) and "blind" not in path.parts,
        "vp_location",
    )
    return path


def locations(root, bank, *outputs):
    clean(root)
    clean(bank)
    require(root.is_dir() and bank.is_dir(), "vp_inputs")
    # Direct children of the lab are allowed. Never create product files in
    # a pinned source, a previous result or a model directory.
    reserved = [bank, root / "assets"]
    for split in inv.COUNTS:
        waves, path, _ = files(root, split)
        reserved.extend((waves, path.parent))
    for path in outputs:
        clean(path)
        require(
            not root.is_relative_to(path)
            and all(
                not path.is_relative_to(old) and not old.is_relative_to(path)
                for old in reserved
            ),
            "vp_overlap",
        )
        reserved.append(path)


def training(bank, pin):
    import numpy as np
    import polarity_corpus

    rows = polarity_corpus.verified(bank, pin)
    labels, items, anchors = [], [], []
    for key, y, v, template, raw in rows:
        pcm = np.frombuffer(raw, dtype="<i2").astype("<f4") / np.float32(32768)
        sha = enc.signal_digest(pcm)
        labels.append((y, v, template))
        items.append((sha, pcm))
        anchors.append((key, y, v, template, sha))
    require(
        len(set(x[0] for x in anchors)) == len(set(x[0] for x in items)) == fit.TRAIN,
        "vp_duplicate_training",
    )
    fit.design(*zip(*labels, strict=True))
    return items, labels, fingerprint(anchors)


def inventory(root, bank, pin, progress):
    progress["stage"] = "environment"
    info = snapshot()
    progress["stage"] = "training"
    items, labels, training_sha = training(bank, pin)
    training_signals = {sha for sha, _ in items}
    assets = clean(root / "assets")
    options = contrast_names.decoder_options(assets, "plain")
    settings = {k: v for k, v in vars(options).items() if k != "assets"}
    refs, banks = {}, {}
    for split in inv.COUNTS:
        progress["stage"] = split
        entries, expected, meta, cases = inv.reference(
            split, files(root, split), info["source"], settings
        )
        for (actual, pcm), saved in zip(entries(), expected, strict=True):
            sha = enc.signal_digest(pcm)
            require(
                fingerprint(actual) == fingerprint(saved)
                and sha == saved["pcm_f32le_sha256"]
                and sha not in training_signals,
                "vp_reference_drift",
            )
            items.append((sha, pcm))
        refs[split] = (expected, cases)
        banks[split] = meta
    progress["stage"] = "weights"
    paths = exp.artifact_files(options, {})
    for path in paths.values():
        clean(path)
    weights = exp.fingerprint(paths)
    require(
        len(items) == COUNT
        and all(weights == {nbest.MODEL: v["model"]} for v in banks.values()),
        "vp_weights",
    )
    protocol = info | dict(
        registration="eb0cb81ec08494f107dd8db5950f0354a6812713",
        weights=weights,
        banks=banks,
        inventory_sha256=fingerprint([sha for sha, _ in items]),
        training_run=pin,
        training_sha256=training_sha,
        reference_pins=inv.PINS,
        rows=COUNT,
    )
    return items, labels, refs, protocol


def order(items):
    indices = {}
    return [indices.setdefault(sha, len(indices)) for sha, _ in items]
