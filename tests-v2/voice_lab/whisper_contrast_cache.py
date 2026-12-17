"""WLA2. Authenticate both synthetic banks, cache only the new representations."""

from __future__ import annotations

import os
from pathlib import Path
import re
import shutil
import signal
import sys

import experiment as exp
from experiment import require
import factor_reads as fa
from fresh_bank import publish
from hybrid_run import encode, sha
import measure
import profile_stage as stage
import spanish_adapter_inputs as data
import whisper_cache as base
import whisper_contrast_bank as bank
import whisper_contrast_fit as fit

PLAN = "91bb5ecdeaea893843440a3e64c45f8fcc7f4254ea69879cf4ddc5c3a454121a"
ORIGINAL = "b5d5af7bec1f1d1b185cf7f7f7788ede5fedf9e4c36f3176da6e5f7d2d32bc68"
ORIGINAL_COMMIT = "2df188835c3eef0feef76fe73687351d8d1d3c78"
REPLICA = "68e55aed209e1ac7670a489db11b77db46edc2ca173d741fb37505a741cdd56b"
REPLICA_COMMIT = "97f3b890f36f2914d522b498a523a971f56edaff"
FIRST = "wla-enc1"
N = 2160
SIGNALS = "391c7f6606bb75b98766597efb2c788943aaad4b2672fbab9dab51c9b2d73a9b"
PADDING = "1f3757d3503a74d7d3b771a631a06207af05886ee241295c0218c404b430f84f"


def _source():
    source = base._source()
    names = (
        "WHISPER_CONTRAST_FIT.md",
        "whisper_contrast_cache.py",
        "whisper_contrast_fit.py",
        "measure.py",
    )
    files = {name: exp.digest(exp.LAB / name) for name in names}
    require(files["WHISPER_CONTRAST_FIT.md"] == PLAN, "wla2_protocol")
    return dict(**source, supplemental=files, synthesis=bank._source())


def _destination(root, folder):
    stage.private(root, folder=True)
    require(
        folder.parent == root and re.fullmatch(r"wla2-enc[1-9][0-9]{0,2}", folder.name),
        "wla2_path",
    )


def _unique(pcm, pads):
    require(len(pcm) == len(pads) == N, "wla2_rows")
    keys = data._keys(pcm)
    signals = set()
    for audio, pad, key in zip(pcm, pads, keys, strict=True):
        require(
            type(pad) is int
            and 0 <= pad < data.FRAME
            and audio.size > pad
            and audio.size % data.FRAME == 0
            and not audio[audio.size - pad :].any(),
            "wla2_padding",
        )
        raw = sha(audio[: audio.size - pad])
        require(signals.isdisjoint((raw, key)), "wla2_repeat")
        signals.update((raw, key))
    return signals, keys


def _overlap(train, test, signals, pads, texts):
    first, _ = _unique(train[0], train[3]["padding_samples"])
    second, keys = _unique(signals, pads)
    require(second.isdisjoint(first) and second.isdisjoint(test.keys), "wla2_leak")

    def phrases(lines):
        return {tuple(measure.words(x)) for x in lines}

    require(phrases(train[1]).isdisjoint(phrases(texts)), "wla2_phrase")
    banks = {}
    for suite, count in data.SIZES.items():
        rows = [r for r in test.rows if r["suite"] == suite]
        require(len(rows) == count, "wla2_suite")
        stats = data._comparisons(rows, texts, suite)
        require(
            stats["normalized_text"]["waves"] == 0 and stats["text"]["waves"] == 0,
            "wla2_text",
        )
        banks[suite] = stats
    return keys, dict(banks=banks, original_and_padded=len(second), pcm=0, old_text=0)


def _pair(root):
    left, right = (
        bank.verified(root, root / name, REPLICA, REPLICA_COMMIT)
        for name in bank.OUTPUTS
    )
    require(len(left) == N and left == right, "wla2_contrast")
    return left


def _inventory(root, *, full):
    train, test, ledger = base.from_cache(
        root, root / FIRST, ORIGINAL, ORIGINAL_COMMIT, full=full
    )
    rows = _pair(root)
    signals, pads = map(tuple, zip(*(data._padded(raw) for _, raw in rows)))
    texts = tuple(e.line.text for e, _ in rows)
    reject = tuple(e.line.label == "reject" for e, _ in rows)
    words, mask = train[1] + texts, train[2] + reject
    require(
        len(words) == len(mask) == fit.SIZE
        and sha(encode((words, mask))) == fit.TRAINING,
        "wla2_labels",
    )
    keys, overlap = _overlap(train, test, signals, pads, texts)
    require(
        (sha(encode(keys)), sha(encode(pads))) == (SIGNALS, PADDING), "wla2_inventory"
    )
    expected = dict(
        schema="wla2-synthetic-extra-v1",
        plan=PLAN,
        vp1=dict(
            header=ORIGINAL,
            producer=ORIGINAL_COMMIT,
            train=base.TRAIN,
            evaluation=base.EVAL,
        ),
        contrast=dict(header=REPLICA, producer=REPLICA_COMMIT, grid=bank.GRID),
        training=fit.TRAINING,
        pcm=sha(encode(keys)),
        padding=sha(encode(pads)),
        overlap=overlap,
        rows=N,
        shape=list(base.SHAPE),
        dtype="<f2",
        engine=fa.nbest.MODEL,
        weights=fa.si.TURBO,
        synthetic_only=True,
        production_authorized_by_report=False,
    )
    return expected, signals, words, mask, tuple(ledger["pins"][: base.LEARN])


def _check(obj, expected, source, packages):
    meta = obj.copy()
    pins, times, samples, load = (
        meta.pop(k) for k in ("pins", "latency_ns", "samples", "load")
    )
    require(
        encode(meta) == encode(dict(expected, source=source, packages=packages))
        and type(pins) is list
        and type(times) is list
        and len(pins) == len(times) == N
        and all(type(s) is str and re.fullmatch(base.DIGEST, s) for s in pins)
        and all(type(t) is int and t > 0 for t in times)
        and type(samples) is list
        and all(
            type(row) is list and len(row) == 2 and type(row[0]) is int
            for row in samples
        )
        and [v[0] for v in samples] == list(range(0, N, 10)) + [N]
        and type(load) is dict
        and load.keys() == {"before", "ready", "load_ms"}
        and type(load["load_ms"]) in (int, float)
        and 0 < load["load_ms"] < 600000,
        "wla2_record",
    )
    fa._budget(load["before"], True)
    fa._budget(load["ready"], False)
    for _, sample in samples:
        fa._budget(sample, False)
    return tuple(pins)


def _inspect(folder, seal, expected, source, packages, *, full):
    node = stage.private(folder, folder=True)
    files = {folder / name for name in [base.HEADER, *(base._key(i) for i in range(N))]}
    require(set(folder.iterdir()) == files, "wla2_files")
    before = exp.stamps({f.name: f for f in files})
    body = stage.locked(folder / base.HEADER, seal)
    obj = stage.record(body, "wla2_header")
    require(type(obj) is dict and encode(obj) == body, "wla2_encoding")
    pins = _check(obj, expected, source, packages)
    for i in range(N):
        if full:
            base.fetch(folder, pins, i)
        else:
            require(
                stage.private(folder / base._key(i)).st_size == base.SIZE, "wla2_size"
            )
    require(
        os.path.samestat(node, stage.private(folder, folder=True))
        and set(folder.iterdir()) == files
        and exp.stamps({f.name: f for f in files}) == before
        and stage.locked(folder / base.HEADER, seal) == body,
        "wla2_changed",
    )
    return pins


def _lookup(first, original, extra, added):
    """Bind only training pins, never the WLA1 evaluation suffix."""
    require(
        type(original) is tuple
        and type(added) is tuple
        and len(original) == base.LEARN
        and len(added) == N,
        "wla2_boundary",
    )

    def fetch(i):
        require(type(i) is int and 0 <= i < base.LEARN + N, "wla2_index")
        if i < base.LEARN:
            return base.fetch(first, original, i)
        return base.fetch(extra, added, i - base.LEARN)

    return fetch


def training(root, folder, pin, producer, *, full=False):
    """Return both training scripts, mask and a bounded sealed index reader."""
    _destination(root, folder)
    require(
        type(pin) is str
        and re.fullmatch(base.DIGEST, pin)
        and type(producer) is str
        and re.fullmatch("[0-9a-f]{40}", producer)
        and type(full) is bool,
        "wla2_producer",
    )
    source = _source()
    packages = fa._packages()
    expected, _, words, mask, original = _inventory(root, full=full)
    pins = _inspect(
        folder, pin, expected, dict(source, git=producer), packages, full=full
    )
    require(source == _source() and packages == fa._packages(), "wla2_drift")
    return words, mask, _lookup(root / FIRST, original, folder, pins)


def run(root, folder, seal=None):
    _destination(root, folder)
    source = _source()
    packages = fa._packages()
    if seal is not None:
        training(root, folder, seal, source["git"], full=True)
        return seal
    require(
        not os.path.lexists(folder)
        and shutil.disk_usage(root).free > base.SIZE * N + (60 << 30),
        "wla2_capacity",
    )
    stamps = fa.si.weights(root)
    expected, signals, *_ = _inventory(root, full=True)
    fa._environment()
    model, load = fa._model(root)
    require(
        model.model.n_mels == 128 and model.feature_extractor.hop_length == 160,
        "wla2_geometry",
    )
    with stage.pending(root, folder) as tmp:
        rows = base._rows(tmp, signals, model)
        del model
        raw = encode(
            dict(**expected, source=source, packages=packages, load=load, **rows)
        )
        pin = sha(raw)
        publish(tmp / base.HEADER, raw)
        _inspect(tmp, pin, expected, source, packages, full=True)
        require(
            stamps == fa.si.weights(root)
            and _inventory(root, full=False)[0] == expected
            and source == _source()
            and packages == fa._packages(),
            "wla2_drift",
        )
    _inspect(folder, pin, expected, source, packages, full=False)
    return pin


def main(argv=None):
    parser = exp.Parser(description=__doc__, allow_abbrev=False)
    parser.add_argument("root", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--seal")
    args = parser.parse_args(argv)
    try:
        print(run(args.root, args.folder, args.seal))
    except (Exception, KeyboardInterrupt):
        print("wla2_cache_failed", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, exp.terminate)
    sys.exit(main())
