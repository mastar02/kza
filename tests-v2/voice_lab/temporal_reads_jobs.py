"""HX963. Dispatch synthetic HX904 reads from a single sealed PCM schedule.

This module runs under two different import paths. WT102 must come first
for WLA1. Only the current checkout may construct the bank and the index.
An index digest is provided by the publisher, never taken from an input
file. Job receipts use flat, exclusive publications under the private root.
"""

import argparse
import os
from pathlib import Path
import re

import experiment as exp
from experiment import Invalid, require
from hybrid_run import encode, sha
from lost_inventory import revision
import profile_stage as stage
import temporal_reads_pcm as pcm

_HERE = Path(__file__).absolute().parent
_STEM = "hx904-"
_SIZE = 1204
_ORDERS = ("forward", "reverse")
_PLAN = "556b58409fa472e2234b3f0d459ed961a651ee34345644cf69c65f41d2e77c9e"


def _pin(value):
    return type(value) is str and re.fullmatch("[0-9a-f]{64}", value)


def _owned(module, name):
    path = getattr(module, "__file__", None)
    require(
        type(path) is str
        and Path(path) == _HERE / name
        and Path(path).resolve(strict=True) == Path(path),
        "hx963_modules",
    )


def _source():
    _owned(pcm, "temporal_reads_pcm.py")
    files = (
        "TEMPORAL_READS.md",
        "temporal_reads_bank.py",
        "temporal_reads_pcm.py",
        "temporal_reads_jobs.py",
        "temporal_reads_nano.py",
        "temporal_reads_wla.py",
    )
    pins = {name: exp.digest(_HERE / name) for name in files}
    require(pins[files[0]] == _PLAN, "hx963_plan")
    return dict(git=revision(_HERE.parents[1]), code=pins)


def _base(root, tag):
    require(
        isinstance(root, Path)
        and root.is_absolute()
        and type(tag) is str
        and re.fullmatch("[a-z][a-z0-9]{0,30}", tag),
        "hx963_target",
    )
    stage.private(root, folder=True)
    return root / (_STEM + tag)


def _file(folder, name, pin):
    require(_pin(pin), "hx963_pin")
    stage.private(folder, folder=True)
    require({p.name for p in folder.iterdir()} == {name}, "hx963_folder")
    raw = stage.locked(folder / name, pin)
    item = stage.record(raw, "hx963_document")
    require(type(item) is dict and raw == encode(item), "hx963_document")
    return item


def _jobs(rows):
    """Do not import the Nano runtime when attesting a WT102 schedule."""
    keys = [k for k, *_, a, b in rows if (b - a) % 1280 == 0]
    return [f"wla-{order}" for order in _ORDERS] + [
        f"nano-{i:03d}" for i in range((len(keys) + 221) // 222)
    ]


def _schedule(tag, manifest, binding, rows):
    require(
        type(manifest) is dict
        and manifest.get("schema") == "nexa-synthetic-hx927-v1"
        and manifest.get("synthetic_only") is True
        and manifest.get("independent_validation") is False
        and manifest.get("production_authorized_by_report") is False
        and manifest.get("physical_actions_measured") is False
        and type(manifest.get("waves")) is int
        and manifest["waves"] == _SIZE
        and type(manifest.get("positions")) is int
        and manifest["positions"] == 9 * _SIZE
        and type(manifest.get("unique_clips")) is int
        and type(rows) is list
        and manifest["unique_clips"] == len(rows)
        and type(manifest.get("publications")) is int
        and manifest["publications"] >= len(rows)
        and _pin(binding)
        and binding == sha(encode(manifest)),
        "hx963_manifest",
    )
    pcm._plan(rows, manifest.get("rows_sha256"))
    return dict(
        schema="nexa-synthetic-hx963-v1",
        tag=tag,
        source=_source(),
        manifest=manifest,
        binding=binding,
        rows=rows,
        jobs=_jobs(rows),
    )


def schedule(root, tag, index):
    """Reconstruct the complete schedule before selecting a reader."""
    doc = _file(_base(root, tag), "index.json", index)
    require(
        doc == _schedule(tag, doc.get("manifest"), doc.get("binding"), doc.get("rows"))
        and doc["jobs"] == _jobs(doc["rows"]),
        "hx963_index",
    )
    return doc


def _load(root, doc):
    return pcm.load(root, doc["rows"], doc["manifest"]["rows_sha256"])


def _document(tag, bank):
    import temporal_reads_bank as current

    require(exp.LAB == _HERE, "hx963_modules")
    _owned(current, "temporal_reads_bank.py")
    require(type(bank) is current.Bank, "hx963_bank")
    return encode(_schedule(tag, bank.manifest(), bank.binding(), bank.rows))


def publish(root, tag, bank):
    """Called with a newly reopened HX927 bank after checking both campaigns."""
    folder = _base(root, tag)
    raw = _document(tag, bank)
    _load(root, stage.record(raw, "hx963_index"))
    require(_document(tag, bank) == raw, "hx963_changed")
    stage.store_new(root, folder, {"index.json": raw})
    index = sha(raw)
    require(encode(schedule(root, tag, index)) == raw, "hx963_changed")
    return index


def bound(root, tag, bank, index):
    doc = schedule(root, tag, index)
    require(encode(doc) == _document(tag, bank), "hx963_changed")
    return doc


def _path(root, tag, job):
    require(
        type(job) is str
        and re.fullmatch(r"(?:wla-(?:forward|reverse)|nano-[0-9]{3})", job),
        "hx963_job",
    )
    folder = _base(root, tag)
    return folder.with_name(folder.name + "-" + job)


def receipt(root, tag, job, pin):
    return _file(_path(root, tag, job), "receipt.json", pin)


def _engine(job, binary):
    if job.startswith("wla-"):
        import temporal_reads_wla as adapter

        _owned(adapter, "temporal_reads_wla.py")
        require(isinstance(binary, Path), "hx963_binary")
        return adapter, (binary,), job[4:]
    import temporal_reads_nano as adapter

    _owned(adapter, "temporal_reads_nano.py")
    require(binary is None, "hx963_binary")
    return adapter, (), int(job[5:])


def run(root, tag, index, job, *, binary=None, verify=None):
    """Acquire once, or independently replay a pinned receipt without a model."""
    doc = schedule(root, tag, index)
    folder = _path(root, tag, job)
    require(job in doc["jobs"], "hx963_job")
    if verify is None:
        require(not os.path.lexists(folder), "hx963_existing")
    else:
        require(_pin(verify), "hx963_pin")
    engine, options, order = _engine(job, binary)
    signals = _load(root, doc)
    args = root, *options, signals, index, order
    item = engine.acquire(*args) if verify is None else receipt(root, tag, job, verify)
    try:
        raw = encode(item)
    except (ValueError, TypeError, RecursionError):
        raise Invalid("hx963_document") from None
    reopened = stage.record(raw, "hx963_document")
    require(
        type(item) is dict and item == reopened and encode(reopened) == raw,
        "hx963_document",
    )
    result = engine.verify(*args, reopened)
    require(
        raw == encode(item) == encode(reopened) and doc == schedule(root, tag, index),
        "hx963_changed",
    )
    # Both the source WAVs and the actual arrays used by the adapter must
    # still correspond to the same schedule before any receipt is published.
    replay = _load(root, doc)
    require(
        list(signals) == list(replay)
        and all(
            value.dtype == replay[k].dtype
            and value.shape == replay[k].shape
            and not value.flags.writeable
            and sha(value.tobytes()) == k
            for k, value in signals.items()
        ),
        "hx963_changed",
    )
    if verify is None:
        stage.store_new(root, folder, {"receipt.json": raw})
    pin = sha(raw)
    require(
        (verify is None or pin == verify)
        and raw == encode(receipt(root, tag, job, pin)),
        "hx963_changed",
    )
    return pin, result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("tag")
    parser.add_argument("index")
    parser.add_argument("job")
    parser.add_argument("--binary", type=Path)
    parser.add_argument("--verify")
    args = parser.parse_args(argv)
    try:
        pin, result = run(**vars(args))
        if args.job.startswith("wla-"):
            print(pin, sha(encode(list(result.values()))))
        else:
            print(pin, sha(encode(result)))
    except (Invalid, OSError, ValueError):
        parser.exit(1, "HX963 rejected source or receipt\n")


if __name__ == "__main__":
    main()
