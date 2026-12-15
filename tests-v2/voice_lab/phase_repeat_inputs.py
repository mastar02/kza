"""Strict, pinned four-bank inventory for the synthetic repeatability study."""

import json
import math
from pathlib import Path
from types import SimpleNamespace

import experiment as exp
import rate_views as rate
import time_origin as origin
from experiment import require

COUNTS = dict(tune=112, guard=185, holdout=152, controls=528)
PINS = dict(
    tune="01929f9cedbfa9c95574c4aeed6dd0ab7cd1fa4e1a3a3533911997ef3df9d84c",
    guard="6b5e44be361a52c330707f33fcb55324a970bd8f8eec889715f8d4626a537bf7",
    holdout="f513f5973a49a53df23c7b532a327d426ce553ed8db82ef7074dd68b43a519dc",
    controls="86322556d02f3aa3192a16180c94d884c42e3c66dd51be52ad6f528c837c3a62",
)
CONTROL_MANIFEST = "38983081721c13b084cd6492dda8d7ff9251b50d0e3e135aae32be53bafc922c"


def source():
    src = rate.source()
    for name in (
        "time_origin.py",
        "time_origin_score.py",
        "signal_views.py",
        "TIME_ORIGIN.md",
        "phase_repeat.py",
        "phase_repeat_score.py",
        "phase_repeat_inputs.py",
        "PHASE_REPEAT.md",
    ):
        src["runners"]["tests-v2/voice_lab/" + name] = exp.digest(exp.LAB / name)
    return src


def unique(items):
    data = dict(items)
    require(len(data) == len(items), "duplicate_key")
    return data


def finite(value):
    number = float(value)
    require(math.isfinite(number), "nonfinite")
    return number


def parse(text):
    # parse_constant alone does not catch valid JSON numbers such as 1e999.
    value = json.loads(
        text, object_pairs_hook=unique, parse_float=finite, parse_constant=finite
    )
    require(type(value) is dict, "invalid_json")
    return value


def checked(path, pin):
    require(
        not path.is_symlink()
        and exp.outside(path).is_file()
        and exp.digest(path) == pin,
        "invalid_pin",
    )
    with path.open(encoding="utf8") as f:
        if path.suffix == ".jsonl":
            for line in f:
                parse(line)
        else:
            return parse(f.read())


def reference(split, params, src, settings):
    root, path, pin = params
    root, path = Path(root), Path(path)
    controls = split == "controls"
    require(
        pin == PINS[split]
        and path.name == "run.json"
        and not root.is_symlink()
        and (
            root.name not in (*rate.ctc_crops.BANKS, "blind")
            if controls
            else root.name == split
        ),
        "unexpected_inventory",
    )
    root = exp.outside(root)
    prior = checked(path, pin)
    if controls:
        require(prior["manifest_sha256"] == CONTROL_MANIFEST, "controls_manifest")
        checked(root / "manifest.json", CONTROL_MANIFEST)
        checked(path.with_name("reads.jsonl"), prior["reads_sha256"])
    else:
        checked(root / "manifest.jsonl", rate.ctc_crops.BANKS[split])
        for name in (
            "report.json",
            "reads.jsonl",
            "reads.meta.json",
            "capture.jsonl",
            "receipts.jsonl",
        ):
            checked(path.with_name(name), prior["artifacts"][name])
    pair = (path, pin)
    args = SimpleNamespace(
        bank=root, native=None if controls else pair, plain=pair if controls else None
    )
    result = rate.reference(args, src, settings)
    _, expected, info, cases = result
    require(
        info["mode"] == ("controls" if controls else "h90")
        and (cases is None) is controls
        and type(info["rows"]) is int
        and info["rows"] == len(expected) == COUNTS[split]
        and all(
            r["id"].startswith(split + "-")
            and type(r["clip"]) is int
            and r["clip"] >= 0
            and type(r["samples"]) is int
            and 0 < r["samples"] <= origin.MAX_SAMPLES
            for r in expected
        ),
        "wrong_grid",
    )
    return result


def prepare(args):
    paths = [args.assets]
    for name in COUNTS:
        root, index, sha = getattr(args, name)
        require(sha == PINS[name], "wrong_pin")
        paths.extend((Path(root), Path(index).parent))
    output = exp.outside(args.output)
    roots = [exp.outside(path) for path in paths]
    require(
        not args.output.is_symlink()
        and len(set(roots)) == len(roots)
        and all(
            not output.is_relative_to(p) and not p.is_relative_to(output) for p in roots
        ),
        "overlap",
    )
    output.mkdir(mode=0o700)
    return output
