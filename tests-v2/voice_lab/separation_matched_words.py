"""SS140. Matched-interval experiment on synthetic VD86 waves only."""

import os
from pathlib import Path
import sys

from experiment import require
import fresh_waves
from hybrid_run import encode, sha
import separation_matched_inputs as inputs
import separation_rescue_words as words

PLAN = "738e6e24174d0b300c56bbae32265ae550caaa295b16666ae2b8eedc6ef3890f"
SIDES = ("separated", "mixture")
PREVIOUS = {
    "noisy": (
        "976cb680f8c57bb71be9215a8b3d3f61676a06701c51eb390622e58a5ba4d1da",
        "ce6ca757781d2aba084331ea76eda8ce31aa8933eac20e4855037edc911611d7",
    ),
    "clean": (
        "27b82eab596d73946165757f6e7e56083da1b2a4207ec1bc1568a59b522b25fa",
        "656b178c45b7e891e9667aa37009f98b1c219ac9d14ee168fbdfe9bf93f68fda",
    ),
    "enhance": (
        "d7e8013c86721a480d5b71a764c8104f033f7c5f1a8ccca9f4c949f3811c9fe2",
        "a1a82869c1e89d7ebe9ed8e1a66210f768af909f422dec8e14c8f2c85b6aa937",
    ),
}
INDEX = words.INDEX
BASE = "b7356e4bbee4879a28d34676c70db0542f481dd0"


def context(root, arm, anchor):
    stamp, origin, identity = words.context(root, arm, anchor)
    code = words.source(
        (
            words.src,
            words.measurement,
            words.measurement.cross,
            words.policy,
            words.bank,
            words.store,
            words,
            inputs,
            fresh_waves,
            sys.modules[__name__],
        )
    )
    plan = words.exp.LAB / "SEPARATION_MATCHED.md"
    require(
        origin["checkout"] == code["checkout"]
        and origin["files"].items() <= code["files"].items()
        and plan.is_file()
        and plan.resolve() == plan
        and words.exp.digest(plan) == PLAN
        and inputs._wav is fresh_waves._wav,
        "ss140_source",
    )
    return stamp, dict(code, matched_plan=PLAN), identity


def _views(arm, anchor, bundle, source, identity):
    data, jobs, receipt = bundle
    cases, clips, _, inventory = data
    first = words.header(arm, anchor, data, source, identity)
    # The entire clip, including its gate and corroboration, stays fixed.
    # Only the waveform supplied to the primary reader may differ.
    swapped = dict(
        inventory,
        wave_sha256=receipt["wave_sha256"],
        schedule_sha256=receipt["schedule_sha256"],
    )
    other = (cases, clips, jobs, swapped)
    second = words.header(arm, anchor, other, source, identity)
    require(
        encode(receipt)
        == encode(
            dict(
                schema="nexa-ss140-inputs-v1",
                arm=arm,
                anchor=anchor,
                inventory_sha256=first["inventory"],
                wave_sha256=swapped["wave_sha256"],
                schedule_sha256=swapped["schedule_sha256"],
            )
        )
        and encode(dict(first, inventory=second["inventory"])) == encode(second),
        "ss140_bind",
    )
    manifest = dict(
        first,
        schema="nexa-ss140-asr-v1",
        previous=PREVIOUS[arm][0],
        mixed_inventory=second["inventory"],
        signal_pair=sha(encode(receipt)),
        sides=list(SIDES),
        calls_per_order=2 * len(clips),
    )
    return manifest, dict(separated=data, mixture=other)


def _files(keys):
    return [n for n, _, _ in words._blocks(keys)] + ["metrics.json"]


def _history(root, arm, data, manifest):
    # These indexes were rebuilt in their own historical checkout. Compare
    # only after binding the old corpus, settings and sources to this grid.
    prior = PREVIOUS[arm][0]
    files = words.runs._stored(
        root / ("ss132-" + arm + "-asr"), prior, False, names=_files(list(data[1]))
    )
    old = words.runs._load_pass(files[INDEX])
    code = old["source"]
    base = words.header(arm, manifest["reference"], data, code, manifest["identity"])
    require(
        code["checkout"]["git"] == BASE
        and code["files"].items() <= manifest["source"]["files"].items()
        and code["plan"] == manifest["source"]["plan"]
        and encode(dict(base, outputs=old["outputs"])) == files[INDEX],
        "ss140_prior",
    )
    return files


def _cache(folder, verify, manifest, names):
    if verify is None:
        return None
    cache = words.runs._stored(folder, verify, False, names=names)
    prior = words.runs._load_pass(cache[INDEX])
    prior.pop("outputs")
    require(encode(prior) == encode(manifest), "ss140_change")
    return cache


def _pack(side, files):
    return {side + "-" + name: raw for name, raw in files.items()}


def _unpack(side, names, files):
    return None if files is None else {n: files[side + "-" + n] for n in names}


async def process(root: Path, arm, anchor, *, acquire=None, verify=None):
    digest = words.runs.provenance.digest
    require(
        (acquire is None or digest(acquire))
        and (verify is None or (acquire is None and digest(verify))),
        "ss140_mode",
    )
    before = context(root, arm, anchor)
    folder = root / ("ss140-" + arm + "-asr")
    if acquire is not None:
        require(not os.path.lexists(folder), "ss140_new")
    bundle = inputs.load(root, arm, anchor)
    manifest, views = _views(arm, anchor, bundle, *before[1:])
    cases, clips, _, inventory = views["separated"]
    keys = list(clips)
    history = _history(root, arm, bundle[0], manifest)
    original = encode(manifest)
    require(context(root, arm, anchor) == before, "ss140_change")
    if acquire is verify is None:
        return sha(original), None
    if acquire is not None:
        require(acquire == sha(original), "ss140_preflight")

    names = _files(keys)
    cache = _cache(
        folder, verify, manifest, [s + "-" + n for s in SIDES for n in names]
    )
    _, reference = await words._series(root, bundle[0], manifest, history)
    files, passes = {}, {}
    for side in SIDES:
        result, reads = await words._series(
            root, views[side], manifest, _unpack(side, names, cache)
        )
        require(list(result) == names, "ss140_files")
        files.update(_pack(side, result))
        passes[side] = reads
    require(
        encode(_views(arm, anchor, bundle, *before[1:])[0])
        == original
        == encode(manifest)
        and _history(root, arm, bundle[0], manifest) == history
        and context(root, arm, anchor) == before,
        "ss140_change",
    )
    pin = words.seal(root, folder, manifest, files, cache, verify)
    return pin, (cases, clips, passes, inventory, reference)
