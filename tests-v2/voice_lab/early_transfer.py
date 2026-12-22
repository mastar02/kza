"""WK276-R. Repeat the initial-attack probe on four synthetic banks in shadow."""

from __future__ import annotations

import gc
import math
import os
from pathlib import Path
import resource
import sys
import time

import numpy as np

import early_token as detector
import experiment as exp
from experiment import require
from hybrid_run import encode, sha
import profile_stage as stage
import segmental_evidence as ev
import segmental_transfer as wk265

OUT = "wk276-transfer"
FILE = wk265.FILE
SCHEMA = "nexa-synthetic-early-transfer-v1"
PLAN = "6e7aa3eddf942dcf62c730c5a4925c21651423a7abf9e2a046e077eed3003709"
# Keep WK265's column identifiers for its comparison and veto code only.
COLUMNS = dict(
    p12="p12", segmental="wk276-early-token", union="first-p12-or-wk276-early-token"
)
_SOURCES = {
    "early_token.py": "1f9b766d61c40d3352e6c20d8fa046ba636d52281b24b4b4aade3a7938521848",
    "mel_causal.py": "fb7acf882dca958c76cc1d4950e74f04075172640090cc39482ba5decb91dd2d",
    "wake_alignment_store.py": "35e12c35409c710690b4914043bfd422388d91cfe869af2ba5519737b032e3b1",
    "segmental_name.py": "6a76b1552e550ad8790f174287a0a0d144c8d65e5de3f5789d5c9ad125b74284",
    "segmental_ba1.py": "c8e876ac0f9e23cce38f30a8e5b9921ea3c100f93a2fca266a9dad1ff7d6e736",
    "segmental_grid.py": "7912ad36054b162e2a08d7be97c734022ccb3d2d33fd9f27d0530e70aad983fa",
    "segmental_transfer.py": "e1bf8440b748898278ee09580e1eb83be92fb64bc782bc2097163ac5d465acf2",
    "segmental_evidence.py": "63def2ac04a6c7fc212aa112f5b712ad06f71499b21f8606a5e4f440b08f91b8",
}


def _scope(root):
    # WK265 enforces a clean checkout, private external root, CPU and NumPy ABI.
    source = wk265._scope(root)
    local = dict(source["local"])
    for name in (
        "early_token.py",
        "mel_causal.py",
        "wake_alignment_store.py",
        "early_transfer.py",
    ):
        local[name] = exp.digest(exp.LAB / name)
    require(
        all(local.get(k) == v for k, v in _SOURCES.items())
        and Path(detector.__file__) == exp.LAB / "early_token.py"
        and exp.digest(exp.LAB / "EARLY_TOKEN.md") == detector._PLAN == PLAN,
        "wk276_sources",
    )
    return {
        **source,
        "local": local,
        "recipe": {**source["recipe"], "EARLY_TOKEN.md": PLAN},
    }


def _fit(root):
    store = wk265.alignment
    for hold in (store.fit.model.HOLD, detector.wk262.HOLD, detector.HOLD, ev.HOLD):
        require(
            type(hold) is tuple
            and all(type(g) is int for g in hold)
            and hold == (0, 7, 14, 21, 28, 35),
            "wk276_origin",
        )
    bank, spans, info = store.load(root, wk265.TIMING, wk265.ORIGIN)
    require(type(info["aligned"]) is int and info["aligned"] == 3240, "wk276_origin")
    train, held = ev.partition(bank, spans)
    then = time.perf_counter_ns()
    model, report = detector.fit(bank, spans)
    elapsed = time.perf_counter_ns() - then
    digest = model.fingerprint()
    folds = report["oof"]["folds"]
    calibration = report["calibration"]
    require(
        report["schema"] == "nexa-synthetic-early-token-v1"
        and report["protocol_sha256"] == PLAN
        and report["synthetic_only"] is True
        and report["production_authorized_by_report"] is False
        and report["independent_validation"] is False
        and wk265._pin(digest)
        and encode(report["model"]) == encode(dict(sha256=digest, parameter_bytes=2320))
        and type(report["train"]) is type(report["held"]) is int
        and report["train"] == len(train) == 2916
        and report["held"] == len(held) == 324
        and type(model.cut) is type(calibration["cut"]) is float
        and math.isfinite(model.cut)
        and model.cut == calibration["cut"] >= 0
        and encode(calibration["controls"]) == encode(dict(n=972, crossings=0))
        and type(folds) is list
        and len(folds) == 9
        and all(
            type(f["train"]) is type(f["test"]) is int
            and (f["train"], f["test"]) == (1296, 324)
            and type(f["cut"]) is float
            and 0 <= f["cut"] < math.inf
            for f in folds
        ),
        "wk276_fit",
    )
    quiet = np.frombuffer(bytes(ev.FRAME * 150 * 4), dtype=np.float32)
    require(ev._checked(model.scan(quiet), 150)[1] is None, "wk276_silence")
    require(model.fingerprint() == digest, "wk276_mutated")
    return model, report, train, held, elapsed


def _pass(root, reverse):
    import segmental_ba1
    import segmental_grid

    model, fit, train, held, fit_ns = _fit(root)
    digest = fit["model"]["sha256"]
    groups, clocks, margins = {}, {}, {}
    inventories = {"train": train}
    for name in reversed(ev.SIZES) if reverse else ev.SIZES:
        observe = ev.Observer(model, reserve=name == "reserve")
        if name == "reserve":
            result = ev.reserve(held, observe, reverse)
        elif name == "ba1":
            result = segmental_ba1.evaluate(root, observe, reverse)
        else:
            result = segmental_grid.evaluate(root, name, observe, reverse)
        wk265._validate(name, result)
        margins[name], clocks[name] = observe.finish(name)
        groups[name] = result
        inventories[name] = observe.inventory
        require(model.fingerprint() == digest, "wk276_mutated")
    evidence = dict(
        training=fit, margins=margins, groups=groups, overlap=ev.overlap(inventories)
    )
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    cost = dict(
        fit_ns=fit_ns,
        groups=clocks,
        process_peak_kib=(peak + 1023) // 1024 if sys.platform == "darwin" else peak,
    )
    return evidence, cost


def _summary(identity, a, b, costs):
    doc = wk265._summary(identity, a, b, costs)
    return {**doc, "schema": SCHEMA, "columns": dict(COLUMNS)}


def run(root, verify=None):
    """Rebuild both fits, all decisions and all vetoes. Retain the original costs."""
    source = _scope(root)
    identity = encode(source)
    out = root / OUT
    if verify is None:
        require(not os.path.lexists(out), "wk276_exists")
    else:
        raw = wk265._read(out, verify)
        expected = stage.record(raw, "wk276_json")
        require(
            type(expected) is dict
            and encode(expected) == raw
            and expected.get("schema") == SCHEMA
            and expected.get("columns") == COLUMNS
            and encode(expected.get("source")) == identity,
            "wk276_wire",
        )
    left, forward = _pass(root, False)
    gc.collect()
    right, reverse = _pass(root, True)
    require(encode(_scope(root)) == identity == encode(source), "wk276_changed")
    doc = _summary(source, left, right, dict(forward=forward, reverse=reverse))
    if verify is not None:
        # The repeat must itself have valid telemetry. Its clocks cannot replace
        # a slow initial measurement, even if they would change the veto.
        require(
            wk265._read(out, verify)
            == raw
            == encode(_summary(source, left, right, expected["cost"])),
            "wk276_replay",
        )
        return verify
    raw = encode(doc)
    require(len(raw) <= stage.LIMIT, "wk276_size")
    stage.store_new(root, out, {FILE: raw})
    pin = sha(raw)
    require(wk265._read(out, pin) == raw, "wk276_write")
    return pin


def main(argv=None):
    cli = exp.Parser(description=__doc__, allow_abbrev=False)
    cli.add_argument("root", type=Path)
    cli.add_argument("--verify", action="append")
    args = cli.parse_args(argv)
    try:
        require(args.verify is None or len(args.verify) == 1, "wk276_verify")
        print(run(args.root, args.verify[0] if args.verify else None))
        return 0
    except (Exception, KeyboardInterrupt):
        print("wk276_invalid", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
