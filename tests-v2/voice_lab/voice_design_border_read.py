"""VD54-ZR. Matched synthetic borders, including a historical extended pass."""

import os
from pathlib import Path
import re
import sys

import experiment as exp
from experiment import Invalid, require
from hybrid_run import encode, sha
import profile_stage as stage
import voice_design_bank as bank
import voice_design_border_score as score
import voice_design_borders as borders
import voice_design_capture as capture
import voice_design_cross as cross
import voice_design_pass as reader

PLAN = "fd74ee1cf182a7987946f500b91e0011b365827888a437e5cdb726ec6cc13f4a"
PINS = cross.PINS
MATCH = ("a", "pre", "pre_zero")


def _state(root, paths, old):
    require(exp.digest(exp.LAB / "VOICE_DESIGN_BORDERS.md") == PLAN, "vd54zr_plan")
    files = {
        f: exp.digest(exp.LAB / ("voice_design_" + f + ".py"))
        for f in ("borders", "border_score", "border_read", "cross", "journey")
    }
    files.update(
        {
            k: exp.digest(exp.LAB / (k + ".py"))
            for k in ("measure", "addressed_words", "experiment")
        }
    )
    return (
        dict(reader=reader._code(), extra=files),
        capture._snapshot(root, dict(forward=PINS[0], reverse=PINS[1]), PINS[2], paths),
        bank._snapshot(old),
    )


def _historical(root, paths, old, oldpin, current):
    inv, core, views, proof = reader._inventory(root, list(PINS), paths, False)
    require(
        inv.proof["variants_match"] is True and inv.proof["repeats_match"] is True,
        "vd54zr_inputs",
    )
    matrices = {False: (core, views, proof)}
    baseline = cross._read(old, oldpin, current, inv, matrices)
    require(baseline.meta["inputs"]["extended"] is True, "vd54zr_short")
    return inv, baseline


def _basis(inv, baseline):
    pcm, views = borders.matrix(inv)
    require(tuple(views) == borders.VIEWS, "vd54zr_schedule")
    available = [i for i, k in enumerate(views["a"]) if k is not None]
    require(
        available
        and all(
            key is None
            if views["a"][i] is None
            else key is not None and key == baseline.views[name][i]
            for name in MATCH
            for i, key in enumerate(views[name])
        ),
        "vd54zr_shared",
    )
    proof = dict(
        pins=list(PINS),
        ledger=sha(encode(inv.proof)),
        order=sha(encode(list(pcm))),
        count=len(pcm),
        views=sha(encode(views)),
        names=list(views),
        eligible_slots=len(available),
        exposed_slots=sum(k is not None for k in inv.views["a"]),
        historical=baseline.meta["pin"],
    )
    return pcm, views, proof


def _agreement(left, right, views):
    def tally(keys):
        return dict(
            unique=len(keys),
            changed=sum(left[k] != right[k] for k in keys),
            fields={
                f: sum(left[k][f] != right[k][f] for k in keys)
                for f in ("text", "status", "tokens")
            },
        )

    cols = {name: {k for k in views[name] if k is not None} for name in MATCH}
    return dict(
        shared=tally(set.union(*cols.values())),
        by_view={k: tally(v) for k, v in cols.items()},
    )


def _files(inv, baseline, pcm, views, basis, source, measured):
    name = baseline.meta["name"]
    first, summary = reader._check_inference(name, measured, pcm)
    reverse = {r["key"]: r["read"] for r in measured["passes"][1]}
    stable = dict(
        forward=_agreement(baseline.forward, first, views),
        reverse=_agreement(baseline.reverse, reverse, views),
    )
    results = score.report(inv, views, first)
    files = {"passes.json": encode(measured), "score.json": encode(results)}
    files["index.json"] = encode(
        dict(
            schema="nexa-vd54zr-v1",
            synthetic_only=True,
            production_authorized_by_report=False,
            independent_validation=False,
            physical_actions_measured=False,
            plan=PLAN,
            name=name,
            context=cross.CONTEXT[name],
            source=source,
            inputs=basis,
            historical=stable,
            summary=summary,
            files={k: sha(v) for k, v in files.items()},
        )
    )
    require(all(0 < len(v) <= stage.LIMIT for v in files.values()), "vd54zr_size")
    return files


def run(root, paths, old, oldpin, out, verify=None):
    paths = tuple(paths)
    require(
        len(paths) == 4
        and old.parent == root
        and out.parent == root
        and re.fullmatch(r"vd54i-[a-z0-9-]{1,42}", old.name)
        and re.fullmatch(r"vd54z-[a-z0-9-]{1,42}", out.name),
        "vd54zr_paths",
    )
    stage.private(root, folder=True)
    bank._pin(oldpin)
    if verify is not None:
        bank._pin(verify)
        existing = bank._snapshot(out)
        index = stage.record(stage.locked(out / "index.json", verify), "vd54zr_index")
        pin = bank._pin(index["files"]["passes.json"])
    else:
        require(not os.path.lexists(out), "vd54zr_exists")
    before = _state(root, paths, old)
    inv, baseline = _historical(root, paths, old, oldpin, before[0]["reader"])
    name = baseline.meta["name"]
    pcm, views, basis = _basis(inv, baseline)
    seal = encode(basis)

    def environment():
        require(
            sha(encode(reader._runtime(root, name))) == cross.CONTEXT[name],
            "vd54zr_backend",
        )

    environment()
    if verify is None:
        measured = reader._infer(root, name, pcm)
    else:
        measured = stage.record(stage.locked(out / "passes.json", pin), "vd54zr_passes")
    files = _files(inv, baseline, pcm, views, basis, before[0], measured)
    # Do not report even a fully reconstructed score on stale evidence.
    environment()
    require(
        seal == encode(basis) == encode(_basis(inv, baseline)[2])
        and before == _state(root, paths, old),
        "vd54zr_drift",
    )
    if verify is None:
        stage.store_new(root, out, files)
        verify = sha(files["index.json"])
    else:
        require(existing == bank._snapshot(out), "vd54zr_read_drift")
    reader._verify(out, verify, files)
    return verify


def main(argv=None):
    p = exp.Parser(description=__doc__, allow_abbrev=False)
    p.add_argument("root", type=Path)
    p.add_argument("old", type=Path)
    p.add_argument("pin")
    p.add_argument("output", type=Path)
    p.add_argument("--paths", nargs=4, type=Path, required=True)
    p.add_argument("--verify", action="append")
    args = p.parse_args(argv)
    try:
        [verify] = args.verify or [None]
        digest = run(args.root, args.paths, args.old, args.pin, args.output, verify)
    except (*capture.BAD, Invalid, OSError, RuntimeError):
        print("VD54-ZR invalid", file=sys.stderr)
        return 2
    print(digest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
