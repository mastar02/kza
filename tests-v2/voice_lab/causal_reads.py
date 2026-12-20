"""Decode the entire FT56-V inventory twice using one local engine.

The worker receives immutable samples in a fixed digest order and then
in reverse. Labels are available only after acquiring all hypotheses.
A diagnostic, including an apparently correct verb in a later fragment,
never authorizes a request. The same observation is counted once.
"""

from pathlib import Path
import sys

import causal_inputs as inputs
import causal_words as words
import experiment as exp
from experiment import Invalid, require
from hybrid_run import encode, sha
import profile_stage as stage
import voice_design_pass as vd


def _source():
    return dict(
        basis=inputs._source(),
        files={
            s: exp.digest(exp.LAB / (s + ".py"))
            for s in (
                "causal_reads",
                "causal_words",
                "addressed_words",
                "granite_score",
                "measure",
            )
        },
    )


def _outputs(pin, name, source, engine, inv, pcm, columns, measured):
    forward, summary = vd._check_inference(name, measured, pcm)
    reverse = {row["key"]: row["read"] for row in measured["passes"][1]}
    require(
        list(columns) == [v + s for v in inputs.VIEWS for s in ("", "_160")]
        and {p["key"] for col in columns.values() for row in col if row for p in row}
        == pcm.keys(),
        "ft56c_inputs",
    )
    files = {"passes.json": encode(measured)}
    for order, readings in (("forward", forward), ("reverse", reverse)):
        for key, column in columns.items():
            files[order + "-" + key + ".json"] = encode(
                words.report(inv.slots, column, readings)
            )
    if summary["divergent"] == 0:
        require(
            all(
                files["forward-" + k + ".json"] == files["reverse-" + k + ".json"]
                for k in columns
            ),
            "ft56c_repeat",
        )
    files["index.json"] = encode(
        dict(
            schema="nexa-synthetic-ft56c-reads-v1",
            synthetic_only=True,
            physical_actions_measured=False,
            production_authorized_by_report=False,
            independent_validation=False,
            inventory=pin,
            columns=sha(encode(columns)),
            count=len(pcm),
            order=sha(encode(list(pcm))),
            source=source,
            name=name,
            engine=engine,
            summary=summary,
            files={k: sha(v) for k, v in files.items()},
        )
    )
    require(all(0 < len(v) <= stage.LIMIT for v in files.values()), "ft56c_size")
    return files


def run(root, pin, name, verify=None):
    require(
        type(name) is str
        and name in vd.MODELS
        and type(pin) is str
        and vd.PINS.fullmatch(pin),
        "ft56c_settings",
    )
    stage.private(root, folder=True)
    out = root / ("ft56c-" + name)
    if verify is None:
        require(not out.exists() and not out.is_symlink(), "ft56c_exists")
    else:
        stage.private(out, folder=True)
        require(type(verify) is str and vd.PINS.fullmatch(verify), "ft56c_pin")
        index = stage.record(stage.locked(out / "index.json", verify), "ft56c_index")
        read_pin = index["files"]["passes.json"]
        require(type(read_pin) is str and vd.PINS.fullmatch(read_pin), "ft56c_reads")
    source = _source()
    _, inv, pcm, columns = inputs.load(root, pin)
    engine = vd._runtime(root, name)
    if verify is None:
        measured = vd._infer(root, name, pcm)
    else:
        measured = stage.record(
            stage.locked(out / "passes.json", read_pin), "ft56c_passes"
        )
    files = _outputs(pin, name, source, engine, inv, pcm, columns, measured)
    require(
        source == _source()
        and encode(engine) == encode(vd._runtime(root, name))
        and inputs.load(root, pin)[0] == pin,
        "ft56c_drift",
    )
    if verify is None:
        stage.store_new(root, out, files)
        verify = sha(files["index.json"])
    vd._verify(out, verify, files)
    return verify


def main(argv=None):
    p = exp.Parser(description=__doc__, allow_abbrev=False)
    p.add_argument("root", type=Path)
    p.add_argument("--inventory", required=True)
    p.add_argument("--name", choices=vd.MODELS, required=True)
    p.add_argument("--verify")
    a = p.parse_args(argv)
    try:
        print(run(a.root, a.inventory, a.name, a.verify))
    except (OSError, Invalid, *inputs.capture.BAD):
        print('{"error":"ft56c_invalid"}', file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
