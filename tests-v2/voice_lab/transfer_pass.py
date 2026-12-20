"""FT57-BR. Replay two causal cuts on the complete pinned BA1 grid.

Inputs and models are local. One forward pass and one reverse pass see
the same immutable samples without labels. Verify mode rebuilds all views
and receipts without firing the VAD, loading ASR, or contacting a service.
Neither voice activity nor these transcripts authorize any action.
"""

from pathlib import Path
import subprocess
import sys

import causal_transfer as bank
import experiment as exp
from experiment import Invalid, require
from hybrid_run import encode, sha
import profile_stage as stage
import transfer_score
from voice_design_capture import BAD
from voice_design_cross import CONTEXT
import voice_design_pass as vd


INVENTORY = "df3978d9acd714e7d07a2ee6251fd6f889e77ab3c98583074a0d1b41492b08ba"
PRODUCER = "72da2bec711bd2091eae7ce3b498726e9a79e3fe"


def _source():
    readers = vd._code()
    current = bank._source()
    require(current["git"] == readers["git"], "ft57br_checkouts")
    return dict(
        reader=readers,
        inventory=dict(current, git=PRODUCER),
        reports={
            key: exp.digest(exp.LAB / (key + ".py"))
            for key in (
                "transfer_pass",
                "transfer_score",
                "causal_words",
                "addressed_words",
                "rate_views",
                "granite_score",
                "measure",
                "voice_design_cross",
            )
        },
    )


def _rebuild(root, source):
    # The original index binds the producer and all score, PCM and crop
    # identities. Keep the later reader identity separate in the report.
    folder = root / bank.FOLDER
    index, scores = bank._sealed(folder, INVENTORY)
    cases = bank.journey.bank(root)
    ledger = bank._ledger(cases)
    require(
        index["source"] == source["inventory"] and index["ledger"] == ledger,
        "ft57br_producer",
    )
    _, pcm, views = bank._views(root, cases, scores)
    files = bank._files(cases, scores, pcm, views, source["inventory"], ledger)
    vd._verify(folder, INVENTORY, files)
    return cases, pcm, views


def _outputs(source, name, engine, inputs, run):
    cases, pcm, views = inputs
    require(
        list(views) == ["short", "pause"]
        and {seg["key"] for col in views.values() for row in col for seg in row}
        == pcm.keys()
        and all(
            not arr.flags.writeable and sha(arr) == key for key, arr in pcm.items()
        ),
        "ft57br_ledger",
    )
    forward, summary = vd._check_inference(name, run, pcm)
    reverse = {r["key"]: r["read"] for r in run["passes"][1]}
    files = {"passes.json": encode(run)}
    for order, values in (("forward", forward), ("reverse", reverse)):
        for view, column in views.items():
            files[f"{order}-{view}.json"] = encode(
                transfer_score.report(cases, column, values)
            )
    if not summary["divergent"]:
        require(
            all(
                files[f"forward-{v}.json"] == files[f"reverse-{v}.json"] for v in views
            ),
            "ft57br_repeat",
        )
    files["index.json"] = encode(
        dict(
            schema="nexa-synthetic-ft57br-v1",
            synthetic_only=True,
            independent_validation=False,
            physical_actions_measured=False,
            production_authorized_by_report=False,
            inventory=INVENTORY,
            columns=sha(encode(views)),
            pcm_order=sha(encode(list(pcm))),
            count=len(pcm),
            source=source,
            name=name,
            engine=engine,
            summary=summary,
            files={k: sha(v) for k, v in files.items()},
        )
    )
    require(all(0 < len(raw) <= stage.LIMIT for raw in files.values()), "ft57br_size")
    return files


def _stored(folder, pin, source, name):
    require(type(pin) is str and vd.PINS.fullmatch(pin), "ft57br_pin")
    stage.private(folder, folder=True)
    index = stage.record(stage.locked(folder / "index.json", pin), "ft57br_index")
    key = index["files"]["passes.json"]
    require(
        type(key) is str
        and vd.PINS.fullmatch(key)
        and index["name"] == name
        and index["inventory"] == INVENTORY
        and encode(index["source"]) == encode(source),
        "ft57br_link",
    )
    return index["engine"], stage.record(
        stage.locked(folder / "passes.json", key), "ft57br_passes"
    )


def run(root, name, verify=None):
    require(type(name) is str and name in CONTEXT and name in vd.MODELS, "ft57br_name")
    stage.private(root, folder=True)
    out = root / ("ft57br-" + name)
    source = _source()
    if verify is None:
        require(not out.exists() and not out.is_symlink(), "ft57br_exists")
        engine = vd._runtime(root, name)
    else:
        engine, result = _stored(out, verify, source, name)
    require(sha(encode(engine)) == CONTEXT[name], "ft57br_engine")
    inputs = _rebuild(root, source)
    if verify is None:
        result = vd._infer(root, name, inputs[1])
        require(sha(encode(vd._runtime(root, name))) == CONTEXT[name], "ft57br_runtime")
    files = _outputs(source, name, engine, inputs, result)
    require(source == _source(), "ft57br_code")
    # Detect a producer change even if it occurred during a long first pass.
    del inputs
    _rebuild(root, source)
    if verify is None:
        stage.store_new(root, out, files)
        verify = sha(files["index.json"])
    vd._verify(out, verify, files)
    return verify


def main(argv=None):
    p = exp.Parser(description=__doc__, allow_abbrev=False)
    p.add_argument("root", type=Path)
    p.add_argument("--name", choices=tuple(CONTEXT), required=True)
    p.add_argument("--verify")
    args = p.parse_args(argv)
    try:
        print(run(args.root, args.name, args.verify))
    except (Invalid, OSError, subprocess.SubprocessError, *BAD):
        print('{"error":"ft57br_invalid"}', file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
