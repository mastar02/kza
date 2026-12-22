"""CS166. Verify WT102-U and measure alternative voice windows, offline.

See CT2_RESCUE.md for the checkout order. Only WT102's pinned synthetic
fixture may be executed. No ASR, audio capture or household connection.
"""

import logging
import os
from pathlib import Path
import sys

import ct2_report as prior
import ct2_rescue as scoring
import ct2_run as reader
import experiment as exp
from experiment import require
import hybrid_run
from hybrid_run import encode, sha
import journey_identity
import journey_inputs
from journey_inputs import git
import onset_evidence as ft97
import profile_stage as store

READER = "d11eea34dd5334bccfee16bcf56c516b2b338f49"
EXPORTED = "3568e1b9891c79baa7642d98b76c02fa07eb054d5f5fca485c35961ade03be6f"
BINARY = "3b99d4103dbee052b422844355e62e64ef1ede4eadc813b353c50ce9081f85ed"
PLAN = "4521c2269436385b3eaa03b33bb5df9179e45cedb9bf4ccd62145cb6b8b668d8"
BASELINES = {
    "ba1": "9b34829479ed2dd578fb62b6e62a306b828ba837607fbce38ea1141997e32365",
    "vd54": "50312cad0ba2af2ee88b26ba6bc92fc1d72240b67314718a7ebf610a1ea86c7f",
    "vd86": "68d6b8a8a48585de048e2fe28f491358ec4cf994e8b95b9847aaa50bcb3aa253",
}


def _source(root, binary):
    here = Path(__file__).resolve(strict=True).parent
    runner = here.parents[1]
    state = store.private(root, folder=True)
    plan = here / "CT2_RESCUE.md"
    local = (Path(__file__), Path(scoring.__file__), plan)
    require(
        runner != exp.ROOT
        and here == runner / "tests-v2/voice_lab"
        and exp.LAB == exp.ROOT / "tests-v2/voice_lab"
        and not any(root.is_relative_to(p) for p in (runner, exp.ROOT))
        and Path.cwd() == runner
        and Path(git(runner, "rev-parse", "--show-toplevel")) == runner
        and os.environ.get("CUDA_VISIBLE_DEVICES") == ""
        and os.environ.get("HF_HUB_OFFLINE") == "1"
        and os.environ.get("TRANSFORMERS_OFFLINE") == "1"
        and os.environ.get("PYTHONPATH", "").split(os.pathsep)
        == [str(exp.ROOT / "workers/nexa-ml/src"), str(exp.LAB), str(here)],
        "cs166u_context",
    )
    dependencies = (
        exp,
        prior,
        reader,
        prior.link,
        prior.link.route,
        prior.link.route.router,
        prior.observer,
        prior.paired,
        prior.costs,
        reader.bank,
        reader.catalog,
        reader.reads,
        reader.export,
        scoring.lexical,
        scoring.projection,
        scoring.typed,
        scoring.fresh_proposals,
        ft97,
        store,
        hybrid_run,
        journey_identity,
        journey_inputs,
    )
    require(
        tuple(p.name for p in local)
        == ("ct2_rescue_run.py", "ct2_rescue.py", "CT2_RESCUE.md")
        and all(p.parent == here and p == p.resolve(strict=True) for p in local)
        and exp.digest(plan) == PLAN
        and all(
            Path(m.__file__) == exp.LAB / f"{m.__name__}.py"
            and Path(m.__file__) == Path(m.__file__).resolve(strict=True)
            for m in dependencies
        )
        and prior.read is reader
        and reader.ft97 is ft97
        and prior.BINARY == BINARY
        and reader.store is store
        and prior.encode is encode
        and prior.sha is sha
        and prior.link.outcome is prior.observer
        and scoring.observer is prior.observer
        and scoring.paired is prior.paired
        and scoring.ct2_run is reader
        and prior.bank is reader.bank,
        "cs166u_source",
    )
    revision = git(runner, "rev-parse", "HEAD")
    target = prior.link.route.router._target(binary, BINARY)
    require(
        journey_identity.revision(revision)
        and not git(runner, "status", "--porcelain", "--untracked-files=all")
        and target[0] == READER,
        "cs166u_checkout",
    )
    return (state.st_dev, state.st_ino, target), dict(
        runner=revision, reader=READER, plan=PLAN, binary=BINARY
    )


def _inputs(row, suite):
    require(
        type(row) is dict
        and row.get("schema") == "nexa-synthetic-wt102-comparison-v1"
        and row.get("suite") == suite
        and row.get("baseline") == BASELINES[suite]
        and row.get("exported") == EXPORTED
        and row.get("binary") == BINARY
        and type(row.get("source")) is dict
        and row["source"].get("checkout") == READER
        and row.get("synthetic_only") is True
        and row.get("results_are_proposals") is True
        and row.get("room_scored") is (suite == "ba1")
        and all(
            row.get(k) is False
            for k in (
                "physical_actions_measured",
                "production_authorized_by_report",
                "independent_validation",
                "functional_success_measured",
                "repeats_are_independent",
                "eos_observed",
            )
        ),
        "cs166u_prior",
    )
    items = row.get("inputs")
    require(
        type(items) is list
        and len(items) == len(reader.SCHEDULE)
        and all(
            type(v) is dict
            and v.keys() == {"order", "arm", "tape"}
            and (v["order"], v["arm"]) == p
            for v, p in zip(items, reader.SCHEDULE, strict=True)
        ),
        "cs166u_tapes",
    )
    return prior._pins([v["tape"] for v in items])


def _replay(root, binary, suite, comparison):
    initial = _source(root, binary)
    folder = root / ("wt102-comparison-" + suite)
    original = ft97._sealed(folder, comparison)
    row = store.record(original[1], "cs166u_json")
    pins = _inputs(row, suite)
    # A receipt digest alone does not identify a valid WT102-U comparison.
    # Recheck the entire historical report with its own, unchanged runner.
    args = root, binary, suite, BASELINES[suite], EXPORTED
    require(
        prior.run(*args, list(pins.values()), verify=comparison) == comparison,
        "cs166u_comparison",
    )
    context = root, suite, BASELINES[suite], EXPORTED
    scope, columns, data = reader.inventory(*context)
    metadata = scope[1]
    slots, pcm, layout, overlap = data
    require(
        all(encode(row[k]) == encode(v) for k, v in {**metadata, **columns}.items()),
        "cs166u_inventory",
    )
    stamps, tapes, telemetry = prior._tapes(root, metadata, columns, pcm, pins)
    before = prior._proof(tapes, telemetry, pins)
    receipts = prior.link.inspect(root, binary, BINARY, pcm, tapes)
    require(
        row["receipts"] == sha(encode(receipts))
        and row["distinct_texts"] == len(receipts)
        and encode(row["telemetry"]) == encode(telemetry),
        "cs166u_receipts",
    )
    panel = scoring.report(suite, slots, pcm, layout, tapes, receipts, overlap)
    require(
        type(panel) is dict
        and panel.get("schema") == "nexa-synthetic-cs166-v1"
        and panel.get("suite") == suite
        and type(panel.get("slots")) is int
        and panel["slots"] == columns["slots"]
        and panel.get("synthetic_only") is True
        and panel.get("production_authorized_by_report") is False
        and panel.get("functional_success_measured") is False
        and panel.get("physical_actions_measured") is False
        and panel.get("eos_observed") is False
        and panel.get("independent_validation") is False
        and panel.get("room_scored") is (suite == "ba1")
        and type(panel.get("groups")) is dict
        and encode(reader.FLAGS)
        == encode(
            dict(
                synthetic_only=True,
                production_authorized_by_report=False,
                independent_validation=False,
                physical_actions_measured=False,
                eos_observed=False,
            )
        ),
        "cs166u_panel",
    )
    require(
        initial == _source(root, binary)
        and row["receipts"] == sha(encode(receipts))
        and before == prior._proof(tapes, telemetry, pins)
        and columns == reader._columns(suite, *data)
        and scope == reader._scope(*context)
        and original == ft97._sealed(folder, comparison)
        and all(
            ft97._sealed(reader.destination(root, suite, o, a), pin)[0] == stamp
            for ((o, a), pin), stamp in zip(pins.items(), stamps, strict=True)
        ),
        "cs166u_drift",
    )
    return dict(
        schema="nexa-synthetic-cs166-rescue-v1",
        suite=suite,
        **reader.FLAGS,
        repeats_are_independent=False,
        functional_success_measured=False,
        results_are_proposals=True,
        room_scored=suite == "ba1",
        source=initial[1],
        comparison=comparison,
        baseline=BASELINES[suite],
        exported=EXPORTED,
        inputs=row["inputs"],
        receipts=row["receipts"],
        **columns,
        panel=panel,
    )


def run(root: Path, binary: Path, suite, comparison, verify=None):
    require(type(suite) is str and suite in BASELINES, "cs166u_suite")
    reader.bank._pin(comparison)
    store.private(root, folder=True)
    folder = root / ("cs166-rescue-" + suite)
    if verify is not None:
        existing = ft97._sealed(folder, reader.bank._pin(verify))
    else:
        require(not os.path.lexists(folder), "cs166u_exists")
    raw = encode(_replay(root, binary, suite, comparison))
    require(len(raw) < store.LIMIT, "cs166u_size")
    pin = sha(raw)
    if verify is not None:
        require(
            pin == verify and existing == ft97._sealed(folder, pin), "cs166u_verify"
        )
    else:
        store.store_new(root, folder, {ft97.SUMMARY: raw})
    require(ft97._sealed(folder, pin)[1] == raw, "cs166u_publish")
    return pin


def main(argv=None):
    mask = os.umask(0o077)
    level = logging.root.manager.disable
    logging.disable(logging.CRITICAL)
    try:
        p = exp.Parser(description=__doc__, allow_abbrev=False)
        p.add_argument("root", type=Path)
        p.add_argument("binary", type=Path)
        p.add_argument("suite")
        p.add_argument("comparison")
        p.add_argument("--verify", action="append")
        args = p.parse_args(argv)
        [args.verify] = args.verify or [None]
        print(run(**vars(args)))
        return 0
    except KeyboardInterrupt:
        return 130
    except Exception:
        print("cs166u_invalid", file=sys.stderr)
        return 1
    finally:
        os.umask(mask)
        logging.disable(level)


if __name__ == "__main__":
    raise SystemExit(main())
