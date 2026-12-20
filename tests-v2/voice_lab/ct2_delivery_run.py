"""WT127. Replay native WT102 reads through the sealed, synthetic FT82 house.

Run from the WT127 checkout with CUDA_VISIBLE_DEVICES empty and both
HF_HUB_OFFLINE=1 and TRANSFORMERS_OFFLINE=1. Start PYTHONPATH with
WT102/workers/nexa-ml/src, WT102/tests-v2/voice_lab, WT127/tests-v2/voice_lab
(in that order, absolute paths). Use a trusted interpreter and environment.
The checks establish consistency of loaded modules, not import isolation.

--preflight checks the local inventories, weights and historical FT82
observations, then replays forward/native. It neither reads CT2 tapes nor
publishes a report. Supply six pins for measurement or verification.
Verification reruns the same double. No model inference or live service.
"""

import logging
import os
from pathlib import Path
import sys

import ct2_delivery_effects as scoring
import ct2_delivery_join as binding
import ct2_report as report
import ct2_run as reader
import delivery_echo_run as echo
import delivery_tail_words as reference
import experiment as exp
from experiment import require
import hybrid_run
from hybrid_run import encode, sha
import journey_identity as identity
import journey_inputs
from journey_inputs import git
import onset_evidence as evidence
import profile_stage as store

SUITE = "ba1"
FOLDER = "wt127-delivery-ba1"
PLAN = "c594d195e033295d444c2a3c58c4ad127921dae362efc0e77fa761fe7970c503"
READER = "d11eea34dd5334bccfee16bcf56c516b2b338f49"
BASELINE = "9b34829479ed2dd578fb62b6e62a306b828ba837607fbce38ea1141997e32365"
EXPORTED = "3568e1b9891c79baa7642d98b76c02fa07eb054d5f5fca485c35961ade03be6f"
PRODUCER = "44a446663950421892c34bedf2542aa93c7eb1a8"
BINARY = "4ecfa53f069107e0b304078836b4f9c63b28efb3d432ea6543af7b50d08f2005"
GOLD = "dd26620030d3205fa8fda173ffa07e8dfe6757b344fce41479563f476b86161d"
GOLD_TABLE = "b10f9e33740748845f2b7bc44474685d140597856dc91bd3d630a3e92b04411f"
NATIVE = ("original", "native", "base", "wla1", "wla2")
VIEWS = binding.VIEWS
ORDERS = reader.ORDERS


def _checkout(wt, expected=None):
    require(
        isinstance(wt, Path)
        and wt.is_absolute()
        and wt.resolve(strict=True) == wt
        and Path(git(wt, "rev-parse", "--show-toplevel")) == wt,
        "wt127_checkout",
    )
    head = git(wt, "rev-parse", "HEAD")
    require(
        identity.revision(head)
        and (expected is None or head == expected)
        and not git(wt, "status", "--porcelain", "--untracked-files=all"),
        "wt127_head",
    )
    return head


def _target(wt, binary):
    head = _checkout(wt, PRODUCER)
    require(
        isinstance(binary, Path)
        and binary.is_absolute()
        and binary.is_relative_to(wt)
        and echo._PATH.fullmatch(binary.relative_to(wt).as_posix())
        and echo.TEST == "echo63::synthetic_echo"
        and reference.TARGET == BINARY,
        "wt127_binary",
    )
    # _stamp also rejects symlinks in every component, including target/.
    stamp = echo.runner._stamp(binary)
    require(
        exp.digest(binary) == BINARY and echo.runner._stamp(binary) == stamp,
        "wt127_target",
    )
    return dict(git=head, binary=BINARY, test=echo.TEST), stamp


def _source(root, wt, binary):
    here = Path(__file__).resolve(strict=True).parent
    runner = here.parents[1]
    require(isinstance(root, Path) and isinstance(wt, Path), "wt127_context")
    # private requires the canonical absolute path outside Git before
    # using it in any worktree comparison.
    state = store.private(root, folder=True)
    require(
        here == runner / "tests-v2/voice_lab"
        and len({runner, wt, exp.ROOT}) == 3
        and exp.LAB == exp.ROOT / "tests-v2/voice_lab"
        and not any(root.is_relative_to(p) for p in (runner, wt, exp.ROOT))
        and Path.cwd() == runner
        and os.environ.get("PYTHONPATH", "").split(os.pathsep)[:3]
        == [str(exp.ROOT / "workers/nexa-ml/src"), str(exp.LAB), str(here)]
        and os.environ.get("CUDA_VISIBLE_DEVICES") == ""
        and os.environ.get("HF_HUB_OFFLINE") == "1"
        and os.environ.get("TRANSFORMERS_OFFLINE") == "1",
        "wt127_context",
    )
    local = (
        Path(__file__),
        Path(binding.__file__),
        Path(scoring.__file__),
        here / "CT2_DELIVERY.md",
    )
    # WT127 adds the harness, join and scorer only. Keep their readers,
    # validators, serialization and checkout helpers on the WT102 side.
    deps = (
        report,
        reader,
        echo,
        reference,
        exp,
        store,
        evidence,
        identity,
        hybrid_run,
        journey_inputs,
        binding.ct2_reads,
        binding.effects,
        binding.outcome,
        reader.bank,
        reader.catalog,
        reader.export,
        echo.runner,
        echo.inputs,
        echo.receipts,
        reference.control,
        reference.tails,
        reference.adapters,
        scoring.effects,
        scoring.words,
        scoring.measure,
        scoring.fj,
    )
    require(
        tuple(p.name for p in local)
        == (
            "ct2_delivery_run.py",
            "ct2_delivery_join.py",
            "ct2_delivery_effects.py",
            "CT2_DELIVERY.md",
        )
        and all(p == p.resolve(strict=True) and p.parent == here for p in local)
        and all(
            Path(m.__file__) == Path(m.__file__).resolve(strict=True)
            and Path(m.__file__) == exp.LAB / f"{m.__name__}.py"
            for m in deps
        )
        and exp.digest(local[-1]) == PLAN
        and report.read is reader
        and report.bank is reader.bank
        and reader.reads is binding.ct2_reads
        and report.observer is binding.outcome
        and binding.effects is scoring.phase is reference.effects
        and scoring.ft82 is reference
        and reference.echo is echo
        and git is journey_inputs.git is echo.git
        and encode is hybrid_run.encode
        and sha is hybrid_run.sha
        and binding.ORDERS == scoring.ORDERS == ORDERS
        and VIEWS == scoring.VIEWS
        and VIEWS[:5] == NATIVE
        and reference.ARMS == reader.ARMS == NATIVE[2:]
        and reference.control.MODEL == "silent"
        and encode(reader.FLAGS)
        == encode(
            dict(
                synthetic_only=True,
                independent_validation=False,
                physical_actions_measured=False,
                production_authorized_by_report=False,
                eos_observed=False,
            )
        ),
        "wt127_source",
    )
    target, stamp = _target(wt, binary)
    return (
        dict(
            checkout=_checkout(runner),
            reader=_checkout(exp.ROOT, READER),
            code={p.name: exp.digest(p) for p in local},
            echo=target,
        ),
        (state.st_dev, state.st_ino),
        stamp,
    )


def _grid(root, target):
    files = reference._stored(root / reference.FOLDER, GOLD)
    index = store.record(files[reference.INDEX], "wt127_gold")
    data = reference._load(root)
    inputs, batches = reference._batches(data)
    require(
        len(batches) == len(inputs) == 16
        and encode(index["source"]) == encode(target)
        and inputs == index["inputs"]
        and index["model"] == "silent"
        and index["synthetic_only"] is True
        and index["probes"] == reference.TAILS
        and index["n"] == len(data[0]) == 312,
        "wt127_anchor",
    )
    scored = {
        pair: echo.evaluate(files[name], data[1][0], payloads)
        for pair, (name, payloads, _) in batches.items()
    }
    table = files[reference.control.TABLE]
    require(
        sha(table) == GOLD_TABLE and encode(reference._score(data, scored)) == table,
        "wt127_gold_table",
    )
    return data, {
        (o, v): (body, files[name])
        for (o, v), (name, _, body) in batches.items()
        if v in NATIVE
    }


def _inventory(root):
    scope, columns, data = reader.inventory(root, SUITE, BASELINE, EXPORTED)
    metadata = scope[1]
    require(
        type(columns["unique"]) is type(columns["slots"]) is int
        and columns["unique"] == 2720
        and columns["slots"] == 1204
        and metadata["source"]["checkout"] == READER
        and metadata["suite"] == SUITE
        and metadata["baseline"] == BASELINE
        and metadata["exported"] == EXPORTED,
        "wt127_inventory",
    )
    return scope, columns, data


def _batch(data, joined, order, view):
    keys, (cases, _, baseline, items, _), _, _, states, *_ = data
    require(order in ORDERS and view in VIEWS, "wt127_view")
    payloads = {}
    for k in keys if order == "forward" else keys[::-1]:
        item = items[k]
        if view != "original":
            item = dict(
                item, command_tail=states[order][k], reads=[joined[order][k][view]]
            )
        payloads[k] = echo.payload(cases[k], baseline[k], item, "silent")
    return payloads, echo._batch(list(payloads.values()))


def _witness(root, binary, stamp, data, joined, anchors, order, view):
    payloads, body = _batch(data, joined, order, view)
    if view in NATIVE:
        require(anchors[order, view][0] == body, "wt127_input")
    raw = echo.execute(root, binary, stamp, body)
    if view in NATIVE:
        require(anchors[order, view][1] == raw, "wt127_output")
    rows = echo.evaluate(raw, data[1][0], payloads)
    return dict(input=sha(body), output=sha(raw)), rows


def _exercise(root, wt, binary, pins):
    initial = _source(root, wt, binary)
    source, _, stamp = initial
    scope, columns, inventory = _inventory(root)
    slots, pcm, layout, overlap = inventory
    data, anchors = _grid(root, source["echo"])
    require(
        list(binding._positions(data, slots, layout)) == data[0] and len(anchors) == 10,
        "wt127_positions",
    )
    result = dict(
        schema="nexa-synthetic-wt127-v1",
        **reader.FLAGS,
        preflight=pins is None,
        scripted=True,
        repeats_are_independent=False,
        first_delivery_only=True,
        source=source,
        wt102=scope[1],
        ft82=GOLD,
        probes=reference.TAILS,
        inventory=columns,
        training_overlap=overlap,
        historical_quality=[*reference.ARMS, *VIEWS[5:8]],
        ct2_quality=list(VIEWS[8:]),
        model="silent",
    )
    if pins is None:
        binding.outcome._grid(SUITE, slots, pcm, layout)
        # The original Turbo read, with observed FT68 tail. No candidate
        # score and no CT2 tape participate in the preflight.
        result["witness"], _ = _witness(
            root, binary, stamp, data, data[5], anchors, "forward", "native"
        )
    else:
        before, tapes, telemetry = report._tapes(root, scope[1], columns, pcm, pins)
        proof = report._proof(tapes, telemetry, pins)
        joined = binding.join(data, slots, pcm, layout, tapes)
        results, receipts = {}, {}
        for o in ORDERS:
            for v in VIEWS:
                receipt, results[o, v] = _witness(
                    root, binary, stamp, data, joined, anchors, o, v
                )
                receipts[o + "-" + v] = receipt
        table = scoring.score(data, joined, results)
        _totals(table)
        require(
            len(receipts) == 22
            and proof == report._proof(tapes, telemetry, pins)
            and all(
                evidence._sealed(reader.destination(root, SUITE, o, a), pin)[0] == state
                for ((o, a), pin), state in zip(pins.items(), before, strict=True)
            ),
            "wt127_tape_drift",
        )
        result.update(
            inputs=[
                dict(order=o, arm=a, tape=p, proof=q)
                for ((o, a), p), q in zip(pins.items(), proof, strict=True)
            ],
            receipts=receipts,
            results=table,
        )
    require(
        reader._columns(SUITE, *inventory) == columns
        and scope == reader._scope(root, SUITE, BASELINE, EXPORTED)
        and sha(
            reference._stored(root / reference.FOLDER, GOLD)[reference.control.TABLE]
        )
        == GOLD_TABLE
        and _source(root, wt, binary) == initial,
        "wt127_drift",
    )
    return result


def _totals(table):
    require(
        table.get("schema") == "nexa-synthetic-wt127s-v1"
        and table["synthetic_only"] is True
        and table["scripted"] is True
        and all(
            table[name] is False
            for name in (
                "physical_actions_measured",
                "production_authorized_by_report",
                "independent_validation",
                "greedy_scores_measured",
                "ct2_eos_measured",
            )
        )
        and tuple(table["ct2_scores"]) == VIEWS[8:]
        and tuple(table["text_only"]) == VIEWS[2:8],
        "wt127_scope",
    )
    expected = dict(
        all=(1204, 312),
        request=(222, 132),
        reference=(80, 44),
        variant=(142, 88),
        control=(982, 180),
        off_literal=(6, 6),
    )
    groups = table["groups"]
    require(
        all(type(table[k]) is int for k in ("waves", "delivered", "absent"))
        and (table["waves"], table["delivered"], table["absent"]) == (1204, 312, 892)
        and expected.keys() <= groups.keys()
        and {
            "holdout",
            "holdout_request",
            "holdout_control",
            "holdout_action",
            "holdout_f01",
            "holdout_f02",
            "request_partial",
            "control_partial",
            "partial",
            "complete",
            "action",
            "query",
            "clarification",
        }
        <= groups.keys(),
        "wt127_counts",
    )
    for name, g in groups.items():
        n, m = g["scheduled"], g["delivered"]
        require(
            all(
                type(g[k]) is int and g[k] >= 0
                for k in ("scheduled", "delivered", "absent", "coverage", "partial")
            )
            and n <= 1204
            and m <= 312
            and (name not in expected or (n, m) == expected[name])
            and g["absent"] == n - m
            and g["coverage"] + g["partial"] == m
            and tuple(g["views"]) == VIEWS
            and all(
                type(count := view[o]["score"]["n"]) is int and count == m
                for view in g["views"].values()
                for o in (*ORDERS, "across_orders")
            ),
            "wt127_counts",
        )


def run(root, wt, binary, tapes, *, preflight=False, verify=None):
    require(type(preflight) is bool and type(tapes) is list, "wt127_options")
    if preflight:
        require(not tapes and verify is None, "wt127_preflight")
        pins = None
    else:
        pins = report._pins(tapes)
        require(tuple(pins) == reader.SCHEDULE, "wt127_schedule")
    folder = root / FOLDER
    store.private(root, folder=True)
    if verify is not None:
        previous = evidence._sealed(folder, reader.bank._pin(verify))
    elif not preflight:
        require(not os.path.lexists(folder), "wt127_exists")
    raw = encode(_exercise(root, wt, binary, pins))
    require(0 < len(raw) < store.LIMIT, "wt127_size")
    seal = sha(raw)
    if preflight:
        return seal
    if verify is None:
        store.store_new(root, folder, {evidence.SUMMARY: raw})
    else:
        require(
            seal == verify and previous == evidence._sealed(folder, verify),
            "wt127_replay",
        )
    require(evidence._sealed(folder, seal)[1] == raw, "wt127_saved")
    return seal


def main(argv=None):
    old = logging.root.manager.disable
    mask = os.umask(0o077)
    try:
        logging.disable(logging.CRITICAL)
        parser = exp.Parser(description=__doc__, allow_abbrev=False)
        parser.add_argument("root", type=Path)
        parser.add_argument("wt", type=Path)
        parser.add_argument("binary", type=Path)
        parser.add_argument("tapes", nargs="*")
        mode = parser.add_mutually_exclusive_group()
        mode.add_argument("--preflight", action="count", default=0)
        mode.add_argument("--verify", action="append")
        args = parser.parse_args(argv)
        require(args.preflight <= 1 and len(args.verify or []) <= 1, "wt127_mode")
        args.verify = args.verify[0] if args.verify else None
        args.preflight = bool(args.preflight)
        print(run(**vars(args)))
        return 0
    except KeyboardInterrupt:
        return 130
    except exp.Invalid:
        print("wt127_invalid", file=sys.stderr)
        return 1
    except Exception:
        print("wt127_failed", file=sys.stderr)
        return 1
    finally:
        logging.disable(old)
        os.umask(mask)


if __name__ == "__main__":
    raise SystemExit(main())
