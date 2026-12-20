"""SS132-U. Replay extra VD86 synthetic clips in a sealed offline double."""

import asyncio
import logging
import math
import os
from pathlib import Path
import sys

import delivery_echo_run as echo
import experiment as exp
from experiment import require
from hybrid_run import encode, sha
import separation_replay as prior
import separation_rescue_echo as simulate
import separation_rescue_score as score
import separation_rescue_words as words

RECEIPTS = ("forward.jsonl", "reverse.jsonl")
TABLE = "summary.json"


def _state(root, arm, anchor):
    stamps, acquisition, _ = words.context(root, arm, anchor)
    tape = words.bank._snapshot(root / ("ss132-" + arm + "-asr"))
    code = words.source(
        (
            words,
            words.src,
            words.measurement,
            words.measurement.cross,
            words.bank,
            words.policy,
            words.store,
            simulate,
            simulate.ss,
            simulate.fresh,
            simulate.fresh_matrix,
            simulate.fj,
            simulate.measure,
            simulate.mix,
            score,
            score.wire,
            score.tables,
            score.effects,
            score.words,
            score.ss120,
            prior,
            echo,
            echo.receipts,
            echo.runner,
            sys.modules[__name__],
        )
    )
    require(
        acquisition["checkout"] == code["checkout"]
        and acquisition["files"].items() <= code["files"].items(),
        "ss132_dependencies",
    )
    return stamps, tape, code


def _bind(arm, anchor, pin, grid, files, inputs):
    cases, clips, passes, inventory = grid
    keys = list(clips)
    require(
        keys == inventory["additional"] == [k for k in cases if k in clips]
        and inventory["arm"] == arm
        and inventory["anchor"] == anchor
        and tuple(passes) == words.ORDERS
        and type(inputs) is type(files) is dict
        and tuple(inputs) == tuple(files) == RECEIPTS,
        "ss132_slots",
    )
    result = {}
    for order, name in zip(words.ORDERS, RECEIPTS, strict=True):
        require(
            list(passes[order]) == keys
            and words.runs.provenance.digest(inputs[name])
            and type(files[name]) is bytes,
            "ss132_order",
        )
        positions = sha(
            encode(
                [
                    (k, cases[k], clips[k], passes[order][k])
                    for k in (keys if order == "forward" else keys[::-1])
                ]
            )
        )
        result[name] = dict(
            count=len(keys),
            batch=inputs[name],
            positions=positions,
            binding=sha(
                encode(
                    [arm, anchor, pin, order, positions, inputs[name], sha(files[name])]
                )
            ),
        )
    return result


def _metrics(obj):
    if type(obj) is dict:
        return all(
            type(k) is str and ((k == "wer_pct" and v is None) or _metrics(v))
            for k, v in obj.items()
        )
    return (type(obj) is int and obj >= 0) or (
        type(obj) is float and math.isfinite(obj) and obj >= 0
    )


def _table(report, inventory):
    require(
        type(report) is dict
        and report.keys() == prior._STATUS.keys() | {"groups"}
        and all(report[k] is flag for k, flag in prior._STATUS.items()),
        "ss132_status",
    )
    groups = report["groups"]
    require(
        type(groups) is dict
        and _metrics(groups)
        and groups["all"]["scheduled"] == inventory["counts"]["readable"]
        and groups["requests"]["scheduled"] == 768
        and groups["controls"]["scheduled"] == 760
        and all(
            groups["all"][k] == inventory["counts"][k]
            for k in (
                "additional",
                "no_crossing",
                "vetoed",
                "multiple",
                "no_crossing_unmarked",
            )
        )
        and groups["all"]["conservative"]["n"]
        == len(set(inventory["no_crossing_unmarked"]) - set(inventory["multiple"]))
        and all(
            g["n"] == g["additional"] <= g["scheduled"]
            and g["conservative"]["n"] <= g["no_crossing_unmarked"]
            for g in groups.values()
        ),
        "ss132_table",
    )
    return encode(report)


def house(root, arm, anchor, pin, *, wt=None, verify=None):
    require(
        words.runs.provenance.digest(pin)
        and (
            (isinstance(wt, Path) and verify is None)
            or (wt is None and words.runs.provenance.digest(verify))
        ),
        "ss132_mode",
    )
    before = _state(root, arm, anchor)
    folder = root / ("ss132-" + arm + "-house")
    if verify is None:
        require(not os.path.lexists(folder), "ss132_new")
        cached, stored = None, None
        target = prior._target(wt)

        def execute(body):
            return echo.execute(root, *target, body)
    else:
        cached = words.runs._stored(folder, verify, False, names=(*RECEIPTS, TABLE))
        stored = {k: cached[k] for k in RECEIPTS}
        execute = target = None
    seal, grid = asyncio.run(words.process(root, arm, anchor, verify=pin))
    require(seal == pin and _state(root, arm, anchor) == before, "ss132_change")
    cases, clips, passes, inventory = grid
    initial = sha(encode(grid))
    files, inputs, scores = simulate.evaluate(cases, clips, passes, execute, stored)
    slots = _bind(arm, anchor, pin, grid, files, inputs)
    report = score.report(cases, clips, passes, scores, inventory)
    files[TABLE] = _table(report, inventory)
    header = dict(
        schema="nexa-ss132-house-v1",
        pilot=False,
        initial_trial_eligible=False,
        **prior._STATUS,
        arm=arm,
        reference=anchor,
        asr=pin,
        grid=initial,
        target=dict(prior.TARGET),
        source=before[2],
        slots=slots,
        slot_order=list(RECEIPTS),
    )
    require(
        initial == sha(encode(grid))
        and (target is None or prior._target(wt) == target)
        and before == _state(root, arm, anchor),
        "ss132_change",
    )
    return words.seal(root, folder, header, files, cached, verify)


def _parse(argv):
    parser = exp.Parser(description=__doc__, allow_abbrev=False)
    parser.add_argument("root", type=Path)
    parser.add_argument("arm", choices=words.ARMS)
    parser.add_argument("anchor")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--preflight", action="count")
    mode.add_argument("--acquire", action="append")
    mode.add_argument("--verify-asr", action="append")
    mode.add_argument("--simulate", action="append")
    mode.add_argument("--verify", nargs=2, action="append")
    parser.add_argument("--wt", action="append", type=Path)
    args = parser.parse_args(argv)
    if (
        args.preflight not in (None, 1)
        or bool(args.wt) != bool(args.simulate)
        or any(
            x is not None and len(x) != 1
            for x in (
                args.wt,
                args.acquire,
                args.simulate,
                args.verify,
                args.verify_asr,
            )
        )
    ):
        parser.error("ss132_arguments")
    return args


def main(argv=None):
    args = _parse(argv)
    source = args.root, args.arm, args.anchor
    old = logging.root.manager.disable
    try:
        logging.disable(logging.CRITICAL)
        if args.simulate:
            pin = house(*source, args.simulate[0], wt=args.wt[0])
        elif args.verify:
            pin = house(*source, args.verify[0][0], verify=args.verify[0][1])
        else:
            pin, _ = asyncio.run(
                words.process(
                    *source,
                    acquire=args.acquire and args.acquire[0],
                    verify=args.verify_asr and args.verify_asr[0],
                )
            )
        print(pin)
        return 0
    except (KeyboardInterrupt, asyncio.CancelledError):
        return 130
    except Exception:
        print("ss132_failed", file=sys.stderr)
        return 1
    finally:
        logging.disable(old)


if __name__ == "__main__":
    raise SystemExit(main())
