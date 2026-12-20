"""SS140. Re-read the exact synthetic interval from each side of separation."""

import asyncio
import logging
import os
from pathlib import Path
import sys

from experiment import require
from hybrid_run import encode, sha
import separation_matched_score as score
import separation_matched_words as matched
import separation_rescue_run as rescue
import separation_rescue_words as words

TABLE = rescue.TABLE
RECEIPTS = rescue.RECEIPTS
SIDES = matched.SIDES


def _state(root, arm, anchor):
    stamp, original, identity = matched.context(root, arm, anchor)
    _, historical, simulation = rescue._state(root, arm, anchor)
    source = words.source(
        (
            matched,
            matched.inputs,
            matched.fresh_waves,
            rescue,
            score,
            score.rescue,
            score.wire,
            score.words,
            sys.modules[__name__],
        )
    )
    files = source["files"]
    for stage in (original, simulation):
        require(
            stage["checkout"] == source["checkout"]
            and all(
                files.setdefault(name, pin) == pin
                for name, pin in stage["files"].items()
            ),
            "ss140_deps",
        )
    tapes = [
        words.bank._snapshot(root / name)
        for name in ("ss140-" + arm + "-asr", "ss132-" + arm + "-house")
    ]
    return (stamp, historical, tapes, identity), dict(source, matched_plan=matched.PLAN)


def _previous(root, arm, anchor, inventory):
    old, pin = matched.PREVIOUS[arm]
    stored = words.runs._stored(
        root / ("ss132-" + arm + "-house"), pin, False, names=(*RECEIPTS, TABLE)
    )
    head = words.runs._load_pass(stored[words.INDEX])
    require(
        head["target"] == dict(rescue.prior.TARGET)
        and (head["reference"], head["asr"], head["arm"]) == (anchor, old, arm)
        and head["schema"] == "nexa-ss132-house-v1"
        and all(head[k] is flag for k, flag in rescue.prior._STATUS.items()),
        "ss140_previous",
    )
    table = stored[TABLE]
    require(
        rescue._table(words.runs._load_pass(table), inventory) == table,
        "ss140_previous",
    )
    return table


def _joint(cases, clips, passes, scores, inventory):
    result = score.report(cases, clips, passes, scores, inventory)
    require(
        type(result) is dict
        and result.keys() == rescue.prior._STATUS.keys() | {*SIDES, "pairs"}
        and all(result[k] is v for k, v in rescue.prior._STATUS.items())
        and type(result["pairs"]) is dict
        and rescue._metrics(result["pairs"]),
        "ss140_report",
    )
    for side in SIDES:
        rescue._table(result[side], inventory)
        groups = result[side]["groups"]
        require(
            result["pairs"].keys() == groups.keys()
            and all(
                pair["scheduled"] == groups[k]["scheduled"]
                and pair["n"] == groups[k]["n"]
                and pair["conservative"]["n"] == groups[k]["conservative"]["n"]
                for k, pair in result["pairs"].items()
            ),
            "ss140_totals",
        )
    return result


def house(root, arm, anchor, pin, *, wt=None, verify=None):
    digest = words.runs.provenance.digest
    require(
        digest(pin)
        and (
            (verify is None and isinstance(wt, Path)) or (wt is None and digest(verify))
        ),
        "ss140_mode",
    )
    before = _state(root, arm, anchor)
    folder = root / ("ss140-" + arm + "-house")
    if verify is None:
        require(not os.path.lexists(folder), "ss140_new")
        cached = None
        target = rescue.prior._target(wt)

        def execute(body):
            return rescue.echo.execute(root, *target, body)
    else:
        names = [s + "-" + n for s in SIDES for n in RECEIPTS] + [TABLE]
        cached = words.runs._stored(folder, verify, False, names=names)
        execute = target = None
    seal, grid = asyncio.run(matched.process(root, arm, anchor, verify=pin))
    require(seal == pin and before == _state(root, arm, anchor), "ss140_change")
    original = sha(encode(grid))
    cases, clips, passes, inventory, reference = grid
    old = _previous(root, arm, anchor, inventory)
    files, slots, scores = {}, {}, {}
    for side in SIDES:
        stored = matched._unpack(side, RECEIPTS, cached)
        raw, inputs, scores[side] = rescue.simulate.evaluate(
            cases, clips, passes[side], execute, stored
        )
        # _bind verifies only the common slot selection from inventory.
        # The ASR seal binds both distinct waveform schedules and the side
        # selects that schedule even for identical responses.
        arm_pin = sha(encode([pin, side]))
        slots[side] = rescue._bind(
            arm, anchor, arm_pin, (cases, clips, passes[side], inventory), raw, inputs
        )
        files.update(matched._pack(side, raw))
    result = _joint(cases, clips, passes, scores, inventory)
    replication = dict(
        reads_changed={
            order: sum(
                encode(reference[order][k]) != encode(passes["separated"][order][k])
                for k in clips
            )
            for order in words.ORDERS
        },
        same_report=encode(result["separated"]) == old,
    )
    files[TABLE] = encode(result)
    header = dict(
        schema="nexa-ss140-house-v1",
        pilot=False,
        initial_trial_eligible=False,
        **rescue.prior._STATUS,
        reference=anchor,
        arm=arm,
        asr=pin,
        grid=original,
        previous=matched.PREVIOUS[arm][1],
        replication=replication,
        target=dict(rescue.prior.TARGET),
        source=before[1],
        sides=list(SIDES),
        orders=list(words.ORDERS),
        slots=slots,
    )
    require(
        original == sha(encode(grid))
        and (target is None or rescue.prior._target(wt) == target)
        and before == _state(root, arm, anchor),
        "ss140_change",
    )
    return words.seal(root, folder, header, files, cached, verify)


def main(argv=None):
    # Same mutually exclusive modes and anchors as SS132. All output names
    # and both schemas are distinct. Replaying a seal never opens a model.
    args = rescue._parse(argv)
    options = (args.root, args.arm, args.anchor)
    old = logging.root.manager.disable
    mask = os.umask(0o077)
    try:
        logging.disable(logging.CRITICAL)
        if args.simulate:
            pin = house(*options, args.simulate[0], wt=args.wt[0])
        elif args.verify:
            source, seal = args.verify[0]
            pin = house(*options, source, verify=seal)
        else:
            pin, _ = asyncio.run(
                matched.process(
                    *options,
                    acquire=args.acquire and args.acquire[0],
                    verify=args.verify_asr and args.verify_asr[0],
                )
            )
        print(pin)
        return 0
    except (KeyboardInterrupt, asyncio.CancelledError):
        return 130
    except Exception:
        print("ss140_failed", file=sys.stderr)
        return 1
    finally:
        os.umask(mask)
        logging.disable(old)


if __name__ == "__main__":
    raise SystemExit(main())
