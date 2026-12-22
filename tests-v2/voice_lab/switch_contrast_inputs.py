"""WK356. Rebind the signed GR5 calendar and project one BA15 row per arm.

The caller verifies both synthetic banks, the PCM and acquisition versions.
The catalog binds a slot to (wave, start, end), never to duration or text.
Only the unpadded first Turbo read crosses this boundary, including "".
"""

from experiment import Invalid, require
import granite_inputs as gr
from hybrid_run import encode
import literal_delivery_inputs as wn13
from ma1_score import ERRORS
import wake_literal_score as wn9
from whisper_lateral_inputs import _interval

_LABEL = {name: target for target, name in wn9._EXPECTED.items()}


def _text(value):
    require(
        type(value) is str and "\0" not in value and len(value.encode("utf-8")) <= 4096,
        "wk356_text",
    )
    return value


def _project(bank):
    require(
        type(bank) is gr.Bank
        and type(bank.batch) is tuple
        and type(bank.keys) is list
        and len(bank.keys) == gr.COUNT == 521
        and all(type(k) is str for k in bank.keys)
        and type(bank.slots) is dict
        and gr.cpu.STEP == 1280,
        "wk356_bank",
    )
    cases, runs, tables = bank.batch
    groups, columns = gr.score._prepare(cases, runs, tables)
    require(
        tuple(runs) == tuple(tables) == tuple(bank.slots) == gr.score.live.ARMS
        and all(
            type(bank.slots[a]) is dict and tuple(bank.slots[a]) == tuple(columns[a])
            for a in runs
        ),
        "wk356_order",
    )
    projected = {arm: [] for arm in runs}
    intervals, first = {}, {}
    switches = literals = 0
    for key, case in cases.items():
        goal, exact, _ = wn9._reference("ba15", case)
        switches += goal is not None
        literals += exact is not None
        reference = dict(
            category=_text(case["category"]),
            item=case["item"],
            text=_text(case["text"]),
            target=_LABEL[goal] if goal is not None else None,
            literal=_LABEL[exact] if exact is not None else None,
        )
        for arm, events in runs.items():
            event = events[key]
            slot = turbo = None
            complete = cut = False
            if event["clips"]:
                (clip,) = event["clips"]
                start, end = clip["start"], clip["end"]
                _interval(case, start, end)
                slot = bank.slots[arm][key]
                require(
                    type(slot) is int
                    and slot == intervals.setdefault((key, start, end), len(intervals)),
                    "wk356_slot",
                )
                turbo = _text(columns[arm][key]["reads"][0]["text"])
                require(first.setdefault(slot, turbo) == turbo, "wk356_shared")
                state = gr.score.live.coverage((case["onset"], case["end"]), clip)
                complete = state["state"] == "complete"
                cut = clip["leading_speech_cut"]
            projected[arm].append(
                dict(
                    reference,
                    detected=event["detected"] > 0,
                    slot=slot,
                    turbo=turbo,
                    complete=complete,
                    cut=cut,
                )
            )

    schedule = [[*span, bank.keys[i]] for span, i in intervals.items()]
    wn13._catalog(encode(schedule))
    require(
        sum(b - a for _, a, b in intervals) == wn13.FRAMES * gr.cpu.STEP
        and (
            literals,
            switches - literals,
            len(groups["requests"]) - switches,
            len(groups["controls"]),
        )
        == wn9._COUNTS["ba15"],
        "wk356_grid",
    )
    return projected


def rows(bank: gr.Bank) -> dict[str, list[dict]]:
    """Preserve all cases, including detected waves without a publication."""
    try:
        return _project(bank)
    except ERRORS:
        pass
    raise Invalid("wk356_inputs") from None
