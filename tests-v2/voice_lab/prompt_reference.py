"""PJ87. HF84-N replies only, for a caller-authenticated .61 FJ2 acquisition.

The binary and its fixture are selected outside this module, never inferred
from a reply, a recognizer feature or the presence of a particular turn.
"""

import function_journey as fj
from function_journey_types import Case, Initial, Oracle
import journey_clock
import journey_effects
import journey_join
import journey_score
import journey_signal


def oracle(case: Case, initial: Initial | None = None) -> Oracle:
    """Preserve every FJ1 obligation except the two literal clarifications."""
    expected = fj.oracle(case, initial)
    if case["expected"] == "ask_climate":
        # f4fdf5cd voice_lab.rs configures the local desk unit, with cool
        # available and set_hvac_mode granted. F11 names no other room.
        return {
            **expected,
            "reply": "¿En qué modo? Decí mi nombre y después «prendé el aire en frío».",
        }
    if case["expected"] == "ask_scene":
        return {
            **expected,
            "reply": "¿Qué escena querés activar? Decí mi nombre y después pedime activar la escena con su nombre y la habitación.",
        }
    return expected


def analyze(root, cases, rows, asr):
    """Use the original FJ2 evidence checks and scoring with this one oracle."""
    items = []
    for row, joins in zip(rows, journey_join.join(rows, asr), strict=True):
        case = cases[row["case"]["id"]]
        effects = journey_effects._check(case, row, oracle)
        clock = journey_clock._check(case, row, oracle)
        signal = journey_signal.check(root, case, row, joins)
        kind = oracle(case, row["case"]["initial"])["kind"]
        items.append(journey_score._item(case, row, signal, effects, clock, kind))
    return items
