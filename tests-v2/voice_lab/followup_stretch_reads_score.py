"""OF10-R. Per-stimulus diagnostics and eight fixed, non-voting comparisons."""

import followup_audio as of
import followup_pronunciation_score as base
from experiment import require
from followup_aux import ENGINES as CPU
from followup_aux_score import ACTIONS, ORDERS
from measure import words

ARMS = ("original", "verb", "lamp", "both")
GRID = tuple((k, arm) for k in of.KEYS for arm in ARMS)
UNPADDED = ("turbo", *CPU)
OFF = {"apaga", "apagar", "apagues"}
ON = ACTIONS - OFF


def lexical(row, text):
    tokens = set(words(text))
    expected, opposite = (OFF, ON) if row["item"].endswith("_off") else (ON, OFF)
    return dict(
        **base.lexical(row, text),
        light="luz" in tokens,
        expected_direction=bool(tokens & expected),
        opposite_direction=bool(tokens & opposite),
    )


def evaluate(rows, texts):
    require(
        [(r["source"], r["condition"]) for r in rows] == list(GRID)
        and texts.keys() == set(ORDERS),
        "of10r_layout",
    )
    slots = []
    lookup = {}
    for r, f, b in zip(rows, texts["forward"], texts["reverse"], strict=True):
        slot = dict(
            **{
                k: r[k]
                for k in ("id", "source", "condition", "voice", "item", "applicable")
            },
            expected_name=base.named(r["text"]),
            order_changed=f != b,
            words_changed=words(f) != words(b),
            forward=lexical(r, f),
            reverse=lexical(r, b),
        )
        slots.append(slot)
        lookup[r["item"], r["voice"], r["condition"]] = slot

    def change(order, item, arm):
        return base._change(
            [
                (lookup[item, i, "original"][order], lookup[item, i, arm][order])
                for i in range(3)
            ]
        )

    return dict(
        slots=slots,
        paired={
            o: {
                item: {a: change(o, item, a) for a in ARMS}
                for item in of.ITEMS.values()
            }
            for o in ORDERS
        },
        order_text_disagreements=sum(s["order_changed"] for s in slots),
        order_word_disagreements=sum(s["words_changed"] for s in slots),
    )


def primary(slots):
    """Only named_off, voices 0 and 1. Neither padding nor 'both' is a vote."""
    fixture = {
        (s["voice"], s["condition"]): s["views"]
        for s in slots
        if s["item"] == "named_off"
    }
    require(len(fixture) == 12 and len(UNPADDED) == 4, "of10r_primary")
    comparisons = []
    for voice in (0, 1):
        for reader in UNPADDED:
            views = {arm: fixture[voice, arm][reader] for arm in ARMS}
            row = dict(
                voice=voice,
                reader=reader,
                drift=[arm for arm in ARMS if views[arm]["words_changed"]],
            )
            for order in ORDERS:
                exact = {arm: views[arm][order]["exact"] for arm in ARMS}
                row[order] = dict(
                    exact=exact, pattern=exact["verb"] and not exact["lamp"]
                )
            comparisons.append(row)
    summary = {
        order: dict(
            original_failed=sum(not c[order]["exact"]["original"] for c in comparisons),
            pattern=sum(c[order]["pattern"] for c in comparisons),
        )
        for order in ORDERS
    }
    stable = all(not set(c["drift"]).difference({"both"}) for c in comparisons)
    return dict(
        n=len(comparisons),
        comparisons=comparisons,
        summary=summary,
        stable=stable,
        reproduced=stable
        and all(s["pattern"] == s["original_failed"] == 8 for s in summary.values()),
    )
