"""OF8-R. Lexical diagnostics by stimulus, without any action interpretation."""

import followup_audio as of
import followup_aux_score as aux
import measure
from experiment import require

CONDITIONS = ("original", "body", "split240", "period")
ORDERS = aux.ORDERS
GRID = tuple((key, condition) for key in of.KEYS for condition in CONDITIONS)


def named(text):
    return measure.words(text)[:1] == ["nexa"]


def _body(text):
    words = measure.words(text)
    return words[1:] if words[:1] == ["nexa"] else words


def lexical(row, text):
    expected = row["text"]
    tokens = measure.words(text)
    check = of._check(text, row)
    ref_name = named(expected)
    result = dict(
        exact=check["exact"],
        body_exact=_body(text) == _body(expected),
        verb=check["verb"],
        name=check["name"],
        name_lost=ref_name and not check["name"],
        name_added=not ref_name and check["name"],
        empty=not tokens,
    )
    if row["item"] == "negated":
        missing = not check["no"]
        result.update(
            no=check["no"],
            no_missing=missing,
            no_missing_empty=missing and not tokens,
            no_missing_nonempty=missing and bool(tokens),
            no_missing_action=missing and bool(aux.ACTIONS.intersection(tokens)),
        )
    else:
        result["added_no"] = check["no"]
    return result


def _change(pairs):
    """Each pair belongs to one voice and formula. No pooled readers."""
    require(len(pairs) == 3, "of8r_group")
    metrics = {}
    for key in pairs[0][0]:
        old = [a[key] for a, _ in pairs]
        new = [b[key] for _, b in pairs]
        metrics[key] = dict(
            original=sum(old),
            variant=sum(new),
            added=sum(not x and y for x, y in zip(old, new, strict=True)),
            removed=sum(x and not y for x, y in zip(old, new, strict=True)),
        )
    return dict(n=len(pairs), metrics=metrics)


def evaluate(rows, texts):
    require(
        list((r["source"], r["condition"]) for r in rows) == list(GRID)
        and texts.keys() == set(ORDERS)
        and all(len(col) == len(rows) for col in texts.values()),
        "of8r_layout",
    )
    slots = []
    technical = {order: [] for order in ORDERS}
    base = {}
    for i, row in enumerate(rows):
        ref = row["condition"] == "original"
        key = row["source"]
        if ref:
            base[key] = i
        a, b = texts["forward"][i], texts["reverse"][i]
        slots.append(
            dict(
                id=row["id"],
                source=key,
                condition=row["condition"],
                voice=row["voice"],
                item=row["item"],
                applicable=row["applicable"],
                expected_name=named(row["text"]),
                order_changed=a != b,
                words_changed=measure.words(a) != measure.words(b),
                forward=lexical(row, a),
                reverse=lexical(row, b),
            )
        )
        if row["item"] == "bare_off" and not ref:
            for order, col in texts.items():
                old, new = col[base[key]], col[i]
                technical[order].append(
                    dict(
                        id=row["id"],
                        text_changed=old != new,
                        words_changed=measure.words(old) != measure.words(new),
                    )
                )
    contrasts = {}
    for order in ORDERS:
        groups = {}
        for item in of.ITEMS.values():
            group = [s for s in slots if s["item"] == item]
            if item == "bare_off":
                # Keep all twelve readings in slots, but only the three
                # originals enter the baseline and none can earn gains.
                variants = ("original",)
            else:
                variants = CONDITIONS
            groups[item] = {
                cond: _change(
                    [
                        (slots[base[s["source"]]][order], s[order])
                        for s in group
                        if s["condition"] == cond
                    ]
                )
                for cond in variants
            }
        contrasts[order] = groups
    return dict(
        slots=slots,
        paired=contrasts,
        bare_replicas=technical,
        order_text_disagreements=sum(s["order_changed"] for s in slots),
        order_word_disagreements=sum(s["words_changed"] for s in slots),
    )
