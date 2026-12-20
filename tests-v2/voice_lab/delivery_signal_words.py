"""FT64-W. Paired lexical measurements on the first synthetic FJ2 deliveries.

The caller authenticates the campaign, PCM and both passes. BA1 supplies
the lexical references. Original is the measured first FJ2 read, including
blanks, before any retry. Each pass compares against that read and its own
native view. Reverse also compares against forward. Gained and lost mean
that a flag turned on or off, even for adverse flags.

Scores use delivered waves only. Micro WER pools edits and reference words.
Scripts count BA1 split and phrase index once across voices and profiles.
Exact matches use normalized words. A single deletion leaves all other
words unchanged. FT59-M scores verb classes and omission roles on nonempty
word sequences for F01-F07. The switch direction flags use F01-F05.
Blank and punctuation-only reads both count as empty. Marker losses follow
FT57-BS even on an empty delivery.
Groups overlap. Crop groups condition on delivery. Geometric losses refer to
BA1 bounds, independently of the leading speech cut flag. No inference of
speech, speaker, authorization, routing or effects.
"""

from collections import Counter
import math
import struct

import addressed_words
from causal_voice import FRAME
import delivery_echo as echo
import delivery_signals as signals
import delivery_words as lexical
from experiment import Invalid, require
import function_journey as fj
import journey_delta
import journey_reasons
import measure
import transfer_score
from voice_design_capture import BAD
from voice_design_pass import PINS

_DIRECTIONS = ("forward", "reverse")
_QUALITY = ("avg_logprob", "compression_ratio", "no_speech_prob")
_ITEM = set(
    "kind score solo ambiguous leading_speech_cut rms samples shadow command_tail "
    "age_ms bound_age_ms reads trace".split()
)
_TRACE = set(
    "tail prior_publications live_reread post_turn_reads reread_differs "
    "clock_estimated missing_capture missing_bound without_turn unrepresentable".split()
)
_FLAGS = (
    "empty",
    "exact",
    "initial_nexa_correct",
    "initial_nexa_without_address",
    "verb_exact",
    "omitted_verb",
    "direction_same",
    "direction_opposite",
    "direction_conflict",
    "direction_missing",
    "literal_intent",
    "lost_no",
    "lost_cancela",
    "lost_either",
    "lost_negation",
    "control_as_switch",
    "control_switch_lost_marker",
    "control_switch_lost_negation",
    "formula_goal",
    "control_as_formula",
    "control_formula_lost_marker",
)


def _read(read):
    require(
        type(read) is dict
        and read.keys() == {"text", *_QUALITY}
        and echo._read(read) == read,
        "ft64w_read",
    )


def _item(case, entry, history, item):
    bits = history["bits"]
    start, end = entry["begin"], entry["end"]
    require(
        type(entry) is dict
        and entry.keys() == lexical._ENTRY
        and type(entry["key"]) is str
        and PINS.fullmatch(entry["key"])
        and type(item) is dict
        and item.keys() == _ITEM
        and type(start) is type(end) is type(item["samples"]) is int
        and 0 <= start < end <= case["samples"]
        and start % FRAME == 0
        and 0 < end - start == item["samples"] <= 112000
        and bits["coverage"]
        is entry["complete"]
        is (start <= case["onset"] and case["end"] <= end)
        and bits["desk"] is True
        and type(item["kind"]) is type(entry["kind"]) is int
        and item["kind"] == entry["kind"] in (1, 5)
        and item["ambiguous"] is entry["ambiguous"] is bits["ambiguous"]
        and type(item["leading_speech_cut"]) is type(item["solo"]) is bool
        and item["leading_speech_cut"] is entry["leading_cut"]
        and all(echo._f32(item[k], 0, 1) == item[k] for k in ("score", "rms"))
        and type(item["shadow"]) is str
        and "\0" not in item["shadow"]
        and len(item["shadow"].encode()) <= 8192,
        "ft64w_delivery",
    )
    reads, trace = item["reads"], item["trace"]
    require(type(reads) is list and 1 <= len(reads) <= 2, "ft64w_attempts")
    for read in reads:
        _read(read)
    first = measure.words(reads[0]["text"])
    tail = history["labels"]["tail"]
    require(
        bits["exact"] is (first == measure.words(case["text"]))
        and (not bits["asr_ok"] or bool(first))
        and type(trace) is dict
        and trace.keys() == _TRACE
        and trace["tail"] == tail
        and item["command_tail"] == (tail if tail in echo._STATES else "unknown")
        and trace["unrepresentable"] == []
        and trace["without_turn"] is (not history["decisions"])
        and trace["clock_estimated"] is True
        and type(trace["prior_publications"]) is int
        and trace["prior_publications"] >= 0
        and type(trace["post_turn_reads"]) is int
        and trace["post_turn_reads"] in range(3)
        and all(
            x is None or type(x) is int and 0 <= x < 2**64
            for x in (item["age_ms"], item["bound_age_ms"])
        )
        and trace["missing_capture"] is (item["age_ms"] is None)
        and trace["missing_bound"] is (item["bound_age_ms"] is None)
        and trace["live_reread"]
        in (echo._PAD.values() if len(reads) == 2 else ("none",))
        and trace["reread_differs"]
        is (reads[0]["text"] != reads[1]["text"] if len(reads) == 2 else None),
        "ft64w_original",
    )


def _validate(cases, ledger, baseline, items, passes):
    require(
        all(type(x) is dict for x in (cases, ledger, baseline, items, passes))
        and len(cases) == 1204
        and list(cases) == list(ledger) == list(baseline) == list(items)
        and tuple(passes) == _DIRECTIONS,
        "ft64w_inventory",
    )
    bits = journey_reasons._bits(baseline)
    journey_delta._keys(cases, bits, bits)
    delivered = []
    for k, c in cases.items():
        entry = ledger[k]
        require(
            c.keys() == fj.Case.__required_keys__
            and c["room"] == "escritorio"
            and type(c["length_scale"]) is float
            and math.isfinite(c["length_scale"])
            and c["length_scale"] > 0
            and all(
                type(c[field]) is int
                for field in ("speaker", "seed", "clipped", "pause_ms")
            )
            and 0 <= c["clipped"] <= c["samples"]
            and baseline[k]["condition"]
            == dict(
                id=k, scene="solo", model="silent", fault="none", initial=c["initial"]
            )
            and bits[k]["command"] is (entry is not None)
            and (items[k] is None) == (entry is None),
            "ft64w_join",
        )
        if entry is None:
            require(not baseline[k]["decisions"], "ft64w_absence")
            continue
        _item(c, entry, baseline[k], items[k])
        delivered.append(k)
    require(
        Counter(cases[k]["cohort"] for k in delivered)
        == dict(reference=44, variant=88, control=180)
        and len({ledger[k]["key"] for k in delivered}) == len(delivered),
        "ft64w_counts",
    )
    for grid in passes.values():
        require(type(grid) is dict and list(grid) == delivered, "ft64w_order")
        for row in grid.values():
            require(type(row) is dict and tuple(row) == signals.NAMES, "ft64w_views")
            for read in row.values():
                _read(read)
    return delivered


def _score(case, text, formulas):
    row = transfer_score._score(case, text, formulas)
    # FT59-M assigns a verb and an omission role only to usable F01-F07.
    status = "ok" if text.strip() else "empty"
    observed = lexical._observe(case, dict(status=status, text=text))
    parts = observed.parts or {}
    hyp = tuple(measure.words(text))
    row.update(
        blank=int(status == "empty"),
        no_words=int(observed.status == "no_words"),
        single_deletion=int(
            row["word_errors"] == 1 and len(hyp) == row["reference_words"] - 1
        ),
        verb_reference=int(case["goal"] in lexical._GOALS),
        verb_scored=int(bool(parts)),
        through_verb=int("through_verb" in observed.flags),
        verb_word=int("verb_word" in observed.flags),
    )
    for kind in (
        "exact",
        "same_direction",
        "opposite",
        "absent",
        "ambiguous",
        "payment",
        "neighbor",
        "other",
    ):
        row["verb_" + kind] = int(parts.get("verb") == kind)
    for role in ("name", "verb", "article", "noun", "room", "value", "modifier"):
        row["omitted_" + role] = int(parts.get("one_omission") == role)
    return row, hyp


def _column(cases, formulas, reads):
    scores, wire = {}, {}
    for k, read in reads.items():
        scores[k], words = _score(cases[k], read["text"], formulas)
        # Compare f32 payloads even for different signs of zero.
        quality = struct.pack("<fff", *(read[field] for field in _QUALITY))
        wire[k] = (read["text"], words, quality)
    return scores, wire


def _paired(before, after, keys):
    old, left = before
    new, right = after
    gained, lost = dict.fromkeys(_FLAGS, 0), dict.fromkeys(_FLAGS, 0)
    text = words = quality = only = fewer = more = 0
    for k in keys:
        a, b = left[k], right[k]
        text += a[0] != b[0]
        words += a[1] != b[1]
        quality += a[2] != b[2]
        only += a[0] == b[0] and a[2] != b[2]
        delta = new[k]["word_errors"] - old[k]["word_errors"]
        fewer += delta < 0
        more += delta > 0
        for flag in _FLAGS:
            diff = new[k][flag] - old[k][flag]
            if diff:
                (gained if diff > 0 else lost)[flag] += 1
    return dict(
        n=len(keys),
        wire_changed=text + only,
        text_changed=text,
        words_changed=words,
        quality_changed=quality,
        quality_only=only,
        fewer_errors=fewer,
        equal_errors=len(keys) - fewer - more,
        more_errors=more,
        gained=gained,
        lost=lost,
    )


def _groups(cases, ledger, delivered):
    all_ids = set(cases)
    seen = set(delivered)

    def where(field, value):
        return {k for k, c in cases.items() if c[field] == value}

    request = where("request", True)
    control = all_ids - request
    reference = where("cohort", "reference")
    variant = request - reference
    holdout = where("split", "holdout")
    on, off = where("goal", "f01"), where("goal", "f02")
    complete = {k for k in seen if ledger[k]["complete"]}
    cut = {k for k in seen if ledger[k]["leading_cut"]}
    return dict(
        all=all_ids,
        request=request,
        reference=reference,
        variant=variant,
        control=control,
        named_control=control & where("named", True),
        unaddressed_control=where("control", "unaddressed"),
        prohibition=where("control", "prohibition"),
        withdrawal=where("control", "withdrawal"),
        holdout=holdout,
        holdout_request=holdout & request,
        holdout_control=holdout & control,
        f01=on,
        f01_reference=on & reference,
        f01_variant=on & variant,
        f02=off,
        off_literal=off & reference,
        f02_variant=off & variant,
        holdout_f01=on & holdout,
        holdout_f02=off & holdout,
        complete=complete,
        partial=seen - complete,
        lost_start={k for k in seen if ledger[k]["begin"] > cases[k]["onset"]},
        lost_end={k for k in seen if ledger[k]["end"] < cases[k]["end"]},
        leading_cut=cut,
        no_leading_cut=seen - cut,
        request_partial=request & (seen - complete),
        control_partial=control & (seen - complete),
        request_leading_cut=request & cut,
        control_leading_cut=control & cut,
    )


def _report(cases, ledger, baseline, items, passes):
    delivered = _validate(cases, ledger, baseline, items, passes)
    formulas = transfer_score._formulas(cases.values())
    original = _column(cases, formulas, {k: items[k]["reads"][0] for k in delivered})
    columns = {
        (side, name): _column(cases, formulas, {k: grid[k][name] for k in delivered})
        for side, grid in passes.items()
        for name in signals.NAMES
    }
    groups = _groups(cases, ledger, delivered)

    def scripts(ids):
        return len({(cases[k]["split"], k.split("-")[2]) for k in ids})

    def group(ids):
        keys = ids & original[0].keys()
        views = {}
        for name in signals.NAMES:
            view = {}
            for side in _DIRECTIONS:
                col = columns[side, name]
                view[side] = dict(
                    score=addressed_words._summed(col[0], keys),
                    vs_original=_paired(original, col, keys),
                    vs_native=_paired(columns[side, "native"], col, keys),
                )
            view["reverse_vs_forward"] = _paired(
                columns["forward", name], columns["reverse", name], keys
            )
            views[name] = view
        return dict(
            scheduled=len(ids),
            delivered=len(keys),
            absent=len(ids) - len(keys),
            scripts=scripts(ids),
            delivered_scripts=scripts(keys),
            complete=len(keys & groups["complete"]),
            partial=len(keys & groups["partial"]),
            lost_start=len(keys & groups["lost_start"]),
            lost_end=len(keys & groups["lost_end"]),
            leading_cut=len(keys & groups["leading_cut"]),
            ambiguous=sum(ledger[k]["ambiguous"] for k in keys),
            original=addressed_words._summed(original[0], keys),
            views=views,
        )

    return dict(
        schema="nexa-synthetic-ft64w-v1",
        synthetic_only=True,
        independent_validation=False,
        production_authorized_by_report=False,
        physical_actions_measured=False,
        waves=len(cases),
        delivered=len(delivered),
        groups={name: group(ids) for name, ids in groups.items()},
    )


def report(cases, ledger, baseline, items, passes) -> dict:
    """Use the first four FT64-I outputs and both grids restored to BA1 order."""
    try:
        return _report(cases, ledger, baseline, items, passes)
    except BAD:
        raise Invalid("ft64w_inputs") from None
