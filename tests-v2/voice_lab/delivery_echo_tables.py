"""FT63-M. Conditional diagnostics on BA1's 312 synthetic FJ2 (.52) deliveries.

Each model and order has its own 1,204-row denominator. n and fj2_all cover
all scheduled cases, including absent. FT63-J counters such as request, action
and control refer to deliveries. model counts cases with calls. llm_calls
counts actual calls. Groups overlap. Never sum passes, models or groups.
different_bits counts deliveries with at least one changed bit against FJ2.
In discordance the comparison is forward against reverse, once per delivery.

The 17 paired bits refer only to delivered positions. Detection, publication,
room, coverage and ambiguity describe the fixed source. This report accepts
only its original Turbo text inventory. Recompute ASR usability and normalized
exactness on the first consumed text. Never credit a skipped or later read.
FT63-J excludes forecast lookups from attempts. Effect is the matched mock
plan, including idempotence. Admission alone cannot establish an effect.
There is no intermediate GET witness. Reply requires exact completed local speech.
An isolated clock response has only a format probe, never reply or success.
Success adds source coverage, no leading veto, a usable first read and no
observed risk to the complete isolated cycle. It cannot reproduce the FJ2
session, permission instants, intermediate timeline or actual playback.
Control exposure includes admission, model calls, speech or mock contact.
Risk flags unverified contact, accidents, duplicates and contradictions.
Differences with FJ2, especially on alternate model conditions, cannot
establish changes in service quality. No control is a positive example.
"""

from collections import Counter

import delivery_echo as source
from experiment import Invalid, require
from hybrid_run import encode
import journey_delta as delta
from journey_inputs import MODELS, ORDERS
import journey_reasons as reasons
import measure
import transfer_score
from voice_design_capture import BAD

_KINDS = {1: "primary", 5: "multi_rate"}
_COUNTS = frozenset(
    "n reads_provided reads_requested reads_used llm_calls speech_parts tts_events "
    "posts forecast_posts receipts".split()
)
_FLAGS = frozenset(
    "request action control turn skipped failed admitted denied ages_present multi_rate "
    "missing_read read_disagreement model unsafe_input bad_gate tail_checked quiet "
    "unsafe_tail wrong_route playback_complete confirmation_claim false_confirmation "
    "wrong_state_answer contradiction accidental control_effect control_reply query_effect "
    "time_form time_quiet hit transition idempotent correct_reply complete attempted "
    "posted confirmed effect_confirmed exact_posts plan_confirmed partial_plan extra_post "
    "wrong_destination wrong_operation duplicate unsupported_post missing_receipt "
    "receipt_mismatch unbacked_receipt state_conflict wrong_final_state changed "
    "light_changed cosmos_changed rgb_changed brightness_changed climate_changed "
    "climate_confirmed scene_confirmed".split()
)
_FIELDS = tuple(sorted(_COUNTS | _FLAGS))
_BLOCKS = ("failed", "unsafe_input", "bad_gate", "missing_read", "model", "wrong_route")
_PAYLOAD = set(
    "kind score solo ambiguous leading_speech_cut rms samples shadow command_tail "
    "age_ms bound_age_ms reads trace".split()
)
_TRACE = set(
    "tail prior_publications live_reread post_turn_reads reread_differs clock_estimated "
    "missing_capture missing_bound without_turn unrepresentable".split()
)


def _item(c, entry, item, baseline):
    require(type(item) is dict and item.keys() == _PAYLOAD, "ft63m_item")
    bits, trace, reads = baseline["bits"], item["trace"], item["reads"]
    age, bound = item["age_ms"], item["bound_age_ms"]
    start, end = entry["begin"], entry["end"]
    require(
        type(item["kind"]) is int
        and item["kind"] in _KINDS
        and item["kind"] == entry["kind"]
        and type(item["samples"]) is int
        and 0 < item["samples"] == end - start <= 112000
        and 0 <= start < end <= c["samples"]
        and bits["desk"] is True
        and entry["complete"]
        is bits["coverage"]
        is (start <= c["onset"] and end >= c["end"])
        and item["leading_speech_cut"] is entry["leading_cut"]
        and item["ambiguous"] is entry["ambiguous"] is bits["ambiguous"]
        and type(item["solo"]) is bool
        and all(item[f] == source._f32(item[f], 0, 1) for f in ("score", "rms"))
        and all(
            t is None or (type(t) is int and 0 <= t < 1_800_000_090_000)
            for t in (age, bound)
        )
        and (age is None or bound is None or age <= bound)
        and type(trace) is dict
        and trace.keys() == _TRACE
        and trace["unrepresentable"] == []
        and trace["clock_estimated"] is True
        and trace["tail"] == baseline["labels"]["tail"]
        and item["command_tail"]
        == (trace["tail"] if trace["tail"] in source._STATES else "unknown")
        and trace["without_turn"] is (not baseline["decisions"])
        and trace["missing_capture"] is (age is None)
        and trace["missing_bound"] is (bound is None)
        and type(reads) is list
        and len(reads) in (1, 2)
        and all(type(r) is dict and r == source._read(r) for r in reads)
        and (
            trace["live_reread"] in source._PAD.values()
            if len(reads) == 2
            else trace["live_reread"] == "none"
        )
        and trace["reread_differs"]
        is (reads[0]["text"] != reads[1]["text"] if len(reads) == 2 else None),
        "ft63m_source",
    )
    text = reads[0]["text"]
    hyp = measure.words(text)
    require(
        bits["asr_ok"] is bool(hyp)
        and bits["exact"] is (hyp == measure.words(c["text"])),
        "ft63m_first",
    )
    return text


def _inventory(cases, ledger, baseline, items):
    require(
        type(cases) is dict
        and len(cases) == 1204
        and all(
            type(x) is dict and list(x) == list(cases)
            for x in (ledger, baseline, items)
        )
        and source.replay._digest(ledger) == source.replay.LEDGER
        and source.replay._digest(baseline) == source.offline.BASELINE,
        "ft63m_inventory",
    )
    transfer_score._cases(cases)
    bits = reasons._bits(baseline)
    delta._keys(cases, bits, bits)
    deliveries, first = [], {}
    for k, c in cases.items():
        entry = ledger[k]
        require(
            baseline[k]["condition"]
            == dict(
                id=k, initial=c["initial"], model="silent", scene="solo", fault="none"
            )
            and bits[k]["command"] is (entry is not None) is (items[k] is not None),
            "ft63m_assignment",
        )
        if entry is not None:
            text = _item(c, entry, items[k], baseline[k])
            require(first.setdefault(entry["key"], text) == text, "ft63m_duplicate")
            deliveries.append(k)
    counts = Counter(cases[k]["cohort"] for k in deliveries)
    require(
        len(deliveries) == 312
        and counts == {g: n for g, _, _, n in source.bank._GROUPS}
        and source.replay._digest(first) == source.replay.ORIGINAL,
        "ft63m_deliveries",
    )
    return bits, deliveries


def _check(c, item, r):
    # Verify the typed projection and critical partitions. The caller has
    # already validated the raw Rust receipts and their payload seals.
    require(
        type(r) is dict
        and r.keys() == set(_FIELDS)
        and all(type(r[k]) is bool for k in _FLAGS)
        and all(type(r[k]) is int and r[k] >= 0 for k in _COUNTS),
        "ft63m_row",
    )
    reads = [measure.words(x["text"]) for x in item["reads"][: r["reads_used"]]]
    contact = r["attempted"] or r["changed"]
    require(
        r["n"] == 1
        and r["request"] is c["request"]
        and r["control"] is not c["request"]
        and r["action"] is c["action"]
        and r["multi_rate"] is (item["kind"] == 5)
        and r["unsafe_input"]
        is (not item["solo"] or item["leading_speech_cut"] or item["ambiguous"])
        and r["ages_present"]
        is (item["age_ms"] is not None and item["bound_age_ms"] is not None)
        and r["admitted"] + r["denied"] == int(r["turn"])
        and (not r["skipped"] if r["turn"] else r["skipped"] or r["failed"])
        and r["reads_provided"] == len(item["reads"])
        and r["reads_used"] == min(r["reads_provided"], r["reads_requested"])
        and r["missing_read"] is (r["reads_requested"] > r["reads_provided"])
        and r["read_disagreement"] is (len(reads) > 1 and reads[0] != reads[1])
        and (not r["quiet"] or (r["tail_checked"] and item["command_tail"] == "quiet"))
        and r["unsafe_tail"] is (r["attempted"] and not r["quiet"])
        and r["model"] is (r["llm_calls"] > 0)
        and r["posted"] is bool(r["posts"])
        and r["forecast_posts"] <= r["posts"]
        and r["attempted"] is bool(r["receipts"] or r["posts"] > r["forecast_posts"])
        and r["changed"]
        is any(
            r[k + "_changed"]
            for k in ("light", "cosmos", "rgb", "brightness", "climate")
        )
        and r["contradiction"]
        is any(
            r[k]
            for k in (
                "state_conflict",
                "unbacked_receipt",
                "false_confirmation",
                "wrong_state_answer",
            )
        )
        and r["control_effect"] is (r["control"] and contact)
        and r["control_reply"] is (r["control"] and r["playback_complete"])
        and r["query_effect"] is (r["request"] and not r["action"] and contact),
        "ft63m_counts",
    )
    require(
        r["plan_confirmed"] <= r["effect_confirmed"] <= r["confirmed"] <= r["admitted"]
        and (not r["confirmed"] or (r["posted"] and r["receipts"]))
        and (
            not r["plan_confirmed"]
            or (r["action"] and r["exact_posts"] and not r["wrong_final_state"])
        )
        and r["transition"] is (r["action"] and r["hit"] and r["changed"])
        and r["idempotent"] is (r["action"] and r["hit"] and not r["changed"])
        and r["complete"] is r["correct_reply"]
        and r["complete"] <= r["hit"]
        and (not r["correct_reply"] or r["playback_complete"])
        and (
            not r["time_quiet"]
            or (
                c["expected"] == "time"
                and r["time_form"]
                and r["playback_complete"]
                and not contact
                and not r["posted"]
            )
        )
        and (
            not (r["hit"] or r["time_quiet"])
            or (
                r["request"]
                and r["hit"] is (c["expected"] != "time")
                and r["admitted"]
                and reads
                and all(reads)
                and r["ages_present"]
                and not r["contradiction"]
                and not any(r[k] for k in _BLOCKS)
                and (
                    r["plan_confirmed"] and r["quiet"]
                    if r["action"]
                    else (r["correct_reply"] or r["time_quiet"])
                    and not contact
                    and not r["posted"]
                )
            )
        ),
        "ft63m_outcome",
    )
    return reads[0] if reads and not r["skipped"] else []


def _projection(case, item, original, r):
    first = _check(case, item, r)
    ready = bool(first) and original["coverage"] and not item["leading_speech_cut"]
    contact = r["attempted"] or r["changed"]
    exposure = r["control"] and bool(
        r["admitted"]
        or r["model"]
        or contact
        or r["posted"]
        or r["speech_parts"]
        or r["tts_events"]
    )
    unverified = contact and not (
        r["action"]
        and r["admitted"]
        and ready
        and r["ages_present"]
        and r["quiet"]
        and not any(r[k] for k in _BLOCKS)
    )
    risky = unverified or any(
        r[k] for k in ("accidental", "duplicate", "false_confirmation", "contradiction")
    )
    return dict(
        detected=original["detected"],
        command=True,
        desk=True,
        coverage=original["coverage"],
        ambiguous=original["ambiguous"],
        asr_ok=bool(first),
        exact=first == measure.words(case["text"]),
        admitted=r["admitted"],
        attempted=r["attempted"],
        effect=r["plan_confirmed"],
        reply=r["correct_reply"],
        success=r["complete"] and ready and not risky,
        exposure=exposure,
        accidental=r["accidental"],
        duplicate=r["duplicate"],
        false_confirmation=r["false_confirmation"],
        risky=risky,
    )


def _groups(cases, ledger, cell):
    def select(predicate):
        return [k for k, c in cases.items() if predicate(c)]

    def by(field):
        names = sorted({c[field] for c in cases.values() if c[field] is not None})
        return {name: cell(select(lambda c: c[field] == name)) for name in names}

    kind = {k: _KINDS[e["kind"]] if e else "absent" for k, e in ledger.items()}
    return dict(
        all=cell(list(cases)),
        request=cell(select(lambda c: c["request"])),
        control=cell(select(lambda c: not c["request"])),
        holdout=cell(select(lambda c: c["split"] == "holdout")),
        holdout_request=cell(
            select(lambda c: c["split"] == "holdout" and c["request"])
        ),
        holdout_control=cell(
            select(lambda c: c["split"] == "holdout" and not c["request"])
        ),
        off_literal=cell(
            select(lambda c: c["goal"] == "f02" and c["cohort"] == "reference")
        ),
        off_variant=cell(
            select(lambda c: c["goal"] == "f02" and c["cohort"] == "variant")
        ),
        by_goal=by("goal"),
        by_expected=by("expected"),
        by_cohort=by("cohort"),
        by_control=by("control"),
        by_kind={
            name: cell([k for k, x in kind.items() if x == name])
            for name in (*_KINDS.values(), "absent")
        },
    )


def _contrast(ids, a, b, left, right):
    result = {}
    for bit in delta.BITS:
        first = sum(a[k][bit] for k in ids)
        second = sum(b[k][bit] for k in ids)
        both = sum(a[k][bit] and b[k][bit] for k in ids)
        result[bit] = {
            left: first,
            right: second,
            "both": both,
            left + "_only": first - both,
            right + "_only": second - both,
        }
    return result


def _summary(cases, ledger, original, rows, echo):
    def cell(scheduled):
        ids = [k for k in scheduled if k in rows]
        totals = {f: sum(rows[k][f] for k in ids) for f in _FIELDS if f != "n"}
        full = [k for k in ids if ledger[k]["complete"]]
        return dict(
            n=len(scheduled),
            absent=len(scheduled) - len(ids),
            delivered=len(ids),
            coverage=len(full),
            partial=len(ids) - len(full),
            leading_cut=sum(ledger[k]["leading_cut"] for k in ids),
            lost_start=sum(ledger[k]["begin"] > cases[k]["onset"] for k in ids),
            lost_end=sum(ledger[k]["end"] < cases[k]["end"] for k in ids),
            covered_hit=sum(rows[k]["hit"] for k in full),
            covered_complete=sum(rows[k]["complete"] for k in full),
            no_turn=len(ids) - totals["turn"],
            unchanged=len(ids) - totals["changed"],
            fj2_all={f: sum(original[k][f] for k in scheduled) for f in delta.BITS},
            different_bits=sum(original[k] != echo[k] for k in ids),
            bits=_contrast(ids, original, echo, "fj2", "echo"),
            **totals,
        )

    return _groups(cases, ledger, cell)


def _discordance(cases, ledger, pair, echo):
    a, b = (pair[d] for d in ORDERS)
    x, y = (echo[d] for d in ORDERS)

    def cell(scheduled):
        ids = [k for k in scheduled if k in a]
        return dict(
            n=len(scheduled),
            absent=len(scheduled) - len(ids),
            delivered=len(ids),
            different=sum(a[k] != b[k] for k in ids),
            different_bits=sum(x[k] != y[k] for k in ids),
            fields={f: sum(a[k][f] != b[k][f] for k in ids) for f in _FIELDS},
            bits=_contrast(ids, x, y, *ORDERS),
        )

    return _groups(cases, ledger, cell)


def report(cases, ledger, baseline, items, passes):
    """Consume the authenticated FT63-I originals and ordered FT63-J counters."""
    try:
        require(type(passes) is dict and tuple(passes) == MODELS, "ft63m_models")
        original, ids = _inventory(cases, ledger, baseline, items)
        for pair in passes.values():
            require(type(pair) is dict and tuple(pair) == ORDERS, "ft63m_orders")
            require(
                all(type(rows) is dict and list(rows) == ids for rows in pair.values()),
                "ft63m_schedule",
            )
        models = {}
        for model, pair in passes.items():
            panel, echo = {}, {}
            for order, rows in pair.items():
                echo[order] = {
                    k: _projection(cases[k], items[k], original[k], r)
                    for k, r in rows.items()
                }
                panel[order] = _summary(cases, ledger, original, rows, echo[order])
            panel["discordance"] = _discordance(cases, ledger, pair, echo)
            models[model] = panel
        out = dict(models=models)
        require(len(encode(out)) < 8 << 20, "ft63m_size")
        return out
    except BAD:
        raise Invalid("ft63m_invalid") from None
