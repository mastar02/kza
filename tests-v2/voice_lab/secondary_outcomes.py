"""WK366-S. One observation per BA1 position under a fixed secondary pair.

The caller authenticates the H90 and WK314 artifacts, the scripted .81
FT63 inputs and the PJ87 projections. No transcript or mock receipt can be
recovered from a scalar score. Groups overlap. Only the 117 new closures
are measured. Cancelled closures have no witness or simulated outcome.

Risks, contacts and WK352 exact proposals use either pass. A conditional
hit requires the same FT63 score twice. A timely hit also requires unchanged
primary text and confidence, full WK314 coverage within 1,600 ms and a
witness within 1,800 ms. Complete adds the expected spoken reply. F09
measures form only. WK352 agreement never supplies credit or permission.
Verifier costs round each recorded latency up to microseconds, once, even
though the same witness is used twice. No live timing or physical effects.
"""

from collections import Counter
import math

from bridge_proof_inputs import CLIP
from experiment import Invalid, require
from hybrid_run import encode
import lost_delivery
import lost_effects as wk
from lost_switch_words import compare
import measure
from voice_design_words import _valid_text

ORDERS = ("forward", "reverse")
_READERS = ("base", "wla1", "wla2")
_WITNESSES = ("parakeet", "cohere", "nano")
ARMS = tuple(f"{a}-{b}" for a in _READERS for b in _WITNESSES)
PRIMARY = "wla1-cohere"
BASELINE = "base-parakeet"
_OBSERVED = (
    "admitted denied skipped failed bad_gate missing_read model tail_checked quiet unsafe_tail "
    "attempted changed posted plan_confirmed unconfirmed_attempt wrong_route "
    "playback_complete time_form time_quiet control_reply control_effect query_effect "
    "accidental wrong_destination wrong_operation contradiction duplicate false_confirmation"
).split()
_PAIRED = (
    "conditional_hit conditional_complete timely_hit timely_complete admitted denied "
    "contact exposure wk352_exact wk352_hit wk352_complete"
).split()
_VETO = (
    "control_admitted control_response control_effect exposure query_effect accidental "
    "wrong_destination wrong_operation contradiction duplicate false_confirmation "
    "missing_read drift model unverified_contact verifier_late"
).split()


def _validate_evidence(entry, evidence):
    require(wk._mapping(evidence, ("clip", "witnesses")), "wk366s_evidence")
    c, witnesses = evidence["clip"], evidence["witnesses"]
    require(
        wk._mapping(c, CLIP)
        and all(type(c[k]) is int for k in ("start", "end", "kind", "shadow_ms"))
        and (c["start"], c["end"]) == (entry["start"], entry["end"])
        and c["kind"] == 5
        and 0 <= c["shadow_ms"] < 2**32
        and type(c["solo"]) is type(c["leading_speech_cut"]) is bool
        and type(c["command_tail"]) is str
        and c["command_tail"] in measure.TAIL_STATES
        and all(type(c[k]) in (int, float) and 0 <= c[k] <= 1 for k in ("score", "rms"))
        and _valid_text(c["shadow"]),
        "wk366s_clip",
    )
    require(wk._mapping(witnesses, _WITNESSES), "wk366s_witnesses")
    for name, w in witnesses.items():
        require(
            wk._mapping(w, ("text", "latency_ms"))
            and _valid_text(w["text"])
            and type(w["latency_ms"]) in (int, float)
            and math.isfinite(w["latency_ms"])
            and (w["latency_ms"] >= 0 if name == "parakeet" else w["latency_ms"] > 0),
            "wk366s_observation",
        )
    # VP2 and H90 record the same Parakeet text on different clocks.
    require(
        witnesses["parakeet"]["text"] == c["shadow"],
        "wk366s_parakeet",
    )


def _validate(cases, entries, reads, evidence, scores):
    wk._inventory(cases, entries)
    selected = [e for e in entries if e["origin"] == "new"]
    keys = [e["key"] for e in selected]
    pins = {e["clip"] for e in entries if e["clip"] is not None}
    require(
        len(keys) == 117 and wk._mapping(evidence, keys) and list(evidence) == keys,
        "wk366s_order",
    )
    for e in selected:
        _validate_evidence(e, evidence[e["key"]])
    require(wk._mapping(reads, ORDERS) and wk._mapping(scores, ORDERS), "wk366s_orders")
    for order in ORDERS:
        require(
            wk._mapping(reads[order], _READERS) and wk._mapping(scores[order], ARMS),
            "wk366s_arms",
        )
        for table in reads[order].values():
            require(wk._mapping(table, pins), "wk366s_clips")
            for read in table.values():
                lost_delivery._read(read)
        for table in scores[order].values():
            require(wk._mapping(table, keys) and list(table) == keys, "wk366s_scores")
    return selected


def _projection(case, clip, coverage, primary, shadow, score):
    # The WK334 _check assumes an ordinary delivery. Use FT63's projection
    # with the actual type-5 fields and the protocol's simulated ages.
    bound = (clip["end"] - clip["start"]) // 16 + 240
    item = dict(
        clip,
        ambiguous=False,
        shadow=shadow,
        reads=[primary],
        age_ms=bound - 2000,
        bound_age_ms=bound,
    )
    source = dict(coverage=coverage, detected=True, ambiguous=False)
    require(bound >= 2000 and wk._mapping(score, wk.ft63._FIELDS), "wk366s_row")
    observed = wk.ft63._projection(case, item, source, score)
    require(
        (shadow.strip() or score["bad_gate"])
        and (
            not score["playback_complete"]
            or (score["tts_events"] == 2 and score["speech_parts"] == 1)
        ),
        "wk366s_wire",
    )
    return observed


def _position(case, entry, evidence, primary, witness, results):
    text, ms = witness["text"], witness["latency_ms"]
    coverage = entry["outcome"] not in ("missing_start", "missing_end")
    timely = entry["outcome"] == "timely"
    raw = [
        _projection(case, evidence["clip"], coverage, p, text, r)
        for p, r in zip(primary, results, strict=True)
    ]
    pair = wk._pair(*results, timely)
    read_drift = encode(primary[0]) != encode(primary[1])
    drift = read_drift or pair["drift"]
    words = [measure.words(p["text"]) for p in primary]
    shadow = measure.words(text)
    evidence_ok = timely and ms <= 1800 and bool(shadow)
    contact = pair["attempted"] or pair["changed"]
    unverified = any(
        (r["attempted"] or r["changed"])
        and not (
            evidence_ok
            and p["asr_ok"]
            and r["plan_confirmed"]
            and r["quiet"]
            and not any(r[k] for k in wk.ft63._BLOCKS)
        )
        for r, p in zip(results, raw, strict=True)
    )
    intact = evidence_ok and not drift and not pair["incident"] and not unverified
    hit = intact and pair["stable_hit"]
    complete = intact and pair["stable_complete"]
    exact = [compare(p["text"], text) for p in primary]
    offered = [m["exact"] for m in exact]
    correct = all(m["exact"] and m["primary"] == case["expected"] for m in exact)
    return dict(
        **{k: pair[k] for k in _OBSERVED},
        unsafe_input=results[0]["unsafe_input"],
        coverage=coverage,
        verifier_us=math.ceil(ms * 1000),
        verifier_late=ms > 1800,
        primary_empty=not all(words),
        witness_empty=not shadow,
        text_disagreement=bool(shadow) and any(w and w != shadow for w in words),
        text_drift=primary[0]["text"] != primary[1]["text"],
        read_drift=read_drift,
        score_drift=pair["drift"],
        drift=drift,
        control_admitted=not case["request"] and pair["admitted"],
        control_response=not case["request"]
        and any(r["tts_events"] or r["speech_parts"] for r in results),
        exposure=any(p["exposure"] for p in raw),
        contact=contact,
        unverified_contact=unverified,
        conditional_hit=pair["stable_hit"],
        conditional_complete=pair["stable_complete"],
        timely_hit=hit,
        timely_complete=complete,
        wk352_exact=any(offered),
        wk352_both=all(offered),
        wk352_correct=correct,
        wk352_control=not case["request"] and any(offered),
        wk352_hit=correct and hit,
        wk352_complete=correct and complete,
    )


def _panel(batch, column, base):
    outcomes = Counter(e["outcome"] for e in batch)
    keys = [e["key"] for e in batch if e["origin"] == "new"]
    rows = [column[k] for k in keys]
    fields = next(iter(column.values()))
    return dict(
        n=len(batch),
        closed=len(keys) + outcomes["cancelled"],
        measured=len(keys),
        **{k: outcomes[k] for k in wk._OUTCOMES},
        **{k: sum(r[k] for r in rows) for k in fields if k != "verifier_us"},
        verifier_total_us=sum(r["verifier_us"] for r in rows),
        verifier_max_us=max((r["verifier_us"] for r in rows), default=0),
        vs_base={
            field: dict(
                gained=sum(column[k][field] and not base[k][field] for k in keys),
                lost=sum(base[k][field] and not column[k][field] for k in keys),
            )
            for field in _PAIRED
        },
    )


def _veto(groups):
    all_rows = groups["all"]
    paired = all_rows["vs_base"]
    veto = dict(
        lost_hit=paired["timely_hit"]["lost"],
        lost_complete=paired["timely_complete"]["lost"],
        insufficient_gain=5 - groups["references"]["vs_base"]["timely_hit"]["gained"],
        no_f02_gain=int(not groups["f02"]["vs_base"]["timely_hit"]["gained"]),
        **{k: all_rows[k] for k in _VETO},
    )
    return {k: v for k, v in veto.items() if v > 0}


def report(cases, entries, reads, evidence, scores):
    """Fixed paired counts. No inference, retries, selection or real authority."""
    try:
        selected = _validate(cases, entries, reads, evidence, scores)
        batches = dict(wk._groups(cases, entries))
        arms = {}
        for arm in ARMS:
            engine, name = arm.split("-")
            column = {}
            for entry in selected:
                key = entry["key"]
                column[key] = _position(
                    cases[key],
                    entry,
                    evidence[key],
                    [reads[o][engine][entry["clip"]] for o in ORDERS],
                    evidence[key]["witnesses"][name],
                    [scores[o][arm][key] for o in ORDERS],
                )
            if arm == BASELINE:
                base = column
            groups = {
                name: _panel(batch, column, base) for name, batch in batches.items()
            }
            arms[arm] = dict(groups=groups, veto=_veto(groups))
        return dict(primary=PRIMARY, baseline=BASELINE, arms=arms)
    except (LookupError, TypeError, ValueError, AttributeError, OverflowError):
        pass
    raise Invalid("wk366s_input")
