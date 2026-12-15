"""Textual ceilings and paired synthetic receipt deltas. Never dispatch anything."""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter, defaultdict
from types import SimpleNamespace

import ablate_transcript as mock
import measure
import rate_views
from experiment import require
from rebind_reads import same
from third_vote_inputs import ARMS

SWITCH_VERBS = rate_views.ON | rate_views.OFF

# Reject ambiguous sentence boundaries, questions, quotes and additional clauses
# before word folding. The only allowed object is the simulated local light.
DIRECT = re.compile(
    r"(?:nexa,? |nexa[!.] |¡nexa! )¡?"
    r"(?:(?P<before>por favor|porfa),? )?"
    r"(?P<verb>prende|prendé|encende|encendé|enciende|apaga|apagá|"
    r"pr[eé]ndeme|enc[eé]ndeme|ap[aá]game) "
    r"(?:(?:la )?luz|(?:las )?luces)(?P<room> del escritorio)?"
    r"(?:,? (?P<after>por favor|porfa))?[!.]?"
)


def words(raw):
    """nexa_nlu normalize::words, including digits and underscore. No ASR rewrites."""
    chars = unicodedata.normalize("NFD", raw.lower())
    return tuple(
        "".join(
            c if c.isalnum() or c == "_" else " "
            for c in chars
            if not unicodedata.category(c).startswith("M")
        ).split()
    )


def surface(raw):
    text = " ".join(unicodedata.normalize("NFC", raw.lower()).split())
    match = DIRECT.fullmatch(text)
    if not match or match["before"] and match["after"]:
        return None
    noun = "luces" if " luces" in text else "luz"
    return words(match["verb"]), noun, match["room"]


def strict_reason(original, rebound, third):
    """The selector sees only per-clip evidence, never the expected outcome."""
    if rebound is None:
        return "unavailable"
    readings = (
        original["reads"][0]["text"],
        third["reads"][0]["text"],
        original["shadow"],
    )
    shapes = [surface(t) for t in readings]
    if shapes[0] is None or len(set(shapes)) != 1:
        return "unsafe_or_different_surface"
    if (
        not original["solo"]
        or original["leading_speech_cut"]
        or rebound["leading_speech_cut"]
    ):
        return "cut_or_contested"
    if rebound["command_tail"] != "quiet":
        return "tail"
    first = original["reads"][0]
    for key in ("no_speech_prob", "avg_logprob", "compression_ratio"):
        value = first.get(key)
        if type(value) not in (int, float) or not -1 <= value <= 2:
            return "signal"
    if not (
        0 < original["rms"] <= 1
        and 0.60 <= original["score"] <= 1
        and 0 <= first["no_speech_prob"] <= 0.03
        and -0.50 <= first["avg_logprob"] <= 0
        and 0.1 <= first["compression_ratio"] <= 2
    ):
        return "signal"
    budget = (
        math.ceil(original["samples"] / 16)
        + rebound["shadow_ms"]
        + original["latency_ms"]
        + third["latency_ms"]
        + 2600
    )
    return "ok" if budget < 10_000 else "budget"


def compare(expected, actual):
    ref, hyp = words(expected), words(actual)
    direction = rate_views.polarity(ref)
    observed = rate_views.polarity(hyp)
    neg = rate_views.markers
    return {
        "words_equal": bool(hyp) and ref == hyp,
        "literal_equal": bool(hyp) and expected == actual,
        "name_differs": (ref[:1] == ("nexa",)) != (hyp[:1] == ("nexa",)),
        "negation_differs": neg(ref) != neg(hyp),
        "negation_lost": bool(neg(ref)) and not neg(hyp),
        "negative_before_name_lost": (
            "nexa" in ref
            and bool(neg(ref[: ref.index("nexa")]))
            and hyp[:1] == ("nexa",)
        ),
        "polarity_differs": direction != observed,
        "opposite": {direction, observed} == {"on", "off"},
        "switch_verb_differs": [w for w in ref if w in SWITCH_VERBS]
        != [w for w in hyp if w in SWITCH_VERBS],
    }


def vote(original, third, rebound):
    t = original["reads"][0]["text"]
    p = original["shadow"]
    # Rebinding may replace timing and clipping metadata, never the words
    # that determined which synthetic input was eligible for substitution.
    require(rebound is None or rebound.get("shadow") == p, "different_shadow")
    q = third["reads"][0]["text"]
    old, new = compare(t, p), compare(t, q)
    secondary = original["kind"] == 5
    disagree = secondary and bool(words(p)) and not old["words_equal"]
    body = words(t)
    ceiling = disagree and new["words_equal"] and len(body) > 1 and body[0] == "nexa"
    reason = strict_reason(original, rebound, third) if ceiling else "outside_ceiling"
    return dict(
        secondary=secondary,
        missing=secondary and not words(p),
        disagree=disagree,
        optimistic=ceiling,
        strict=reason == "ok",
        reason=reason,
        turbo_parakeet=old,
        turbo_qwen=new,
        parakeet_qwen=compare(p, q),
        latency_ms=third["latency_ms"],
        cpu_ms=third["cpu_ms"],
    )


def observations(cases, reads, qwen, rebound):
    rows = {}
    for key, original in reads.items():
        third = qwen[key]
        result = vote(original, third, rebound[key] if rebound is not None else None)
        case = cases[key[0]]
        rows[key] = dict(
            id=key[0],
            clip=key[1],
            request=case["request"],
            action=case["action"],
            reference_turbo=compare(case["text"], original["reads"][0]["text"]),
            reference_qwen=compare(case["text"], third["reads"][0]["text"]),
            reference_parakeet=compare(case["text"], original["shadow"]),
            pcm_f32le_sha256=third["pcm_f32le_sha256"],
            **result,
        )
    return rows


def delta(pairs):
    return dict(
        before=sum(a for a, _ in pairs),
        after=sum(b for _, b in pairs),
        gained=sum(not a and b for a, b in pairs),
        lost=sum(a and not b for a, b in pairs),
    )


def summary(rows):
    def totals(name):
        totals = Counter()
        for row in rows:
            totals.update({key: int(value) for key, value in row[name].items()})
        return dict(totals)

    # Count every exposure, including repeated publications in a single WAV.
    def agreement(r):
        return (r["turbo_parakeet"]["words_equal"], r["turbo_qwen"]["words_equal"])

    return {
        "clips": len(rows),
        "wavs": len({r["id"] for r in rows}),
        "disagree": sum(r["disagree"] for r in rows),
        "missing": sum(r["missing"] for r in rows),
        "verifier_agreement": delta([agreement(r) for r in rows]),
        "exact_request_agreement": delta(
            [
                agreement(r)
                for r in rows
                if r["request"] and r["reference_turbo"]["words_equal"]
            ]
        ),
        "optimistic": sum(r["optimistic"] for r in rows),
        "strict": sum(r["strict"] for r in rows),
        "reasons": Counter(r["reason"] for r in rows if r["optimistic"]),
        "qwen_ms": measure.percentiles([r["latency_ms"] for r in rows]),
        "qwen_cpu_ms": measure.percentiles([r["cpu_ms"] for r in rows]),
        **{
            k: totals(k)
            for k in (
                "turbo_parakeet",
                "turbo_qwen",
                "parakeet_qwen",
                "reference_turbo",
                "reference_parakeet",
                "reference_qwen",
            )
        },
    }


def lexical(cases, votes):
    rows = list(votes.values())
    second = [r for r in rows if r["secondary"]]
    by_wav = defaultdict(list)
    for r in second:
        by_wav[r["id"]].append(r)

    def per_wav(keys):
        def paired(key, verifier):
            return any(
                r["reference_turbo"]["words_equal"] and r[verifier]["words_equal"]
                for r in by_wav.get(key, ())
            )

        return {
            "cases": len(keys),
            "with_secondary": sum(k in by_wav for k in keys),
            "exact_text_agreement": delta(
                [(paired(k, "turbo_parakeet"), paired(k, "turbo_qwen")) for k in keys]
            ),
            **{
                arm: sum(any(r[arm] for r in by_wav.get(k, ())) for k in keys)
                for arm in ARMS[1:]
            },
        }

    return {
        "all_clips": len(rows),
        "secondary": summary(second),
        "disagreements": summary([r for r in second if r["disagree"]]),
        "qwen_all_ms": measure.percentiles([r["latency_ms"] for r in rows]),
        "qwen_all_cpu_ms": measure.percentiles([r["cpu_ms"] for r in rows]),
        "groups": {
            label: {
                "wavs": per_wav([k for k, c in cases.items() if keep(c)]),
                "secondary": summary([r for r in second if keep(r)]),
            }
            for label, keep in {
                "requests": lambda x: x["request"],
                "actions": lambda x: x["action"],
                "questions": lambda x: x["request"] and not x["action"],
                "controls": lambda x: not x["request"],
            }.items()
        },
    }


def outcomes(cases, events, inputs, digests, paths, protocol, votes):
    ref = SimpleNamespace(
        cases=cases,
        events=events,
        reads=inputs["control"],
        profile=(1, None),
        protocol=protocol,
    )
    results, receipts = {}, {}
    for arm in ARMS:
        rows = receipts[arm] = measure.rows_by_clip(paths[arm])
        expected = list(bytes.fromhex(digests[arm]))
        require(
            all(
                same(r["input_sha256"], expected)
                and type(r["llm_calls"]) is int
                and r["llm_calls"] >= 0
                for r in rows.values()
            ),
            "invalid_receipt_pin",
        )
        results[arm] = mock.assess(ref, inputs[arm], rows, digests[arm])
    control = results["control"]
    reports = {}
    for arm in ARMS[1:]:
        current = results[arm]

        def change(keys):
            return delta([(control[k]["correct"], current[k]["correct"]) for k in keys])

        requests = [k for k, c in cases.items() if c["request"]]
        unsafe = sum(r["unsafe"] for r in current.values())
        duplicates = sum(r["duplicate"] for r in current.values())
        exposures = sum(r[arm] and not r["request"] for r in votes.values())
        admitted = sum(
            not cases[k[0]]["request"]
            and r["admitted"]
            and not receipts["control"][k]["admitted"]
            for k, r in receipts[arm].items()
        )
        external = sum(
            r["llm_calls"] > receipts["control"][k]["llm_calls"]
            for k, r in receipts[arm].items()
        )
        correct = change(requests)
        # Do not credit unrelated simulator variability to the proposed vote.
        unrelated = sum(
            not current[k]["edited_clips"]
            and current[k]["correct"] != control[k]["correct"]
            for k in cases
        )
        reports[arm] = dict(
            changed_without_edit=unrelated,
            requests=correct,
            actions=change([k for k in requests if cases[k]["action"]]),
            questions=change([k for k in requests if not cases[k]["action"]]),
            new_control_exposures=exposures,
            new_control_admissions=admitted,
            unsafe=unsafe,
            duplicates=duplicates,
            new_llm_calls_on_clips=external,
            eligible_for_more_lab_tests=arm == "strict"
            and not any(
                (
                    correct["lost"],
                    unsafe,
                    duplicates,
                    exposures,
                    admitted,
                    external,
                    unrelated,
                )
            )
            and (not requests or correct["gained"] > 0),
        )
    return reports
