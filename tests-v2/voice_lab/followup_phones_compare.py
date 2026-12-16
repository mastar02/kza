"""OF8-P. Symbol comparisons only. No alignment of letters to audio."""

from __future__ import annotations

from experiment import require
from followup_phones_signal import GAP, NAME, alternatives

PUNCT = {",", ".", ";", ":", "!", "?"}
STRESS = {"ˈ", "ˌ"}
VOWELS = set("aeiouɛɔɐɑɒəɪʊ")


def segmental(part):
    return [
        p
        for chunk in part["chunks"]
        for p in chunk["phonemes"]
        if not p.isspace() and p not in PUNCT and p not in STRESS
    ]


def boundary(left, right, joined):
    """No searching for a better cut. Abstain if the surrounding phones drift."""
    if min(len(left), len(right)) < 2:
        return dict(status="insufficient")
    outer_left, outer_right = left[:-1], right[1:]
    a = len(outer_left)
    b = len(joined) - len(outer_right)
    expect = [left[-1], right[0]]
    note = dict(expected=expect, two_vowels=all(p in VOWELS for p in expect))
    if b < a or joined[:a] != outer_left or joined[b:] != outer_right:
        return dict(**note, status="unresolved")
    actual = joined[a:b]
    if actual == expect:
        status = "same"
    elif note["two_vowels"] and expect[0] == expect[1] and actual == expect[:1]:
        status = "single_matching_vowel"
    else:
        status = "different"
    return dict(**note, status=status, observed=actual)


def _signature(part, key):
    return [c[key] for c in part["chunks"]]


def compare(a, b):
    return dict(
        segmental_equal=segmental(a) == segmental(b),
        phones_equal=_signature(a, "phonemes") == _signature(b, "phonemes"),
        ids_equal=_signature(a, "effective_ids") == _signature(b, "effective_ids"),
        rendered_equal=a["pcm"] == b["pcm"],
    )


def _markers(part):
    chunks = part["chunks"]
    return dict(
        chunks=len(chunks),
        unmapped=sum(len(c["unmapped"]) for c in chunks),
        empty_mapping=sum(len(c["empty_mapping"]) for c in chunks),
        different_ids=sum(not c["ids_agree"] for c in chunks),
        stress=[c["phonemes"][i] for c in chunks for i in c["stress"]],
        pause=[c["phonemes"][i] for c in chunks for i in c["pause"]],
        # Edges below the same absolute threshold used by corpus.render.
        between_chunks=[
            a["samples"] - a["active"][1] + b["active"][0]
            if a["active"] and b["active"]
            else None
            for a, b in zip(chunks, chunks[1:])
        ],
    )


def analyze(observed, texts):
    """One comparison per synthetic voice plus matched parts across voices."""
    by_voice = {}
    for voice, row in observed.items():
        parts = row["parts"]
        name = parts[NAME]
        contrasts = {}
        for item, sentence in texts.items():
            views = alternatives(sentence)
            if views["body"] == sentence:
                continue
            body, period = parts[views["body"]], parts[views["period"]]
            joined = parts[sentence]
            edges = dict(
                name_tail=name["samples"] - name["active"][1],
                inserted=GAP,
                body_lead=body["active"][0],
            )
            contrasts[item] = dict(
                original=boundary(segmental(name), segmental(body), segmental(joined)),
                period=boundary(segmental(name), segmental(body), segmental(period)),
                original_vs_period=compare(joined, period),
                split240_edges=edges,
                split240_quiet_samples=sum(edges.values()),
            )
        require(set(contrasts) == {"named_on", "named_off", "negated"}, "of8_contrasts")
        off = alternatives(texts["named_off"])["body"]
        by_voice[voice] = dict(
            parts={key: _markers(part) for key, part in parts.items()},
            boundary=contrasts,
            off_body_vs_bare=compare(parts[off], parts[texts["bare_off"]]),
        )
    agreement = {}
    for a, b in (("0", "1"), ("0", "2"), ("1", "2")):
        lhs, rhs = observed[a]["parts"], observed[b]["parts"]
        agreement[a + "-" + b] = {text: compare(lhs[text], rhs[text]) for text in lhs}
    return dict(voices=by_voice, pairs=agreement)
