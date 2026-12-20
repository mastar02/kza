"""FT89-L. Read only the original and extended first primary, in slot order.

The caller authenticates each bank, ABBA capture and decoder pass. Pass the
first element of voice_design_pass._review as readings. A PCM identity is a
unit of work, never an observation count. Each slot votes once per arm.

WER uses measure.words and weights reference words. Missing, ineligible and
truncated reads incur full reference deletions. 'delivered' additionally
reports WER on nontruncated reads including empty ones. Only these reads
receive lexical credit or observed marker-loss counts. 'partial_crop' means
the first clip missed a reference edge, independent of the cut flag or ASR
truncation. Recovering an onset does not locate a word within that interval.

Report exposures on all observed text, including partial crops and incomplete
decoder output. The initial-name plus imperative-token screen deliberately
ignores polarity, negation and quotation. The separate FT57-N imperative
requires a complete named local or room form. A gained flag means B only,
including adverse flags. Nothing measures an intent, authorization or effect.
"""

import numpy as np

import addressed_words
import causal_pair
import causal_safety
from experiment import Invalid, require
from hybrid_run import encode, sha
import measure
import prefix_geometry as geometry
from voice_design_capture import BAD
import voice_design_pass as reader
import voice_design_words as words

_SPLITS = {1204: ("tune", "guard", "holdout"), 240: ("design", "evaluation")}
_VERBS = {
    "apaga",
    "apagame",
    "prende",
    "prendeme",
    "encende",
    "encendeme",
    "enciende",
    "enciendeme",
}
_CHANGES = (
    "exact",
    "exact_full",
    "initial_nexa_correct",
    "initial_nexa_without_address",
    "matching_switch",
    "wrong_object",
    "direction_opposite",
    "lost_no",
    "lost_cancela",
    "control_named_verb",
    "control_imperative",
    "control_as_switch",
    "truncated",
)


def _views(slots, runs, pcm=None):
    proof = geometry.report(slots, runs)
    require(
        len(slots) in _SPLITS
        and all(c["split"] in _SPLITS[len(slots)] for c, _, _ in slots),
        "ft89l_bank",
    )
    views = {}
    for i, (_, wave, _) in enumerate(slots):
        event = runs["af"][i]
        if not event or not event["clips"]:
            continue
        first = event["clips"][0]
        if first["kind"] != 1 or not first["solo"]:
            continue
        pair = []
        for arm in ("af", "bf"):
            clip = runs[arm][i]["clips"][0]
            samples = wave[clip["start"] : clip["end"]]
            require(samples.size <= reader.CAPTURE_LIMIT, "ft89l_length")
            # Each exported view owns just these bytes. Changing the caller's
            # wave cannot mutate it, even via setflags or an array base.
            raw = samples.tobytes()
            key = (
                sha(raw) if pcm is None else reader._add(pcm, np.frombuffer(raw, "<f4"))
            )
            pair.append(key)
        views[i] = pair
    return views, proof


def matrix(slots, runs) -> dict[str, np.ndarray]:
    """Canonical SHA-256 -> immutable mono f32LE. Does not consult transcripts."""
    pcm = {}
    _views(slots, runs, pcm)
    return pcm


def _check(readings, views):
    keys = dict.fromkeys(k for pair in views.values() for k in pair)
    require(type(readings) is dict and readings.keys() == keys.keys(), "ft89l_keys")
    modes = set()
    for key in keys:
        item = readings[key]
        require(type(item) is dict and type(item.get("status")) is str, "ft89l_read")
        counted = item.get("tokens") is not None
        reader._check("q17" if counted else None, item)
        modes.add(counted)
    require(len(modes) <= 1, "ft89l_mixed")
    return sha(encode(list(keys)))


def _score(case, item, full):
    text = item["text"] if item else ""
    truncated = bool(item and item["status"] == "truncated")
    delivered = item is not None and not truncated
    row = words._score(case, text if delivered else None)
    # The ordinary positive metrics exclude incomplete ASR. Risk probes
    # must see the actual partial text even if the decoder never reached EOS.
    hyp = measure.words(text)
    control = not case["request"]
    marker = control and hyp[:1] == ["nexa"] and bool(_VERBS.intersection(hyp))
    imperative = (
        control and causal_safety._broad(causal_pair._surface(text)) is not None
    )
    partial = item is not None and not full
    return dict(
        n=1,
        reference_words=row["reference_words"],
        word_errors=row["word_errors"],
        exact=row["exact"],
        exact_full=int(full and row["exact"]),
        named_reference=row["named_reference"],
        initial_nexa=row["initial_nexa"],
        initial_nexa_correct=row["initial_nexa_correct"],
        initial_nexa_without_address=row["initial_nexa_without_address"],
        matching_switch=row["literal_intent"],
        wrong_object=row["wrong_object"],
        direction_opposite=row["direction_opposite"],
        lost_no=int(delivered and row["lost_no"]),
        lost_cancela=int(delivered and row["lost_cancela"]),
        empty=row["empty"],
        partial_crop=int(partial),
        truncated=int(truncated),
        control_named_verb=int(marker),
        control_imperative=int(imperative),
        control_as_switch=int(control and words._literal(text, hyp) is not None),
        control_partial_named_verb=int(marker and partial),
        control_partial_imperative=int(imperative and partial),
        control_truncated_named_verb=int(marker and truncated),
        control_truncated_imperative=int(imperative and truncated),
    )


def _paired(a, b, ids):
    result = dict(n=len(ids), fewer_errors=0, equal_errors=0, more_errors=0)
    labels = ("neither", "gained", "lost", "both")
    for field in _CHANGES:
        result[field] = dict.fromkeys(labels, 0)
    for i in ids:
        x, y = a[i], b[i]
        for field in _CHANGES:
            result[field][labels[2 * x[field] + y[field]]] += 1
        delta = y["word_errors"] - x["word_errors"]
        result[
            "fewer_errors" if delta < 0 else "more_errors" if delta else "equal_errors"
        ] += 1
    return result


def _groups(slots, runs, eligible, proof):
    ids = set(range(len(slots)))
    requests = {i for i in ids if slots[i][0]["request"]}
    f02, f04 = (
        {i for i in requests if slots[i][0]["goal"] == goal} for goal in ("f02", "f04")
    )
    reference = {i for i in requests if slots[i][0]["cohort"] == "reference"}
    cut = {i for i in eligible if runs["af"][i]["clips"][0]["leading_speech_cut"]}
    changed = set(proof["changed_slots"])
    recovered = set(proof["groups"]["request/uncut"]["recovered_onset_positions"])
    strata = dict(
        changed=changed, unchanged=eligible - changed, cut=cut, uncut=eligible - cut
    )
    scopes = dict(
        request=requests,
        control=ids - requests,
        reference=reference,
        variant=requests - reference,
        f02=f02,
        f04=f04,
        off_literal=f02 & reference,
        off_local_variant=f02 - reference,
    )
    groups = dict(all=ids, recupera_inicio_sin_marca=recovered, **strata, **scopes)
    for tag, scope in scopes.items():
        for name, subset in strata.items():
            groups[f"{tag}/{name}"] = subset & scope
    for split in _SPLITS[len(slots)]:
        area = {i for i in ids if slots[i][0]["split"] == split}
        groups[f"split/{split}"] = area
        for tag in ("request", "control", "f02", "f04"):
            group = area & scopes[tag]
            groups[f"{split}/{tag}"] = group
            for name in ("changed", "unchanged"):
                groups[f"{split}/{tag}/{name}"] = group & strata[name]
    return groups


def _report(slots, runs, readings):
    views, proof = _views(slots, runs)
    seal = _check(readings, views)
    eligible = set(views)
    missing, unpublished = set(), set()
    raw_changed, normalized_changed = set(), set()
    scores = [{}, {}]
    for i, (case, wave, marks) in enumerate(slots):
        require(
            words._valid_text(case["text"]) and measure.words(case["text"]),
            "ft89l_reference",
        )
        if wave is None:
            missing.add(i)
        elif not runs["af"][i]["clips"]:
            unpublished.add(i)
        if i in views:
            x, y = (readings[key]["text"] for key in views[i])
            if x != y:
                raw_changed.add(i)
                if measure.words(x) != measure.words(y):
                    normalized_changed.add(i)
        for j, arm in enumerate(("af", "bf")):
            item = None
            full = False
            if i in views:
                item = readings[views[i][j]]
                full = geometry._geometry(runs[arm][i]["clips"][0], marks)["complete"]
            scores[j][i] = _score(case, item, full)

    def group(ids):
        both = ids & eligible

        def arm(rows):
            total = addressed_words._summed(rows, ids)
            good = {i for i in both if not rows[i]["truncated"]}
            delivered = addressed_words._summed(rows, good)
            total["delivered"] = {
                k: delivered[k]
                for k in ("n", "reference_words", "word_errors", "wer_pct")
            }
            return total

        return dict(
            scheduled=len(ids),
            unavailable=len(ids & missing),
            unpublished=len(ids & unpublished),
            ineligible=len(ids - missing - unpublished - eligible),
            eligible=len(both),
            a=arm(scores[0]),
            b=arm(scores[1]),
            paired=dict(
                _paired(*scores, both),
                text_changed=len(both & raw_changed),
                normalized_changed=len(both & normalized_changed),
            ),
        )

    return dict(
        schema="nexa-synthetic-ft89-words-v1",
        synthetic_only=True,
        functional_success_measured=False,
        physical_actions_measured=False,
        production_authorized_by_report=False,
        independent_validation=False,
        slots=len(slots),
        distinct_pcm=len(readings),
        order_sha256=seal,
        groups={
            name: group(ids)
            for name, ids in _groups(slots, runs, eligible, proof).items()
        },
    )


def report(slots, runs, readings) -> dict:
    """Score one validated pass by key, irrespective of forward/reverse order."""
    try:
        return _report(slots, runs, readings)
    except BAD:
        raise Invalid("ft89l_input") from None
