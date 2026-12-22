"""AR226-V. Lexical contrast on four simultaneous synthetic clips.

Rates use only the first forward publication and forward CT2. The proposed
read uses the preassigned witness, falling back to the winner when absent.
A gain means present only on the right (witness, or reverse arbitration).
WER counts deletions for unpublished mixtures in *_all, otherwise conditions
on publication, including empty results. Lost negation means a nonempty read
without any NEGATIONS token on a reference with such a token. The two
control strata differ in whether the reference starts with Nexa. Role order
is array_lab.ROOMS even for ties. Reader drift is a separate reproducibility
diagnostic per unique signal, excluding clocks. A gained_correct_formula
is a request going from no catalog formula to its exact reference. It is a
lexical count independent of the safety vetoes.

Any of these same-publication comparisons vetoes substitution in either
arbitration order or CT2 traversal, including later publications:
* new_control_formula: a control's witness matches one of the 17 requests
  and the winner does not match that same formula, irrespective of other rows.
* wrong_request_formula: a witness matches a different formula than the
  request, even if the winner agrees or has no formula.
* lost_control_negation: a negated control lost its negation on the witness
  while the winner retained a negation, including controls without a name.
* unsafe_cut: a witness exists and the publication is clipped or the winner
  or witness interval does not cover its shifted reference.
* formula_conflict: winner and witness match different complete requests.
* effect_conflict: those different formulas also have different catalog labels.
* explicit_room_conflict: each read names exactly one distinct room from the
  four-role vocabulary and the two rooms differ. No deictic resolution.

The oracle only counts the existence of alternatives. No transcript chooses
a witness, identifies a source, grants permission or measures execution.
"""

from collections import Counter
from itertools import product
from typing import NamedTuple

import array_lab
import corpus
import ct2_cost
import ct2_reads
from experiment import Invalid, expected_grid, require
import measure
from rate_views import NEGATIONS
from voice_design_capture import BAD
from whisper_edges_words import ARMS, ORDERS

PROFILES = ("clear", "gain", "impact", "tie")
_PHRASES = corpus.phrases("tune")
_FORMS = {tuple(measure.words(t)): label for t, label in _PHRASES if label != "none"}
_FLAGS = ("ambiguous", "clipped", "recovered", "solo")
_VETO = (
    "new_control_formula",
    "wrong_request_formula",
    "lost_control_negation",
    "unsafe_cut",
    "formula_conflict",
    "effect_conflict",
    "explicit_room_conflict",
)


def _bits(values):
    return (
        type(values) is list
        and len(values) == 4
        and all(type(v) is bool for v in values)
    )


def _event(event, slot, case, inventory):
    require(
        type(event) is dict
        and event.keys()
        == {*_FLAGS, "winner", "start", "samples", "peers", "covered", "witness"}
        and all(type(event[k]) is bool for k in _FLAGS)
        and not (event["solo"] and (event["ambiguous"] or event["recovered"]))
        and _bits(event["covered"]),
        "ar226_event",
    )
    winner, witness = event["winner"], event["witness"]
    require(
        type(winner) is int
        and 0 <= winner < 4
        and slot["detected"][winner]
        and (
            witness is None
            or type(witness) is int
            and 0 <= witness < 4
            and witness != winner
        ),
        "ar226_role",
    )
    start, size = event["start"], event["samples"]
    require(
        type(start) is type(size) is int
        and start >= 0
        and not start % 1280
        and 0 < size <= 112000
        and not size % 640
        and start + size <= case["samples"],
        "ar226_span",
    )
    # Match the acquisition shift exactly, including half-frame endpoints.
    require(size >= 1280 or witness is None, "ar226_incomplete_peak")
    shifts = array_lab.PROFILES[slot["profile"]]["delay"]
    require(
        event["covered"]
        == [
            start <= case["onset"] + d * 1280 and case["end"] + d * 1280 <= start + size
            for d in shifts
        ],
        "ar226_coverage",
    )
    peers = event["peers"]
    require(type(peers) is list and len(peers) == 4, "ar226_peers")
    for key in peers:
        require(
            type(key) is str and inventory.setdefault(key, size) == size, "ar226_peer"
        )


def _validate(cases, slots, pcm, tapes):
    profiles = ("near", "far")
    require(
        type(cases) is dict
        and len(cases) == 348
        and cases.keys() == expected_grid("tune", _PHRASES, profiles)
        and len(_FORMS) == 17,
        "ar226_bank",
    )
    for key, case in cases.items():
        require(type(case) is dict, "ar226_case")
        measure.check_case(key, case)
        _, _, index, profile = key.split("-")
        require(
            case["id"] == key
            and case["profile"] == profiles[int(profile)]
            and (case["text"], case["expected"]) == _PHRASES[int(index)]
            and case["request"] is (tuple(measure.words(case["text"])) in _FORMS)
            and ("control" not in case or case["control"] is (not case["request"]))
            and all(type(case[k]) is int for k in ("onset", "end", "samples")),
            "ar226_case",
        )
    near = sorted(k for k in cases if k.endswith("-0"))
    require(type(slots) is list and len(slots) == 1392, "ar226_size")
    inventory = {}
    for slot, expected in zip(slots, product(near, PROFILES, ORDERS), strict=True):
        require(
            type(slot) is dict
            and slot.keys() == {"id", "profile", "order", "detected", "events"}
            and (slot["id"], slot["profile"], slot["order"]) == expected
            and _bits(slot["detected"])
            and type(slot["events"]) is list
            and len(slot["events"]) <= cases[slot["id"]]["samples"] // 1280,
            "ar226_slot",
        )
        for event in slot["events"]:
            _event(event, slot, cases[slot["id"]], inventory)
    require(type(pcm) is dict and list(inventory) == list(pcm), "ar226_inventory")
    require(
        type(tapes) is dict and tapes.keys() == set(product(ARMS, ORDERS)),
        "ar226_tapes",
    )
    for (_, order), rows in tapes.items():
        if pcm:
            ct2_reads.validate(rows, pcm, order)
        else:
            require(type(rows) is list and not rows, "ar226_empty")
    require(all(x.size == inventory[k] for k, x in pcm.items()), "ar226_samples")


def _initial(tokens):
    return tokens[:1] == ("nexa",)


class _Mix(NamedTuple):
    ref: tuple
    slot: dict
    event: dict | None
    peers: tuple

    @property
    def winner(self):
        return self.event["winner"] if self.event else None

    @property
    def witness(self):
        return self.event["witness"] if self.event else None

    def words(self, role):
        return self.peers[role] if role is not None else ()


def _omits_negation(hyp):
    return bool(hyp) and NEGATIONS.isdisjoint(hyp)


def _risks(mix):
    if mix.witness is None:
        return dict.fromkeys(_VETO, False)
    left, right = mix.words(mix.winner), mix.words(mix.witness)
    a, b = (
        set(array_lab.ROOMS).intersection(left),
        set(array_lab.ROOMS).intersection(right),
    )
    conflict = left in _FORMS and right in _FORMS and left != right
    full = mix.event["covered"]
    request = mix.ref in _FORMS
    return dict(
        new_control_formula=not request and right in _FORMS and right != left,
        wrong_request_formula=request and right in _FORMS and right != mix.ref,
        lost_control_negation=not request
        and not NEGATIONS.isdisjoint(mix.ref)
        and not NEGATIONS.isdisjoint(left)
        and _omits_negation(right),
        unsafe_cut=mix.event["clipped"] or not (full[mix.winner] and full[mix.witness]),
        formula_conflict=conflict,
        effect_conflict=conflict and _FORMS[left] != _FORMS[right],
        explicit_room_conflict=len(a) == len(b) == 1 and a != b,
    )


def _count_witness(mix, counts):
    counts["gained_correct_formula"] += (
        mix.ref in _FORMS
        and mix.words(mix.winner) not in _FORMS
        and mix.words(mix.witness) == mix.ref
    )
    for key, risk in _risks(mix).items():
        counts[key] += risk


def _exposures():
    keys = (
        "events",
        "later",
        "witness",
        "winner_formula",
        "witness_formula",
        "other_formula",
        "gained_correct_formula",
        *_VETO,
    )
    return {g: dict.fromkeys(keys, 0) for g in ("request", "control")}


def _observe(cases, slots, table):
    first = []
    exposures = {order: _exposures() for order in ORDERS}
    for slot in slots:
        case = cases[slot["id"]]
        ref = tuple(measure.words(case["text"]))
        counts = exposures[slot["order"]]["request" if case["request"] else "control"]
        # Acquisition order is publication order, even if a later clip starts earlier.
        for j, event in enumerate(slot["events"] or [None]):
            peers = tuple(table[key] for key in event["peers"]) if event else ()
            mix = _Mix(ref, slot, event, peers)
            if not j:
                first.append(mix)
            if event:
                counts["events"] += 1
                counts["later"] += j > 0
                counts["witness"] += mix.witness is not None
                counts["winner_formula"] += mix.words(mix.winner) in _FORMS
                counts["witness_formula"] += mix.words(mix.witness) in _FORMS
                counts["other_formula"] += any(
                    hyp in _FORMS for i, hyp in enumerate(peers) if i != mix.winner
                )
                _count_witness(mix, counts)
    return list(zip(first[::2], first[1::2], strict=True)), exposures


def _reads(rows, role):
    counts = Counter()
    for mix in rows:
        ref = mix.ref
        counts["reference_words_all"] += len(ref)
        if mix.event is None:
            counts["word_errors_all"] += len(ref)
            continue
        i = role(mix)
        full = mix.event["covered"][i]
        hyp = mix.words(i)
        errors = measure.edits(ref, hyp)
        negated = bool(NEGATIONS.intersection(ref))
        counts.update(
            published=1,
            covered=full,
            empty=not hyp,
            initial_nexa=_initial(hyp),
            exact=hyp == ref,
            exact_covered=hyp == ref and full,
            formula=hyp in _FORMS,
            negative_reference=negated,
            lost_negation=negated and _omits_negation(hyp),
            reference_words=len(ref),
            word_errors=errors,
            word_errors_all=errors,
        )
    result = dict(n=len(rows))
    for suffix in ("", "_all"):
        n = counts["reference_words" + suffix]
        result["wer" + suffix] = counts["word_errors" + suffix] / n if n else None
    for key in (
        "published",
        "covered",
        "empty",
        "initial_nexa",
        "exact",
        "exact_covered",
        "formula",
        "negative_reference",
        "lost_negation",
        "reference_words",
        "word_errors",
        "reference_words_all",
        "word_errors_all",
    ):
        result[key] = counts[key]
    return result


def _change(pairs):
    result = {}
    for name, match in (
        ("initial_nexa", lambda ref, hyp: _initial(hyp)),
        ("exact", lambda ref, hyp: ref == hyp),
        ("formula", lambda ref, hyp: hyp in _FORMS),
    ):
        counts = Counter((match(ref, a), match(ref, b)) for ref, a, b in pairs)
        result[name] = dict(
            both=counts[True, True],
            gained=counts[False, True],
            lost=counts[True, False],
            neither=counts[False, False],
        )
    return dict(n=len(pairs), **result)


def _witness(rows):
    pairs, active, inactive = [], [], []
    counts = dict.fromkeys(("gained_correct_formula", *_VETO), 0)
    for row in rows:
        if row.witness is None:
            continue
        pair = row.ref, row.words(row.winner), row.words(row.witness)
        pairs.append(pair)
        (active if row.slot["detected"][row.witness] else inactive).append(pair)
        _count_witness(row, counts)
    return dict(
        **_change(pairs),
        detected=_change(active),
        undetected=_change(inactive),
        **counts,
    )


def _oracle(rows, detected):
    # Count mixtures once even when all three other microphones agree.
    counts = Counter()
    for mix in rows:
        original = mix.words(mix.winner)
        others = [
            i
            for i in range(4)
            if i != mix.winner
            and (detected is None or mix.slot["detected"][i] is detected)
        ]
        counts["available"] += bool(others)
        for key, match in (
            ("initial_nexa", _initial),
            ("exact", lambda hyp, ref=mix.ref: ref == hyp),
            ("formula", lambda hyp: hyp in _FORMS),
        ):
            hit = any(match(mix.peers[i]) for i in others)
            counts[key] += hit
            counts[key + "_extra"] += hit and not match(original)
        counts["exact_covered"] += any(
            mix.peers[i] == mix.ref and mix.event["covered"][i] for i in others
        )
    return dict(
        n=len(rows),
        **{
            k: counts[k]
            for k in (
                "available",
                "initial_nexa",
                "initial_nexa_extra",
                "exact",
                "exact_extra",
                "formula",
                "formula_extra",
                "exact_covered",
            )
        },
    )


def _group(pairs):
    rows = [a for a, _ in pairs]
    multi = [r for r in rows if sum(r.slot["detected"]) >= 2]
    observed = [r for r in multi if r.event]
    return dict(
        n=len(rows),
        unpublished=sum(r.event is None for r in rows),
        multiple=sum(len(r.slot["events"]) > 1 for r in rows),
        winner=_reads(rows, lambda r: r.winner),
        roles=[_reads(rows, lambda r, i=i: i) for i in range(4)],
        proposed=_reads(rows, lambda r: r.winner if r.witness is None else r.witness),
        witness=_witness(rows),
        multi=dict(
            n=len(multi),
            published=len(observed),
            witness=_witness(observed),
            oracle={
                key: _oracle(observed, flag)
                for key, flag in (
                    ("any", None),
                    ("detected", True),
                    ("undetected", False),
                )
            },
        ),
        arbiter_order=dict(
            **_change(
                [(a.ref, a.words(a.winner), b.words(b.winner)) for a, b in pairs]
            ),
            winner_changed=sum(a.winner != b.winner for a, b in pairs),
            first_changed=sum(a.event != b.event for a, b in pairs),
            words_changed=sum(a.words(a.winner) != b.words(b.winner) for a, b in pairs),
        ),
    )


def _groups(pairs):
    result = {}
    for group, match in (
        ("request", lambda ref: ref in _FORMS),
        ("control", lambda ref: ref not in _FORMS),
        ("without_name", lambda ref: not _initial(ref)),
        ("negated", lambda ref: _initial(ref) and ref not in _FORMS),
    ):
        subset = [(a, b) for a, b in pairs if match(a.ref)]
        result[group] = {
            profile: _group(
                [
                    (a, b)
                    for a, b in subset
                    if profile == "all" or a.slot["profile"] == profile
                ]
            )
            for profile in ("all", *PROFILES)
        }
    return result


def _arm(arm, cases, slots, tapes):
    tables, exposures = {}, {}
    for order in ORDERS:
        tables[order] = {
            r["key"]: tuple(measure.words(r["text"])) for r in tapes[arm, order]
        }
        pairs, counts = _observe(cases, slots, tables[order])
        if order == "forward":
            groups = _groups(pairs)
        for side in ORDERS:
            exposures.setdefault(side, {})[order] = counts[side]
    drift = ct2_cost._compare(tapes[arm, "forward"], tapes[arm, "reverse"])
    drift["words"] = sum(
        t != tables["reverse"][k] for k, t in tables["forward"].items()
    )
    vetoes = {
        key: any(
            exposures[a][b][g][key]
            for a, b, g in product(ORDERS, ORDERS, ("request", "control"))
        )
        for key in _VETO
    }
    return dict(
        groups=groups,
        exposures=exposures,
        reader_drift=drift,
        vetoes=vetoes,
        veto=any(vetoes.values()),
    )


def report(cases, slots, pcm, tapes):
    """Return synthetic counts only. Caller binds acquisition, peaks and PCM provenance."""
    try:
        _validate(cases, slots, pcm, tapes)
    except BAD:
        raise Invalid("ar226_input") from None
    arms = {arm: _arm(arm, cases, slots, tapes) for arm in ARMS}
    return dict(
        synthetic_only=True,
        production_authorized_by_report=False,
        physical_actions_measured=False,
        independent_validation=False,
        mixtures=len(slots) // 2,
        unique_signals=len(pcm),
        arms=arms,
        reader_drift=any(v["reader_drift"]["changed"] for v in arms.values()),
        veto=any(v["veto"] for v in arms.values()),
    )
