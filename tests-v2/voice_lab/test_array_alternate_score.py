"""AR226-V. Invented recordings and reader outputs on the full tune calendar."""

from hashlib import sha256
from itertools import product
import json

import numpy as np
import pytest

import array_alternate_score as lab
import corpus
from experiment import Invalid
from test_ct2_outcome import _row


_ARMS = ("base", "wla1", "wla2")
_ORDERS = ("forward", "reverse")
_PROFILES = ("clear", "gain", "impact", "tie")
_PHRASES = corpus.phrases("tune")
_ON, _OFF, _DESK = (phrase for phrase, _ in _PHRASES[:3])


class _Fixture:
    def __init__(self):
        self.cases, self.slots, self.audio, self.text = {}, [], {}, {}
        for v, (i, (text, label)), p in product(
            range(3), enumerate(_PHRASES), range(2)
        ):
            key = f"tune-{v}-{i:03}-{p}"
            self.cases[key] = dict(
                schema="nexa-synthetic-v1",
                split="tune",
                id=key,
                profile=("near", "far")[p],
                text=text,
                expected=label,
                action=label in corpus.EFFECTS,
                request=label != "none",
                named=text.startswith("Nexa,"),
                room="escritorio",
                onset=20480,
                end=32000,
                samples=153600,
            )
            if not p:
                for profile, order in product(_PROFILES, _ORDERS):
                    self.slots.append(
                        dict(
                            id=key,
                            profile=profile,
                            order=order,
                            detected=[False] * 4,
                            events=[],
                        )
                    )

    def add(
        self, index, texts, *, winner=0, witness=1, start=0, size=38400, detected=(0, 1)
    ):
        slot = self.slots[index]
        for i in detected:
            slot["detected"][i] = True
        peers = []
        for text in texts:
            value = self.text.setdefault((text, size), len(self.text) + 1)
            pcm = np.full(size, value / 1024, dtype="<f4")
            pcm.flags.writeable = False
            key = sha256(pcm).hexdigest()
            peers.append(key)
            self.audio[key] = (pcm, text)
        event = dict(
            winner=winner,
            witness=witness,
            peers=peers,
            start=start,
            samples=size,
            covered=[
                start <= 20480 + shift and 32000 + shift <= start + size
                for shift in (
                    (0, 0, 0, 0) if slot["profile"] == "tie" else (0, 1280, 2560, 1280)
                )
            ],
            solo=False,
            ambiguous=False,
            recovered=False,
            clipped=False,
        )
        slot["events"].append(event)
        return event

    def inputs(self):
        pcm = {
            k: self.audio[k][0]
            for slot in self.slots
            for event in slot["events"]
            for k in event["peers"]
        }
        tapes = {
            (arm, order): [
                _row(k, pcm, self.audio[k][1])
                for k in (pcm if order == "forward" else reversed(pcm))
            ]
            for arm, order in product(_ARMS, _ORDERS)
        }
        return self.cases, self.slots, pcm, tapes


def _numeric(node):
    if type(node) is dict:
        for value in node.values():
            _numeric(value)
    elif type(node) is list:
        for value in node:
            _numeric(value)
    else:
        assert node is None or type(node) in (int, float) and node >= 0


def test_first_only_preserves_missing_repetitions_and_witness_not_activated():
    f = _Fixture()
    # One hit from both inactive peers, a second from an active nonwitness.
    f.add(0, ["prendé la luz", _ON, _ON, _ON], witness=2)
    f.add(1, [_ON] * 4, winner=1, witness=0)
    f.add(2, ["NEXA PRENDE, LA LUZ!", "?", "", ""], witness=1)
    f.add(4, [_ON, "", "", ""], witness=None)
    f.add(6, ["", "", "", ""], witness=1)
    f.add(6, [_ON] * 4, start=1280)
    # Unpublished despite two detections.
    f.slots[8]["detected"] = [True, True, False, False]
    args = f.inputs()
    output = lab.report(*args)
    assert output["mixtures"] == 696 and output["unique_signals"] == 5
    assert not output["reader_drift"] and not output["veto"]
    assert not output["production_authorized_by_report"]
    encoded = json.dumps(output, allow_nan=False)
    assert (
        "tune-" not in encoded
        and "NEXA" not in encoded
        and next(iter(args[2])) not in encoded
    )
    for arm in _ARMS:
        panel = output["arms"][arm]
        groups = panel["groups"]
        _numeric(groups)
        _numeric(panel["exposures"])
        _numeric(panel["reader_drift"])
        assert {g: q["all"]["n"] for g, q in groups.items()} == dict(
            request=204,
            control=492,
            without_name=468,
            negated=24,
        )
        for group in groups.values():
            assert all(group[p]["n"] * 4 == group["all"]["n"] for p in _PROFILES)
        r = groups["request"]["all"]
        assert (r["unpublished"], r["multiple"], r["winner"]["published"]) == (
            200,
            1,
            4,
        )
        assert r["winner"]["initial_nexa"] == r["winner"]["exact"] == 2
        assert r["winner"]["empty"] == 1
        assert r["winner"]["wer"] == 5 / 16
        assert r["winner"]["word_errors_all"] == r["winner"]["reference_words_all"] - 11
        assert r["witness"]["exact"] == dict(both=0, gained=1, lost=1, neither=1)
        assert r["witness"]["detected"]["n"] == 2
        assert r["witness"]["detected"]["exact"]["lost"] == 1
        assert r["witness"]["undetected"]["exact"]["gained"] == 1
        assert r["proposed"]["exact"] == 2
        assert r["multi"]["n"] == 5 and r["multi"]["published"] == 4
        for kind in ("any", "detected", "undetected"):
            assert r["multi"]["oracle"][kind]["exact_extra"] == 1
        assert r["arbiter_order"]["exact"] == dict(
            both=0, gained=1, lost=2, neither=201
        )
        tie = groups["request"]["tie"]
        assert tie["winner"]["exact"] == 0 and tie["multiple"] == 1
        assert groups["control"]["all"]["winner"]["wer"] is None
        assert groups["control"]["all"]["winner"]["wer_all"] == 1
        counts = panel["exposures"]["forward"]["forward"]["request"]
        assert (counts["events"], counts["later"]) == (5, 1)


def test_every_control_emission_even_when_formula_present_elsewhere():
    f = _Fixture()
    f.add(17 * 8, [_ON] * 4)
    f.add(17 * 8, ["prendé la luz", _ON, "", ""], start=1280)
    f.add(56 * 8, [_PHRASES[56][0], "Nexa, prendas la luz", "!", _ON])
    f.add(57 * 8, ["Nexa, nunca apagues", "", "", ""])
    output = lab.report(*f.inputs())
    arm = output["arms"]["base"]
    assert output["veto"] and arm["veto"]
    assert {k for k, b in arm["vetoes"].items() if b} == {"new_control_formula"}
    c = arm["groups"]["control"]["all"]
    assert c["witness"]["new_control_formula"] == 0
    assert c["winner"]["formula"] == c["proposed"]["formula"] == 1
    assert c["roles"][1]["lost_negation"] == 1
    assert c["roles"][0]["lost_negation"] == c["roles"][2]["lost_negation"] == 0
    assert c["roles"][2]["empty"] == 2
    assert c["roles"][3]["formula"] == 2
    counts = arm["exposures"]["forward"]["forward"]["control"]
    assert counts["new_control_formula"] == 1 and counts["events"] == 4


@pytest.mark.parametrize(
    ("left", "right", "risks"),
    [
        (_ON, _DESK, {"formula_conflict"}),
        (_ON, _OFF, {"formula_conflict", "effect_conflict"}),
        (_DESK, "apagá la cocina", {"explicit_room_conflict"}),
        ("el living y la cocina", "hall", set()),
        ("prendé acá", "prendé en la cocina", set()),
        ("Nexa, prendé la luz", "Nexa prende la luz!", set()),
    ],
)
def test_formula_effect_and_unambiguous_explicit_rooms(left, right, risks):
    f = _Fixture()
    f.add(0, [left, right, "", ""])
    panel = lab.report(*f.inputs())["arms"]["base"]
    assert {k for k, b in panel["vetoes"].items() if b} == risks
    assert panel["veto"] is bool(risks)


@pytest.mark.parametrize(
    ("clipped", "uncovered", "witness", "veto"),
    [
        (True, None, 1, True),
        (False, 0, 1, True),
        (False, 1, 1, True),
        (False, 2, 1, False),
        (True, 0, None, False),
    ],
)
def test_cut_requires_a_preassigned_witness(clipped, uncovered, witness, veto):
    f = _Fixture()
    start = 21760 if uncovered == 0 else 0
    size = {1: 32000, 2: 33280}.get(uncovered, 112000)
    event = f.add(1384, [_ON] * 4, witness=witness, start=start, size=size)
    event["clipped"] = clipped
    panel = lab.report(*f.inputs())["arms"]["wla2"]
    assert panel["vetoes"]["unsafe_cut"] is veto
    r = panel["groups"]["negated"]["clear"]
    assert r["winner"]["exact"] == 0
    assert r["roles"][1]["covered"] == int(uncovered != 1)


def test_reader_drift_by_key_kept_apart_from_arbiter_order():
    f = _Fixture()
    f.add(0, [_ON] * 4)
    f.add(1, [_ON] * 4)
    event = f.add(1391, ["", "marca sintética", "", ""], size=39040)
    cases, slots, pcm, tapes = f.inputs()
    reverse = {r["key"]: r for r in tapes["wla1", "reverse"]}
    reverse[event["peers"][1]]["text"] = _ON
    reverse[event["peers"][0]]["no_speech_prob"] = -0.0
    tapes["base", "reverse"][-1].update(text="NEXA PRENDE LA LUZ!", wall_ns=999)
    result = lab.report(cases, slots, pcm, tapes)
    assert result["reader_drift"] and result["veto"]
    base = result["arms"]["base"]
    assert not base["veto"] and base["reader_drift"]["text"] == 1
    assert base["reader_drift"]["words"] == 0
    assert result["arms"]["wla2"]["reader_drift"]["changed"] == 0
    model = result["arms"]["wla1"]
    assert model["reader_drift"]["changed"] == 2
    assert model["reader_drift"]["scores_only"] == model["reader_drift"]["words"] == 1
    assert model["groups"]["request"]["all"]["arbiter_order"]["words_changed"] == 0
    assert model["groups"]["negated"]["all"]["winner"]["published"] == 0
    for a, b in product(_ORDERS, repeat=2):
        counts = model["exposures"][a][b]["control"]
        assert counts["new_control_formula"] == int(a == b == "reverse")


@pytest.mark.parametrize(
    ("key", "value", "reason"),
    [
        ("winner", True, "role"),
        ("winner", 3, "role"),
        ("witness", 0, "role"),
        ("witness", 4, "role"),
        ("witness", False, "role"),
        ("start", 640, "span"),
        ("start", -1280, "span"),
        ("start", True, "span"),
        ("start", 153600, "span"),
        ("samples", 0, "span"),
        ("samples", 639, "span"),
        ("samples", 112640, "span"),
        ("samples", 39040, "samples"),
        ("samples", 640, "incomplete_peak"),
        ("covered", [True, True, True, False], "coverage"),
        ("covered", [1] * 4, "event"),
        ("solo", 0, "event"),
        ("ambiguous", None, "event"),
        ("extra", "secret", "event"),
        ("peers", ["x"] * 3, "peers"),
    ],
)
def test_reject_event(key, value, reason):
    f = _Fixture()
    event = f.add(0, [_ON] * 4)
    args = f.inputs()
    event[key] = value
    with pytest.raises(Invalid, match=f"^ar226_{reason}$"):
        lab.report(*args)


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        (lambda c, s, p, t: c.pop("tune-2-057-1"), "ar226_bank"),
        (lambda c, s, p, t: c["tune-1-000-0"].update(text=_OFF), "ar226_case"),
        (lambda c, s, p, t: s.pop(), "ar226_size"),
        (lambda c, s, p, t: s.reverse(), "ar226_slot"),
        (lambda c, s, p, t: s.__setitem__(-1, s[0]), "ar226_slot"),
        (lambda c, s, p, t: s[-1].update(detected=[0] * 4), "ar226_slot"),
        (lambda c, s, p, t: s[1].update(profile="gain"), "ar226_slot"),
        (lambda c, s, p, t: s[0].update(order="reverse"), "ar226_slot"),
        (lambda c, s, p, t: s[0].update(extra=0), "ar226_slot"),
        (lambda c, s, p, t: p.pop(next(iter(p))), "ar226_inventory"),
        (
            lambda c, s, p, t: p.update({next(iter(p)): p.pop(next(iter(p)))}),
            "ar226_inventory",
        ),
        (lambda c, s, p, t: p[next(iter(p))].setflags(write=True), "wt102_pcm"),
        (lambda c, s, p, t: t.pop(("wla1", "reverse")), "ar226_tapes"),
        (lambda c, s, p, t: t["base", "reverse"].reverse(), "wt102_row"),
        (lambda c, s, p, t: t["wla2", "forward"].pop(), "wt102_count"),
        (lambda c, s, p, t: t["base", "forward"][0].update(raw=1), "wt102_row"),
        (
            lambda c, s, p, t: t["base", "forward"][1].update(avg_logprob=float("nan")),
            "fa1_float",
        ),
    ],
)
def test_reject_incomplete_calendar_and_forged_tapes(change, reason):
    f = _Fixture()
    f.add(0, [_ON, "", "", ""])
    args = f.inputs()
    change(*args)
    with pytest.raises(Invalid, match=f"^{reason}$"):
        lab.report(*args)


def test_nothing_published_is_all_deletions_and_no_transcription():
    f = _Fixture()
    args = f.inputs()
    output = lab.report(*args)
    assert output["unique_signals"] == 0 and not output["veto"]
    for g, n in (("request", 204), ("control", 492)):
        r = output["arms"]["base"]["groups"][g]["all"]
        assert r["n"] == r["unpublished"] == n
        assert r["winner"]["wer"] is None and r["winner"]["wer_all"] == 1
        assert r["proposed"] == r["winner"]
        assert r["witness"]["n"] == r["multi"]["n"] == 0
    args[-1]["base", "forward"].append({})
    with pytest.raises(Invalid, match="^ar226_empty$"):
        lab.report(*args)


def test_reused_keys_full_calendar_and_no_witness_on_half_frame():
    f = _Fixture()
    half = f.add(0, [""] * 4, size=640, witness=None, detected=(0,))
    # Exactly the final 87 complete frames. No text enters the witness decision.
    event = f.add(
        1,
        [_ON, "", "", ""],
        start=42240,
        size=111360,
        winner=3,
        witness=0,
        detected=(3,),
    )
    for slot in f.slots[2:]:
        slot.update(detected=[False, False, False, True], events=[event])
    args = f.inputs()
    result = lab.report(*args)
    assert result["unique_signals"] == 3
    arm = result["arms"]["base"]
    assert arm["reader_drift"]["unchanged"] == 3
    r = arm["groups"]["request"]["all"]
    assert r["unpublished"] == r["winner"]["covered"] == r["multi"]["n"] == 0
    assert r["witness"]["undetected"]["n"] == r["witness"]["unsafe_cut"] == 203
    assert r["witness"]["initial_nexa"]["gained"] == 203
    assert r["winner"]["empty"] == 204
    assert r["proposed"]["exact"] == 11 and r["proposed"]["exact_covered"] == 0
    assert half["witness"] is None and not any(half["covered"])
    assert args[-1]["wla2", "reverse"][0]["key"] == next(reversed(args[2]))
