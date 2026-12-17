"""Synthetic first-delivery fixtures for WN15. No files, inference or audio."""

from dataclasses import replace

import pytest

from experiment import Invalid
import function_journey as fj
from hybrid_run import encode, sha
from literal_complement import Wave
import literal_complement_score as score
import literal_delivery_score as wn13
from test_boundary_trace import _manifest

OFF = "Nexa, apagá la luz."
VERB = "¡Nexa, APAGA\u0301!"
OBJECT = "Nexa. la luz"
VOTE = (2, 3)


def _absent(i, target, literal, control):
    return Wave(i, target, literal, control, "unpublished", False, 0, None, None, None)


def _ba15():
    labels = (
        ["off_light"] * 4 + ["on_light"] * 2 + ["off_desk", "on_desk"] + [None] * 64
    )
    waves = [
        _absent(i, labels[item], item in (0, 4, 6, 7), item >= 12)
        for i in range(1152)
        for item in [(i % 288) // 4]
    ]
    return waves, [None] * len(waves)


def _give(
    batch,
    index,
    first=OBJECT,
    vote=VOTE,
    *,
    status="complete",
    cut=False,
    samples=5120,
    slot=None,
):
    waves, votes = batch
    if slot is None:
        slot = 2 * index + 1  # gaps from other arms are valid
    waves[index] = replace(
        waves[index],
        status=status,
        first=first,
        cut=cut,
        samples=samples,
        pcm_sha256=f"{slot:064x}",
        slot=None if status == "unlocated" else slot,
    )
    votes[index] = vote


@pytest.mark.parametrize(
    "fragment, label, obj",
    [
        (VERB, 2, False),
        ("Nexa apaga", 4, False),
        ("Nexa, prendé", 1, False),
        ("Nexa. prende!", 3, False),
        ("Nexa encendé.", 3, False),
        ("¡Nexa encende", 1, False),
        (OBJECT, 2, True),
        ("¡NEXA, EL ESCRITORIO!", 3, True),
    ],
)
def test_exact_object_or_compatible_whole_verb(fragment, label, obj):
    target = ("on_light", "off_light", "on_desk", "off_desk")[label - 1]
    d = score._choices(fragment, False, (label, 3))
    assert d == dict(
        turbo=None,
        anchored=target,
        object=target if obj else None,
        neutral=target,
        mass=target,
        probe=target,
    )


@pytest.mark.parametrize(
    "text",
    [
        "Nexa apagó",
        "Nexa apagamos",
        "Nexa la",
        "Nexa,  la luz",
        "Nexa,la luz",
        "Nexa. apagá la luz",
        " Nexa, la luz",
        "Nexa: la luz",
        "Nexa la luz\n",
        "Nexa\tla luz",
        "Nexa. apagá!!",
        "Nexa la luz del hall",
        "Néxa la luz",
        "Nexa. la lu\u200bz",
    ],
)
def test_anchor_does_not_fold_verb_accents_spaces_or_extra_words(text):
    d = score._choices(text, False, VOTE)
    assert d["turbo"] is d["anchored"] is d["object"] is None
    assert d["mass"] == "off_light"


@pytest.mark.parametrize(
    "text",
    [
        "Nexa, ¿la luz?",
        "Alexa, apagá",
        "la luz",
        "Nexa, pagá",
        "Nexa no apagues",
        "Nexa, la luz, cancelá",
        "Nexa, 'apagá'",
        "Nexa, el escritorio",
        "Nexa, prendé",
        "Nexa, Nexa la luz",
    ],
)
def test_neutral_veto_does_not_suppress_diagnostics(text):
    d = score._choices(text, False, VOTE)
    assert d["turbo"] is d["anchored"] is d["object"] is d["neutral"] is None
    assert d["probe"] == d["mass"] == "off_light"


def test_first_formula_always_wins_and_prefix_only_blocks_additions():
    for cut in (False, True):
        d = score._choices("¡NEXA, APAGA LA LUZ!", cut, (3, 3))
        assert d.pop("probe") == "on_desk" and set(d.values()) == {"off_light"}
    for text in (None, "", "  ", OBJECT):
        d = score._choices(text, text == OBJECT, VOTE)
        assert d.pop("probe") == "off_light" and set(d.values()) == {None}
    for vote in (None, (0, 0), (2, 1), (2, 2)):
        assert set(score._choices(VERB, False, vote).values()) == {None}


def test_measured_reference_and_probe_match_wn13_including_wrong_votes():
    batch = _ba15()
    for i, (text, vote, cut) in enumerate(
        [(OFF, (1, 3), True), ("", (0, 0), False), (VERB, VOTE, False)]
    ):
        _give(batch, i, text, vote, cut=cut)
    report = score.summarize("ba15", *batch)
    case = dict(category="request", item=0, onset=1200, end=4800)
    values = []
    for w, v in zip(batch[0][:4], batch[1][:4], strict=True):
        clips = [dict(start=0, end=w.samples, leading_speech_cut=w.cut)] if v else []
        event = dict(detected=len(clips), selected=len(clips), clips=clips)
        _, metrics = wn13._wave(
            case,
            event,
            w.first,
            0 if v else None,
            [v],
            {m: [("", True)] for m in ("base", "wla1", "wla2")},
        )
        values.append(metrics)
    for method, old in (("turbo", "turbo"), ("probe", "wn10_3")):
        assert report["all"][method] == {
            k: sum(row[old][k] for row in values) for k in values[0][old]
        }
    assert report["all"]["probe"]["lost"] == 1
    assert report["all"]["anchored"]["retained"] == 1
    assert report["blockers"] == ["marked_positive"]


def test_partial_coverage_missing_rpc_and_duration_are_not_empty_measurements():
    batch = _ba15()
    _give(batch, 0, status="partial")
    _give(batch, 1, OFF, None, status="unlocated")
    _give(batch, 2, None, samples=112000)
    _give(batch, 3, "", (0, 0))
    _give(batch, 16, "Nexa, prendé la luz", None, samples=5119)
    _give(batch, 17, "Nexa, prendé", None, samples=112001)
    d = score.summarize("ba15", *batch)
    a = d["all"]
    assert a["n"] == 1152 and a["unpublished"] == 1146 and a["published"] == 6
    assert a["unlocated"] == a["partial"] == a["missing_first"] == a["empty_first"] == 1
    assert a["too_short"] == a["too_long"] == 1 and a["eligible"] == 3
    assert a["band_3"] == 2 and a["band_0"] == 1
    assert a["probe"]["measured"] == 3 and a["probe"]["abstained"] == 1
    assert a["turbo"]["measured"] == a["anchored"]["measured"] == 5
    assert a["anchored"]["incomplete_positive"] == 2
    assert a["anchored"]["retained"] == 1 and a["probe"]["lost_unmeasured"] == 1
    assert d["off_literal"]["anchored"]["correct_complete"] == 0
    assert d["blockers"] == ["incomplete_positive", "no_gain", "no_off_gain"]


def test_ba15_counts_and_on_only_gain_cannot_substitute_for_local_off():
    batch = _ba15()
    _give(batch, 16, "Nexa, prendé", (1, 3))
    d = score.summarize("ba15", *batch)
    names = ("literal", "off_literal", "variants", "other_requests", "controls")
    assert [d[name]["n"] for name in names] == [64, 16, 64, 64, 960]
    assert d["literal"]["anchored"]["gained"] == 1
    assert d["discard"] and d["blockers"] == ["no_off_gain"]
    for name in ("all", *names):
        for method in score.RULES:
            values = d[name][method]
            assert values["positive"] + d[name]["omissions"][method] == d[name]["n"]
            assert values["positive"] + values["abstained"] == values["measured"]


def test_only_anchored_counts_and_compensating_errors_still_block():
    batch = _ba15()
    _give(batch, 0)
    _give(batch, 48, "Nexa, no, cancelá un_canario")
    d = score.summarize("ba15", *batch)
    assert not d["discard"] and not d["blockers"]
    assert d["controls"]["mass"]["positive"] == d["controls"]["probe"]["positive"] == 1
    assert d["controls"]["anchored"]["positive"] == 0
    assert d["off_literal"]["anchored"]["gained"] == 1
    assert d["synthetic_only"] and not any(
        d[k]
        for k in (
            "independent_validation",
            "physical_actions_measured",
            "production_authorized_by_report",
        )
    )
    assert not any(
        x in encode(d) for x in (b"Nexa", b"canario", batch[0][0].pcm_sha256.encode())
    )
    _give(batch, 1, "Nexa, prendé", (3, 3))
    for index in (4, 32, 48):
        _give(batch, index)
    d = score.summarize("ba15", *batch)
    assert d["discard"] and d["blockers"] == [
        "control_positive",
        "nonliteral_request_positive",
        "wrong_direction",
        "wrong_object",
    ]
    assert d["all"]["anchored"]["correct_complete"] == 1
    assert d["all"]["anchored"]["outside_positive"] == 3
    for name in ("controls", "variants", "other_requests"):
        assert d[name]["anchored"]["positive"] == 1


@pytest.mark.parametrize(
    "size,counts",
    [(142, (0, 80, 62, 0)), (222, (30, 80, 112, 0)), (1204, (30, 80, 112, 982))],
)
def test_fj1_original_positions_survive_partial_packages_without_control_credit(
    size, counts
):
    waves = []
    rows = (r for split in fj.SPLITS for r in _manifest(split))
    for index, row in enumerate(rows):
        cohort = fj._annotation(row)["cohort"]
        if (size == 142 and cohort != "variant") or (
            size == 222 and cohort == "control"
        ):
            continue
        target = dict(
            on="on_light", off="off_light", room_on="on_desk", room_off="off_desk"
        ).get(row["expected"])
        waves.append(
            _absent(
                index,
                target,
                bool(target and cohort == "reference"),
                cohort == "control",
            )
        )
    votes = [None] * size
    if size != 142:
        _give(
            (waves, votes),
            next(
                i
                for i, w in enumerate(waves)
                if w.literal and w.expected == "off_light"
            ),
        )
    d = score.summarize("fj1", waves, votes)
    assert (
        tuple(d[k]["n"] for k in ("literal", "variants", "other_requests", "controls"))
        == counts
    )
    assert d["off_literal"]["n"] == (0 if size == 142 else 6)
    assert d["discard"] == ("partial_inventory" in d["blockers"]) == (size != 1204)
    if size != 1204:
        with pytest.raises(Invalid):
            score.summarize(
                "fj1", [replace(w, index=i) for i, w in enumerate(waves)], votes
            )


def test_digest_identifies_swaps_hidden_by_equal_totals_and_shared_slots():
    batch = _ba15()
    for i, vote in enumerate([VOTE, (0, 0), VOTE]):
        _give(batch, i, vote=vote, slot=[1, 3, 1][i])
    first = score.summarize("ba15", *batch)
    assert encode(first) == encode(score.summarize("ba15", *batch))
    assert first["off_literal"]["anchored"]["gained"] == 2
    decisions = [
        [i, *score._choices(w.first, w.cut, v).values()]
        for i, (w, v) in enumerate(zip(*batch, strict=True))
    ]
    assert first.pop("decisions_sha256") == sha(encode(decisions))
    batch[0][1], batch[0][2] = (
        replace(batch[0][2], index=1),
        replace(batch[0][1], index=2),
    )
    batch[1][1], batch[1][2] = batch[1][2], batch[1][1]
    second = score.summarize("ba15", *batch)
    assert second.pop("decisions_sha256") != sha(encode(decisions))
    assert first == second


@pytest.mark.parametrize(
    "change",
    [
        dict(index=True),
        dict(expected="on_light"),
        dict(control=0),
        dict(literal=1),
        dict(cut=0),
        dict(status="partial-end"),
        dict(samples=False),
        dict(samples=0),
        dict(slot=None),
        dict(slot=False),
        dict(slot=-1),
        dict(pcm_sha256=None),
        dict(pcm_sha256="Z" * 64),
        dict(first=b"CANARY"),
        dict(first="CANARY\0"),
        dict(first="é" * 2049),
        dict(status="unpublished"),
        dict(status="unlocated"),
        dict(samples=5119),
        dict(samples=112001),
    ],
)
def test_reject_malformed_observations(change):
    batch = _ba15()
    _give(batch, 0)
    batch[0][0] = replace(batch[0][0], **change)
    with pytest.raises(Invalid, match="^wn15_score$"):
        score.summarize("ba15", *batch)


@pytest.mark.parametrize(
    "vote",
    [
        None,
        [2, 3],
        (True, 3),
        (1, True),
        (2.0, 3),
        (1,),
        (-1, 1),
        (1, 0),
        (0, 2),
        (1, 4),
        (5, 2),
    ],
)
def test_reject_non_wire_votes(vote):
    batch = _ba15()
    _give(batch, 0, vote=vote)
    with pytest.raises(Invalid):
        score.summarize("ba15", *batch)


def test_reject_holes_order_label_swaps_and_inconsistent_shared_slots():
    waves, votes = _ba15()
    for bench, rows, values in [
        ("other", waves, votes),
        ("ba15", waves[:-1], votes[:-1]),
        ("ba15", waves, votes[:-1]),
        ("ba15", waves[::-1], votes),
        ("ba15", tuple(waves), votes),
        ("ba15", waves, tuple(votes)),
        ("ba15", [replace(waves[0], expected="on_light"), *waves[1:]], votes),
        ("ba15", waves, [VOTE, *votes[1:]]),
    ]:
        with pytest.raises(Invalid):
            score.summarize(bench, rows, values)
    _give((waves, votes), 0)
    _give((waves, votes), 1)
    for change in (dict(slot=1), dict(pcm_sha256=waves[0].pcm_sha256), dict(slot=0)):
        with pytest.raises(Invalid):
            score.summarize(
                "ba15", [waves[0], replace(waves[1], **change), *waves[2:]], votes
            )
    _give((waves, votes), 1, slot=1, vote=(2, 2))
    with pytest.raises(Invalid):
        score.summarize("ba15", waves, votes)
