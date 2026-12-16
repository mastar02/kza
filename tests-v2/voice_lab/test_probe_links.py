"""PC3. Hand-built bits and the synthetic, pinned miniature RA1 fixture."""

from collections import Counter
from copy import deepcopy
import json

import pytest

from experiment import Invalid
import probe_links as links
import rearm_proof_inputs as inputs
import test_rearm_proof as fake
from test_rearm_proof import F, ID, bits


def fixture(monkeypatch, *, second=False, repeat=False):
    args = (
        fake.followed(monkeypatch) if repeat else fake.fixtures(monkeypatch, paced=True)
    )
    first, last = args["labels"][ID]["zones"]
    first.update(expected="on", source="tune-0-000-0")
    last.update(expected="off", source="tune-0-001-0")
    if second:
        # Move the only additional publication onto the second position.
        args["records"][0]["scores"][22]["probe"] = bits(0.08)
        clip = args["streams"]["ra1"][ID]["clips"][-1]
        for arm in ("subordinate", "ra1"):
            event = args["streams"][arm][ID]
            event["clips"][int(repeat) :] = [clip.copy()]
            n = len(event["clips"])
            event.update(detected=n, selected=n)
            args["sides"][arm]["follow_report"]["cases"][0]["normal"] = n
        args["sides"]["ra1"][inputs.REPORT]["cases"][0].update(
            armed=None, enqueued=None
        )
    return args


def seal(monkeypatch, args):
    monkeypatch.setattr(inputs.grid, "ZONES", inputs.manifest(args["labels"], True))
    sha = inputs.archive_sha(args["sides"]["current"]["stored"], args["records"])
    monkeypatch.setitem(inputs.CACHE, inputs.PAIRS, sha)
    for side in args["sides"].values():
        side["cache_sha256"] = sha


@pytest.mark.parametrize(
    "left,right,margin",
    [(11, 11, "both"), (12, 11, "right"), (11, 12, "left"), (12, 12, "complete")],
)
def test_grant_margins_exclude_all_warm_ticks(left, right, margin):
    ticks = [3] * 32 + [0] * left + [2] + [0] * right
    assert list(links._groups(ticks)) == [(32 + left, 33 + left, "probe", margin)]
    assert not list(links._groups([2] * 32 + [0] * 50))


def test_group_union_is_not_frame_coincidence_and_never_spans_grants():
    first = [0] * 44 + [1]
    last = [0] * 11 + [2] + [0] * 12
    assert list(links._groups(first + last)) == [(44, 57, "both", "complete")]
    assert list(links._groups(first + [0] + last)) == [
        (44, 45, "primary", "complete"),
        (57, 58, "probe", "complete"),
    ]
    assert list(links._groups(first)) == [(44, 45, "primary", "right")]
    assert list(links._groups([0] * 32 + last)) == [(43, 44, "probe", "left")]


def test_thresholds_are_f32_and_bank_does_not_vote():
    score = dict(primary=bits(0.40), probe=bits(0.90), bank=bits(1.0))
    assert links._bits(score) == 3
    score["primary"] -= 1
    assert links._bits(score) == 2
    score["probe"] -= 1
    assert links._bits(score) == 0


@pytest.mark.parametrize("size", [32, 782])
def test_no_assumption_of_partial_or_publishable_permit(size):
    with pytest.raises(Invalid, match="wrong_grant_size"):
        links._meter([0] * size, [], None, Counter(), Counter())


@pytest.mark.parametrize(
    "start,end,place",
    [
        (10, 20, "first"),
        (21, 30, "second"),
        (20, 21, "outside"),
        (9, 11, "edge"),
        (19, 21, "edge"),
        (19, 22, "mixed"),
    ],
)
def test_half_open_overlap_requires_complete_containment(start, end, place):
    zones = [{"onset": 10, "end": 20}, {"onset": 21, "end": 30}]
    assert links._locate(start, end, zones) == place


def test_a_later_complete_bit_cannot_replace_a_warm_first_attempt(monkeypatch):
    args = fixture(monkeypatch)
    seal(monkeypatch, args)
    summary, rows = links.evaluate(**args)
    [row] = rows
    assert row["added"] == 0 and row["first_group"] is None
    assert row["positions"]["first"]["strict_gain"]
    assert not row["positions"]["first"]["bit"]
    local = summary["positions"]["second"]["off_here"]
    assert local["exclusive_groups"] == local["exclusive_after_probe"] == 1
    assert local["linked"] == local["strict_gain"] == 0
    assert summary["frames"]["warm_probe"] == summary["frames"]["probe_frames"] == 1
    assert summary["pc2_public"] is None
    assert summary["positions"]["first"]["off_here"]["n"] == 0


def test_positive_link_exactly_once_without_exposing_shadow_or_pcm(monkeypatch):
    args = fixture(monkeypatch, second=True)
    # Two exclusive groups in the same zone are still one linked position.
    args["records"][0]["scores"][153]["probe"] = bits(0.91)
    seal(monkeypatch, args)
    original = deepcopy(args)
    result = links.evaluate(**args)
    assert args == original
    summary, [row] = result
    assert row["first_group"] == dict(kind="probe", margin="complete", place="second")
    local = summary["positions"]["all"]["off_here"]
    assert local["exclusive_groups"] == 2
    assert local["with_exclusive"] == local["linked"] == local["strict_gain"] == 1
    assert summary["additions"]["whole"] == 1
    encoded = json.dumps(result)
    assert "synthetic_text_must_not_escape" not in encoded and "tune-0-" not in encoded
    assert links.evaluate(**(args | {"pcm": args["pcm"].__getitem__})) == result


@pytest.mark.parametrize(
    "case",
    ["control", "edge", "partial", "mixed", "explicit", "room", "unknown", "repeat"],
)
def test_contact_alone_is_not_a_local_off_gain(monkeypatch, case):
    args = fixture(monkeypatch, second=True, repeat=case == "repeat")
    first, second = args["labels"][ID]["zones"]
    if case == "control":
        second.update(request=False, expected="none", source="guard-0-001-0")
    elif case == "edge":
        second["onset"] = 140 * F + 1
    elif case == "partial":
        second["end"] = 164 * F + 1
    elif case == "mixed":
        first["end"] = 124 * F + 1
    elif case == "explicit":
        second["source"] = "tune-0-004-0"
    elif case == "room":
        second.update(expected="room_off", source="tune-0-007-0")
    elif case == "unknown":
        args["sides"]["current"]["follow_report"]["cases"][0]["late_normal"] = 1
    seal(monkeypatch, args)
    summary, [row] = links.evaluate(**args)
    local = summary["positions"]["all"]["off_here"]
    assert not local["linked"]
    pos = row["positions"]["second"]
    assert pos["touched"]
    if case == "control":
        assert pos["class"] == "control" and not pos["strict_gain"]
        assert summary["groups"][0]["category"] == "control"
    elif case == "edge":
        assert pos["probe_alone"] and row["first_group"]["place"] == "edge"
    elif case in ("partial", "mixed"):
        assert row["shape"] == case and not pos["strict_gain"]
    elif case in ("room", "explicit"):
        assert pos["class"] == "other" and pos["linked"]
    else:
        assert pos[case] and not pos["strict_gain"]


@pytest.mark.parametrize(
    "bad", ["unpaced", "other", "cache", "zone", "cut", "trace", "guard", "follow"]
)
def test_fail_closed_before_returning_any_links(monkeypatch, bad):
    args = fixture(monkeypatch)
    seal(monkeypatch, args)
    event = args["streams"]["subordinate"][ID]
    if bad == "unpaced":
        args["paced"] = False
    elif bad == "other":
        args["split"] = "guard"
    elif bad == "cache":
        args["records"][0]["scores"][50]["probe"] = bits(1)
    elif bad == "zone":
        args["labels"][ID]["zones"][0]["end"] += 1
    elif bad == "cut":
        event["clips"][0]["leading_speech_cut"] = True
    elif bad == "trace":
        event["trace"][1][0] = 0.4
    elif bad == "guard":
        event["guard"] += 1
    elif bad == "follow":
        args["sides"]["subordinate"].pop("follow_report")
    with pytest.raises(Invalid):
        links.evaluate(**args)


@pytest.mark.parametrize("primary", [False, True])
def test_early_bank_or_primary_veto_can_leave_a_later_exclusive_group(
    monkeypatch, primary
):
    args = fixture(monkeypatch, second=True)
    score = fake.f32(0.40 if primary else 0.55)
    args["records"][0]["scores"][60]["primary" if primary else "bank"] = bits(score)
    for arm in inputs.ARMS:
        event = args["streams"][arm][ID]
        event["trace"][60][0 if primary else 1] = score
        event["peak" if primary else "secondary"] = score
        event.update(clips=[], detected=0, selected=0)
        args["sides"][arm]["follow_report"]["cases"][0]["normal"] = 0
    seal(monkeypatch, args)
    summary, [row] = links.evaluate(**args)
    assert summary["frames"]["primary_frames"] == int(primary)
    assert row["added"] is None
    local = summary["positions"]["all"]["off_here"]
    assert local["exclusive_groups"] == local["exclusive_after_veto"] == 1
    assert local["exclusive_after_probe"] == local["linked"] == 0


@pytest.mark.parametrize(
    "first,margin", [(32, None), (33, "left"), (44, "left"), (45, "complete")]
)
def test_one_based_probe_does_not_round_either_boundary(first, margin):
    ticks = [0] * 130
    ticks[first - 1] = 2
    zones = [
        dict(request=False, onset=a * F, end=b * F) for a, b in [(9, 55), (70, 100)]
    ]
    attributed, bit, group = links._meter(ticks, zones, first, Counter(), Counter())
    assert bit == (first > 32)
    assert (group[1] if group else None) == margin
    assert attributed["first"] == int(margin == "complete")


@pytest.mark.parametrize("target", ["probe", "label"])
def test_callable_cannot_replace_a_validated_payload(monkeypatch, target):
    args = fixture(monkeypatch, second=True)
    seal(monkeypatch, args)
    pcm = args["pcm"]

    def load(key):
        if target == "probe":
            args["records"][0]["scores"][190]["probe"] = bits(0.94)
        else:
            args["labels"][ID]["zones"][1]["source"] = "tune-0-004-0"
        return pcm[key]

    args["pcm"] = load
    with pytest.raises(Invalid, match="changed_link_inputs"):
        links.evaluate(**args)


@pytest.mark.parametrize("kind", ["request", "mixed", "control"])
def test_late_unknown_is_a_reported_negative_even_with_a_valid_probe(monkeypatch, kind):
    args = fixture(monkeypatch, second=True)
    first, second = args["labels"][ID]["zones"]
    if kind != "request":
        second.update(request=False, expected="none", source="guard-0-001-0")
    if kind == "mixed":
        first["end"] = 124 * F + 1
    # The same delivered clip and acoustic history remain valid. The late
    # query can return unknown once the earlier terminal quiet verdict expires.
    for arm in ("subordinate", "ra1"):
        args["streams"][arm][ID]["clips"][0]["command_tail"] = "unknown"
    seal(monkeypatch, args)
    summary, [row] = links.evaluate(**args)
    shape = "mixed" if kind == "mixed" else "whole"
    assert summary["waves"] == summary["tail_unknown"] == 1
    assert summary["additions"][shape] == summary["tail_unknown_by_shape"][shape] == 1
    assert row["added"] == 0 and row["tail_unknown"] and row["comparable"]
    second = row["positions"]["second"]
    assert second["touched"] and second["tail_unknown"] and not second["unknown"]
    assert second["with_exclusive"]
    assert second["class"] == ("off_here" if kind == "request" else "control")
    assert row["positions"]["first"]["tail_unknown"] == (kind == "mixed")
    totals = summary["positions"]["all"]
    assert sum(s["n"] for s in totals.values()) == 2
    assert sum(s["tail_unknown"] for s in totals.values()) == 1 + (kind == "mixed")
    assert not any(
        s[k]
        for s in totals.values()
        for k in ("strict_gain", "bit", "probe_alone", "linked")
    )


@pytest.mark.parametrize(
    "conflict", ["kind", "solo", "cut", "empty", "continued", "score", "guard"]
)
def test_unverified_delivery_does_not_excuse_conflicting_evidence(
    monkeypatch, conflict
):
    args = fixture(monkeypatch)
    seal(monkeypatch, args)
    event = args["streams"]["subordinate"][ID]
    clip = event["clips"][0]
    clip["command_tail"] = "unknown"
    if conflict == "kind":
        clip["kind"] = 1
    elif conflict == "solo":
        clip["solo"] = False
    elif conflict == "cut":
        clip["leading_speech_cut"] = True
    elif conflict == "empty":
        clip["shadow"] = "  "
    elif conflict == "continued":
        clip["command_tail"] = "continued"
    elif conflict == "score":
        clip["score"] = 0.95
    elif conflict == "guard":
        event["guard"] += 1
    with pytest.raises(Invalid, match="bad_initial"):
        links.evaluate(**args)


@pytest.mark.parametrize("publication", [False, True])
def test_wave_without_probe_is_safe_unless_it_claims_a_publication(
    monkeypatch, publication
):
    args = fixture(monkeypatch, second=True)
    args["records"][0]["scores"][140]["probe"] = bits(0.08)
    if not publication:
        for arm in ("subordinate", "ra1"):
            args["streams"][arm][ID].update(clips=[], detected=0, selected=0)
            args["sides"][arm]["follow_report"]["cases"][0]["normal"] = 0
    seal(monkeypatch, args)
    if publication:
        with pytest.raises(Invalid, match="bad_initial|missing_probe"):
            links.evaluate(**args)
    else:
        summary, [row] = links.evaluate(**args)
        assert not summary["tail_unknown"] and not summary["groups"]
        assert row["added"] is None and row["first_group"] is None
        assert not row["positions"]["second"]["warm_loss"]


def test_exact_local_off_sources_match_the_registered_plan():
    plan = inputs.pairs
    requests = plan.corpus.phrases("tune")
    cases = {
        f"tune-{v}-{i:03}-{p}": dict(request=True)
        for v in range(3)
        for p in range(2)
        for i, (_, label) in enumerate(requests)
        if label != "none"
    }
    cases.update(
        {
            f"guard-{v}-{i:03}-{p}": dict(request=False)
            for v in range(3)
            for p in range(3)
            for i in range(48)
        }
    )
    local = set()
    for _, a, b in plan.plan(cases):
        for source in (a, b):
            if not cases[source]["request"]:
                continue
            text, label = requests[int(source.split("-")[2])]
            category = links._category(
                dict(request=True, expected=label, source=source)
            )
            match = label == "off" and "escritorio" not in text.split()
            assert (category == "off_here") == match
            if match:
                assert source == b
                local.add(source)
    assert len(local) == 6 and local == links.LOCAL_OFF
