"""LP200-G. Invented FT97 slots and native wire arms, no model or files."""

from copy import deepcopy

import numpy as np
import pytest

import edge_inventory as lab
from experiment import Invalid
from hybrid_run import encode, sha
import sealed_wire as wire

F = 1280


def _wave(n):
    codes = (np.arange(n * F, dtype="<i4") % 32767).astype("<f4") / 32768
    codes.flags.writeable = False
    return codes


def _arm(enabled, end):
    clip = dict(
        start=3 * F,
        end=end,
        kind=1,
        score=0.75,
        rms=0.125,
        matches=1,
        solo=True,
        ambiguous=False,
        leading_speech_cut=False,
        parent=None,
    )
    return dict(
        enabled=enabled,
        detected=1,
        selected=1,
        published=1,
        dropped=0,
        guard=0,
        no_speech=0,
        incomplete=0,
        followups=0,
        clips=[clip],
        replies=[],
    )


def _data(suite, n=17):
    wave = _wave(n)
    slots, plan, rows = [], [], []
    for i in range(lab.ft97.COUNTS[suite]):
        case = dict(
            request=i == 0,
            cohort="control" if i else "reference",
            goal="f02",
            split="tune" if suite == "ba1" else "design",
        )
        marks = dict(
            profile=("near", "far")[i % 2], samples=wave.size, onset=F, end=15 * F
        )
        if i in lab.frames._HOLES[suite]:
            missing = (
                None
                if suite == "vd54"
                else dict(marks, samples=None, onset=None, end=None)
            )
            slots.append((case, None, missing))
            plan.append(None)
            continue
        slots.append((case, wave, marks))
        digest = sha(encode(i))
        plan.append(wire.Record(i, n, digest))
        rows.append(
            dict(
                i=i,
                frames=n,
                bytes_sha256=digest,
                arms=[_arm(False, 17 * F), _arm(True, 17 * F)],
            )
        )
    left = wire.dense(encode(dict(rows=rows)), plan)
    return suite, slots, left, deepcopy(left), {}


def _earlier(row):
    row["arms"][1]["clips"][0]["start"] = 0


@pytest.fixture
def mini(monkeypatch):
    monkeypatch.setitem(lab.ft97.COUNTS, "ba1", 3)
    args = _data("ba1", 95)
    _earlier(args[3][0])
    return args


def test_complete_schedules_keep_all_groups_and_order_without_double_copying():
    pcm = {}
    for suite, last in (("ba1", 1203), ("vd54", 239), ("vd86", 1535)):
        _, slots, left, right, _ = _data(suite)
        assert lab.select(suite, slots, left, right, pcm) == ()
        _earlier(right[0])
        _earlier(right[last])
        before = encode((left, right))
        wave = slots[0][1]
        raw = wave.tobytes()
        a, b = lab.select(suite, slots, left, right, pcm)
        assert encode((left, right)) == before
        assert wave.tobytes() == raw and not wave.flags.writeable
        assert a[0] == 0 and b[0] == last
        assert a[1] == tuple(lab.ft97._groups(suite, 0, slots[0]))
        assert "off_literal" in a[1] and "profile/near/request" in a[1]
        assert "control" in b[1] and "profile/far/control" in b[1]
        assert tuple(a[2]) == ("current", "candidate")
        assert (
            a[2]
            == b[2]
            == {
                "current": dict(
                    start=3 * F, end=17 * F, key=sha(raw[12 * F :]), closed=None
                ),
                "candidate": dict(start=0, end=17 * F, key=sha(raw), closed=None),
            }
        )
        assert list(pcm) == [sha(raw[12 * F :]), sha(raw)]
        for key, x in pcm.items():
            assert x.dtype.str == "<f4" and not x.flags.writeable and x.ndim == 1
            assert sha(x) == key


def _second(arm):
    child = dict(arm["clips"][0], start=20 * F, end=39 * F, kind=5, solo=False)
    arm.update(detected=2, published=2, selected=2)
    arm["clips"].append(child)
    reply = dict(child, kind=3, parent=0, score=0.0, start=40 * F, end=60 * F)
    arm.update(replies=[reply], followups=1)


def test_preserves_matching_replies_and_later_publications_without_filtering_controls(
    mini,
):
    _, _, left, right, pcm = mini
    for rows in (left, right):
        _second(rows[0]["arms"][1])
        rows[1]["arms"][1].update(published=0, selected=0, clips=[])
        rows[2]["arms"][1]["clips"][0].update(
            kind=5, solo=False, leading_speech_cut=True, end=80_000 + 4 * F
        )
    selected = lab.select(*mini)
    assert len(selected) == 1 and selected[0][0] == 0 and len(pcm) == 2


@pytest.mark.parametrize(
    "old,valid",
    [
        (14, True),
        (47, True),
        (48, False),
        (49, False),
        (50, False),
        (51, True),
        (84, True),
        (85, False),
    ],
)
def test_lengths_never_cross_a_review_boundary(mini, old, valid):
    for rows in mini[2:4]:
        rows[0]["arms"][1]["clips"][0]["end"] = (3 + old) * F
    if valid:
        (item,) = lab.select(*mini)
        assert item[2]["candidate"]["end"] == (old + 3) * F
    else:
        with pytest.raises(Invalid, match="lp200_length"):
            lab.select(*mini)


@pytest.mark.parametrize("delta", [1, 2, 4])
def test_rejects_other_prefix_lengths(mini, delta):
    mini[2][0]["arms"][1]["clips"][0].update(start=delta * F, end=22 * F)
    mini[3][0]["arms"][1]["clips"][0].update(end=22 * F)
    with pytest.raises(Invalid, match="lp200_length"):
        lab.select(*mini)


@pytest.mark.parametrize(
    "end,reason", [(80_000 + 4 * F, "lp200_length"), (16 * F, "vn99_native")]
)
def test_no_half_frame_or_short_native_clip(mini, end, reason):
    for rows in mini[2:4]:
        rows[0]["arms"][1]["clips"][0]["end"] = end
    with pytest.raises(Invalid, match=reason):
        lab.select(*mini)


@pytest.mark.parametrize(
    "change",
    [
        dict(kind=5),
        dict(ambiguous=True),
        dict(solo=False),
        dict(leading_speech_cut=True),
    ],
)
def test_forbidden_even_if_same_on_both_sides(mini, change):
    for rows in mini[2:4]:
        rows[0]["arms"][1]["clips"][0].update(change)
    with pytest.raises(Invalid, match="lp200_primary"):
        lab.select(*mini)


@pytest.mark.parametrize(
    "fault",
    [
        "guard",
        "score",
        "rms",
        "end",
        "added",
        "cleared",
        "combined",
        "next",
        "reply",
        "lost",
        "later",
        "disabled",
    ],
)
def test_late_drift_cannot_leave_a_partial_inventory(mini, fault):
    _, _, left, right, pcm = mini
    original = lab.select(*mini)
    key = original[0][2]["candidate"]["key"]
    del pcm[key]  # A previously recorded current crop is still shared with this suite.
    previous = pcm.copy()
    current, candidate = left[2]["arms"][1], right[2]["arms"][1]
    a, b = current["clips"][0], candidate["clips"][0]
    if fault == "guard":
        candidate["guard"] += 1
    if fault in ("score", "rms"):
        b[fault] = 0.25
    if fault == "end":
        b["end"] += F
    if fault in ("added", "combined"):
        b["leading_speech_cut"] = True
        if fault == "combined":
            _earlier(right[2])
    if fault == "cleared":
        a["leading_speech_cut"] = True
    if fault in ("next", "reply"):
        _second(current)
        _second(candidate)
        _earlier(right[2])
        (candidate["clips"][1] if fault == "next" else candidate["replies"][0])[
            "start"
        ] += F
    if fault == "lost":
        current["dropped"] = candidate["dropped"] = 1
        candidate.update(clips=[], published=0)
    if fault == "later":
        b["start"] += F
    if fault == "disabled":
        right[2]["arms"][0]["clips"][0]["start"] += F
    with pytest.raises(
        Invalid, match="lp200_control" if fault == "disabled" else "lp200_delta"
    ):
        lab.select(*mini)
    assert list(pcm) == list(previous)
    assert all(pcm[k] is value for k, value in previous.items())


@pytest.mark.parametrize(
    "fault",
    [
        "missing",
        "position",
        "bool",
        "digest",
        "same_bad_digest",
        "frames",
        "enabled",
        "extra",
        "score",
        "match",
    ],
)
def test_rechecks_both_wire_records_even_on_unchanged_positions(mini, fault):
    _, _, left, right, _ = mini
    row = right[1]
    if fault == "missing":
        right[1] = None
    if fault == "position":
        row["i"] = 0
    if fault == "bool":
        row["i"] = True
    if fault == "digest":
        row["bytes_sha256"] = "a" * 64
    if fault == "same_bad_digest":
        row["bytes_sha256"] = left[1]["bytes_sha256"] = "invalid"
    if fault == "frames":
        row["frames"] = left[1]["frames"] = 94
    if fault == "enabled":
        row["arms"].reverse()
    if fault == "extra":
        row["arms"][1]["extra"] = "unreported"
    if fault == "score":
        row["arms"][1]["clips"][0]["score"] = float("nan")
    if fault == "match":
        row["arms"][1]["clips"][0]["matches"] = 2
    with pytest.raises(Invalid, match="lp157_|lp200_packet"):
        lab.select(*mini)


@pytest.mark.parametrize(
    "fault",
    [
        "writable",
        "metadata",
        "axis",
        "off_grid",
        "dtype",
        "zero",
        "nan",
        "imprecise",
        "markers",
        "length",
    ],
)
def test_source_pcm_and_geometry_are_bound(mini, fault):
    case, wave, marks = mini[1][1]
    x = wave.copy()
    if fault == "metadata":
        x = x.view(np.dtype("<f4", metadata={"field": True}))
    if fault == "axis":
        x = x[:, None]
    if fault == "off_grid":
        x = x[:-1]
    if fault == "dtype":
        x = x.astype(">f4")
    if fault == "zero":
        x[-1] = -0.0
    if fault == "nan":
        x[-1] = np.nan
    if fault == "imprecise":
        x[-1] = 0.1
    if fault == "markers":
        marks["onset"] = True
    if fault == "length":
        marks["samples"] -= F
    if fault != "writable":
        x.flags.writeable = False
    mini[1][1] = case, x, marks
    with pytest.raises(Invalid, match="lp200_wave|lp200_marks|lp200_input"):
        lab.select(*mini)


def test_a_hole_cannot_hide_a_result_or_move():
    args = _data("vd54")
    _, slots, left, right, _ = args
    right[90] = right[0]
    with pytest.raises(Invalid, match="lp200_hole"):
        lab.select(*args)
    right[90] = None
    for items in slots, left, right:
        items[90], items[92] = items[92], items[90]
    with pytest.raises(Invalid, match="lp200_holes"):
        lab.select(*args)


def test_unknown_population_length_and_cached_byte_collision(mini):
    suite, slots, left, right, pcm = mini
    for name, rows in [("unknown", left), (suite, left[:-1]), (suite, tuple(left))]:
        with pytest.raises(Invalid, match="lp200_population"):
            lab.select(name, slots, rows, right, pcm)
    key = sha(slots[0][1][: 17 * F])
    pcm[key] = np.frombuffer(bytes(4 * 17 * F), dtype="<f4")
    with pytest.raises(Invalid, match="vn99_collision"):
        lab.select(*mini)
    assert list(pcm) == [key]


def test_each_enabled_span_uses_its_own_interior_start_and_exact_end(mini):
    _, slots, left, right, pcm = mini
    for rows, start in ((left, 12), (right, 9)):
        rows[1]["arms"][1]["clips"][0].update(start=start * F, end=39 * F)
    selected = lab.select(*mini)
    assert tuple(x[0] for x in selected) == (0, 1)
    assert "control" in selected[1][1]
    for name, start in (("current", 12), ("candidate", 9)):
        part = selected[1][2][name]
        expected = slots[1][1][start * F : 39 * F]
        assert part == dict(start=start * F, end=39 * F, key=sha(expected), closed=None)
        assert pcm[part["key"]].tobytes() == expected.tobytes()
    assert list(pcm) == [x["key"] for _, _, parts in selected for x in parts.values()]


@pytest.mark.parametrize("fault", ["short", "dtype", "shape"])
def test_rejects_collision_even_if_byte_owner_matches(mini, fault):
    _, slots, _, _, pcm = mini
    raw = slots[0][1][: 17 * F].tobytes()
    key = sha(raw)
    x = np.frombuffer(raw, dtype="<f4")
    if fault == "short":
        x = np.frombuffer(raw, dtype="<f4", count=100)
    if fault == "dtype":
        x = np.frombuffer(raw, dtype=">f4")
    if fault == "shape":
        x = np.ndarray((17, F), dtype="<f4", buffer=raw)
    assert x.base is raw
    pcm[key] = x
    with pytest.raises(Invalid, match="lp200_cache"):
        lab.select(*mini)
    assert list(pcm) == [key] and pcm[key] is x


@pytest.mark.parametrize("suite,hole", [("vd54", 90), ("vd86", 160)])
def test_an_unavailable_slot_cannot_carry_a_duration(suite, hole):
    args = _data(suite)
    case, _, marks = args[1][hole]
    args[1][hole] = case, None, dict(marks or {"profile": "near"}, samples=F)
    with pytest.raises(Invalid, match="lp200_hole"):
        lab.select(*args)
