"""LP288-S synthetic schedule, exact native endpoints and atomic crop storage."""

import numpy as np
import pytest

import edge_bank as bank
from experiment import Invalid
from hybrid_run import encode, sha
import residual_inventory as lab
from test_edge_inventory import F, _data, _second


def _pair(args, i, old=48, new=50, end=53 * F):
    for rows, frames in zip(args[2:4], (old, new), strict=True):
        rows[i]["arms"][1]["clips"][0].update(start=end - frames * F, end=end)


@pytest.fixture
def mini(monkeypatch):
    monkeypatch.setitem(lab.edge.ft97.COUNTS, "ba1", 3)
    args = _data("ba1", 95)
    _pair(args, 0)
    return args


def test_every_schedule_tracks_requests_and_controls_and_reuses_identical_bytes():
    groups, pcm = {}, {}
    for suite in bank.BANKS:
        args = _data(suite, 54)
        _, slots, left, right, _ = args
        assert lab.select(suite, slots, left, right, pcm) == ()
        last = len(slots) - 1
        _pair(args, 0, 48, end=50 * F)
        _pair(args, last, 49, end=53 * F)
        before = encode((left, right))
        selected = lab.select(suite, slots, left, right, pcm)
        assert [i for i, _, _ in selected] == [0, last]
        assert "off_literal" in selected[0][1]
        assert "control" in selected[1][1]
        assert encode((left, right)) == before
        groups[suite] = tuple((i, slots[i], tags, parts) for i, tags, parts in selected)
        for i, tags, parts in selected:
            wave = slots[i][1]
            assert tags == tuple(lab.edge.ft97._groups(suite, i, slots[i]))
            assert tuple(parts) == ("current", "candidate")
            end, old = (50, 48) if i == 0 else (53, 49)
            for mode, length in (("current", old), ("candidate", 50)):
                start = (end - length) * F
                x = wave[start : end * F]
                assert parts[mode] == dict(
                    start=start, end=end * F, key=sha(x), closed=None
                )
                assert pcm[sha(x)].tobytes() == x.tobytes()
    assert len(pcm) == 4
    grid = bank.fingerprint(groups, pcm)
    assert grid["distinct"] == 4
    assert all(
        info["changed"] == 2 and info["requests"] == 1
        for info in grid["suites"].values()
    )


def test_matching_later_publication_and_reply_preserved_and_only_first_selected(mini):
    for rows in mini[2:4]:
        arm = rows[0]["arms"][1]
        _second(arm)
        arm["clips"][1].update(start=55 * F, end=69 * F)
        arm["replies"][0].update(start=70 * F, end=86 * F)
        rows[1]["arms"][1].update(selected=0, published=0, clips=[])
        rows[2]["arms"][1]["clips"][0].update(
            kind=5, solo=False, leading_speech_cut=True
        )
    (row,) = lab.select(*mini)
    assert row[0] == 0 and len(mini[-1]) == 2


@pytest.mark.parametrize(
    ("old", "new"),
    [(47, 50), (48, 49), (48, 51), (49, 51), (50, 51), (51, 54), (47, 48)],
)
def test_no_other_earlier_geometry_even_if_allowed_by_lp200(mini, old, new):
    _pair(mini, 0, old, new, end=55 * F)
    with pytest.raises(Invalid, match="lp288_length"):
        lab.select(*mini)


def test_half_frame_at_same_end_is_not_50_complete_frames(mini):
    for rows in mini[2:4]:
        rows[0]["arms"][1]["clips"][0]["end"] += F // 2
    with pytest.raises(Invalid, match="lp288_length"):
        lab.select(*mini)


@pytest.mark.parametrize(
    "change",
    [
        dict(kind=5),
        dict(solo=False),
        dict(ambiguous=True),
        dict(leading_speech_cut=True),
    ],
)
def test_even_shared_veto_or_ineligible_origin_excludes_a_change(mini, change):
    for rows in mini[2:4]:
        rows[0]["arms"][1]["clips"][0].update(change)
    with pytest.raises(Invalid, match="lp288_primary"):
        lab.select(*mini)


@pytest.mark.parametrize(
    "fault",
    [
        "disabled",
        "rms",
        "score",
        "guard",
        "veto_added",
        "veto_cleared",
        "combined",
        "later",
        "end",
        "shift",
        "reply",
        "next",
        "lost",
        "wrong_duration",
    ],
)
def test_late_drift_on_control_aborts_entire_suite(mini, fault):
    _, slots, left, right, pcm = mini
    previous = np.frombuffer(slots[0][1][: 40 * F].tobytes(), dtype="<f4")
    pcm[sha(previous)] = previous
    _pair(mini, 2, 49)
    a, b = (rows[2]["arms"][1] for rows in (left, right))
    current, candidate = a["clips"][0], b["clips"][0]
    reason = "lp288_delta"
    if fault == "disabled":
        right[2]["arms"][0]["clips"][0]["start"] += F
        reason = "lp288_disabled"
    elif fault in ("rms", "score"):
        candidate[fault] = 0.25
    elif fault == "guard":
        b["guard"] += 1
    elif fault in ("veto_added", "veto_cleared"):
        candidate["start"] = current["start"]
        (candidate if fault == "veto_added" else current)["leading_speech_cut"] = True
    elif fault == "combined":
        candidate["leading_speech_cut"] = True
    elif fault == "later":
        candidate["start"] = current["start"] + F
    elif fault == "end":
        candidate["end"] += F
    elif fault == "shift":
        # 49 to 50 frames, still earlier, but one lost frame at the end.
        candidate["end"] -= F
        candidate["start"] -= F
    elif fault in ("reply", "next"):
        for arm in a, b:
            _second(arm)
        (b["replies"][0] if fault == "reply" else b["clips"][1])["start"] += F
    elif fault == "lost":
        b.update(selected=0, published=0, clips=[])
    else:
        _pair(mini, 2, 47)
        reason = "lp288_length"
    with pytest.raises(Invalid, match=reason):
        lab.select(*mini)
    assert list(pcm) == [sha(previous)] and pcm[sha(previous)] is previous


@pytest.mark.parametrize("suite,hole", [("vd54", 90), ("vd86", 160)])
def test_holes_cannot_move_or_acquire_records_in_either_arm(suite, hole):
    args = _data(suite)
    _, slots, left, right, _ = args
    for rows, code in ((left, "lp200_hole"), (right, "lp288_hole")):
        rows[hole] = rows[0]
        with pytest.raises(Invalid, match=code):
            lab.select(*args)
        rows[hole] = None
    slots[hole], slots[0] = slots[0], slots[hole]
    with pytest.raises(Invalid, match="lp200_holes"):
        lab.select(*args)


@pytest.mark.parametrize(
    "fault,code",
    [
        ("short", "lp288_population"),
        ("digest", "lp157_row"),
        ("position", "lp157_row"),
        ("enabled", "lp157_arm"),
        ("missing", "lp157_row"),
        ("short_left", "lp200_population"),
        ("extra", "lp157_arm"),
        ("marker", "lp200_marks"),
        ("wave", "lp200_wave"),
    ],
)
def test_revalidate_unchanged_positions_and_packets(mini, fault, code):
    _, slots, left, right, pcm = mini
    row = right[1]
    if fault == "short":
        right.pop()
    elif fault == "short_left":
        left.pop()
    elif fault == "digest":
        row["bytes_sha256"] = "b" * 64
    elif fault == "position":
        right[1], right[2] = right[2], right[1]
    elif fault == "enabled":
        row["arms"].reverse()
    elif fault == "missing":
        right[1] = None
    elif fault == "extra":
        row["arms"][1]["extra"] = False
    elif fault == "marker":
        slots[1][2]["samples"] -= F
    else:
        case, wave, marks = slots[1]
        slots[1] = case, wave.copy(), marks
    with pytest.raises(Invalid, match=code):
        lab.select(*mini)
    assert not pcm


@pytest.mark.parametrize(
    "fault,code", [("shape", "lp200_cache"), ("collision", "vn99_collision")]
)
def test_candidate_cache_failure_never_commits_current(mini, fault, code):
    pcm = mini[-1]
    raw = mini[1][0][1][3 * F : 53 * F].tobytes()
    value = (
        np.ndarray((50, F), dtype="<f4", buffer=raw)
        if fault == "shape"
        else np.frombuffer(bytes(len(raw)), dtype="<f4")
    )
    key = sha(raw)
    pcm[key] = value
    with pytest.raises(Invalid, match=code):
        lab.select(*mini)
    assert list(pcm) == [key] and pcm[key] is value
