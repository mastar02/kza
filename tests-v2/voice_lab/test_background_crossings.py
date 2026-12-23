"""HC1067. Separate acoustic opportunities, NoSpeech and publication."""

import itertools

import numpy as np
import pytest

import background_crossings as c
from experiment import Invalid
from transfer_acoustics import Frame


def signal(j=15, gap=31, lost=2, vote=0.49, onset_level=197, quiet=131):
    n = j + 50
    pcm = np.full((n, c.FRAME), quiet, dtype="<i2")
    pcm[j + 33 - lost : j + 36] = onset_level
    vad = [0.0] * n
    vad[j + 33 - lost : j + 33] = [vote] * lost
    vad[j + 33 : j + 36] = [0.50] * 3
    ticks = tuple(
        Frame(vad[i], c.PRIMARY_MIN if i in (j, j + gap) else 0.0, 0.0, 0.0)
        for i in range(n)
    )
    return ticks, pcm.tobytes()


def measure(ticks, raw, sent=False, rejected=0):
    event = dict(frames=len(ticks), clips=[{}] if sent else [], no_speech=rejected)
    return c._measure(ticks, raw, event)


@pytest.mark.parametrize("gap", [30, 31, 32, 47, 48, 49])
@pytest.mark.parametrize("lost", [1, 2])
def test_distance_is_inclusive_and_a_pulse_need_not_imply_a_rejection(gap, lost):
    row = measure(*signal(gap=gap, lost=lost))
    assert all(row[k] == int(31 <= gap <= 48) for k in c.CONDITIONS)
    assert row["pair_and_no_speech"] == 0
    assert row["primary"] == row["absent_primary"] == 1
    assert row["published"] == 0


@pytest.mark.parametrize(
    "vote,onset,weak",
    [(0.19, 0, 0), (c.native_score(0.20), 1, 1), (0.49, 1, 1), (0.50, 1, 0)],
)
@pytest.mark.parametrize("lost", [1, 2])
def test_old_probability_and_length(vote, onset, weak, lost):
    row = measure(*signal(lost=lost, vote=vote), sent=True, rejected=1)
    assert row["pair_and_no_speech"] == 1 and row["published_primary"] == 1
    assert (row["onset"], row["weak_onset"]) == (onset, weak)


@pytest.mark.parametrize(
    "change",
    [
        "silence",
        "above",
        "below",
        "short",
        "preroll",
        "gap",
        "pause",
        "low_last",
        "partial",
    ],
)
def test_opportunity_survives_a_failed_level_or_continuity_condition(change):
    j = 14 if change == "preroll" else 15
    ticks, raw = signal(
        j=j,
        quiet={"silence": 0, "above": 132}.get(change, 131),
        onset_level=196 if change == "below" else 197,
    )
    if change == "partial":
        with pytest.raises(Invalid, match="hc1067_frames"):
            measure(ticks, raw[:-1])
        return
    if change == "short":
        ticks = ticks[: j + 35]
        raw = raw[: len(ticks) * 2 * c.FRAME]
    if change in {"gap", "low_last", "pause"}:
        i = j + {"gap": 30, "low_last": 35, "pause": 32}[change]
        ticks = (
            ticks[:i]
            + (ticks[i]._replace(vad=0.21 if change == "gap" else 0.0),)
            + ticks[i + 1 :]
        )
    row = measure(ticks, raw)
    assert row["pair"] == 1 and row["onset"] == 0
    assert row["low_first"] == int(change not in {"preroll", "silence", "above"})
    assert row["quiet_run"] == int(change not in {"preroll", "silence", "above", "gap"})


@pytest.mark.parametrize(
    "first,secondary,sent", tuple(itertools.product([False, True], repeat=3))
)
def test_mutually_exclusive_arms_at_native_thresholds(first, secondary, sent):
    def peak(floor, hit):
        return floor if hit else float(np.nextafter(np.float32(floor), np.float32(0)))

    ticks = (Frame(0, peak(c.PRIMARY_MIN, first), peak(c.BANK_MIN, secondary), 1.0),)
    row = measure(ticks, bytes(c.FRAME * 2), sent=sent, rejected=1)
    arm = {
        (False, False): "neither",
        (False, True): "bank",
        (True, False): "primary",
        (True, True): "both",
    }[first, secondary]
    assert sum(row[k] for k in c.ARMS) == row[arm] == 1
    assert row[("published_" if sent else "absent_") + arm] == 1
    assert row["any_no_speech"] == 1 and not row["pair_and_no_speech"]


def test_never_count_multiple_peaks_twice_or_depend_on_crossing_order():
    ticks, raw = signal()
    more = tuple(
        t._replace(primary=0.95) if i in (1, 48) else t for i, t in enumerate(ticks)
    )
    assert measure(more, raw) == measure(ticks, raw)
    assert measure(more, raw)["onset"] == 1


def test_no_report_if_reordering_changes_cases_or_counts(monkeypatch, tmp_path):
    monkeypatch.setattr(c, "_pass", lambda root, reverse: ("b" if reverse else "a", {}))
    with pytest.raises(Invalid, match="hc1067_order"):
        c.evaluate(tmp_path)
