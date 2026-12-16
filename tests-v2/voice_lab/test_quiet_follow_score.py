"""QD7 postprocessing with fabricated native-shaped observations only."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pytest

import quiet_follow_score as s
from experiment import Invalid
from test_quiet_follow import F, f, fixture_rows, source


def publication(start, end, cut=False, tail="quiet"):
    return dict(
        start=start,
        end=end,
        kind=1,
        score=0.75,
        rms=0.01,
        solo=True,
        shadow="",
        shadow_ms=0,
        leading_speech_cut=cut,
        command_tail=tail,
    )


def test_first_only_coverage_and_distinct_late_clocks():
    first = publication(0, 3 * F)
    second = publication(4 * F, 8 * F)
    result = s.geometry(4 * F, 7 * F, 3, [first, second])
    assert result["multiple"] and result["any_full"] and result["any_ready"]
    assert not result["first_ready"] and not result["late"]
    assert result["causal_late"]
    assert not s.geometry(None, None, None, [first])["any_full"]
    assert s.geometry(4 * F, 7 * F, None, [])["missing"]
    late = s.geometry(4 * F - 1, 8 * F + 1, 4, [second])
    assert late["late"] and late["unmarked_late"] and late["short"]
    assert not late["causal_late"]
    second["leading_speech_cut"] = True
    flagged = s.geometry(4 * F, 8 * F, 4, [second])
    assert flagged["first_full"] and not flagged["first_ready"]
    second.update(leading_speech_cut=False, command_tail="continued")
    assert not s.geometry(4 * F, 8 * F, 4, [second])["first_ready"]


def traces(directory):
    v = source()
    v.samples[v.row["onset"] : v.row["end"]] = np.arange(12 * F, dtype="<i2") - 1000
    plan = next(f.witnesses(fixture_rows()))
    cases, levels, activity, events = {}, {}, {}, {}
    for row, raw, rms in f.grid([plan], [v]):
        if row["gap"] != 31:
            continue
        p, key = row["p"], row["id"]
        (directory / (key + ".wav")).write_bytes(raw)
        cases[key] = row
        levels[key] = rms
        ticks = [[float(i == p + 31), value] for i, value in enumerate(rms)]
        activity[key] = dict(id=key, sha256=row["sha256"], activity=ticks)
        trace = [[0.0, 0.0, 0.0] for _ in rms]
        trace[p + 35][0] = 0.75
        pub = publication(row["onset"], row["end"])
        pub["rms"] = float(
            np.sqrt(
                np.mean(
                    np.square(
                        v.samples[v.row["onset"] : v.row["end"]].astype(np.float64)
                        / 32768
                    )
                )
            ).astype(np.float32)
        )
        if row["arm"] == "tone":
            trace[p][0] = 0.5
            pub["start"] += F
            pub["rms"] = float(
                np.sqrt(
                    np.mean(
                        np.square(
                            v.samples[v.row["onset"] + F : v.row["end"]].astype(
                                np.float64
                            )
                            / 32768
                        )
                    )
                ).astype(np.float32)
            )
        events[key] = dict(
            id=key,
            sha256=row["sha256"],
            frames=len(rms),
            threshold=s.q3.GATE,
            clips=[pub],
            peak=0.75,
            secondary=0.0,
            max_wake_ms=0.0,
            trace=trace,
            detected=1 + int(row["arm"] == "tone"),
            selected=1,
            dropped=0,
            guard=0,
            no_speech=int(row["arm"] == "tone"),
            incomplete=0,
        )
    return cases, levels, activity, events


@pytest.fixture
def sample():
    with TemporaryDirectory(prefix="qd7-score-") as d:
        path = Path(d).resolve()
        yield (*traces(path), path)


def test_pair_delta_and_late_source(sample):
    result = s.score(*sample)
    one = result["summary"]["request"]
    assert one["tone_unmarked_late"] == one["first_ready_lost_vs_both"] == 1
    assert not one["first_ready_added_vs_both"]
    assert one["clean_controls"] == one["tone_causal_31_32"] == 1
    assert result["summary"]["source/tune-0-001-0/gap/31"] == one
    assert len(result["cells"]) == 1
    assert result["cells"][0]["arms"]["tone"]["clips"][0]["score_frames"] == [82 + 35]


@pytest.mark.parametrize(
    "defect",
    [
        "vad",
        "prefix",
        "rms",
        "tail",
        "early",
        "score",
        "wave",
        "shadow",
        "frame",
        "convergence",
    ],
)
def test_cannot_replay_inconsistent_native_inputs(sample, defect):
    cases, _, activity, events, folder = sample
    key = next(iter(cases))
    p = cases[key]["p"]
    event = events[key]
    if defect == "vad":
        activity[key]["activity"][p][0] = 0.125
    elif defect == "prefix":
        event["trace"][p][0] = 0.625
    elif defect == "rms":
        event["clips"][0]["rms"] = 0.99
    elif defect == "tail":
        event["clips"][0]["command_tail"] = "bad"
    elif defect == "early":
        event["trace"][p - 1][0] = 0.5
    elif defect == "score":
        event["clips"][0]["score"] = 0.625
    elif defect == "wave":
        (folder / (key + ".wav")).write_bytes(b"x")
    elif defect == "shadow":
        event["clips"][0]["shadow"] = "unexpected"
    elif defect == "frame":
        activity[key]["activity"].pop()
    else:
        event["trace"][p + 26][0] = 0.25
    with pytest.raises(Invalid):
        s.score(*sample)


def test_unmatched_control_rise_remains_visible_and_not_a_common_loss(sample):
    cases, _, _, events, _ = sample
    shift = list(cases)[1]
    events[shift]["trace"][cases[shift]["p"] + 1][0] = 0.5
    events[shift].update(clips=[], selected=0, no_speech=1)
    one = s.score(*sample)["summary"]["request"]
    assert one["first_ready_lost_vs_floor"] == 1
    assert one["first_ready_lost_vs_both"] == 0 and one["clean_controls"] == 0
    assert one["shift_high_after_anchor"] == 1
