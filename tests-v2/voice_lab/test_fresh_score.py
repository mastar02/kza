"""HF2 evaluation on fake synthesis and causal first crossings only."""

import hashlib
import json
from copy import deepcopy
from importlib import import_module
from pathlib import Path

import pytest

from experiment import Invalid

np = pytest.importorskip("numpy")
fw = import_module("fresh_wake")
hf = import_module("hybrid_wake")
score = import_module("fresh_score")


def synth(voice, text, scale):
    seed = hashlib.sha256(f"{voice}:{text}:{scale}".encode()).digest()[:8]
    # All fragments span at least three frames. The background starts first.
    size = 24000 if text == fw.BACKGROUND else 4200 + len(text) * 11
    return np.random.default_rng(int.from_bytes(seed)).uniform(0.1, 0.2, size)


@pytest.fixture(scope="module")
def corpus():
    cases, rows = {}, {}
    for case in fw.grid():
        info, pcm = fw.render(case, synth)
        cases[case.key] = info
        z = np.zeros(len(pcm) // 2560, dtype=np.float32)
        rows[case.key] = hf.scan(z, z)
    return cases, rows


@pytest.fixture
def grid(corpus):
    return deepcopy(corpus)


def hit(rows, key, p12=None, extra=None, lm1=None):
    """Feed live pulses to the real scanner, including optional weak support."""
    a, b = np.zeros((2, rows[key]["frames"]), dtype=np.float32)
    if extra is not None:
        a[extra - 1], b[extra - 1] = 0.5, 0.99
    if p12 is not None:
        a[p12 - 1] = 0.99
    if lm1 is not None:
        b[lm1 - 1] = 0.99
    rows[key] = hf.scan(a, b)


CALL, RIVAL = "hf2-0-00-0", "hf2-0-12-0"
NONORDER, MENTION = "hf2-0-24-0", "hf2-0-28-0"
TV, PAUSE = "hf2-0-00-3", "hf2-0-00-2"


def test_summarize_needs_no_files_synthesis_or_inference(grid, monkeypatch):
    def unexpected(*args, **kwargs):
        raise AssertionError("unexpected external access")

    with monkeypatch.context() as m:
        m.setattr("builtins.open", unexpected)
        m.setattr(Path, "open", unexpected)
        m.setattr(fw, "render", unexpected)
        m.setattr(hf, "scan", unexpected)
        report = score.summarize(*grid)
    assert report["cases"] == 512


def test_no_crossings_retains_every_denominator_but_is_not_a_gain(grid):
    cases, rows = grid
    report = score.summarize(cases, rows)
    assert report["schema"] == "nexa-fresh-score-v1" and report["cases"] == 512
    assert report["blockers"] == ["no_new_timely"]
    assert report["blocked_ids"] == {}
    assert list(report["by_id"]) == list(cases)
    for label, expected in [
        ("group", [192, 192, 64, 64]),
        ("voice", [128] * 4),
        ("profile", [128] * 4),
        ("intent", [64, 64, 16, 16, 32, 320]),
    ]:
        buckets = report["by_" + label]
        assert [s["n"] for s in buckets.values()] == expected
        assert sum(s["requests"] for s in buckets.values()) == 192
    for arm in ("p12", "supplement", "lm1"):
        summary = report["summary"]["arms"][arm]
        assert summary["name"]["missing"] == 512
        assert summary["crossed"]["n"] == 512
        assert summary["timely_requests"]["n"] == 192
        assert summary["timely_after_onset_ms"]["p99"] is None
        controls = report["by_group"]["mention"]["arms"][arm]
        assert controls["timely_requests"]["pct"] is None
        assert report["rival_pairs"][arm]["neither"] == 192


def test_genuine_gain_does_not_grant_authority_or_disclose_inputs(grid):
    cases, rows = grid
    hit(rows, CALL, extra=34)
    hit(rows, RIVAL, lm1=31)
    hit(rows, "hf2-1-05-1", p12=35, extra=34)
    hit(rows, "hf2-3-09-3", p12=34, extra=34)
    before = deepcopy(grid)
    report = score.summarize(cases, rows)
    assert report == score.summarize(cases, rows) and grid == before
    dump = json.dumps(report, ensure_ascii=False, allow_nan=False)
    assert json.loads(dump) == report
    assert not any(m["text"] in dump or m["pcm_sha256"] in dump for m in cases.values())
    assert report["synthetic_only"] is True
    assert report["production_authorized_by_report"] is report["opens_reserve"] is False
    assert report["reference"] == "p12" and report["candidate"] == "supplement"
    assert report["diagnostic"] == "lm1"
    assert not report["blockers"] and not report["blocked_ids"]
    assert report["changes"]["new_timely"] == [CALL]
    assert report["changes"]["advanced"] == ["hf2-1-05-1"]
    assert report["summary"]["timely_delta_ms"] == dict(n=2, p50=-80, p95=0, p99=0)
    assert report["by_voice"]["0"]["paired"]["timely_gained"] == 1
    assert report["by_intent"]["off"]["paired"]["new_crossing"] == 1
    assert report["by_profile"]["brisk"]["paired"]["new_timely"] == 1
    assert report["rival_pairs"]["supplement"] == dict(
        n=192, request_only=3, rival_only=0, both=0, neither=189
    )
    assert report["rival_pairs"]["lm1"]["both"] == 1
    assert report["by_id"][RIVAL]["arms"]["lm1"]["name"] == "no_name"
    assert report["by_id"][CALL]["arms"]["supplement"]["name"] == "end_unknown"


def test_recovering_a_late_request_or_adding_a_late_crossing_is_insufficient(grid):
    cases, rows = grid
    hit(rows, CALL, p12=50, extra=34)
    hit(rows, TV, extra=rows[TV]["frames"])
    report = score.summarize(cases, rows)
    assert report["changes"]["new_crossing"] == [TV]
    assert report["changes"]["late_to_timely"] == [CALL]
    assert report["changes"]["timely_gained"] == [CALL]
    assert report["blockers"] == ["no_new_timely"]
    arms = report["summary"]["arms"]
    assert arms["supplement"]["request_crossed"]["hits"] == 2
    assert arms["supplement"]["timely_requests"]["hits"] == 1
    assert arms["supplement"]["late"]["hits"] == 1
    # Timing uses the target even while the television is still speaking.
    assert cases[TV]["end"] + 12800 < cases[TV]["mix_end"]
    hit(rows, TV, extra=47)
    assert (
        score.summarize(cases, rows)["by_id"][TV]["arms"]["supplement"]["timing"]
        == "late"
    )


def test_a_first_early_pulse_loses_the_order_despite_equal_timely_totals(grid):
    cases, rows = grid
    hit(rows, CALL, p12=35, extra=32)
    hit(rows, TV, extra=33)
    report = score.summarize(cases, rows)
    assert report["changes"]["new_timely"] == [TV]
    assert report["blocked_ids"] == {"timely_lost": [CALL], "unsafe_advance": [CALL]}
    for arm in ("p12", "supplement"):
        assert report["summary"]["arms"][arm]["timely_requests"]["hits"] == 1
    assert report["summary"]["timely_delta_ms"]["n"] == 0


@pytest.mark.parametrize("key", [RIVAL, MENTION, NONORDER])
@pytest.mark.parametrize("first", [12, 39, 60])
def test_any_new_control_counts_even_after_the_target(grid, key, first):
    cases, rows = grid
    hit(rows, CALL, extra=34)
    hit(rows, key, extra=first)
    report = score.summarize(cases, rows)
    risk = "new_" + cases[key]["group"]
    assert report["blocked_ids"][risk] == [key]
    expected = {risk, "unsafe_advance"} if first == 12 else {risk}
    assert set(report["blockers"]) == expected
    assert report["changes"]["timely_gained"] == [CALL]


@pytest.mark.parametrize("key", [CALL, RIVAL, MENTION, NONORDER])
def test_moving_an_already_early_crossing_earlier_also_blocks(grid, key):
    cases, rows = grid
    hit(rows, TV, extra=34)
    hit(rows, key, p12=32, extra=31)
    report = score.summarize(cases, rows)
    assert report["blockers"] == ["unsafe_advance"]
    assert report["blocked_ids"] == {"unsafe_advance": [key]}
    assert report["changes"]["advanced"] == [key]


def test_a_mention_can_trigger_after_target_onset_but_before_the_name(grid):
    cases, rows = grid
    hit(rows, MENTION, p12=37, extra=33)
    hit(rows, PAUSE, p12=34)
    report = score.summarize(cases, rows)
    assert report["blocked_ids"] == {"unsafe_advance": [MENTION]}
    assert report["changes"]["new_mention"] == []
    marks = report["by_id"][MENTION]["arms"]
    assert marks["p12"]["name"] == "during"
    assert marks["supplement"] == dict(first=33, timing="in_window", name="before")
    assert report["by_id"][PAUSE]["arms"]["p12"]["name"] == "during"


def test_sample_exact_boundaries_and_unknown_end_without_rounding():
    m = dict(onset=1280 * 30, name_onset=1280 * 32, name_end=1280 * 34, end=1280 * 40)
    assert score._event(m, 30)["timing"] == "premature"
    assert score._event(m, 32)["name"] == "before"
    assert score._event(m, 34)["name"] == "during"
    assert score._event(m, 35)["name"] == "after"
    assert score._event(m, 50)["timing"] == "in_window"
    assert score._event({k: v - 1 for k, v in m.items()}, 50)["timing"] == "late"
    assert score._event(dict(m, onset=m["onset"] - 1), 30)["timing"] == "in_window"
    assert score._event(dict(m, name_end=None), 50)["name"] == "end_unknown"


def test_independent_frame_oracle_on_all_pairs_and_timing_transitions(grid):
    cases, rows = grid
    rng = np.random.default_rng(20261216)
    primary, supplement, deadline, floor = {}, {}, {}, {}
    for k, m in cases.items():
        # Use integer frame numbers only. A score of 0.99 supported by 0.5
        # crosses even when P12 alone never reaches the individual gate.
        deadline[k] = m["end"] // 1280 + 10
        floor[k] = (m["name_onset"] or m["onset"]) // 1280
        options = [None, None, 31, 32, 33, 35, deadline[k], deadline[k] + 1]
        a, b = [options[i] for i in rng.integers(0, len(options), size=2)]
        hit(rows, k, p12=a, extra=b)
        if a:
            primary[k] = a
        if a or b:
            supplement[k] = min(t for t in (a, b) if t)
    report = score.summarize(cases, rows)

    def timely(times):
        return {
            k
            for k, t in times.items()
            if cases[k]["request"] and floor[k] < t <= deadline[k]
        }

    before, after = timely(primary), timely(supplement)
    added = supplement.keys() - primary.keys()
    earlier = {k for k, t in primary.items() if supplement[k] < t}
    early = {k for k in added | earlier if supplement[k] <= floor[k]}
    expected = {
        "new_crossing": added,
        "advanced": earlier,
        "unsafe_advance": early,
        "timely_gained": after - before,
        "timely_lost": before - after,
        "new_timely": after & added,
        "late_to_timely": (after - before) - added,
        **{
            "new_" + group: {k for k in added if cases[k]["group"] == group}
            for group in ("phonetic", "mention", "named_nonorder")
        },
    }
    assert all(expected.values())
    assert report["changes"] == {tag: sorted(keys) for tag, keys in expected.items()}
    assert report["blocked_ids"] == {
        tag: sorted(expected[tag])
        for tag in (
            "new_phonetic",
            "new_mention",
            "new_named_nonorder",
            "timely_lost",
            "unsafe_advance",
        )
    }
    for label in ("group", "voice", "profile", "intent"):
        for name, bucket in report["by_" + label].items():
            subset = {k for k in cases if str(cases[k][label]) == name}
            assert bucket["paired"] == {
                tag: len(keys & subset) for tag, keys in expected.items()
            }
            for arm, times in (("p12", primary), ("supplement", supplement)):
                values = bucket["arms"][arm]
                assert values["crossed"]["hits"] == len(subset & times.keys())
                assert values["timely_requests"]["hits"] == len(subset & timely(times))
                assert sum(values["name"].values()) == len(subset)


def test_enough_samples_must_remain_for_each_individual_synthesized_unit(grid):
    cases, rows = grid
    # Even with a short active part there must be room for all 320 samples
    # of the middle fragment before the end of the enclosing clean target.
    m = cases[MENTION]
    m["name_onset"] = m["onset"] + 320
    m["name_end"] = m["name_onset"] + 1
    m["end"] = m["onset"] + 640
    with pytest.raises(Invalid, match="hf2_splice"):
        score.summarize(cases, rows)
    m["end"] += 1
    assert score.summarize(cases, rows)["cases"] == 512


@pytest.mark.parametrize(
    "name,value",
    [
        ("WARMUP", 10),
        ("RECENT", 7),
        ("CAP", 1.0),
        ("ODDS", 18.9),
        ("GATE", 0.9),
    ],
)
def test_rejects_drift_from_the_registered_parameters(grid, monkeypatch, name, value):
    monkeypatch.setattr(hf, name, value)
    with pytest.raises(Invalid, match="hf2_grid"):
        score.summarize(*grid)


@pytest.mark.parametrize(
    "fault",
    [
        "missing",
        "extra",
        "reverse",
        "both_reverse",
        "same_order_missing",
        "swap",
        "wrong_type",
    ],
)
def test_exact_grid_and_metadata_identity_even_when_both_inputs_agree(grid, fault):
    cases, rows = grid
    if fault == "missing":
        rows.popitem()
    elif fault == "extra":
        rows["another"] = rows[CALL]
    elif fault == "reverse":
        rows = dict(reversed(list(rows.items())))
    elif fault == "both_reverse":
        cases, rows = (dict(reversed(list(d.items()))) for d in grid)
    elif fault == "same_order_missing":
        for d in grid:
            d.pop(CALL)
    elif fault == "swap":
        cases[CALL], cases[RIVAL] = cases[RIVAL], cases[CALL]
    else:
        rows = list(rows.items())
    with pytest.raises(Invalid, match="^hf2_"):
        score.summarize(cases, rows)


@pytest.mark.parametrize(
    "key,field,value",
    [
        (CALL, "schema", "other"),
        (CALL, "id", "hf2-0-00-1"),
        (CALL, "voice", False),
        (CALL, "item", 0.0),
        (CALL, "pair", True),
        (CALL, "profile", "tv_mix"),
        (CALL, "group", "mention"),
        (CALL, "intent", "on"),
        (CALL, "request", 1),
        (CALL, "named", 1),
        (CALL, "text", "do not print this"),
        (CALL, "seed", [20261216, 2, False, 0, 0]),
        (CALL, "phase", 112),
        (CALL, "onset", 40960),
        (CALL, "length_scale", 1.0),
        (CALL, "source_start", True),
        (CALL, "source_end", 10),
        (CALL, "end", 2**63),
        (CALL, "name_end", 43000),
        (CALL, "name_onset", None),
        (CALL, "room_end", 45000),
        (CALL, "mix_end", 0),
        (CALL, "samples", 1281),
        (CALL, "pcm_sha256", "B" * 64),
        (CALL, "direct_gain", 0),
        (CALL, "direct_gain", float("inf")),
        (CALL, "mix_gain", float("nan")),
        (CALL, "mix_gain", True),
        (CALL, "background_gain", 0.01),
        (RIVAL, "name_end", 44500),
        (RIVAL, "name_onset", 41073),
        (PAUSE, "pause_ms", 0),
        (PAUSE, "name_end", None),
        (MENTION, "name_onset", 1),
        (MENTION, "name_end", 2**32),
        (TV, "background_voice", True),
        (TV, "background_onset", 1),
        (TV, "background_start", -1),
        (TV, "background_end", 1),
        (TV, "background_gain", 0.0),
        (TV, "overlap_samples", 1_000_000),
        (TV, "overlap_samples", 0),
    ],
)
def test_forged_labels_edges_or_gains_are_never_soft_errors(grid, key, field, value):
    cases, rows = grid
    cases[key][field] = value
    with pytest.raises(Invalid, match="^hf2_[a-z_]+$"):
        score.summarize(cases, rows)


def test_reject_every_missing_field_and_reused_pcm(grid):
    cases, rows = grid
    for field in list(cases[TV]):
        saved = cases[TV].pop(field)
        with pytest.raises(Invalid, match="hf2_metadata"):
            score.summarize(cases, rows)
        cases[TV][field] = saved
    cases[RIVAL]["pcm_sha256"] = cases[CALL]["pcm_sha256"]
    with pytest.raises(Invalid, match="hf2_reused_pcm"):
        score.summarize(cases, rows)


@pytest.mark.parametrize(
    "change",
    [
        {"p12": True},
        {"lm1": 11},
        {"supplement": 0},
        {"symmetric": 1_000_000},
        {"union": 12.0},
        {"p12": np.int64(12)},
        {"extra": None},
        {"union": 20},
        {"supplement": 16},
        {"symmetric": 17},
        {"p12": 12, "union": 12},
        {"p12": 15, "union": 15, "supplement": 16},
        {"p12": 16, "lm1": 21, "union": 16, "supplement": 16},
        {"p12": 16, "lm1": 21, "union": 16, "supplement": 16, "symmetric": 22},
        {"p12": 16, "lm1": 21, "union": 16, "supplement": 15, "symmetric": 15},
    ],
)
def test_incompatible_closings_including_impossible_corroboration(grid, change):
    cases, rows = grid
    rows[CALL]["first"].update(change)
    with pytest.raises(Invalid, match="hf2_(row|incoherent)"):
        score.summarize(cases, rows)


def test_full_receipt_shape_and_six_frame_edge(grid):
    cases, rows = grid
    hit(rows, CALL, p12=16, lm1=22)
    score.summarize(cases, rows)
    valid = rows[CALL]
    for bad in [
        None,
        {},
        dict(valid, extra=None),
        dict(valid, frames=True),
        dict(valid, frames=valid["frames"] + 1),
        dict(valid, frames=float(valid["frames"])),
        dict(valid, first={}),
        dict(valid, first=None),
    ]:
        rows[CALL] = bad
        with pytest.raises(Invalid, match="hf2_row"):
            score.summarize(cases, rows)
