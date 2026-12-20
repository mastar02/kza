"""FT58-C. Deterministic synthetic traces and a label-only FJ1 grid."""

from random import Random

import pytest

from experiment import Invalid
import function_journey as fj
from hybrid_run import encode
import measure
from test_boundary_trace import _manifest
from test_transfer_timing import F, first, fixture, parts
import transfer_timing as timing
import transfer_window as window


def inspect(seq, preset):
    return window._window(parts(seq, preset), first(seq, preset), seq)


def test_f32_edges_count_each_frame_once_and_keep_p12_diagnostic():
    below = fixture(
        primary={3: 0.3999999761581421},
        bank={5: 0.5499999523162842},
        probe={5: 0.8999999165534973},
    )
    assert inspect(below, "pause") == window._Window(3, 28, frozenset(), False)
    seq = fixture(
        primary={2: 1.0, 3: timing.PRIMARY_MIN, 5: timing.PRIMARY_MIN},
        bank={3: timing.BANK_MIN, 14: timing.BANK_MIN},
        probe={7: timing.PROBE_MIN},
    )
    # Primary and bank coincide at 3. Only P12 survives in the short window.
    assert inspect(seq, "pause") == window._Window(3, 28, {3, 5, 14}, False)
    assert inspect(seq, "short") == window._Window(6, 14, set(), True)
    assert first(seq).pulse_at() == 12
    assert window._edge(3, None) == "no_interval"
    with pytest.raises(Invalid):
        window._edge(6, inspect(seq, "short"))


def test_never_use_the_horizon_endpoint_a_later_interval_or_an_absent_opening():
    seq = fixture((9, 11, 20, 26), bank={28: 1.0, 29: 1.0}, probe={29: 1.0})
    assert inspect(seq, "pause").hits == {28}
    later = fixture((9, 11, 26, 27), primary={26: 1.0}, probe={26: 1.0})
    assert len(parts(later)) == 2
    assert inspect(later, "pause") == window._Window(3, 16, set(), False)
    assert inspect(fixture((7,), primary={7: 1.0}), "short") is None


def test_same_trigger_and_nested_first_windows_under_both_frozen_policies():
    # Longer lead and later endpoint cannot remove a short pulse here.
    # The cap may shorten the PCM, but always lies past the 20-frame horizon.
    random = Random(58)
    for _ in range(300):
        size = random.randrange(1, 170)
        seq = fixture(
            [i for i in range(size) if random.randrange(5) == 0],
            size,
            primary={i: 1.0 for i in range(size) if random.randrange(7) == 0},
            bank={i: 1.0 for i in range(size) if random.randrange(6) == 0},
        )
        short, pause = (inspect(seq, k) for k in ("short", "pause"))
        if short is None:
            assert pause is None
        else:
            assert pause.start <= short.start < short.until <= pause.until
            assert short.hits <= pause.hits
            assert first(seq, "short").open_at == first(seq, "pause").open_at


def test_waited_through_render_vs_early_closure_and_uncertain_cap():
    closed = fixture((9, 11), primary={10: timing.PRIMARY_MIN})
    assert first(closed, "short").closed_at == 18
    assert parts(closed, "short")[0]["end"] == 14 * F
    capped = fixture(range(9, 100), 128, primary={10: 1.0})
    seqs = [closed] * 4 + [capped]
    ends = [14 * F, 14 * F + 1, 18 * F, 18 * F + 1, 90 * F]
    cases = [dict(onset=6 * F, end=n) for n in ends]
    result = window._conditions(
        cases,
        [parts(s, "short") for s in seqs],
        [first(s, "short") for s in seqs],
        [inspect(s, "short") for s in seqs],
    )
    assert result["end_missing"] == {1, 2, 3, 4}
    assert result["discarded_after_wait"] == {1, 2}
    assert result["premature"] == {3}
    assert result["pulse_complete_closed"] == {0}
    assert result["end_missing_unclosed"] == result["pulse_unclosed"] == {4}


@pytest.fixture
def grid(monkeypatch):
    rows = [row for split in fj.SPLITS for row in _manifest(split)]
    cases, proof = fj._matrix(rows)
    monkeypatch.setattr(timing.transcripts.journey, "MATRIX", proof["matrix_sha256"])
    patterns = {
        ("holdout", 24): dict(primary={3: 1.0, 4: 1.0}),
        ("guard", 15): dict(bank={14: 1.0, 27: 1.0}),
        ("guard", 16): dict(primary={3: 1.0}, bank={14: 1.0}),
        ("guard", 18): dict(primary={3: 1.0, 6: 1.0, 9: 1.0}, bank={6: 1.0}),
        ("guard", 19): dict(probe={9: timing.PROBE_MIN}),
    }
    frames = {}
    for key, c in cases.items():
        size = c["samples"] // F
        pattern = patterns.get(window._position(c))
        if pattern:
            seq = fixture((9, 11, 23, 24), size, **pattern)
        elif key == "tune-0-000-0":
            # Same pulse. Only the longer view contains the complete render.
            seq = fixture((34, 36, 43, 47, 52), size, primary={34: 1.0})
        elif c["cohort"] == "reference" and c["goal"] == "f02":
            # The short policy closes. Pause reaches the 80-frame cap first.
            seq = fixture((9, 11, *range(23, 92)), size, primary={9: 1.0})
        else:
            seq = fixture((), size, primary={10: 1.0})
        frames[key] = seq
    views = {k: [parts(seq, k) for seq in frames.values()] for k in timing.PRESETS}
    return cases, views, frames


def test_risk_subset_is_exactly_the_controls_with_a_complete_action_prefix(grid):
    cases, _, _ = grid
    formulas = {tuple(measure.words(c["text"])) for c in cases.values() if c["action"]}
    exposed = set()
    for key, c in cases.items():
        script = tuple(measure.words(c["text"]))
        if not c["request"] and any(
            script[:n] in formulas for n in range(1, len(script))
        ):
            exposed.add(key)
    assert len(exposed) == 68
    assert exposed == {k for k, c in cases.items() if window.risk_prefix(c)}


def test_aligned_population_and_support_count_scripts_without_replicating_profiles(
    grid,
):
    cases, views, frames = grid
    result = window.compare(*grid)
    baseline = timing.report(*grid)
    assert result["timing"] == baseline["timing"]
    assert result["columns"] == baseline["columns"]
    overall = result["all"]
    assert (overall["n"], overall["positions"], overall["scripts"]) == (1204, 141, 140)
    assert (overall["voices"], overall["voice_positions"]) == (8, 388)
    assert result["control"]["n"] == 982
    assert result["addressed_control"]["n"] == 380
    assert result["unaddressed_control"]["n"] == 602
    assert result["negative_control"]["n"] == 146
    assert result["by_cohort"]["variant"]["n"] == 142
    assert result["by_goal"]["f02"]["n"] == 28
    assert result["by_split"]["holdout"]["n"] == 280
    assert result["by_control"]["withdrawal"]["n"] == 32

    for name in timing.PRESETS:
        for key in (
            "first",
            "closed",
            "pulse",
            "pulse_closed",
            "probe_only",
            "pulse_complete_closed",
        ):
            assert overall[name][key] == baseline["views"][name]["all"][key]
    risk = result["risk_prefix"]
    assert (risk["n"], risk["positions"], risk["voice_positions"]) == (68, 6, 17)
    assert risk["pause"]["probe_only"] == 12
    assert risk["shared"] == risk["shared_different_first"] == 12
    assert risk["shared_frames"] == 24 and risk["disjoint"] == 0
    # H24 adds 16 early frames, G16 and G18 add 12 each. G18 also
    # shares two later ticks, so it cannot count as a recovered wave.
    assert risk["pause_extra_frames"] == dict(start=40, end=36, no_interval=0)
    assert not any(risk["short_extra_frames"].values())
    assert {key: cell["n"] for key, cell in risk["pause_only"].items()} == dict(
        start=8, end=12, both=12, no_interval=0
    )
    assert risk["changes"]["pulse"]["gained"] == dict(
        n=32, positions=3, scripts=3, voices=5, voice_positions=8
    )
    gain = result["by_goal"]["f01"]
    assert gain["shared"] == gain["short"]["late_start"] == 1
    assert gain["changes"]["pulse_complete_closed"]["gained"]["n"] == 1
    literal = result["off_literal"]["changes"]
    assert literal["pulse"]["both"] == 6
    assert literal["pulse_closed"]["lost"] == dict(
        n=6, positions=1, scripts=1, voices=3, voice_positions=3
    )
    raw = encode(result)
    assert all(s not in raw for s in (b"Nexa", b"es_AR", b"tune-", b"guard-"))
    assert raw == encode(window.compare(cases, views, frames))


def test_disjoint_pulses_need_a_counterfactual_pair_of_nonnested_windows(
    grid, monkeypatch
):
    # Exercise the bookkeeping separately from the frozen nested-policy test.
    cases, _, frames = grid
    monkeypatch.setattr(timing, "PRESETS", {"short": (6, 6, 2), "pause": (3, 14, 4)})
    views = {k: [parts(seq, k) for seq in frames.values()] for k in timing.PRESETS}
    risk = window.compare(cases, views, frames)["risk_prefix"]
    # G16 has two hits, one in each exclusive margin. G18 still shares frames.
    assert risk["disjoint"] == risk["shared"] == 12
    assert risk["changes"]["pulse"]["both"] == 24
    assert risk["short_only"]["start"]["n"] == 8
    assert risk["pause_only"]["end"]["n"] == 12


def test_different_nonfirst_pulse_is_bound_even_if_first_timing_is_unchanged(grid):
    cases, views, frames = grid
    old = window.compare(*grid)
    key = "guard-0-018-0"
    seq = list(frames[key])
    seq[9] = seq[9]._replace(primary=0.0)
    frames[key] = tuple(seq)
    new = window.compare(cases, views, frames)
    assert old["timing"] == new["timing"] and old["frames"] != new["frames"]
    assert old["all"]["shared_frames"] == 1 + new["all"]["shared_frames"]


def test_channel_and_geometry_must_match_before_pairing(grid):
    cases, views, frames = grid
    with pytest.raises(Invalid):
        window.compare(cases, views, dict(reversed(list(frames.items()))))
    key = next(iter(frames))
    seq = frames[key]
    frames[key] = (*seq[:-1], seq[-1]._replace(primary=float("nan")))
    with pytest.raises(Invalid):
        window.compare(*grid)
    frames[key] = seq
    views["short"][list(cases).index("guard-0-018-0")][1]["closed"] = False
    with pytest.raises(Invalid):
        window.compare(*grid)
