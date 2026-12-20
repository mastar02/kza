"""FT58-T. No audio, models or production inputs."""

import pytest

from experiment import Invalid
from hybrid_run import encode
import transfer_timing as timing

F = timing.F
A = timing.Frame
ZERO = A(0.0, 0.0, 0.0, 0.0)
VOICE = ZERO._replace(vad=0.5)


def fixture(hits=(9, 11, 23), size=48, **fields):
    seq = [ZERO] * size
    for i in hits:
        seq[i] = VOICE
    for name, values in fields.items():
        for i, level in values.items():
            seq[i] = seq[i]._replace(**{name: level})
    return tuple(seq)


def parts(seq, name="pause"):
    lead, quiet, keep = timing.PRESETS[name]
    return [
        dict(start=x, end=y, closed=z, key="a" * 64)
        for x, y, z in timing.voice.intervals(
            (f.vad for f in seq), lead=lead, quiet_frames=quiet, keep=keep
        )
    ]


def first(seq, name="pause"):
    return timing._timeline(seq, len(seq) * F, parts(seq, name), name)


def test_crossing_before_open_needs_both_vad_hits_and_excludes_older_noise():
    mp = timing.PRIMARY_MIN
    seq = fixture(primary={2: 1.0, 3: mp}, bank={6: timing.BANK_MIN})
    e = first(seq)
    assert e == timing.Evidence(9, 12, 28, 3, 6, None, 38)
    assert e.pulse_at() == 12
    # Short lead removes the primary and closes before the last vowel.
    assert first(seq, "short") == timing.Evidence(9, 12, 14, None, 6, None, 18)
    assert first(fixture((2, 9), primary={2: 1.0})) is None


def test_diagnostic_probe_alone_never_counts_and_threshold_is_inclusive():
    seq = fixture(
        primary={5: 0.3999999761581421},
        bank={9: 0.5499999523162842},
        probe={11: timing.PROBE_MIN},
    )
    e = first(seq)
    assert (e.primary, e.bank, e.probe, e.pulse_at()) == (None, None, 11, None)
    assert first(fixture(bank={16: timing.BANK_MIN})).pulse_at() == 17


def test_exclusive_horizon_never_takes_tail_or_later_peak():
    hits = (9, 11, 20, 26)
    assert first(fixture(hits, primary={28: 1.0})).pulse_at() == 29
    late = first(fixture(hits, primary={29: 1.0}))
    assert (late.until, late.primary, late.pulse_at()) == (29, 29, None)
    assert first(fixture(hits, primary={31: 1.0})).primary is None
    two = fixture((9, 11, 26, 27), primary={26: 1.0})
    assert len(parts(two)) == 2 and first(two).primary is None


def test_uncertain_close_and_frame_cap_are_not_eof_silence():
    assert first(fixture((9, 11), 25)).closed_at is None
    assert first(fixture((9, 11), 26)).closed_at == 26
    assert first(fixture(range(4, 85), 96)).closed_at is None
    assert first(fixture((9, 11), 25, primary={12: 1.0})).pulse_at() == 13


@pytest.mark.parametrize(
    "change", [{"start": 0}, {"end": 1}, {"closed": 1}, {"key": "bad"}, {"other": 0}]
)
def test_mismatched_geometry_rejected_even_on_second_interval(change):
    seq = fixture((9, 11, 26, 27))
    column = parts(seq)
    column[-1].update(change)
    with pytest.raises(Invalid):
        timing._timeline(seq, len(seq) * F, column, "pause")


@pytest.mark.parametrize("bad", [0, False, 1.5, -1.0, float("inf"), float("nan")])
def test_bad_measurement_even_in_an_unused_frame(bad):
    seq = fixture()
    with pytest.raises(Invalid):
        timing._timeline(
            (*seq[:-1], ZERO._replace(bank=bad)), len(seq) * F, parts(seq), "pause"
        )


def test_disjoint_risks_and_nearest_rank_do_not_override_the_label(monkeypatch):
    waves = {
        "x": fixture(primary={11: 1.0}, bank={11: 1.0}),
        "y": fixture(probe={12: 1.0}),
        "z": fixture((9, 11, 20, 26), bank={29: 1.0}),
        "w": fixture(()),
    }
    cases = {
        k: dict(
            id=k,
            samples=len(seq) * F,
            goal="f02" if k == "x" else None,
            control=None if k == "x" else "mention",
            cohort="reference" if k == "x" else "control",
            request=k == "x",
            split="tune",
            text=("Nexa, prueba" if k in ("x", "y") else "otra prueba"),
            onset=9 * F,
            end=24 * F,
        )
        for k, seq in waves.items()
    }
    views = {n: [parts(seq, n) for seq in waves.values()] for n in timing.PRESETS}
    monkeypatch.setattr(
        timing.transcripts, "_cases", lambda cases: list(cases.values())
    )
    report = timing.report(cases, views, waves)
    assert b"prueba" not in encode(report)
    s = report["views"]["pause"]
    a = s["all"]
    assert (a["n"], a["first"], a["pulse"], a["pulse_complete_closed"]) == (4, 3, 1, 1)
    assert (a["early_both"], a["bank_extra"], a["late_only"], a["probe_only"]) == (
        1,
        0,
        1,
        1,
    )
    assert s["addressed_control"]["probe_only"] == 1
    assert s["unaddressed_control"]["n"] == 2
    assert s["off_literal"]["pulse_after_onset_ms"]["p95"] == 240
    assert s["off_literal"]["pulse_close_after_end_ms"]["p50"] == 1120
    assert (
        report["views"]["short"]["off_literal"]["close_after_end_ms"]["negative"] == 1
    )
    assert timing._ms([-16, 0, 16, 32]) == dict(n=4, negative=1, p50=0, p95=2, p99=2)
    assert timing._ms([])["p50"] is None
    with pytest.raises(Invalid):
        timing.align(cases, views, dict(reversed(list(waves.items()))))
    with monkeypatch.context() as change:
        change.setattr(
            timing.transcripts, "_cases", lambda cases: list(reversed(cases.values()))
        )
        with pytest.raises(Invalid):
            timing.report(cases, views, waves)
    views["pause"].pop()
    with pytest.raises(Invalid):
        timing.align(cases, views, waves)
