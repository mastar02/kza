"""Re-signed synthetic pair replays exercise clock consistency and reporting."""

from pathlib import Path

import experiment as exp
import flow_pairs as lab
import flow_pairs_analysis as analysis
import flow_pairs_inputs as inputs
import pytest
import test_flow_pairs_analysis as fixtures

pair = fixtures.pair
setup = fixtures.setup


def test_nearest_ranks_keep_microseconds_including_the_first_deadline():
    event = dict(id="pair", frames=100)
    side = dict(
        mode="read",
        pipeline_wall_sum_ms=8000.1,
        source_clock=dict(
            period_us=80_000,
            cases=[dict(id="pair", late_us=list(range(1, 101)))],
        ),
    )
    summary = inputs.source_clock(side, {"pair": event})
    assert summary["late_us"] == dict(n=100, p50=50, p95=95, p99=99, max=100)
    assert summary["min_pipeline_wall_us"] == 8_000_100


def test_duplicate_clock_key_cannot_conceal_an_invalid_value(setup):
    args = setup(fault=paced)
    pos = args.index("--current")
    path = Path(args[pos + 1] + ".cache.json")
    raw = path.read_text()
    path.write_text(raw.replace('"period_us":', '"period_us": 40, "period_us":'))
    args[pos + 3] = exp.digest(path)
    assert lab.main(args) == 2
    assert exp.read_json(Path(args[1]) / "run.json")["error"] == "duplicate_field"


def paced(events, sides, _record):
    # All three submissions have the same deadlines, independent actual lags.
    for delay, name in enumerate(analysis.METHODS, 1):
        rows = [dict(id=e["id"], late_us=[delay] * e["frames"]) for e in events[name]]
        rows[0]["late_us"][:3] = [80_000, 160_001, 80_001]
        rows[1]["late_us"][-1] = 80_000
        sides[name]["source_clock"] = dict(period_us=80_000, cases=rows)
        sides[name]["pipeline_wall_sum_ms"] = (
            sum(len(c["late_us"]) * 80_000 + c["late_us"][-1] for c in rows) / 1000
        )


def test_common_cadence_binds_publication_deadlines_and_preserves_independent_lags(
    setup,
):
    args = setup(fault=paced)
    assert lab.main(args) == 0
    result = exp.read_json(Path(args[1]) / "run.json")
    protocol = result["protocol"]
    assert protocol["clock"] == "paced" and not result["service_latency_measured"]
    for delay, method in enumerate(analysis.METHODS, 1):
        stats = protocol[method]["source_clock"]
        count = protocol["bank"]["frames"]
        assert stats["period_us"] == 80_000
        assert stats["late_us"] == dict(
            n=count, p50=delay, p95=delay, p99=delay, max=160_001
        )
        assert stats["frames_late_ge_period"] == 4 and stats["wavs_late_ge_period"] == 2
        assert stats["min_pipeline_wall_us"] == (count + 1) * 80_000 + 4 * delay
        assert stats["pipeline_wall_sum_ms"] == stats["min_pipeline_wall_us"] / 1000
    assert result["protocol_sha256"] == analysis.fingerprint(protocol)


def test_accelerated_captures_have_no_measured_source_lag(setup):
    args = setup(writer=True)
    assert lab.main(args) == 0
    protocol = exp.read_json(Path(args[1]) / "run.json")["protocol"]
    assert protocol["clock"] == "accelerated"
    assert all(protocol[k]["source_clock"] is None for k in analysis.METHODS)


@pytest.mark.parametrize("method", analysis.METHODS)
def test_one_unpaced_policy_is_not_comparable_even_if_pins_are_fresh(setup, method):
    def edit(events, sides, record):
        paced(events, sides, record)
        sides[method].pop("source_clock")

    args = setup(fault=edit)
    assert lab.main(args) == 2
    out = Path(args[1])
    assert exp.read_json(out / "run.json")["error"] == "mixed_source_clocks"
    assert not (out / "cases.jsonl").exists()


def test_even_a_valid_h90_writer_cannot_claim_a_paced_replay(setup):
    args = setup(writer=True, fault=paced)
    assert lab.main(args) == 2
    assert not (Path(args[1]) / "cases.jsonl").exists()


@pytest.mark.parametrize(
    "fault",
    [
        lambda side, clock, rows: side.update(source_clock=None),
        lambda side, clock, rows: clock.update(period_us=80_000.0),
        lambda side, clock, rows: clock.update(period_us=79_999),
        lambda side, clock, rows: clock.update(extra=1),
        lambda side, clock, rows: rows.pop(),
        lambda side, clock, rows: rows.reverse(),
        lambda side, clock, rows: rows[0].update(id=rows[1]["id"]),
        lambda side, clock, rows: rows[0]["late_us"].pop(),
        lambda side, clock, rows: rows[0]["late_us"].__setitem__(0, True),
        lambda side, clock, rows: rows[0]["late_us"].__setitem__(0, -1),
        lambda side, clock, rows: rows[0]["late_us"].__setitem__(0, 2**64),
        # Recorded publication would precede its predecessor by one microsecond.
        lambda side, clock, rows: rows[0]["late_us"].__setitem__(2, 80_000),
        # Still covers every nominal deadline and the largest individual WAV.
        lambda side, clock, rows: side.update(
            pipeline_wall_sum_ms=side["pipeline_wall_sum_ms"] - 0.001
        ),
    ],
)
def test_invalid_source_clocks_never_produce_metrics(setup, fault):
    def edit(events, sides, record):
        paced(events, sides, record)
        side = sides["current"]
        clock = side["source_clock"]
        fault(side, clock, clock["cases"])

    args = setup(fault=edit)
    assert lab.main(args) == 2
    out = Path(args[1])
    assert "result" not in exp.read_json(out / "run.json")
    assert not (out / "cases.jsonl").exists()
