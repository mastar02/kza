"""Synthetic contract tests for activity_reading observations."""

import pytest

import activity_record as source
from experiment import Invalid


@pytest.fixture
def ledger():
    historical = {2: "texto sintético", 7: "otra frase"}
    frames = {2: 40, 7: 55}
    rows = {
        name: [
            [i, level, profile, "a" * 64, [frames[i], 7, 5, 3], historical[i], 4, 6, 10]
            for i, level, profile in source.schedule(historical, name)
        ]
        for name in source.PASSES
    }
    samples = [[i, 3555, 74, 60, 1989] for i in (0, 10, 20, 24)]
    return historical, frames, rows, samples


def test_reversed_grid_and_separate_clocks(ledger):
    indices, _, obs, _ = ledger
    assert (
        source.schedule(indices, "reverse") == source.schedule(indices, "forward")[::-1]
    )
    assert [row[:3] for row in obs["forward"][:3]] == [
        [2, "native", p] for p in ("neutral", "peak", "hp100")
    ]
    obs["reverse"][1][6:] = [1, 2, 0]
    keys, activity, texts, stats = source.analyze(*ledger)
    assert keys[2]["quiet"]["peak"] == "a" * 64
    assert activity[7]["native"]["peak"] == (55, 7, 5, 3)
    assert texts[2]["quiet"]["hp100"] == indices[2]
    assert stats["calls"] == 24
    assert stats["latency"]["forward"]["activity"]["total_ns"] == 48
    assert stats["latency"]["reverse"]["decoder"]["total_ns"] == 68
    assert stats["latency"]["reverse"]["process_ns"] == 110
    assert stats["gpu"]["peak_process_mib"] == 1989
    assert indices[2] not in repr(stats)


@pytest.mark.parametrize(
    ("column", "bad", "reason"),
    [
        (0, True, "ac5_measurement"),
        (0, 7, "ac5_order"),
        (1, "quiet", "ac5_order"),
        (2, "other", "ac5_order"),
        (3, "g" * 64, "ac5_digest"),
        (4, [True, 1, 1, 1], "ac5_measurement"),
        (4, [40, True, 1, 1], "ac5_measurement"),
        (4, [40, 1, True, 1], "ac5_measurement"),
        (4, [40, 1, 1, True], "ac5_measurement"),
        (4, [40, 7, 5.0, 3], "ac5_measurement"),
        (4, [40, 88, 1, 1], "ac5_measurement"),
        (4, [40, 41, 1, 1], "ac5_counts"),
        (4, [40, 1, 2, 1], "ac5_counts"),
        (4, [40, 7, 5, 6], "ac5_counts"),
        (4, [40, 7, 5, 0], "ac5_counts"),
        (4, [40, 37, 37, 8], "ac5_counts"),
        (4, [55, 7, 5, 3], "ac5_counts"),
        (5, "\x00", "ac5_text"),
        (5, "nuevo", "ac5_identity"),
        (5, ["otro"], "ac5_text"),
        (6, 0, "ac5_measurement"),
        (7, True, "ac5_measurement"),
        (7, 0.1, "ac5_measurement"),
        (8, -1, "ac5_measurement"),
        (8, 2**63, "ac5_measurement"),
    ],
)
def test_corrupt_records(ledger, column, bad, reason):
    # Identical corruption in both orders must fail independently of drift.
    rows = ledger[2]
    rows["forward"][0][column] = rows["reverse"][-1][column] = bad
    with pytest.raises(Invalid, match=f"^{reason}$"):
        source.analyze(*ledger)


def test_observed_true_does_not_alias_the_first_integer_index():
    indices, frames = {1: "synthetic"}, {1: 29}
    observed = {
        name: [
            [1, a, b, "f" * 64, [29, 1, 1, 1], indices[1], 1, 1, 0]
            for _, a, b in source.schedule(indices, name)
        ]
        for name in source.PASSES
    }
    samples = [[n, 1350, 78, 100, 1] for n in (0, 10, 12)]
    source.analyze(indices, frames, observed, samples)
    observed["forward"][0][0] = observed["reverse"][-1][0] = True
    with pytest.raises(Invalid, match="^ac5_measurement$"):
        source.analyze(indices, frames, observed, samples)


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        (lambda r: r.pop("reverse"), "ac5_records"),
        (lambda r: r["reverse"].append(r["reverse"][0]), "ac5_records"),
        (lambda r: r["forward"][2].pop(), "ac5_record"),
        (lambda r: r["reverse"][2].__setitem__(3, "b" * 64), "ac5_order_drift"),
        (lambda r: r["reverse"][2].__setitem__(5, "nueva lectura"), "ac5_order_drift"),
        (lambda r: r["reverse"][2].__setitem__(4, [55, 8, 5, 3]), "ac5_order_drift"),
        (lambda r: r["reverse"].reverse(), "ac5_order"),
    ],
)
def test_drift_or_incomplete(ledger, change, reason):
    change(ledger[2])
    with pytest.raises(Invalid, match=f"^{reason}$"):
        source.analyze(*ledger)


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        (lambda s: s.pop(), "ac5_samples"),
        (lambda s: s.append([]), "ac5_samples"),
        (lambda s: s.reverse(), "ac5_samples"),
        (lambda s: s[1].append(1), "ac5_samples"),
        (lambda s: s[0].__setitem__(0, False), "ac5_measurement"),
        (lambda s: s[1].__setitem__(1, 1349), "fa1_gpu_budget"),
        (lambda s: s[2].__setitem__(2, 79), "fa1_gpu_budget"),
        (lambda s: s[2].__setitem__(3, 101), "fa1_gpu_budget"),
        (lambda s: s[2].__setitem__(3, False), "fa1_telemetry"),
        (lambda s: s[3].__setitem__(4, None), "ac5_measurement"),
    ],
)
def test_out_of_budget_and_invalid_samples(ledger, change, reason):
    change(ledger[3])
    with pytest.raises(Invalid, match=f"^{reason}$"):
        source.analyze(*ledger)


@pytest.mark.parametrize("level", source.LEVELS)
@pytest.mark.parametrize("profile", source.PROFILES)
def test_only_native_neutral_is_bound_to_the_historical_reading(level, profile):
    key = (0, level, profile)
    text = "á" * 2048
    row = [*key, "e" * 64, [29, 0, 0, 0], text, 1, 2, 0]
    if (level, profile) == ("native", "neutral"):
        with pytest.raises(Invalid, match="^ac5_identity$"):
            source._view(row, key, 29, "different")
    else:
        assert source._view(row, key, 29, "different")[0][2] == text
    assert source._view(row, key, 29, text)[1] == (1, 2, 0)


@pytest.mark.parametrize("text", ["á" * 2048 + "a", "bad\ud800"], ids=["bytes", "utf8"])
def test_invalid_text_fails_with_opaque_reason(text):
    key = (0, "quiet", "hp100")
    row = [*key, "b" * 64, [29, 0, 0, 0], text, 1, 1, 0]
    with pytest.raises(Invalid, match="^ac5_text$"):
        source._view(row, key, 29, "")


def test_complete_two_pass_sample_grid_has_exactly_one_final_observation():
    calls = 2 * 5850
    samples = [[i, 2048, 70, 0, 100] for i in range(0, calls + 1, 10)]
    samples[-1] = [calls, 1350, 78, 100, 200]
    assert source.check_samples(samples, calls) == dict(
        samples=1171,
        min_free_mib=1350,
        peak_temperature_c=78,
        max_device_busy_pct=100,
        peak_process_mib=200,
    )
    samples[-1][0] -= 1
    with pytest.raises(Invalid, match="^ac5_samples$"):
        source.check_samples(samples, calls)
