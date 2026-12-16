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
    ("column", "bad"),
    [
        (0, True),
        (0, 7),
        (1, "quiet"),
        (2, "other"),
        (3, "g" * 64),
        (3, "b" * 64),
        (4, [40, True, 1, 1]),
        (4, [40, 7, 5, 0]),
        (4, [40, 37, 37, 8]),
        (4, [55, 7, 5, 3]),
        (5, "\x00"),
        (5, "nuevo"),
        (5, ["otro"]),
        (6, 0),
        (7, True),
        (7, 0.1),
        (8, -1),
    ],
)
def test_corrupt_records(ledger, column, bad):
    ledger[2]["forward"][0][column] = bad
    with pytest.raises(Invalid):
        source.analyze(*ledger)


@pytest.mark.parametrize(
    "change",
    [
        lambda r: r.pop("reverse"),
        lambda r: r["reverse"].append(r["reverse"][0]),
        lambda r: r["forward"][2].pop(),
        lambda r: r["reverse"][2].__setitem__(5, "nueva lectura"),
        lambda r: r["reverse"][2].__setitem__(4, [55, 8, 5, 3]),
        lambda r: r["reverse"].reverse(),
    ],
)
def test_drift_or_incomplete(ledger, change):
    change(ledger[2])
    with pytest.raises(Invalid):
        source.analyze(*ledger)


@pytest.mark.parametrize(
    "change",
    [
        lambda s: s.pop(),
        lambda s: s.append([]),
        lambda s: s.reverse(),
        lambda s: s[1].append(1),
        lambda s: s[0].__setitem__(0, False),
        lambda s: s[1].__setitem__(1, 1349),
        lambda s: s[2].__setitem__(2, 79),
        lambda s: s[2].__setitem__(3, 101),
        lambda s: s[3].__setitem__(4, None),
    ],
)
def test_out_of_budget_and_invalid_samples(ledger, change):
    change(ledger[3])
    with pytest.raises(Invalid):
        source.analyze(*ledger)
