"""WT102-T. Synthetic reader clocks and inert transcripts only."""

from copy import deepcopy

import numpy as np
import pytest

import ct2_cost as lab
from experiment import Invalid
from hybrid_run import encode, sha

ARMS = ("base", "wla1", "wla2")
ORDERS = ("forward", "reverse")


def _fixtures(lengths):
    pcm, rows = {}, []
    for i, samples in enumerate(lengths, 1):
        x = np.full(samples, i / 8192, dtype="<f4")
        x.setflags(write=False)
        key = sha(x)
        pcm[key] = x
        rows.append(
            dict(
                key=key,
                samples=samples,
                text=f"Centinela {i}",
                compression_ratio=1.0,
                avg_logprob=-i / 8192,
                no_speech_prob=0.0,
                worker_ms=i,
                wall_ns=i * 1_000_000 + 17,
                cpu_ns=i * 2_000_000,
            )
        )
    tapes = {
        order: {
            arm: deepcopy(rows if order == "forward" else rows[::-1]) for arm in ARMS
        }
        for order in ORDERS
    }
    return pcm, tapes


def test_six_costs_pay_once_per_unique_signal_even_when_empty(capsys):
    pcm, tapes = _fixtures([16_000, 48_000])
    for order in ORDERS:
        for arm in ARMS:
            for row in tapes[order][arm]:
                if row["samples"] == 16_000:
                    row.update(
                        text="",
                        compression_ratio=0.0,
                        avg_logprob=0.0,
                        no_speech_prob=1.0,
                    )
    tapes["reverse"]["wla2"][0].update(
        worker_ms=300, wall_ns=500_000_000, cpu_ns=1_000_000_000
    )
    tapes["reverse"]["wla2"][1].update(worker_ms=0, wall_ns=100_000_000, cpu_ns=0)
    before = deepcopy(tapes)
    result = lab.report(pcm, tapes)
    assert tapes == before and all(not x.flags.writeable for x in pcm.values())
    assert (result["n"], result["samples"], result["hz"]) == (2, 64_000, 16_000)
    for order in ORDERS:
        assert result[order].keys() == set(ARMS)
        for arm in ARMS:
            c = result[order][arm]
            assert c["n"] == 2 and c["samples"] == 64_000
            if (order, arm) == ("reverse", "wla2"):
                assert c["worker_ms"] == dict(
                    n=2, p50=0, p95=300, p99=300, max=300, total=300, rtf=0.075
                )
                # The ratio of sums is different from the mean of per-call ratios.
                assert c["wall_ns"]["rtf"] == 0.15
                assert c["cpu_ns"]["rtf"] == 0.25
            else:
                assert c["worker_ms"]["total"] == 3
                assert c["wall_ns"]["total"] == 3_000_034
                assert c["cpu_ns"]["total"] == 6_000_000
            assert result["by_order_change"][arm]["changed"] == 0
            assert result["by_order_change"][arm]["unchanged"] == 2
    assert result["synthetic_only"] and not result["eos_observed"]
    assert not result["production_authorized_by_report"]
    raw = encode(result)
    assert b"Centinela" not in raw and all(k.encode() not in raw for k in pcm)
    assert capsys.readouterr() == ("", "")


def test_nearest_rank_resists_reordering_and_large_integer_clocks():
    pcm, tapes = _fixtures([1] * 101)
    limit = (1 << 63) - 1
    for index in (-1, -2):
        tapes["reverse"]["wla1"][index]["cpu_ns"] = limit
    result = lab.report(pcm, tapes)
    for order in ORDERS:
        row = result[order]["base"]
        for key, unit, offset in (
            ("worker_ms", 1, 0),
            ("wall_ns", 1_000_000, 17),
            ("cpu_ns", 2_000_000, 0),
        ):
            clock = row[key]
            assert [clock[k] for k in ("p50", "p95", "p99", "max")] == [
                rank * unit + offset for rank in (51, 96, 100, 101)
            ]
            assert clock["total"] == 5151 * unit + 101 * offset
    big = result["reverse"]["wla1"]["cpu_ns"]
    assert big["p99"] == big["max"] == limit
    assert big["total"] == 2 * limit + (5151 - 3) * 2_000_000


def test_disjoint_duration_edges_and_empty_bins():
    lengths = (1, 16_000, 16_001, 32_000, 32_001, 64_000, 64_001, 112_000)
    pcm, tapes = _fixtures(lengths)
    result = lab.report(pcm, tapes)["reverse"]["base"]
    bands = result["by_duration"]
    for i, name in enumerate(("le_1s", "gt_1s_le_2s", "gt_2s_le_4s", "gt_4s_le_7s")):
        part = bands[name]
        assert part["n"] == 2
        assert part["samples"] == sum(lengths[2 * i : 2 * i + 2])
        assert part["worker_ms"]["total"] == 4 * i + 3
        assert part["worker_ms"]["rtf"] == (4 * i + 3) * 16 / part["samples"]
    for clock in ("worker_ms", "wall_ns", "cpu_ns"):
        assert sum(b[clock]["total"] for b in bands.values()) == result[clock]["total"]
    single = lab.report(*_fixtures([16_000]))["forward"]["base"]["by_duration"]
    blank = single["gt_1s_le_2s"]
    assert blank["samples"] == blank["n"] == 0
    assert blank["wall_ns"] == dict(
        n=0, p50=None, p95=None, p99=None, max=None, total=0, rtf=None
    )


def test_exact_text_and_wire_bits_join_by_key_without_pooling_arms():
    pcm, tapes = _fixtures([777] * 5)
    rows = tapes["reverse"]["wla1"]
    rows[-1]["text"] = "centinela 1"  # Same normalized words.
    rows[-2]["no_speech_prob"] = -0.0
    rows[-3].update(text="", compression_ratio=2.0, avg_logprob=-1.0)
    rows[-4]["avg_logprob"] = float(
        np.nextafter(np.float32(rows[-4]["avg_logprob"]), np.float32(0))
    )
    # Changing only a timer on the fifth input must not count as drift.
    rows[-5]["cpu_ns"] = 0
    changes = lab.report(pcm, tapes)["by_order_change"]
    assert changes["wla1"] == dict(
        n=5,
        changed=4,
        unchanged=1,
        text=2,
        scores=3,
        both=1,
        text_only=1,
        scores_only=2,
        by_score=dict(compression_ratio=1, avg_logprob=2, no_speech_prob=1),
    )
    assert changes["base"]["changed"] == changes["wla2"]["changed"] == 0


@pytest.mark.parametrize("order", ORDERS)
@pytest.mark.parametrize("arm", ARMS)
@pytest.mark.parametrize(
    ("fault", "reason"),
    [
        ("omit", "count"),
        ("duplicate", "row"),
        ("order", "row"),
        ("forged", "row"),
        ("clock", "clock"),
        ("wire", "wire"),
    ],
)
def test_any_single_invalid_traversal_blocks_the_report(order, arm, fault, reason):
    pcm, tapes = _fixtures([10, 10, 10])
    rows = tapes[order][arm]
    if fault == "omit":
        rows.pop()
    elif fault == "duplicate":
        rows[2] = rows[0]
    elif fault == "order":
        rows.reverse()
    elif fault == "forged":
        rows[0]["samples"] = 9
    elif fault == "clock":
        rows[2]["wall_ns"] = 1
    elif fault == "wire":
        rows[0]["avg_logprob"] = -0.1
    with pytest.raises(Invalid, match=f"^wt102_{reason}$"):
        lab.report(pcm, tapes)


@pytest.mark.parametrize(
    ("fault", "reason"),
    [
        ("order", "wt102t_orders"),
        ("extra", "wt102t_orders"),
        ("arm", "wt102t_arms"),
        ("alias", "wt102t_arms"),
        ("empty", "wt102_inventory"),
        ("mutable", "wt102_pcm"),
        ("swapped", "wt102_pcm"),
    ],
)
def test_closed_domains_and_pcm_mutations(fault, reason):
    pcm, tapes = _fixtures([10, 20])
    if fault == "order":
        del tapes["forward"]
    elif fault == "extra":
        tapes["repeat"] = tapes["reverse"]
    elif fault == "arm":
        del tapes["reverse"]["base"]
    elif fault == "alias":
        tapes["forward"]["custom"] = tapes["forward"].pop("wla1")
    elif fault == "empty":
        pcm.clear()
    elif fault == "mutable":
        next(iter(pcm.values())).setflags(write=True)
    elif fault == "swapped":
        a, b = pcm
        pcm[a], pcm[b] = pcm[b], pcm[a]
    with pytest.raises(Invalid, match=f"^{reason}$"):
        lab.report(pcm, tapes)
