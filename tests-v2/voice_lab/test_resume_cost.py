"""CR195-K. Invented signals, clocks and outputs, with no model inference."""

import json

import numpy as np
import pytest

from experiment import Invalid
from hybrid_run import encode
import resume_cost as lab
from test_ct2_reads import _pcm


def _batch(sizes=(1600, 3200, 4800, 6400)):
    pcm = _pcm(*(np.zeros(n, dtype="<f4") for n in sizes))
    rows = [
        dict(
            key=k,
            samples=x.size,
            text=f"Caso sintético {i}",
            avg_logprob=-0.25,
            compression_ratio=1.5,
            no_speech_prob=0.125,
            wall_ns=i * 10_000_000,
            cpu_ns=i * 20_000_000,
            worker_ms=i * 9,
        )
        for i, (k, x) in enumerate(pcm.items(), 1)
    ]
    tapes = {"forward": {}, "reverse": {}}
    loads = {"forward": {}, "reverse": {}}
    for i, (order, arm) in enumerate(lab.SCHEDULE, 1):
        seq = rows if order == "forward" else rows[::-1]
        tapes[order][arm] = [x.copy() for x in seq]
        loads[order][arm] = 1_000_000_000 * i
    return pcm, tapes, loads


def test_first_read_per_traversal_total_audio_and_independent_clocks():
    pcm, tapes, loads = _batch((1600, 6400))
    # The first reverse arm has a different run time and no content change.
    tapes["reverse"]["wla2"][0]["wall_ns"] = 100_000_000
    before = encode((tapes, loads))
    report = lab.report(pcm, tapes, loads)
    assert report["distinct_pcm"] == 2 and report["samples"] == 8000
    assert tuple(report["runs"]["reverse"]) == ("wla2", "wla1", "base")
    for i, (order, arm) in enumerate(lab.SCHEDULE, 1):
        run = report["runs"][order][arm]
        assert run["load_ns"] == i * 1_000_000_000
        assert run["all"]["n"] == 2 and run["all"]["samples"] == 8000
        assert run["first"]["samples"] == (1600 if order == "forward" else 6400)
        assert run["rest"]["samples"] == (6400 if order == "forward" else 1600)
        assert not report["stability"][arm]["any_changed"]
    base = report["runs"]["forward"]["base"]
    assert base["first"]["wall_ns"]["rtf_ppm"] == 100000
    assert base["rest"]["wall_ns"]["rtf_ppm"] == 50000
    # Ratio of totals, not an arithmetic mean of per-clip ratios.
    assert base["all"]["wall_ns"]["rtf_ppm"] == 60000
    assert base["all"]["cpu_ns"]["rtf_ppm"] == 120000
    assert base["all"]["worker_ms"]["rtf_ppm"] == 54000
    assert report["runs"]["reverse"]["wla2"]["first"]["wall_ns"]["total"] == 100_000_000
    assert before == encode((tapes, loads))
    # Canonical JSON may sort every mapping, including the reverse arms.
    assert report == lab.report(pcm, *json.loads(before))


@pytest.mark.parametrize(("n", "upper"), [(100, (50, 95, 99)), (101, (51, 96, 100))])
def test_nearest_rank_on_and_above_a_boundary(n, upper):
    runs = lab.report(*_batch(range(1, n + 1)))["runs"]
    for order in ("forward", "reverse"):
        panel = runs[order]["base"]["all"]
        for clock, step in (
            ("wall_ns", 10_000_000),
            ("cpu_ns", 20_000_000),
            ("worker_ms", 9),
        ):
            assert panel[clock]["total"] == n * (n + 1) // 2 * step
            assert panel[clock]["max"] == n * step
            for q, position in zip(("p50", "p95", "p99"), upper, strict=True):
                assert panel[clock][q] == position * step


def test_no_rest_is_different_from_zero_observed_cost():
    pcm, tapes, loads = _batch((32,))
    tapes["forward"]["base"][0].update(worker_ms=0, cpu_ns=0, wall_ns=1)
    run = lab.report(pcm, tapes, loads)["runs"]["forward"]["base"]
    assert run["first"] == run["all"]
    # 1 ns at 32 samples (2 ms) is exactly 0.5 ppm.
    assert run["first"]["wall_ns"]["rtf_ppm"] == 1
    assert all(x == 0 for x in run["first"]["worker_ms"].values())
    assert run["rest"]["n"] == run["rest"]["samples"] == 0
    assert run["rest"]["cpu_ns"] == dict(
        total=0, p50=None, p95=None, p99=None, max=None, rtf_ppm=None
    )


def test_changes_by_pcm_not_list_position_or_number_of_changed_fields():
    pcm, tapes, loads = _batch()
    a = tapes["forward"]["wla1"]
    b = tapes["reverse"]["wla1"]
    a[0]["text"], b[-1]["text"] = "Subí al 40%.", "subi al cuarenta por ciento"
    a[1]["text"], b[-2]["text"] = "", "otra lectura"
    b[-2]["avg_logprob"] = float(np.nextafter(np.float32(-0.25), np.float32(0)))
    b[-3].update(compression_ratio=1.0, no_speech_prob=0.5, avg_logprob=-0.5)
    report = lab.report(pcm, tapes, loads)
    assert report["stability"]["wla1"] == dict(
        n=4,
        text_changed=2,
        words_changed=1,
        scores_changed=2,
        any_changed=3,
        score_changes=dict(compression_ratio=1, no_speech_prob=1, avg_logprob=2),
    )
    assert not report["stability"]["base"]["any_changed"]
    assert not report["stability"]["wla2"]["any_changed"]
    raw = encode(report)
    assert all(k.encode() not in raw for k in pcm) and b"otra lectura" not in raw

    def aggregates(item):
        if type(item) is dict:
            for value in item.values():
                aggregates(value)
        else:
            assert type(item) is int

    aggregates(report)


@pytest.mark.parametrize("position", (1, 2))
@pytest.mark.parametrize("bad", ("order", "missing_arm", "extra_arm", "container"))
def test_both_grids_are_closed(position, bad):
    data = _batch()
    grid = data[position]
    if bad == "order":
        grid["back"] = grid.pop("reverse")
    elif bad == "missing_arm":
        del grid["forward"]["wla1"]
    elif bad == "extra_arm":
        grid["reverse"]["other"] = grid["reverse"]["base"]
    else:
        grid["reverse"] = list(grid["reverse"].values())
    with pytest.raises(Invalid, match="^cr195_cost_grid$"):
        lab.report(*data)


@pytest.mark.parametrize("duration", (False, 1.0, -1, 0, 2**63))
def test_load_duration_is_a_positive_ns_count(duration):
    pcm, tapes, loads = _batch()
    loads["reverse"]["base"] = duration
    with pytest.raises(Invalid, match="^cr195_cost_load$"):
        lab.report(pcm, tapes, loads)


@pytest.mark.parametrize(
    ("bad", "reason"),
    [
        ("missing", "wt102_count"),
        ("reorder", "wt102_row"),
        ("duplicate", "wt102_row"),
        ("extra", "wt102_row"),
        ("mutable", "wt102_pcm"),
        ("clock", "wt102_clock"),
        ("numeric", "wt102_wire"),
        ("nonfinite", "fa1_float"),
    ],
)
def test_checks_every_row_even_on_the_last_traversal(bad, reason):
    pcm, tapes, loads = _batch()
    rows = tapes["reverse"]["base"]
    if bad == "missing":
        rows.pop()
    elif bad == "reorder":
        rows.reverse()
    elif bad == "duplicate":
        rows[-1] = rows[0]
    elif bad == "extra":
        rows[-1]["eos"] = True
    elif bad == "mutable":
        pcm[rows[-1]["key"]].setflags(write=True)
    elif bad == "clock":
        rows[-1]["wall_ns"] = 8_998_999
    elif bad == "numeric":
        rows[-1]["avg_logprob"] = -0.1
    elif bad == "nonfinite":
        rows[-1]["no_speech_prob"] = float("nan")
    with pytest.raises(Invalid, match=f"^{reason}$"):
        lab.report(pcm, tapes, loads)
