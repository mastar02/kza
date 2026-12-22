"""CP289. Complete synthetic payloads. No model, clock or source bank."""

from copy import deepcopy
import json

import numpy as np
import pytest

from experiment import Invalid
from hybrid_run import encode, sha
import silent_cost as lab
from test_ct2_outcome import _row

WIDTHS = (3000, 500, 800, 1500)
ORDERS = ("forward", "reverse")
SIZES = (5120, *range(6400, 32000, 1280), 64000)
SCORES = dict(avg_logprob=-0.5, compression_ratio=1.5, no_speech_prob=0.875)


def _batch(sizes=SIZES):
    pcm = {}
    for n in sizes:
        x = np.zeros(n, dtype="<f4")
        x.flags.writeable = False
        pcm[sha(x)] = x
    payloads = {}
    for width in WIDTHS:
        for order in ORDERS:
            rows = []
            for i, key in enumerate(pcm, 1):
                row = _row(key, pcm, f"Canario sintético {i}")
                row.update(
                    wall_ns=i * 10_000_000, cpu_ns=i * 20_000_000, worker_ms=i * 9
                )
                rows.append(row)
            if order == "reverse":
                rows.reverse()
            payloads[width, order] = dict(
                load_ns=3_000_000_000, rows=rows, rss_kib=9000 + width
            )
    return pcm, payloads


def test_metrics_use_every_row_once_and_keep_the_first_read_separate():
    pcm, payloads = _batch()
    before = deepcopy(payloads)
    result = lab.report(pcm, payloads)
    assert result["distinct_pcm"] == 22
    assert result["synthetic_only"] is True
    for flag in (
        "production_authorized_by_report",
        "functional_success_measured",
        "physical_actions_measured",
        "independent_validation",
        "queue_cost_measured",
    ):
        assert result[flag] is False
    assert lab.WIDTHS == WIDTHS and lab.ORDERS == ORDERS
    assert tuple(result["widths"]) == tuple(map(str, WIDTHS))
    for key, panel in result["widths"].items():
        assert panel["texts_preserved"] and panel["stability"]["n"] == 22
        assert not panel["stability"]["any_changed"]
        assert (
            not panel["transparent_veto"]
            and not panel["cost_veto"]
            and not panel["veto"]
        )
        assert panel["vs_full_distinct_changed"] == 0
        for order, first, p50, p95, p99 in (
            ("forward", 1, 12, 21, 22),
            ("reverse", 22, 11, 20, 21),
        ):
            run = panel["runs"][order]
            assert run["rss_kib"] == 9000 + int(key)
            assert run["load_ns"] == 3_000_000_000
            assert run["cold_ns"] == run["load_ns"] + first * 10_000_000
            assert [run[k]["n"] for k in ("all", "first", "rest")] == [22, 1, 21]
            assert run["first"]["samples"] == SIZES[first - 1]
            assert run["all"]["samples"] == sum(SIZES)
            for clock, scale in (
                ("wall_ns", 10_000_000),
                ("cpu_ns", 20_000_000),
                ("worker_ms", 9),
            ):
                assert run["all"][clock]["total"] == sum(range(1, 23)) * scale
                assert run["first"][clock]["total"] == first * scale
                assert [
                    run["rest"][clock][q] for q in ("p50", "p95", "p99", "max")
                ] == [n * scale for n in (p50, p95, p99, p99)]

    def aggregates(value):
        if type(value) is dict:
            for child in value.values():
                aggregates(child)
        else:
            assert type(value) in (int, bool)

    aggregates(result)
    raw = encode(result)
    assert b"Canario" not in raw and all(k.encode() not in raw for k in pcm)
    assert result == json.loads(raw)
    assert payloads == before
    assert encode(lab.report(pcm, dict(reversed(payloads.items())))) == raw


@pytest.mark.parametrize("field", SCORES)
def test_same_score_change_twice_vetoes_transparency_only(field):
    pcm, payloads = _batch()
    for order, i in (("forward", 0), ("reverse", -1)):
        payloads[500, order]["rows"][i][field] = SCORES[field]
    panel = lab.report(pcm, payloads)["widths"]["500"]
    assert panel["texts_preserved"] and not panel["stability"]["any_changed"]
    assert panel["transparent_veto"] and panel["veto"] and not panel["cost_veto"]
    assert panel["vs_full_distinct_changed"] == 1
    for comparison in panel["vs_full"].values():
        assert comparison["scores_changed"] == comparison["any_changed"] == 1
        assert comparison["score_changes"] == {k: int(k == field) for k in SCORES}
        assert comparison["text_changed"] == comparison["abstention_changed"] == 0


def test_abstention_counts_are_directional():
    pcm, payloads = _batch()
    for row in payloads[500, "reverse"]["rows"][:2]:
        row["text"] = ""
    cell = lab.report(pcm, payloads)["widths"]["500"]
    for pair in (cell["stability"], cell["vs_full"]["reverse"]):
        assert pair["to_abstention"] == 2 and pair["from_abstention"] == 0
    assert cell["vs_full"]["forward"]["abstention_changed"] == 0


def test_exact_text_is_not_word_equality_and_empty_swaps_do_not_cancel():
    pcm, payloads = _batch()
    for width in (3000, 500):
        for order, i, j, k in (("forward", 0, 1, 2), ("reverse", -1, -2, -3)):
            rows = payloads[width, order]["rows"]
            rows[i]["text"] = "" if width == 3000 else "Texto"
            rows[j]["text"] = "Texto" if width == 3000 else "  "
            if width == 500:
                rows[k]["text"] += "!"
    result = lab.report(pcm, payloads)["widths"]
    panel = result["500"]
    assert panel["vs_full_distinct_changed"] == 3 and not panel["texts_preserved"]
    assert panel["transparent_veto"] and not panel["cost_veto"]
    for order, diff in panel["vs_full"].items():
        assert (
            result["3000"]["runs"][order]["abstentions"]
            == panel["runs"][order]["abstentions"]
            == 1
        )
        assert diff["text_changed"] == 3 and diff["words_changed"] == 2
        assert diff["abstention_changed"] == 2
        assert diff["to_abstention"] == diff["from_abstention"] == 1


def test_distinct_union_and_within_width_drift_are_separate():
    pcm, payloads = _batch()
    f = payloads[800, "forward"]["rows"]
    r = payloads[800, "reverse"]["rows"]
    f[0].update(text="Otro canario", **SCORES)
    r[-1].update(text="Otro canario", **SCORES)
    f[1]["text"] = ""
    r[0]["text"] = " "
    result = lab.report(pcm, payloads)
    panel = result["widths"]["800"]
    assert all(d["any_changed"] == 2 for d in panel["vs_full"].values())
    assert panel["vs_full_distinct_changed"] == 3
    assert panel["stability"]["text_changed"] == panel["stability"]["any_changed"] == 2
    assert panel["stability"]["scores_changed"] == 0
    assert (
        panel["stability"]["to_abstention"]
        == panel["stability"]["from_abstention"]
        == 1
    )
    assert panel["cost_veto"] and panel["transparent_veto"] and panel["veto"]
    assert not result["widths"]["1500"]["veto"]
    assert b"Canario" not in encode(result)


@pytest.mark.parametrize("text", [False, True])
def test_reference_drift_blocks_even_exact_matches_per_order(text):
    pcm, payloads = _batch()
    for w in (3000, 1500):
        row = payloads[w, "reverse"]["rows"][-1]
        if text:
            row["text"] += "."
        else:
            row.update(**SCORES)
    results = lab.report(pcm, payloads)["widths"]
    assert all(p["transparent_veto"] and p["veto"] for p in results.values())
    for w, panel in results.items():
        drifting = w in ("3000", "1500")
        assert panel["texts_preserved"] is (not text)
        assert panel["cost_veto"] is drifting
        assert panel["vs_full_distinct_changed"] == int(not drifting)
        assert panel["stability"]["any_changed"] == int(drifting)
        assert panel["stability"]["scores_changed"] == int(drifting and not text)


def test_a_slow_reference_is_not_a_cost_measurement_for_shorter_widths():
    pcm, payloads = _batch()
    for row in payloads[3000, "reverse"]["rows"]:
        row["wall_ns"] = 3_000_000_000
    panels = lab.report(pcm, payloads)["widths"]
    assert panels["3000"]["cost_veto"] and not panels["3000"]["transparent_veto"]
    assert not any(panels[str(width)]["veto"] for width in WIDTHS[1:])


@pytest.mark.parametrize("order", ORDERS)
@pytest.mark.parametrize(
    "p95,maximum,first,p95_veto,max_veto",
    [
        (1_499_999_999, 1_900_000_000, 1_900_000_000, False, False),
        (1_500_000_000, 1_500_000_000, 1_700_000_000, True, False),
        (1_000_000_000, 1_900_000_001, 1_000_000_000, False, True),
        (1_000_000_000, 1_000_000_000, 1_900_000_001, False, True),
        (1_500_000_000, 1_900_000_001, 1_000_000_000, True, True),
    ],
)
def test_only_warm_p95_but_all_22_for_maximum(
    order, p95, maximum, first, p95_veto, max_veto
):
    pcm, payloads = _batch()
    rows = payloads[1500, order]["rows"]
    rows[0].update(wall_ns=first, cpu_ns=8_000_000_000)
    rows[1]["wall_ns"], rows[2]["wall_ns"] = p95, maximum
    panel = lab.report(pcm, payloads)["widths"]["1500"]
    run = panel["runs"][order]
    assert run["rest"]["wall_ns"]["p95"] == p95
    assert run["all"]["wall_ns"]["max"] == max(first, maximum)
    assert run["cold_ns"] > 1_900_000_000
    assert run["p95_veto"] is p95_veto and run["max_veto"] is max_veto
    assert not panel["transparent_veto"]
    assert panel["cost_veto"] is panel["veto"] is (p95_veto or max_veto)


@pytest.mark.parametrize(
    "key",
    [
        None,
        (800,),
        (800, "reversed"),
        (800.0, "reverse"),
        (np.int64(800), "reverse"),
        ("800", "reverse"),
        800,
    ],
)
def test_missing_or_mistyped_column(key):
    pcm, payloads = _batch()
    payload = payloads.pop((800, "reverse"))
    if key is not None:
        payloads[key] = payload
    with pytest.raises(Invalid, match="^cp289_columns$"):
        lab.report(pcm, payloads)


def test_no_extra_width_and_no_model_fields():
    pcm, payloads = _batch()
    payloads[600, "forward"] = payloads[500, "forward"]
    with pytest.raises(Invalid, match="^cp289_columns$"):
        lab.report(pcm, payloads)
    payloads.pop((600, "forward"))
    payloads[3000, "forward"]["model"] = "Canario"
    with pytest.raises(Invalid, match="^cr195_clock$"):
        lab.report(pcm, payloads)


@pytest.mark.parametrize(
    "sizes", [SIZES[1:], (*SIZES, 63000), (5119, *SIZES[1:]), (*SIZES[:-1], 64001)]
)
def test_inventory_must_be_complete_and_already_filtered(sizes):
    with pytest.raises(Invalid, match="^cp289_inventory$"):
        lab.report(*_batch(sizes))


@pytest.mark.parametrize(
    "bad,reason",
    [
        ("missing", "wt102_count"),
        ("duplicate", "wt102_row"),
        ("order", "wt102_row"),
        ("inventory_order", "wt102_row"),
        ("writable", "wt102_pcm"),
        ("hash", "wt102_pcm"),
        ("load", "cr195_clock"),
        ("rss", "cr195_clock"),
        ("clock", "wt102_clock"),
        ("nonfinite", "fa1_float"),
        ("rounded", "wt102_wire"),
        ("samples", "wt102_row"),
        ("text", "wt102_row"),
        ("missing_score", "wt102_row"),
    ],
)
def test_even_last_traversal_is_validated(bad, reason):
    pcm, payloads = _batch()
    payload = payloads[1500, "reverse"]
    rows = payload["rows"]
    row = rows[-1]
    if bad == "missing":
        rows.pop()
    elif bad == "duplicate":
        rows[-1] = rows[-2].copy()
    elif bad == "order":
        rows.reverse()
    elif bad == "inventory_order":
        pcm = dict(reversed(pcm.items()))
    elif bad == "writable":
        pcm[row["key"]].flags.writeable = True
    elif bad == "hash":
        pcm[row["key"]] = pcm[rows[0]["key"]]
    elif bad == "load":
        payload["load_ns"] = True
    elif bad == "rss":
        payload["rss_kib"] = 0
    elif bad == "clock":
        row["worker_ms"] = 5000
    elif bad == "nonfinite":
        row["no_speech_prob"] = float("nan")
    elif bad == "rounded":
        row["avg_logprob"] = -0.1
    elif bad == "samples":
        row["samples"] += 1
    elif bad == "text":
        row["text"] = "Canario\x00"
    else:
        del row["compression_ratio"]
    with pytest.raises(Invalid, match=f"^{reason}$"):
        lab.report(pcm, payloads)
