"""HX918. Synthetic CPU columns only. WT453 supplies the actual Nano projection."""

from copy import deepcopy
from itertools import batched
import json

import pytest

from experiment import Invalid
from hybrid_run import encode
import temporal_reads_cost as cost
from test_ct2_outcome import _row
from test_temporal_reads_nano import _cut, _frames
import verifier_pass as vp

_CANARY = "synthetic-canary"
_MS = 1_000_000


def _data(n=3, partial=False, readings=None):
    pcm = _frames(n)
    if partial:
        pcm = _cut(1) | pcm | _cut(112000)
    wla = {}
    for d, order in (("forward", pcm), ("reverse", reversed(pcm))):
        wla[d] = {}
        for k in order:
            wla[d][k] = _row(k, pcm, _CANARY)
    for i, k in enumerate(pcm):
        for d in wla:
            t, text = readings[d][i] if readings else ((i + 1) * _MS, _CANARY)
            wla[d][k].update(text=text, wall_ns=t, cpu_ns=t * 2)
    nano = []
    for index, part in enumerate(
        batched((k for k, x in pcm.items() if x.size % 1280 == 0), 222)
    ):
        subset = {k: pcm[k] for k in part}
        passes = []
        for d, order in (("forward", part), ("reverse", part[::-1])):
            rows = []
            for k in order:
                r = wla[d][k]
                rows.append(
                    dict(
                        key=k,
                        samples=r["samples"],
                        wall_ns=r["wall_ns"],
                        cpu_ns=13 if d == "forward" else 17,
                        read=dict(
                            text=r["text"],
                            status="ok" if r["text"].strip() else "empty",
                            tokens=None,
                        ),
                    )
                )
            passes.append(rows)
        run = dict(
            passes=passes,
            load_ns=(index + 1) * 100,
            rss_kib=1000 - index,
            diagnostics=dict(errors=0, non_eos_fallbacks=index),
        )
        header = dict(name="nano")
        nano.append(vp._observations("nano", subset, vp._receipt(header, run), header))
    return list(pcm), wla, nano


def test_distinct_pcm_and_pooled_percentiles_not_batch_averages():
    args = _data(223, partial=True)
    keys, _, nano = args
    original = deepcopy(args)
    result = cost.report(*args)
    assert args == original
    assert [len(orders["reverse"]) for orders, _ in nano] == [222, 1]
    assert result["n"] == result["wla"]["n"] == 225
    assert result["budget_ms"] == 1800 and result["queue_cost_measured"] is False
    wla, alt = result["wla"], result["nano"]
    assert wla["device"] == alt["device"] == "cpu"
    assert wla["load_ns"] is None
    assert wla["forward"]["first"]["samples"] == 1
    assert wla["reverse"]["first"]["samples"] == 112000
    assert wla["reverse"]["rest"]["n"] == 224
    assert wla["forward"]["cpu_ns"]["p50"] == 226 * _MS
    assert wla["forward"]["worker_ms"]["total"] == 0
    assert alt["n"] == 223 and alt["excluded_partial_frame"] == 2
    assert alt["batches"] == 2 and alt["non_eos_fallbacks"] == 1
    assert alt["load_ns"] == dict(total=300, p50=100, p95=200, p99=200, max=200)
    assert alt["max_rss_kib"] == 1000
    for d, cpu in (("forward", 13), ("reverse", 17)):
        assert alt[d]["n"] == 223 and alt[d]["samples"] == 223 * 1280
        assert alt[d]["wall_ns"] == dict(
            total=sum(range(2, 225)) * _MS,
            p50=113 * _MS,
            p95=213 * _MS,
            p99=222 * _MS,
            max=224 * _MS,
        )
        assert alt[d]["cpu_ns"] == dict(total=223 * cpu)
        assert alt[d]["waits_ms"]["0"]["available"] == 223
    raw = encode(result)
    assert json.loads(raw) == result
    assert _CANARY.encode() not in raw and all(k.encode() not in raw for k in keys)


@pytest.mark.parametrize("wait", [0, 100, 300, 800, 1500])
def test_budget_is_strict_to_one_ns_with_empty_precedence_and_paired_changes(wait):
    boundary = (1800 - wait) * _MS
    rows = [(boundary + i, _CANARY) for i in (-1, 0, 1)] + [
        (1, "  "),
        (boundary + 1, ""),
    ]
    reverse = [rows[1], rows[0], rows[2], rows[4], rows[3]]
    args = _data(5, readings=dict(forward=rows, reverse=reverse))
    report = cost.report(*args)
    for label in ("wla", "nano"):
        section = report[label]
        for d in ("forward", "reverse"):
            assert section[d]["empty"] == 2
            assert section[d]["waits_ms"][str(wait)] == dict(available=1, timeout=2)
            assert section[d]["waits_ms"]["1800"] == dict(available=0, timeout=3)
        stability = section["stability"]
        assert stability["waits_ms"][str(wait)] == dict(
            both=0, forward_only=1, reverse_only=1, neither=3
        )
        assert stability["text_changed"] == 2 and stability["words_changed"] == 0
        assert stability["became_empty"] == stability["became_nonempty"] == 0


def test_each_direction_preserves_its_clock_and_each_key_its_own_scores():
    readings = dict(
        forward=[(1, ""), (1, _CANARY), (1, "árbol")],
        reverse=[(1, _CANARY), (1, " "), (1, "Arbol!")],
    )
    keys, wla, nano = _data(readings=readings)
    wla["reverse"][keys[1]].update(no_speech_prob=1.0)
    wla["reverse"][keys[2]].update(
        text="árbol", avg_logprob=-0.5, compression_ratio=1.0, wall_ns=1800 * _MS
    )
    result = cost.report(keys, wla, nano)
    a = result["wla"]["stability"]
    assert a["score_changes"] == dict(
        avg_logprob=1, compression_ratio=1, no_speech_prob=1
    )
    assert a["scores_changed"] == 2 and a["text_changed"] == 2 and a["any_changed"] == 3
    b = result["nano"]["stability"]
    assert b["text_changed"] == 3 and b["words_changed"] == 2
    assert "score_changes" not in b
    for section in (a, b):
        assert section["n"] == 3
        assert section["became_empty"] == section["became_nonempty"] == 1
    assert a["waits_ms"]["0"] == dict(both=0, forward_only=2, reverse_only=1, neither=0)
    assert b["waits_ms"]["0"] == dict(both=1, forward_only=1, reverse_only=1, neither=0)
    assert result["wla"]["reverse"]["first"]["wall_ns"]["total"] == 1800 * _MS
    assert result["nano"]["reverse"]["wall_ns"]["total"] == 3


def test_incompatible_intervals_are_not_missing_or_late_nano_reads():
    result = cost.report(*_data(0, partial=True))
    nano = result["nano"]
    assert nano["excluded_partial_frame"] == 2 and nano["n"] == nano["batches"] == 0
    assert nano["load_ns"]["max"] is None and nano["max_rss_kib"] is None
    assert nano["forward"]["wall_ns"]["p95"] is None
    assert nano["reverse"]["waits_ms"]["0"] == dict(available=0, timeout=0)
    assert cost.report(*_data(1))["wla"]["reverse"]["rest"]["wall_ns"]["p50"] is None


def test_reject_unbound_keys_order_and_row_identity():
    keys, wla, nano = _data()
    for bad in (
        [],
        tuple(keys),
        keys[::-1],
        keys + [keys[0]],
        [keys[0].upper()],
        [True],
        [None],
    ):
        with pytest.raises(Invalid, match="^hx918_(keys|order)$"):
            cost.report(bad, wla, nano)
    reverse = wla["reverse"]
    with pytest.raises(Invalid, match="^hx918_order$"):
        cost.report(keys, dict(wla, reverse=wla["forward"]), nano)
    with pytest.raises(Invalid, match="^hx918_wla$"):
        cost.report(keys, dict(wla, gpu=reverse), nano)
    for field, bad, reason in (
        ("key", keys[1], "wt102_row"),
        ("samples", 640, "wt102_row"),
        ("text", "\0", "wt102_row"),
        ("worker_ms", True, "wt102_clock"),
        ("cpu_ns", -1, "wt102_clock"),
        ("wall_ns", 0, "wt102_clock"),
        ("avg_logprob", -0.1, "wt102_wire"),
        ("no_speech_prob", False, "fa1_float"),
    ):
        corrupt = deepcopy(wla)
        corrupt["reverse"][keys[0]][field] = bad
        with pytest.raises(Invalid, match=f"^{reason}$"):
            cost.report(keys, corrupt, nano)


def test_batches_are_exact_contiguous_whole_frame_subsequences():
    keys, wla, nano = _data(223, partial=True)
    for bad in (
        nano[:1],
        nano[::-1],
        nano + [nano[-1]],
        tuple(nano),
        [list(nano[0]), nano[1]],
    ):
        with pytest.raises(Invalid, match="^hx918_(batches|batch|order)$"):
            cost.report(keys, wla, bad)
    for d in ("forward", "reverse"):
        changed = deepcopy(nano)
        orders = changed[0][0]
        orders[d] = dict(reversed(orders[d].items()))
        with pytest.raises(Invalid, match="^hx918_order$"):
            cost.report(keys, wla, changed)
        changed = deepcopy(nano)
        row = changed[1][0][d].popitem()[1]
        changed[1][0][d][keys[-1]] = row
        with pytest.raises(Invalid, match="^hx918_order$"):
            cost.report(keys, wla, changed)


@pytest.mark.parametrize(
    "bad", [None, True, 1, 0.0, -1.0, 1.1e-6, float("inf"), float("nan")]
)
def test_nano_clock_requires_the_float_projection_of_positive_integer_ns(bad):
    keys, wla, nano = _data(2)
    nano[0][0]["reverse"][keys[-1]]["latency_ms"] = bad
    with pytest.raises(Invalid, match="^hx918_clock$"):
        cost.report(keys, wla, nano)


def test_nano_reconciles_both_metrics_and_rejects_extra_content():
    keys, wla, nano = _data(3)
    for edit, reason in (
        (lambda x: x[0]["forward"][keys[0]].update(score=0), "nano"),
        (lambda x: x[0]["reverse"][keys[1]].update(latency_ms=4.0), "pass"),
        (lambda x: x[0]["reverse"][keys[1]].update(text="otro"), "differences"),
        (lambda x: x[1].update(divergent=False), "differences"),
        (lambda x: x[1]["differences"].update(tokens=1), "differences"),
        (lambda x: x[1].update(load_ns=True), "metrics"),
        (lambda x: x[1].update(rss_kib=0), "metrics"),
        (lambda x: x[1].update(extra=_CANARY), "metrics"),
        (lambda x: x[1]["diagnostics"].update(errors=1), "diagnostics"),
        (lambda x: x[1]["diagnostics"].update(non_eos_fallbacks=True), "diagnostics"),
        (lambda x: x[1]["forward"].update(cpu_ns=True), "cpu"),
        (lambda x: x[1]["reverse"]["states"].update(ok=2), "pass"),
        (lambda x: x[1]["reverse"]["latency_ns"].update({"99": 1}), "pass"),
        (lambda x: x[1]["reverse"].update(wall_ns=3), "pass"),
        (lambda x: x[1]["forward"].update(late=False), "pass"),
        (lambda x: x[1]["reverse"].update(max_ns=1), "pass"),
    ):
        damaged = deepcopy(nano)
        edit(damaged[0])
        with pytest.raises(Invalid, match=f"^hx918_{reason}$"):
            cost.report(keys, wla, damaged)


def test_ambiguous_wall_clock_cannot_be_reconstructed_from_projected_ms():
    ns = 2**53 + 1
    assert ns / _MS == (ns + 1) / _MS
    with pytest.raises(Invalid, match="^hx918_clock$"):
        cost._nano_row(dict(text="", latency_ms=ns / _MS))


def test_rare_unambiguous_wall_clock_rounds_only_once():
    # At this scale one float step is almost one nanosecond.
    ns = 4503599627370507
    ms = ns / _MS
    assert (ns - 1) / _MS < ms < (ns + 1) / _MS
    assert cost._nano_row(dict(text="", latency_ms=ms))["wall_ns"] == ns
