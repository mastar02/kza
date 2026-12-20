"""WT102-B. Synthetic traversals through WLA6-R with an inert subprocess double."""

from copy import deepcopy
from unicodedata import normalize

import numpy as np
import pytest

import ct2_link as link
from experiment import Invalid
from hybrid_run import sha
import test_ct2_outcome as scores
import test_transfer_router as wire
from transfer_router import key

lab = wire.lab
cases, observations, grid = scores.cases, scores.observations, scores.grid


def _inputs(n=3):
    pcm = {}
    for i in range(n):
        x = np.frombuffer(np.float32(i / 32768).tobytes(), dtype="<f4")
        pcm[sha(x)] = x
    return pcm, scores._tapes(pcm, "")


def _inspect(lab, pcm, tapes):
    return link.inspect(lab.root, lab.binary, lab.pin, pcm, tapes)


def test_in_memory_receipts_feed_the_positional_observer(lab, grid):
    slots, pcm, layout, tapes, expected = grid
    lab.respond = lambda rows: wire._stdout([expected[r["key"]] for r in rows])
    receipts = _inspect(lab, pcm, tapes)
    assert receipts == expected
    cells = link.outcome.observe("vd86", slots, pcm, layout, tapes, receipts)
    assert cells["forward"]["native"]["base"][4]["named_values_full"] == 1
    assert cells["reverse"]["native"]["base"][4]["named_values_full"] == 0
    assert cells["forward"]["native"]["wla2"][128]["empty"] == 1


@pytest.mark.parametrize("size", [1, 4279, 4608])
def test_align_both_traversals_before_batching(size, lab, monkeypatch, capsys):
    pcm, tapes = _inputs(size)
    unique = set()
    for order, arms in tapes.items():
        for arm, rows in arms.items():
            rows[0]["text"] = f"{order}-{arm}"
            if size > 1:
                rows[1]["text"] = normalize(
                    "NFC" if order == "forward" else "NFD", "apagá"
                )
            unique.update(key(row["text"]) for row in rows)
    before = deepcopy(tapes)
    seen = []
    inspect = link.route.inspect

    def check(root, binary, pin, keys, passes):
        start = len(seen)
        seen.extend(keys)
        assert keys == list(pcm)[start : start + 4279]
        for order in ("forward", "reverse"):
            for arm in ("base", "wla1", "wla2"):
                expected = {row["key"]: row["text"] for row in tapes[order][arm]}
                assert passes[order][arm] == [(expected[k], True) for k in keys]
        return inspect(root, binary, pin, keys, passes)

    monkeypatch.setattr(link.route, "inspect", check)
    answers = _inspect(lab, pcm, tapes)
    assert answers.keys() == unique
    assert seen == list(pcm) and tapes == before
    assert len(lab.calls) == (4 if size > 4279 else 2)
    for a, b in zip(lab.calls[::2], lab.calls[1::2], strict=True):
        assert a == b[::-1]
    if size > 1:
        assert key("") in answers and key("apagá") != key("apaga\u0301")
    assert capsys.readouterr() == ("", "")


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ("too_many", "wt102_inventory"),
        ("zero", "wt102_inventory"),
        ("order", "wt102b_orders"),
        ("arm", "wt102b_arms"),
        ("omitted", "wt102_count"),
        ("forward", "wt102_row"),
        ("duplicate", "wt102_row"),
        ("surrogate", "wt102_row"),
        ("wrong_type", "wt102_clock"),
        ("quality", "wt102_wire"),
        ("digest", "wt102_pcm"),
        ("pin", "ft58i_target"),
    ],
)
def test_no_child_until_all_six_tapes_validate(lab, change, reason):
    pcm, tapes = _inputs({"too_many": 4609, "zero": 0}.get(change, 3))
    last = tapes["reverse"]["wla2"]
    if change == "order":
        del tapes["reverse"]
    elif change == "arm":
        tapes["reverse"]["reference"] = last
    elif change == "omitted":
        last.pop()
    elif change == "forward":
        last.reverse()
    elif change == "duplicate":
        last[-1] = last[0]
    elif change == "surrogate":
        last[-1]["text"] = "\ud800"
    elif change == "wrong_type":
        last[-1]["cpu_ns"] = False
    elif change == "quality":
        last[-1]["avg_logprob"] = -0.1
    elif change == "digest":
        pcm[next(iter(pcm))] = list(pcm.values())[1]
    elif change == "pin":
        lab.pin = "1" * 64
    with pytest.raises(Invalid, match=reason):
        _inspect(lab, pcm, tapes)
    assert lab.calls == []


def test_reject_cross_batch_text_collision_before_first_router_call(lab, monkeypatch):
    pcm, tapes = _inputs()
    monkeypatch.setattr(link.route.inputs, "MAX_INPUTS", 2)
    for arms in tapes.values():
        for rows in arms.values():
            for row in rows:
                row["text"] = "first" if row["key"] == list(pcm)[-1] else "other"
    monkeypatch.setattr(link.route.router, "key", lambda _: "0" * 64)
    with pytest.raises(Invalid, match="wt102b_collision"):
        _inspect(lab, pcm, tapes)
    assert lab.calls == []


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ("extra", "wt102b_coverage"),
        ("omitted", "wt102b_coverage"),
        ("conflict", "wt102b_repeat"),
        ("int_bool", "wt102b_repeat"),
        ("invalid", "ft58i_fields"),
        ("null", "wt102b_receipt"),
    ],
)
def test_batch_overlap_cannot_hide_differences(lab, monkeypatch, change, reason):
    pcm, tapes = _inputs()
    tapes["forward"]["base"][2]["text"] = "nuevo"
    monkeypatch.setattr(link.route.inputs, "MAX_INPUTS", 2)
    inspect = link.route.inspect

    def alter(*args):
        rows = inspect(*args)
        if len(lab.calls) == 4:
            if change == "extra":
                rows[key("extra")] = wire._row(key("extra"))
            if change == "omitted":
                del rows[key("")]  # Present in the first batch.
            if change == "conflict":
                rows[key("")]["named"] = False
            if change == "int_bool":
                rows[key("")]["named"] = 1
            if change == "null":
                rows[key("nuevo")] = None
            if change == "invalid":
                rows[key("nuevo")]["proposal"] = 1
        return rows

    monkeypatch.setattr(link.route, "inspect", alter)
    with pytest.raises(Invalid, match=reason):
        _inspect(lab, pcm, tapes)
    assert len(lab.calls) == 4


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ("pcm", "wt102_pcm"),
        ("timing", "wt102b_changed"),
        ("score", "wt102b_changed"),
        ("swap", "wt102b_changed"),
        ("router", "wla6r_repeat"),
    ],
)
def test_revalidate_after_last_direction(lab, change, reason):
    pcm, tapes = _inputs()
    lane = tapes["reverse"]["base"]
    lane[0]["text"] = wire.CANARY

    def alter(rows):
        if len(lab.calls) == 2:
            if change == "pcm":
                pcm[next(iter(pcm))] = list(pcm.values())[1]
            if change == "timing":
                lane[1]["wall_ns"] += 1
            if change == "score":
                lane[1]["avg_logprob"] = -0.5
            if change == "swap":
                lane[0]["text"], lane[1]["text"] = lane[1]["text"], lane[0]["text"]
            if change == "router":
                rows[0]["named"] = False
        return wire._stdout(rows)

    lab.respond = alter
    with pytest.raises(Invalid, match=reason) as exc:
        _inspect(lab, pcm, tapes)
    assert wire.CANARY not in str(exc.value)
    assert len(lab.calls) == 2
