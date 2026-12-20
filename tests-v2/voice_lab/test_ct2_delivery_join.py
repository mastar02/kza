"""WT127-I. Synthetic FT82 receipts and six distinct in-memory WT102 tapes."""

from copy import deepcopy

import numpy as np
import pytest

import ct2_delivery_join as lab
from experiment import Invalid
from hybrid_run import encode, sha
import test_delivery_tail_words as ft82

campaign, archive, sealed = ft82.campaign, ft82.archive, ft82.sealed
distinct_waves, recorded = ft82.distinct_waves, ft82.recorded
samples, prepared = ft82.samples, ft82.prepared
F = 1280


def _tape(pcm, order, arm):
    keys = list(pcm)
    if order == "reverse":
        keys.reverse()
    return [
        dict(
            key=k,
            samples=pcm[k].size,
            text="" if i == 0 else f"  {order} {arm} {i} ¡sí!  ",
            compression_ratio=1.25 + lab.ARMS.index(arm),
            avg_logprob=-0.125 if order == "forward" else -0.5,
            no_speech_prob=i / 4096,
            worker_ms=0,
            wall_ns=1,
            cpu_ns=0,
        )
        for i, k in enumerate(keys)
    ]


@pytest.fixture(scope="module")
def pair(prepared):
    data, _ = prepared
    keys, grid, _, _, states, joined, anchor, inputs = data
    cases, ledger, history, items, passes = grid
    cases, ledger, items = deepcopy((cases, ledger, items))
    slots, pcm, layout = [], {}, []
    # FT82's original miniature clips are below WT102's 14-frame minimum.
    # Give them distinct exact S16 ramps, preserving onset coverage and holes.
    for i, (k, case) in enumerate(cases.items()):
        entry = ledger[k]
        size = (20 if entry else 12) * F
        units = np.arange(size, dtype="<i2") - i
        x = np.frombuffer((units.astype("<f4") / 32768).tobytes(), dtype="<f4")
        case.update(
            samples=size, sha256=sha(lab.outcome.catalog.ft97.to_wave(units.tobytes()))
        )
        slots.append((case.copy(), x, case.copy()))
        row = dict(slot=i, key=sha(x), native=None, short=None, pause=None)
        if entry:
            start = entry["begin"]
            end = start + 14 * F
            native = lab.outcome.catalog.fresh._put(
                pcm, x, (start, end, None), native=True
            )
            row["native"] = native
            entry.update(end=end, key=native["key"])
            items[k]["samples"] = end - start
        # Interleave other intervals before and between native entries.
        if i % 4 == 0:
            row["short"] = lab.outcome.catalog.fresh._put(pcm, x, (0, F, True))
            row["pause"] = dict(row["short"], closed=False)
        layout.append(row)
    grid = cases, ledger, history, items, passes
    first = {ledger[k]["key"]: items[k]["reads"][0]["text"] for k in keys}
    tapes = {
        order: {arm: _tape(pcm, order, arm) for arm in arms}
        for order, arms in (("forward", lab.ARMS), ("reverse", lab.ARMS[::-1]))
    }
    # Replace only synthetic source pins. Both actual grid validators run.
    with pytest.MonkeyPatch.context() as patch:
        replay = lab.effects.echo.source.replay
        matrix = lab.effects.fj._matrix(cases.values())[1]
        patch.setattr(
            lab.outcome.transfer_score.journey, "MATRIX", matrix["matrix_sha256"]
        )
        patch.setattr(replay, "LEDGER", sha(encode(ledger)))
        patch.setattr(replay, "ORIGINAL", sha(encode(first)))
        patch.setattr(lab.effects.signals, "ITEMS", sha(encode(list(items.items()))))
        ids, source, goals = lab.effects._inventory(*grid[:4])
        assert keys == ids
        yield (
            (keys, grid, source, goals, states, joined, anchor, inputs),
            slots,
            pcm,
            layout,
            tapes,
        )


def test_complete_ba1_by_key_in_both_orders(pair, capsys):
    data, slots, pcm, layout, tapes = pair
    keys, (_, ledger, _, items, _), _, _, _, joined, _, _ = data
    assert len(slots) == 1204 and len(keys) == 312 < len(pcm)
    assert sum(r["native"] is None for r in layout) == 892
    before = sha(encode([data, layout, tapes]))
    result = lab.join(*pair)
    assert tuple(result) == ("forward", "reverse")
    for order, by_id in result.items():
        assert list(by_id) == keys
        by_hash = {
            arm: {r["key"]: r for r in rows} for arm, rows in tapes[order].items()
        }
        for k, views in by_id.items():
            assert (
                tuple(views)
                == lab.VIEWS
                == (
                    "original",
                    "native",
                    "base",
                    "wla1",
                    "wla2",
                    "base_text",
                    "wla1_text",
                    "wla2_text",
                    "base_full",
                    "wla1_full",
                    "wla2_full",
                )
            )
            (read,) = items[k]["reads"]
            assert views["original"] == views["native"] == read
            for arm in lab.ARMS:
                row = by_hash[arm][ledger[k]["key"]]
                assert views[arm] == joined[order][k][arm]
                assert views[arm + "_text"] == dict(read, text=row["text"])
                assert views[arm + "_full"] == {f: row[f] for f in read}
    first = result["forward"][keys[0]]
    assert first["base_full"]["text"] == first["base_text"]["text"] == ""
    assert result["reverse"][keys[0]]["base_full"]["text"]
    first["original"]["text"] = "otro"
    first["wla1"]["avg_logprob"] = -2.0
    assert first["native"]["text"] != "otro"
    assert before == sha(encode([data, layout, tapes]))
    assert capsys.readouterr() == ("", "")


@pytest.mark.parametrize("field", ["key", "start", "end", "closed", "missing"])
def test_native_must_be_the_exact_ledger_interval(pair, field, monkeypatch):
    data, _, _, layout, _ = pair
    keys, grid = data[:2]
    i = list(grid[0]).index(keys[0])
    part = layout[i]["native"]
    if field == "missing":
        monkeypatch.setitem(layout[i], "native", None)
    else:
        changed = dict(
            key=grid[1][keys[1]]["key"],
            start=float(part["start"]),
            end=part["end"] - F,
            closed=False,
        )
        monkeypatch.setitem(part, field, changed[field])
    with pytest.raises(Invalid, match="wt127i_native"):
        lab.join(*pair)


@pytest.mark.parametrize(
    "mode",
    ["truncated", "index", "case", "unused", "unpublished", "ids", "order", "view"],
)
def test_no_case_selection_or_short_substitution(pair, mode, monkeypatch):
    data, slots, pcm, layout, tapes = pair
    keys, grid = data[:2]
    hole = next(i for i, r in enumerate(layout) if r["native"] is None and r["short"])
    reason = "wt127i_cases"
    if mode == "truncated":
        slots = slots[:-1]
    elif mode == "index":
        slots = slots[::-1]
    elif mode in ("case", "unused"):
        slot = slots[hole if mode == "unused" else 0]
        monkeypatch.setitem(slot[0], "seed", True)
    elif mode == "unpublished":
        monkeypatch.setitem(layout[hole], "native", layout[hole]["short"])
        reason = "wt127i_missing"
    else:
        reason = "wt127i_schedule"
        if mode == "ids":
            data = (keys[::-1], *data[1:])
        elif mode == "order":
            monkeypatch.delitem(data[5], "reverse")
        else:
            monkeypatch.setitem(
                grid[4], "reverse", dict(reversed(grid[4]["reverse"].items()))
            )
    with pytest.raises(Invalid, match=reason):
        lab.join(data, slots, pcm, layout, tapes)


def test_rewriting_both_ledgers_does_not_reseal_ft82(pair, monkeypatch):
    data, _, _, layout, _ = pair
    k = data[0][0]
    i = list(data[1][0]).index(k)
    monkeypatch.setitem(layout[i]["native"], "start", 0)
    monkeypatch.setitem(data[1][1][k], "begin", 0)
    with pytest.raises(Invalid, match="ft63m_inventory"):
        lab.join(*pair)


def test_different_whole_wave_even_if_native_crop_is_unchanged(pair, monkeypatch):
    data, slots, pcm, layout, tapes = pair
    c, wave, marks = slots[0]
    altered = wave.copy()
    assert layout[0]["native"]["start"] >= F
    altered[0] = 1 / 32768
    assert sha(altered) != sha(wave)
    altered.setflags(write=False)
    monkeypatch.setitem(layout[0], "key", sha(altered))
    with pytest.raises(Invalid, match="wt102s_binding"):
        lab.join(data, [(c, altered, marks), *slots[1:]], pcm, layout, tapes)


def test_key_does_not_authenticate_another_pcm_or_mapping_order(pair):
    data, slots, pcm, layout, tapes = pair
    a, b = (data[1][1][k]["key"] for k in data[0][:2])
    assert pcm[a].size == pcm[b].size
    with pytest.raises(Invalid, match="wt102_pcm"):
        lab.join(data, slots, pcm | {a: pcm[b]}, layout, tapes)
    with pytest.raises(Invalid, match="wt102s_keys"):
        lab.join(data, slots, dict(reversed(pcm.items())), layout, tapes)


@pytest.mark.parametrize("order", ["forward", "reverse"])
@pytest.mark.parametrize("arm", ["base", "wla1", "wla2"])
def test_each_tape_checks_effective_traversal_order(pair, order, arm, monkeypatch):
    _, _, pcm, _, tapes = pair
    rows = tapes[order][arm]
    monkeypatch.setitem(tapes[order], arm, [rows[1], rows[0], *rows[2:]])
    with pytest.raises(Invalid, match="wt102_row"):
        lab._columns(pcm, tapes)


@pytest.mark.parametrize(
    ("field", "value", "reason"),
    [
        ("text", "not\0a transcript", "wt102_row"),
        ("samples", True, "wt102_row"),
        ("no_speech_prob", 1.25, "wt102_scores"),
        ("compression_ratio", 0.1, "wt102_wire"),
        ("avg_logprob", float("nan"), "fa1_float"),
        ("wall_ns", 0, "wt102_clock"),
        ("ended", True, "wt102_row"),
    ],
)
def test_unused_intervals_are_still_validated(pair, field, value, reason, monkeypatch):
    _, _, pcm, layout, tapes = pair
    digest = next(
        r["short"]["key"] for r in layout if r["native"] is None and r["short"]
    )
    row = next(r for r in tapes["forward"]["base"] if r["key"] == digest)
    monkeypatch.setitem(row, field, value)
    with pytest.raises(Invalid, match=reason):
        lab._columns(pcm, tapes)


def test_no_partial_or_excess_tape_sets(pair):
    _, _, pcm, _, tapes = pair
    with pytest.raises(Invalid, match="wt127i_orders"):
        lab._columns(pcm, dict(reversed(tapes.items())))
    for order in lab.ORDERS:
        permuted = dict(reversed(tapes[order].items()))
        with pytest.raises(Invalid, match="wt127i_arms"):
            lab._columns(pcm, tapes | {order: permuted})
    with pytest.raises(Invalid, match="wt127i_orders"):
        lab._columns(pcm, dict(forward=tapes["forward"]))
    for invalid in (dict(tapes["reverse"], late=[]), dict(base=[])):
        with pytest.raises(Invalid, match="wt127i_arms"):
            lab._columns(pcm, dict(tapes, reverse=invalid))
    changed = dict(tapes["forward"], base=tapes["forward"]["base"][:-1])
    with pytest.raises(Invalid, match="wt102_count"):
        lab._columns(pcm, dict(tapes, forward=changed))


@pytest.mark.parametrize(
    ("view", "field", "value", "reason"),
    [
        ("native", "text", "changed", "wt127i_reference"),
        ("wla1", "compression_ratio", 2.25, "wt127i_greedy"),
        ("wla2", "avg_logprob", False, "wt127i_greedy"),
        ("base", "text", "bad\0word", "ft63i_text"),
    ],
)
def test_prior_greedy_preserves_all_three_scores_and_text_contract(
    pair, view, field, value, reason, monkeypatch
):
    data = pair[0]
    k = data[0][0]
    group = data[5]["reverse"][k]
    monkeypatch.setitem(group, view, dict(group[view], **{field: value}))
    with pytest.raises(Invalid, match=reason):
        lab.join(*pair)


def test_extra_attempt_is_inconsistent_with_the_recorded_trace(pair, monkeypatch):
    data = pair[0]
    item = data[1][3][data[0][0]]
    monkeypatch.setitem(item, "reads", 2 * item["reads"])
    with pytest.raises(Invalid, match="ft63m_source"):
        lab.join(*pair)


def test_valid_wire_score_still_requires_the_original_pin(pair, monkeypatch):
    data = pair[0]
    (read,) = data[1][3][data[0][0]]["reads"]
    monkeypatch.setitem(read, "avg_logprob", -7.5)
    lab.effects.words._read(read)
    with pytest.raises(Invalid, match="ft78e_inventory"):
        lab.join(*pair)


def test_error_does_not_repeat_untrusted_content(pair, capsys):
    with pytest.raises(Invalid, match="^wt127i_structure$"):
        lab.join(("bogus",), *pair[1:])
    assert capsys.readouterr() == ("", "")
