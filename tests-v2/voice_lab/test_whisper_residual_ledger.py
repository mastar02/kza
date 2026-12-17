"""Independent token schedules for the WLA4 and WLA3 synthetic readers."""

import json
from types import SimpleNamespace

import pytest

from experiment import Invalid
from hybrid_run import encode, sha
import whisper_residual_ledger as w

EOS = 50257
SKIP, BEGIN = (1, 2), (220, EOS)
KEYS = [sha(encode(i)) for i in range(521)]
NEW = ("base", "wla2", "residual")
OLD = ("base", "wla1", "wla2")
CODES = {"base": 1000, "wla1": 2000, "wla2": 3000, "residual": 4000}


def rows(count, readers):
    forward = [(i, a) for i in range(count) for a in readers]
    for order, schedule in (("forward", forward), ("reverse", forward[::-1])):
        for i, arm in schedule:
            token = CODES[arm] + i
            # No two corresponding anchors have equal timing across experiments.
            offset = 20_000 if readers == OLD else 0
            yield dict(
                order=order,
                index=i,
                pcm=KEYS[i],
                arm=arm,
                tokens=[token, EOS],
                wall_ns=token + offset,
                cpu_ns=2 * token + offset,
            )


def fake_text(ids, *, skip_special_tokens, clean_up_tokenization_spaces):
    assert EOS not in ids
    assert skip_special_tokens is clean_up_tokenization_spaces is False
    # Different token sequences can decode to the same text.
    return f"  artificial-{ids[0]} " if ids else ""


def tape(items):
    return b"".join(map(encode, items))


def decode(new, old, keys):
    return w.decode(new, old, keys, SimpleNamespace(decode=fake_text), SKIP, BEGIN)


def test_complete_bank_both_orders_exact_anchors_and_only_current_timings():
    new, old = (tape(rows(521, readers)) for readers in (NEW, OLD))
    passes, metrics = decode(new, old, KEYS)
    assert metrics["ledger"] == sha(new) and metrics["reference"] == sha(old)
    assert metrics["rows"] == 3126 and metrics["signals"] == 521
    assert metrics["anchor_pairs"] == 2084
    assert metrics["blocked_by"] == []
    assert tuple(passes) == ("forward", "reverse")
    assert b"artificial-" not in encode(metrics) and KEYS[0].encode() not in encode(
        metrics
    )
    for order, readers in passes.items():
        assert metrics["anchors"][order] == {"base": 521, "wla2": 521}
        assert tuple(readers) == NEW and "wla1" not in metrics["cost"][order]
        for arm in NEW:
            times = range(CODES[arm], CODES[arm] + 521)
            assert readers[arm] == [(f"artificial-{n}", True) for n in times]
            assert metrics["between_orders"][arm] == dict(tokens=0, text=0, ended=0)
            costs = metrics["cost"][order][arm]
            assert costs["empty"] == costs["limit"] == 0
            for field, mult in (("wall_ns", 1), ("cpu_ns", 2)):
                assert costs[field] == dict(
                    n=521,
                    total_ns=sum(times) * mult,
                    p50_ns=times[260] * mult,
                    p95_ns=times[494] * mult,
                    p99_ns=times[515] * mult,
                    max_ns=times[-1] * mult,
                )


@pytest.fixture
def tiny(monkeypatch):
    monkeypatch.setattr(w.prior, "COUNT", 2)
    return list(rows(2, NEW)), list(rows(2, OLD))


def slot(items, order, arm, index=0):
    return next(
        r for r in items if (r["order"], r["arm"], r["index"]) == (order, arm, index)
    )


@pytest.mark.parametrize("arm", ("base", "wla2"))
@pytest.mark.parametrize("order", ("forward", "reverse"))
@pytest.mark.parametrize("which", [0, 1])
def test_anchor_must_match_even_if_a_token_difference_preserves_text(
    tiny, arm, order, which
):
    slot(tiny[which], order, arm)["tokens"].insert(1, 220)
    with pytest.raises(Invalid, match="^wla4_anchor$"):
        decode(*map(tape, tiny), KEYS[:2])


@pytest.mark.parametrize(
    ("field", "value"), [("text", "PRIVATE-CANARY"), ("ended", False)]
)
def test_equal_token_paths_do_not_excuse_text_or_end_flag_drift(
    tiny, monkeypatch, field, value
):
    read = w.prior._read

    def divergent(*args):
        row = read(*args)
        if row["wall_ns"] == 23_001:
            row[field] = value
        return row

    monkeypatch.setattr(w.prior, "_read", divergent)
    with pytest.raises(Invalid, match="^wla4_anchor$"):
        decode(*map(tape, tiny), KEYS[:2])


def test_residual_swaps_are_not_hidden_by_equal_aggregates_or_matching_anchors(tiny):
    new, old = tiny
    a, b = (slot(new, "reverse", "residual", i) for i in range(2))
    a["tokens"], b["tokens"] = b["tokens"], a["tokens"]
    passes, metrics = decode(tape(new), tape(old), KEYS[:2])
    assert metrics["anchors"]["reverse"] == dict(base=2, wla2=2)
    assert metrics["between_orders"]["residual"] == dict(tokens=2, text=2, ended=0)
    assert metrics["blocked_by"] == ["decoder_order"]
    assert passes["forward"]["residual"] == passes["reverse"]["residual"][::-1]


def test_whole_text_equality_does_not_conceal_end_or_token_drift(tiny):
    new, old = tiny
    slot(new, "forward", "residual")["tokens"] = [4000] * 47 + [EOS]
    slot(new, "reverse", "residual")["tokens"] = [4000] * 48
    passes, metrics = decode(tape(new), tape(old), KEYS[:2])
    assert passes["reverse"]["residual"][0] == ("artificial-4000", False)
    assert metrics["cost"]["reverse"]["residual"]["limit"] == 1
    assert metrics["cost"]["forward"]["residual"]["limit"] == 0
    assert metrics["between_orders"]["residual"] == dict(tokens=1, text=0, ended=1)
    assert metrics["blocked_by"] == ["decoder_order", "token_limit"]


@pytest.mark.parametrize("arm", NEW)
def test_token_limit_in_any_reader_applies_to_all_projections_even_if_repeatable(
    tiny, arm
):
    for items in tiny:
        for row in items:
            if row["arm"] == arm and row["index"] == 1:
                row["tokens"] = [100] * 48
    passes, metrics = decode(*map(tape, tiny), KEYS[:2])
    assert passes["forward"] == passes["reverse"]
    assert metrics["blocked_by"] == ["token_limit"]


def test_anchors_must_match_per_pass_not_just_the_first_order(tiny):
    for items in tiny:
        slot(items, "reverse", "base")["tokens"] = [654, EOS]
    _, metrics = decode(*map(tape, tiny), KEYS[:2])
    assert metrics["anchor_pairs"] == 8
    assert metrics["between_orders"]["base"] == dict(tokens=1, text=1, ended=0)
    assert metrics["blocked_by"] == ["decoder_order"]


@pytest.mark.parametrize("which", [0, 1])
def test_validates_non_anchor_slots_on_each_tape_before_reporting(tiny, which):
    item = slot(tiny[which], "reverse", ("residual", "wla1")[which])
    original = dict(item)
    for bad in (
        dict(index=False),
        dict(index=0.0),
        dict(order="forward"),
        dict(arm="wla2"),
        dict(text="PRIVATE-CANARY"),
        dict(wall_ns=False),
        dict(cpu_ns=1 << 63),
        dict(cpu_ns=0),
        dict(pcm=KEYS[1]),
        dict(tokens=[True, EOS]),
        dict(tokens=[1, EOS]),
        dict(tokens=[220, EOS]),
        dict(tokens=[3, EOS, EOS]),
        dict(tokens=[3] * 47),
        dict(tokens=[3] * 48 + [EOS]),
        dict(tokens=[EOS + 1, EOS]),
    ):
        item.update(bad)
        with pytest.raises(Invalid, match="^wla4_row$"):
            decode(*map(tape, tiny), KEYS[:2])
        item.clear()
        item.update(original)


@pytest.mark.parametrize("which", [0, 1])
def test_rejects_noncanonical_lines_bad_order_and_extra_or_missing_rows_on_both_tapes(
    tiny, which
):
    bodies = list(map(tape, tiny))
    lines = bodies[which].splitlines(keepends=True)
    for data in (
        bytearray(bodies[which]),
        b"",
        bodies[which][:-1],
        b"".join(lines[:-1]),
        bodies[which] + lines[-1],
        b"".join(lines[:6] + lines[6:][::-1]),
        json.dumps(json.loads(lines[0])).encode() + b"\n" + b"".join(lines[1:]),
        lines[0].replace(b"{", b'{"index":0,') + b"".join(lines[1:]),
        b"\xff\n",
        b"0\n",
        b"[]\n",
        b"x" * 1025 + b"\n",
    ):
        bodies[which] = data
        with pytest.raises(Invalid):
            decode(*bodies, KEYS[:2])


def test_reference_and_candidate_are_not_interchangeable(tiny):
    new, old = map(tape, tiny)
    for candidate, reference in ((old, old), (new, new), (old, new)):
        with pytest.raises(Invalid):
            decode(candidate, reference, KEYS[:2])


def test_catalog_repeated_or_moved_slots_are_not_accepted(tiny):
    for keys in (
        KEYS[:1],
        KEYS[:2][::-1],
        KEYS[:1] * 2,
        KEYS[:1] + ["x"],
        tuple(KEYS[:2]),
    ):
        with pytest.raises(Invalid):
            decode(*map(tape, tiny), keys)
