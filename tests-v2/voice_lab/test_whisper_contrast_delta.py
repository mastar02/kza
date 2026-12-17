"""WLA2-G. Compare synthetic ledgers without running an encoder or decoder."""

from copy import deepcopy
from types import SimpleNamespace

import pytest

from experiment import Invalid
from hybrid_run import encode, sha
import test_whisper_contrast_risks as synthetic
from test_whisper_greedy import BEGIN, EOS, KEYS, SKIP, Tokenizer, slots, tape
import whisper_contrast_risks as risks

labels = synthetic.labels


def compare(current, history, signals, tokenizer):
    from whisper_contrast_greedy import _delta

    return _delta(current, history, signals, tokenizer, SKIP, BEGIN)


@pytest.fixture
def tiny(monkeypatch):
    monkeypatch.setattr(risks, "summarize", lambda *_: {"blocked_by": []})
    return SimpleNamespace(keys=KEYS, rows=({},) * len(KEYS))


def test_all_three_pairings_by_position_and_order_and_only_current_blockers(
    tiny, monkeypatch
):
    current, history = slots(), slots()
    for records, offset in ((current, 4000), (history, 2000)):
        for row in records:
            if row["arm"] == "adapted":
                start = offset + (1000 if row["order"] == "reverse" else 0)
                row["tokens"] = [start + row["index"], EOS]
            # Same reference tokens, different costs in the two runs.
            row["cpu_ns"] += offset
            row["wall_ns"] += 2 * offset

    def words(start):
        return tuple(f"synthetic-{start + i}" for i in range(len(KEYS)))

    expected, scores = {}, {}
    for order, before, after, first, second in (
        ("forward", words(2000), words(4000), "d", "b"),
        ("reverse", words(3000), words(5000), "c", "a"),
    ):
        expected[order] = {}
        for key, old, new, alert in (
            ("vs_base", words(1000), after, first),
            ("vs_wla1", before, after, second),
            ("prior_vs_base", words(1000), before, "prior_only"),
        ):
            result = dict(count=len(scores), blocked_by=[alert, "shared"])
            scores[old, new] = result
            expected[order][key] = result

    def score(rows, old, new):
        assert rows is tiny.rows
        return deepcopy(scores.pop((old, new)))

    monkeypatch.setattr(risks, "summarize", score)
    result = compare(tape(current), tape(history), tiny, Tokenizer())
    assert not scores
    assert result == dict(passes=expected, blocked_by=["a", "b", "c", "d", "shared"])


@pytest.mark.parametrize("order", ["forward", "reverse"])
@pytest.mark.parametrize("arm", ["base", "adapted"])
def test_different_final_token_with_identical_text_is_allowed_only_for_adapter(
    tiny, order, arm
):
    current, history = slots(), slots()
    # Both sequences are legal and the fake tokenizer renders both identically.
    for rows, last in ((current, EOS), (history, 1001)):
        for r in rows:
            if (r["order"], r["arm"], r["index"]) == (order, arm, 1):
                r["tokens"] = [1001] * 47 + [last]
    args = tape(current), tape(history), tiny, Tokenizer()
    if arm == "base":
        with pytest.raises(Invalid, match="^wla2_frozen_arm$"):
            compare(*args)
    else:
        assert compare(*args)["blocked_by"] == []


@pytest.mark.parametrize("side", ["current", "history"])
@pytest.mark.parametrize(
    "damage",
    [
        lambda r: tape(r[:-1]),
        lambda r: tape(r + r[:1]),
        lambda r: tape(r)[:-1],
        lambda r: tape(r[:-1]) + b"{\n",
        lambda r: tape(r).replace(b"\n", b" \n", 1),
        lambda r: tape(r[2:4] + r[:2] + r[4:]),
        lambda r: tape(r[:-2] + r[-2:][::-1]),
        lambda r: tape(r[:-1] + r[-2:-1]),
    ],
    ids=[
        "missing",
        "extra",
        "no_lf",
        "invalid_json",
        "whitespace",
        "swapped_pcm",
        "swapped_arm",
        "duplicate",
    ],
)
def test_each_ledger_must_be_canonical_and_complete(tiny, damage, side):
    both = dict.fromkeys(("current", "history"), tape(slots()))
    both[side] = damage(slots())
    with pytest.raises(Invalid):
        compare(**both, signals=tiny, tokenizer=Tokenizer())


@pytest.mark.parametrize("side", ["current", "history"])
@pytest.mark.parametrize(
    "slot,edit",
    [
        (0, dict(index=False)),
        (0, dict(wall_ns=True)),
        (-1, dict(extra=0)),
        (1, dict(pcm=KEYS[1])),
        (1, dict(tokens=[7, EOS, EOS])),
        (-2, dict(tokens=[7])),
        (-2, dict(tokens=[220, EOS])),
        (-2, dict(tokens=[7, 2, EOS])),
    ],
)
def test_malformed_reading_fails_in_either_ledger(tiny, slot, edit, side):
    both = dict(current=slots(), history=slots())
    both[side][slot].update(edit)
    with pytest.raises(Invalid):
        compare(tape(both["current"]), tape(both["history"]), tiny, Tokenizer())


@pytest.mark.parametrize("side", ["current", "history"])
@pytest.mark.parametrize("field", ["tokens", "cpu_ns", "wall_ns"])
def test_absent_field_is_controlled_rejection_even_in_last_slot(tiny, field, side):
    both = dict(current=slots(), history=slots())
    del both[side][-1][field]
    with pytest.raises(Invalid):
        compare(tape(both["current"]), tape(both["history"]), tiny, Tokenizer())


def test_real_scores_keep_net_zero_exposure_and_exclude_a_repaired_loss(labels):
    # Reuse synthetic grid labels only. Two controls appear twice each.
    def publish(i, row, *_):
        if i in (36, 37):
            assert not row["request"] and "no " in row["text"]
            row["cur"] = [synthetic.clip(i), synthetic.clip(i)]

    rows, base, _ = synthetic.fixture(labels, publish)
    signals = SimpleNamespace(
        keys=tuple(sha(encode(i)) for i in range(len(rows))), rows=rows
    )
    words = {1000 + i: text for i, text in enumerate(base)}
    words.update({4000: "Nexa, apagá la luz.", 4001: "Nexa, prendé la luz."})
    tokenizer = SimpleNamespace(decode=lambda ids, **kw: words[ids[0]])
    current, history = slots(signals.keys), slots(signals.keys)
    for r in history:
        if r["arm"] == "adapted" and r["index"] in (0, 36):
            r["tokens"] = [4001 if r["index"] == 0 else 4000, EOS]
    for r in current:
        if (r["arm"], r["order"], r["index"]) == ("adapted", "reverse", 37):
            r["tokens"] = [4000, EOS]

    result = compare(tape(current), tape(history), signals, tokenizer)
    assert result["passes"]["forward"]["vs_base"]["blocked_by"] == []
    reverse = result["passes"]["reverse"]
    assert "new_opposite" in reverse["prior_vs_base"]["blocked_by"]
    assert "new_opposite" not in result["blocked_by"]
    assert {"new_negation_dropped", "new_exposed"} <= set(result["blocked_by"])
    cuts = reverse["vs_wla1"]["banks"]["ks2"]["controls"]["cur"]
    assert cuts["published"] == 2
    for population, n in (("first", 1), ("any", 1), ("all", 2)):
        cells = cuts[population]
        assert cells["base"]["exposed"] == cells["adapted"]["exposed"] == n
        assert cells["alerts"]["new_exposed"] == n
        for direction in ("gained", "lost"):
            assert cells["adapted_vs_base"][direction]["exposed"] == n
    raw = encode(result)
    assert all(k not in raw for k in (b"blind-", b"Nexa,", b"cpu_ns", b"tokens"))
