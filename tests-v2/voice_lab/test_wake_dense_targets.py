"""WN3-D. Script and boundary oracles using generated integers only."""

from collections import Counter
from dataclasses import replace

import numpy as np
import pytest

from experiment import Invalid
import wake_dense_targets as dense
import wake_sequence_decode as decode
import wake_sequence_model as model
import wake_sequence_pairs as pairs
import whisper_contrast_text as wla


@pytest.fixture(scope="module")
def scripts():
    # This is the order of the verified WLA2 bank followed by WN2.
    initial, _ = wla.grid()
    extra, _ = pairs.grid()
    return (*sorted(initial, key=lambda e: e.key), *extra)


@pytest.fixture(scope="module")
def roles(scripts):
    return {e.line.role: e for e in scripts if e.line.group == 0}


@pytest.mark.parametrize(
    "name_end,expected",
    [
        (319, (1, 5, 5, 5)),
        (320, (1, 5, 5, 5)),
        (321, (0, 5, 5, 5)),
    ],
)
def test_end_inclusive_to_step_not_start_of_word(roles, name_end, expected):
    parts = [(1, 0, name_end), (5, name_end, 640), (8, 640, 641)]
    assert dense.targets(roles["off"], parts, 641) == expected


def test_long_pause_keeps_state_and_suffix_only_changes_after_completion(roles):
    parts = [[1, 12, 320], [5, 3200, 3521], [8, 3521, 3700]]
    direct = dense.targets(roles["off"], parts, 3841)
    revoked = dense.targets(roles["retract_off"], parts + [[9, 3700, 3841]], 3841)
    assert direct == (1,) * 11 + (5,) * 5
    assert revoked[:12] == direct[:12] and revoked[12:] == (9,) * 4
    assert dense.targets(roles["off"], parts, 3840) == direct[:12]


def test_all_transitions_within_one_step_only_emit_the_last_state(roles):
    # No intermediate on/off target survives an already completed withdrawal.
    data = [(1, 0, 1), (4, 1, 2), (8, 2, 3), (9, 3, 4)]
    assert dense.targets(roles["retract_on"], data, 4) == (9, 9, 9, 9)
    data[-1] = (9, 3, 321)
    assert dense.targets(roles["retract_on"], data, 321) == (4, 9, 9, 9)


def _parts(example):
    return [
        [token, i * 320 + 1, (i + 1) * 320 + 1]
        for i, token in enumerate(decode.labels(example))
    ]


def _expected(role):
    # Literal step histories independent of the implementation's transitions.
    histories = {
        "on": (0, 1, 4),
        "off": (0, 1, 5),
        "rival": (0, 2),
        "bare": (0, 8),
        "quote": (0, 3),
        "negative": (0, 1, 7),
        "payment": (0, 1, 6),
        "retract_on": (0, 1, 4, 4, 9),
        "retract_off": (0, 1, 5, 5, 9),
    }
    expected = histories[role]
    return expected + (expected[-1],) * (8 - len(expected))


@pytest.fixture(scope="module")
def inputs(scripts):
    raw = np.arange(1281, dtype="<i2").tobytes()
    return tuple((e, raw) for e in scripts), [_parts(e) for e in scripts]


def test_all_scripts_keep_the_wn2_front_end_and_split(inputs, monkeypatch):
    prepare = model.prepare
    originals = []

    def observe(example, pcm):
        entry = prepare(example, pcm)
        originals.append((example, entry))
        return entry

    monkeypatch.setattr(model, "prepare", observe)
    train, held = dense.partition(*inputs)
    assert [e for e, _ in originals] == [e for e, _ in inputs[0]]
    assert (len(train), len(held)) == (2916, 324)
    excluded = {0, 7, 14, 21, 28, 35}
    for reserved, part in ((False, train), (True, held)):
        before = [
            (e, o) for e, o in originals if (e.line.group in excluded) == reserved
        ]
        counts = Counter()
        for (e, old), new in zip(before, part, strict=True):
            assert type(new) is model.Entry and new.role == old.role == e.line.role
            assert new.x is old.x and new.x.shape == (8, 24)
            assert type(new.targets) is tuple and all(
                type(x) is int for x in new.targets
            )
            assert old.targets == decode.labels(e)
            assert new.targets == _expected(new.role)
            assert (new.targets[-1] in (4, 5)) == (e.line.label != "reject")
            counts[new.role] += 1
        assert counts == dict.fromkeys(wla.ROLES + pairs.ROLES, 36 if reserved else 324)


@pytest.mark.parametrize("bad", [None, True, -1, 0, 641.0, np.int64(641), 112001])
def test_bad_sample_domain(roles, bad):
    with pytest.raises(Invalid, match="wn3d_samples"):
        dense.targets(roles["on"], [[1, 0, 1], [4, 1, 2], [8, 2, 3]], bad)


@pytest.mark.parametrize(
    "bad",
    [
        None,
        [],
        [1, 0, 320],
        [[1, 0, 320], [5, 320, 640]],
        [[1, 0, 320], [5, 320, 640], [8, 640, 641], [9, 641, 642]],
        [None, [5, 320, 640], [8, 640, 641]],
        [[1, -1, 320], [5, 320, 640], [8, 640, 641]],
        [[1, 0, 320], [5, 319, 640], [8, 640, 641]],
        [[1, 0, 320], [5, 320, 320], [8, 640, 641]],
        [[1, 0, 320], [5, 320, 640], [8, 640, 642]],
        [[True, 0, 320], [5, 320, 640], [8, 640, 641]],
        [[1, 0, 320.0], [5, 320, 640], [8, 640, 641]],
        [[1, 0, 320], [4, 320, 640], [8, 640, 641]],
        [[1, 0, 320], [8, 320, 640], [5, 640, 641]],
        [[1, 0, 320], [5, 320, 640], [8, 640, 641, 1]],
    ],
)
def test_missing_overlap_token_drift_or_cross_into_right_padding(roles, bad):
    with pytest.raises(Invalid, match="wn3[ad]_"):
        dense.targets(roles["off"], bad, 641)


def test_script_and_final_state_both_required(roles, monkeypatch):
    e = roles["on"]
    wrong = replace(e, line=replace(e.line, text=roles["off"].line.text))
    with pytest.raises(Invalid, match="wn2_direction"):
        dense.targets(wrong, _parts(e), 1281)
    monkeypatch.setitem(dense._CHANGE, (1, "on"), 5)
    with pytest.raises(Invalid, match="wn3d_state"):
        dense.targets(e, _parts(e), 1281)


@pytest.mark.parametrize(
    "change",
    ["missing", "length", "duplicate", "odd", "malformed", "empty", "past_end"],
)
def test_fails_before_feature_extraction_even_at_last_row(change, inputs, monkeypatch):
    bank, spans = map(list, inputs)
    if change == "missing":
        spans[-1] = None
    elif change == "length":
        spans.pop()
    elif change == "duplicate":
        bank[-1], spans[-1] = bank[0], spans[0]
    elif change == "odd":
        bank[-1] = (bank[-1][0], b"x")
    elif change == "malformed":
        bank[-1] = None
    elif change == "empty":
        bank[-1] = (bank[-1][0], b"")
    else:
        bank[-1] = (bank[-1][0], bytes(2 * 1280))
    monkeypatch.setattr(model, "prepare", lambda *_: pytest.fail("unexpected features"))
    with pytest.raises(Invalid):
        dense.partition(bank, spans)


@pytest.mark.parametrize("change", ["time", "width", "finite", "role", "tokens"])
def test_front_end_drift_rejected(inputs, monkeypatch, change):
    e, raw = inputs[0][0]
    entry = model.prepare(e, raw)
    bad = {
        "time": replace(entry, x=entry.x[:-1]),
        "width": replace(entry, x=entry.x[:, :-1]),
        "finite": replace(entry, x=np.full_like(entry.x, np.nan)),
        "role": replace(entry, role="other"),
        "tokens": replace(entry, targets=entry.targets[:-1]),
    }
    monkeypatch.setattr(model, "prepare", lambda *_: bad[change])
    with pytest.raises(Invalid, match="wn3d_features"):
        dense.partition(*inputs)


def test_all_end_residues_at_longest_raw_length_and_hold_across_padding(roles):
    # 112000 is exactly 350 steps but pads to 352. Varying the start of
    # the retraction must never move a target while its end stays fixed.
    prefix = [[1, 0, 320], [5, 320, 641], [8, 900, 1400]]
    for end in range(111680, 112001):
        expected = tuple(
            1 if t < 641 else 5 if t < end else 9 for t in range(320, 112641, 320)
        )
        for start in (1400, end - 1):
            assert (
                dense.targets(roles["retract_off"], prefix + [[9, start, end]], 112000)
                == expected
            )
