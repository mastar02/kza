"""FT58-V. Synthetic 80 ms votes, S16 magnitudes and a sealed test matrix."""

from itertools import product
import json
import math

import numpy as np
import pytest

from experiment import Invalid
from hybrid_run import encode, sha
from name_cover import native_score
from test_boundary_trace import _manifest
import transfer_veto as v

F = v.timing.F
BED = (native_score(0.02), 33 / 32768)
HIGH = (native_score(0.90), 983 / 32768)
SOFT = (HIGH[0], 65 / 32768)
ZERO = (0.0, 0.0)
QUIET = v.Verdict("quiet", 24, "quiet")


def tail(*blocks, context=BED):
    return v._observe([context, *blocks], 1, 1)


def test_ft58j_gate_and_observer_have_distinct_clocks():
    # Same indices as the native FT58-J test. Weak activity is [49, 53).
    for level, strong in [
        (native_score(0.0019), False),
        (float(np.nextafter(np.float32(0.002), np.float32(0))), False),
        (native_score(0.002), True),
        (65 / 32768, False),
        (66 / 32768, True),
    ]:
        wave = [BED] * 32 + [HIGH] * 8 + [BED] * 9 + [(HIGH[0], level)] * 4 + [BED] * 43
        native = v._observe(wave, 48, 48)
        expected = v.Verdict("continued", 3, "adjacent") if strong else QUIET
        assert native.original == native.two_of_three == expected
        assert (
            native.persistent
            == native.combined
            == (expected if strong else v.Verdict("continued", 4, "persistent"))
        )
        assert v._observe(wave, 57, 67).original == QUIET
        assert v._observe(wave[:50], 48, 48).original == ("unknown", 2, "eof")
        if strong:
            assert v._observe(wave[:51], 48, 48).original == expected
        else:
            assert v._observe(wave[:71], 48, 48).original == ("unknown", 23, "eof")
            assert v._observe(wave[:72], 48, 48).original == QUIET


def test_closing_frame_supplies_only_one_context_bit():
    voiced = (native_score(0.35), native_score(0.002))
    assert tail(voiced, context=voiced).original == ("continued", 1, "adjacent")
    result = tail(BED, HIGH, context=voiced)
    assert result.original == ("unknown", 2, "eof")
    assert result.two_of_three == result.combined == ("continued", 2, "two_of_three")
    assert tail(*([BED] * 24), context=ZERO).original == QUIET
    assert tail(SOFT, SOFT, context=SOFT).combined == ("unknown", 2, "eof")
    # The penultimate previously observed hit is unavailable to the tail.
    signal = [HIGH, BED, HIGH] + [BED] * 23
    assert v._observe(signal, 1, 2).combined == QUIET


def test_three_consecutive_low_level_hits_use_f32_inclusive_minima():
    edge = (native_score(0.90), 32 / 32768)
    assert edge[0] < 0.90
    assert tail(edge, edge, edge).persistent == ("continued", 3, "persistent")
    for wrong in (
        (float(np.nextafter(np.float32(0.90), np.float32(0))), edge[1]),
        (edge[0], 31 / 32768),
        (edge[0], native_score(0.002)),
        ZERO,
    ):
        result = tail(edge, wrong, edge, edge)
        assert result.combined == result.original == ("unknown", 4, "eof")
    assert tail(ZERO, SOFT, SOFT, SOFT).combined == ("continued", 4, "persistent")


def test_eof_digital_blank_and_final_onset_cannot_supply_quiet():
    for n in range(24):
        result = tail(*([BED] * n))
        assert result.available == n
        for name in v.POLICIES:
            assert getattr(result, name) == ("unknown", n, "eof")
    assert tail(*([BED] * 24), HIGH, HIGH).original == QUIET
    for gap in range(24):
        signal = [BED] * 24
        signal[gap] = ZERO
        assert tail(*signal).original == ("unknown", 24, "digital_blank")
    assert tail(*([BED] * 23), HIGH, HIGH).combined == ("unknown", 24, "final_voice")
    assert tail(ZERO, *([BED] * 21), HIGH, HIGH).original == (
        "continued",
        24,
        "adjacent",
    )
    # A blank can still be followed by a veto. The new spaced rule also
    # sees two high frames separated by a blank, without removing any veto.
    assert tail(HIGH, ZERO, HIGH).two_of_three == ("continued", 3, "two_of_three")


def test_monotone_earliest_verdict_against_independent_window_search():
    for seq in product((BED, HIGH, SOFT, ZERO), repeat=6):
        for suffix in ([], [BED] * 24):
            r = tail(*seq[1:], *suffix, context=seq[0])
            pair = next(
                (i for i in range(1, 6) if seq[i - 1 : i + 1] == (HIGH, HIGH)), None
            )
            spaced = next(
                (i for i in range(2, 6) if seq[i - 2] == seq[i] == HIGH), None
            )
            weak = next(
                (i for i in range(3, 6) if seq[i - 2 : i + 1] == (SOFT,) * 3), None
            )
            if not suffix:
                fallback = ("unknown", 5, "eof")
            elif ZERO in seq[1:]:
                fallback = ("unknown", 24, "digital_blank")
            else:
                fallback = QUIET
            choices = [(), (spaced,), (weak,), (spaced, weak)]
            for name, extra in zip(v.POLICIES, choices, strict=True):
                expected = min((k for k in (pair, *extra) if k), default=None)
                actual = getattr(r, name)
                if expected is None:
                    assert actual == fallback
                else:
                    assert actual[:2] == ("continued", expected)
                    prefix = tail(*seq[1 : expected + 1], context=seq[0])
                    assert getattr(prefix, name) == actual


def test_rms_matches_scalar_native_rounding_even_for_mixed_s16_frames():
    rng = np.random.default_rng(58)
    samples = rng.integers(-32768, 32768, (7, F), dtype=np.int16)
    samples[:3] = np.array([[32], [65], [66]])
    wave = samples.astype("<f4").ravel() / np.float32(32768)
    wave.flags.writeable = False
    seq = [v.timing.Frame(*([0.5] * 4))] * len(samples)
    result = v._signal(wave, seq)
    assert result == [
        (0.5, native_score(math.sqrt(sum((int(n) / 32768) ** 2 for n in row) / F)))
        for row in samples
    ]


LOW = "tune-0-001-0"
LOUD = "guard-0-015-0"
SPACED = "holdout-0-024-0"
GAP = "guard-0-018-0"
CAP = "tune-0-000-0"
OPEN = "tune-0-002-0"
TRIM = "tune-0-003-0"


def _fixture(key):
    if key in (LOW, LOUD, SPACED, GAP, TRIM):
        sig = [BED] * 96
        sig[32:40] = [HIGH] * 8
        if key == GAP:
            sig[42:44] = [(native_score(0.35), 66 / 32768)] * 2
        elif key == SPACED:
            sig[49] = sig[51] = HIGH
        elif key == TRIM:
            return sig[:49]
        else:
            sig[49:53] = [SOFT if key == LOW else HIGH] * 4
        return sig
    if key == CAP:
        return [HIGH] * 80 + [BED] * 2 + [HIGH] * 2 + [BED] * 20
    if key == OPEN:
        return [BED] * 44 + [HIGH] * 2 + [BED] * 4
    return [BED]


@pytest.fixture
def lab(tmp_path, monkeypatch):
    # Full FJ1 schedule, tiny invented PCM and a real FT57-B receipt.
    root = tmp_path.resolve()
    records = [row for split in v.bank.fj.SPLITS for row in _manifest(split)]
    frames, values = {}, {}
    for case in records:
        key = case["id"]
        signal = _fixture(key)
        n = len(signal)
        case.update(samples=n * F, onset=min(32, n - 1) * F, end=min(n, 53) * F)
        frames[key] = tuple(v.timing.Frame(vad, 0.0, 0.0, 0.0) for vad, _ in signal)
        values[key] = [rms for _, rms in signal]
    cases, proof = v.bank.fj._matrix(records)
    monkeypatch.setattr(v.bank.journey, "MATRIX", proof["matrix_sha256"])

    def tracks(path, case, scene):
        assert (path, scene) == (root, "solo")
        wave = np.repeat(np.array(values[case["id"]], dtype="<f4"), F)
        return {"escritorio": (wave, 0)}

    monkeypatch.setattr(v.bank.crops, "_tracks", tracks)
    scores = [[f.vad for f in seq] for seq in frames.values()]
    _, pcm, views = v.bank._views(root, cases, scores)
    files = v.bank._files(cases, scores, pcm, views, {}, v.bank._ledger(cases))
    v.bank.stage.store_new(root, root / v.bank.FOLDER, files)
    monkeypatch.setattr(v, "INVENTORY", sha(files[v.bank.INDEX]))
    return (root, cases, views, frames), values


def test_paired_denominators_known_clocks_and_separate_lookahead(lab):
    args, _ = lab
    _, cases, views, frames = args
    frozen = sha(encode([cases, views, frames]))
    rows = v.align(*args)
    ix = list(cases).index
    short = rows["short"]
    assert short[ix(LOW)].closed_at == 46
    assert short[ix(LOW)].persistent == ("continued", 6, "persistent")
    assert short[ix(LOUD)].original == ("continued", 5, "adjacent")
    assert short[ix(SPACED)].combined == ("continued", 6, "two_of_three")
    assert short[ix(GAP)].between == (2, True, False)
    assert short[ix(GAP)].combined == QUIET
    assert short[ix(TRIM)].available == 3
    assert short[ix(TRIM)].original == ("unknown", 3, "eof")
    assert rows["pause"][ix(LOW)].closed_at == 67
    assert rows["pause"][ix(LOW)].original == QUIET
    for name in rows:
        assert len(rows[name]) == 1204
        assert views[name][ix(CAP)][1]["closed"]
        assert rows[name][ix(CAP)] is rows[name][ix(OPEN)] is None

    report = v.report(*args)
    assert report["synthetic_only"] and not report["production_authorized_by_report"]
    assert not report["physical_actions_measured"]
    assert report["tails"] == sha(encode(rows))
    assert encode(json.loads(encode(report))) == encode(report)
    assert LOW.encode() not in encode(report) and b"Nexa" not in encode(report)
    assert sha(encode([cases, views, frames])) == frozen
    a, b = (report["views"][k] for k in ("short", "pause"))
    for profile in (a, b):
        assert profile["request"]["n"] == 222 and profile["control"]["n"] == 982
        assert profile["withdrawal"]["n"] == 32 and profile["risk_prefix"]["n"] == 68
        assert sum(g["n"] for g in profile["by_split"].values()) == 1204
        g = profile["all"]
        assert (g["n"], g["absent"], g["unclosed_cap"]) == (1204, 1197, 1)
        for name in v.POLICIES:
            assert (
                sum(g[name][k] for k in ("quiet", "continued", "unknown"))
                == g["closed"]
            )
    assert (a["all"]["closed"], b["all"]["closed"]) == (5, 4)
    assert (a["all"]["unclosed_eof"], b["all"]["unclosed_eof"]) == (1, 2)
    assert a["all"]["short_tail"] == 1
    assert a["all"]["between"]["adjacent_with_quiet_tail"] == 1
    assert b["all"]["between"]["any_voice"] == 0
    assert a["all"]["original"]["continued_at"] == {"5": 1}
    assert a["all"]["original"]["unknown_at"] == {"3": 1}
    assert a["all"]["combined"]["continued_at"] == {"5": 1, "6": 2}
    assert a["all"]["combined"]["missing_end_quiet_to_continued"] == 2
    assert a["all"]["combined"]["complete_quiet_to_continued"] == 0
    assert b["all"]["combined"]["complete_quiet"] == 3
    assert a["all"]["combined"]["quiet_to_continued"] == 2
    assert a["risk_prefix"]["two_of_three"]["quiet_to_continued"] == 1
    assert a["off_literal"]["persistent"]["quiet_to_continued"] == 1
    assert b["all"]["combined"]["quiet"] == 4


@pytest.mark.parametrize(
    "change",
    ["order", "shape", "vote", "unused", "precision", "key", "pcm", "s16", "pin"],
)
def test_invalid_or_drifted_inputs_fail_without_label_or_pcm(lab, change):
    args, levels = lab
    root, cases, views, frames = args
    if change == "order":
        args = root, cases, views, dict(reversed(list(frames.items())))
    elif change == "shape":
        views["short"].pop()
    elif change == "vote":
        # No interval changes. The VAD pin must still catch this edit.
        seq = frames[LOW]
        frames[LOW] = (*seq[:-1], seq[-1]._replace(vad=0.0))
    elif change == "unused":
        seq = frames[OPEN]
        frames[OPEN] = (*seq[:-1], seq[-1]._replace(bank=float("nan")))
    elif change == "precision":
        seq = frames[CAP]
        frames[CAP] = (*seq[:-1], seq[-1]._replace(probe=0.9))
    elif change == "key":
        views["short"][list(cases).index(LOW)][1]["key"] = "a" * 64
    elif change == "pcm":
        levels[LOW][49] = 50 / 32768
    elif change == "s16":
        levels[OPEN][0] = 0.0001
    else:
        (root / v.bank.FOLDER / v.bank.INDEX).write_bytes(b"{}")
    with pytest.raises(Invalid) as error:
        v.report(*args)
    assert LOW not in str(error.value) and "Nexa" not in str(error.value)
