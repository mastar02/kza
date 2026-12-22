"""Independent scalar oracle and synthetic edge cases for AG350."""

import struct
from fractions import Fraction
from random import Random

import pytest
from experiment import Invalid
from gain_frames import render

N = 1280
WIDTH = N * 2


def _frame(*values):
    return struct.pack(f"<{len(values)}h", *values).ljust(WIDTH, b"\0")


def _samples(raw):
    return struct.unpack(f"<{len(raw) // 2}h", raw)


def _oracle(pcm, level, profile):
    """Exact scalar fractions, no array arithmetic or rolling state."""
    plain = list(_samples(pcm))
    if level == "weak":
        plain = [round(Fraction(x, 8)) for x in plain]
    gained = []
    boosted = changed = 0
    for i in range(0, len(plain), N):
        source = plain[i : i + N]
        context = plain if profile == "global" else plain[max(i - 6 * N, 0) : i + N]
        peak = max(map(abs, context))
        gain = Fraction(1)
        if profile != "plain":
            gain = max(1, min(4, Fraction(24576, peak or 1)))
        out = [round(x * gain) for x in source]
        boosted += gain > 1
        changed += out != source
        gained.extend(out)
    return struct.pack(f"<{len(gained)}h", *gained), dict(
        frames=len(plain) // N,
        samples=len(plain),
        boosted_frames=boosted,
        changed_frames=changed,
        changed_samples=sum(a != b for a, b in zip(plain, gained, strict=True)),
        rails_before=sum(abs(x) >= 32441 for x in plain),
        rails_after=sum(abs(x) >= 32441 for x in gained),
        saturated_before=sum(x in (-32768, 32767) for x in plain),
        saturated_after=sum(x in (-32768, 32767) for x in gained),
        peak_before=max(map(abs, plain)),
        peak_after=max(map(abs, gained)),
    )


@pytest.mark.parametrize("level", ["native", "weak"])
@pytest.mark.parametrize("profile", ["plain", "local", "global"])
def test_random_signed_frames_match_scalar_fractions_and_exact_counter_schema(
    level, profile
):
    rng = Random(350)
    peaks = [
        0,
        1,
        6143,
        6144,
        6145,
        16384,
        17777,
        24575,
        24576,
        24577,
        32440,
        32441,
        32767,
        32768,
    ]
    pcm = b"".join(
        _frame(-p, *(rng.randint(-p, min(p, 32767)) for _ in range(N - 1)))
        for p in peaks + peaks[::-1]
    )
    actual = render(pcm, level, profile)
    assert actual == _oracle(pcm, level, profile)
    raw, stats = actual
    assert type(raw) is bytes and len(raw) == len(pcm)
    assert type(stats) is dict and all(
        type(x) is int and x >= 0 for x in stats.values()
    )
    assert stats["rails_after"] == stats["rails_before"]
    assert stats["saturated_after"] == stats["saturated_before"]


@pytest.mark.parametrize("profile", ["local", "global"])
def test_halfway_values_round_to_even_with_both_signs(profile):
    pcm = _frame(1, -1, 3, -3, 5, -5, 7, -7, 16384, -16384)
    # Peak 16384 implies gain 3/2. The tie alternates sides with parity.
    actual, stats = render(pcm, "native", profile)
    assert actual == _frame(2, -2, 4, -4, 8, -8, 10, -10, 24576, -24576)
    assert (stats["boosted_frames"], stats["changed_samples"]) == (1, 10)
    weak = _frame(4, -4, 12, -12, 20, -20, 28, -28, 36, -36)
    assert render(weak, "weak", "plain")[0] == _frame(0, 0, 2, -2, 2, -2, 4, -4, 4, -4)
    # Round the level before gain, never replace the two operations by /2.
    out, stats = render(weak, "weak", profile)
    assert out == _frame(0, 0, 8, -8, 8, -8, 16, -16, 16, -16)
    assert (stats["peak_before"], stats["peak_after"], stats["changed_samples"]) == (
        4,
        16,
        8,
    )


def test_entire_s16_domain_at_weak_level_has_one_maximal_gain():
    values = range(-32768, 32768)
    pad = (-len(values)) % N
    raw = struct.pack("<65536h", *values) + bytes(2 * pad)
    plain = render(raw, "weak", "plain")
    assert plain == _oracle(raw, "weak", "plain")
    assert plain[1]["changed_samples"] == plain[1]["changed_frames"] == 0
    assert plain[1]["peak_before"] == 4096
    local = render(raw, "weak", "local")
    assert local == render(raw, "weak", "global") == _oracle(raw, "weak", "local")
    assert local[1]["boosted_frames"] == len(raw) // WIDTH
    assert local[1]["peak_after"] == 16384


@pytest.mark.parametrize("level", ["native", "weak"])
def test_every_local_prefix_is_independent_of_future_frames_and_previous_calls(level):
    pcm = b"".join(
        _frame(x, -3) for x in (13, 8001, 25000, 1, 2, 3, 4, 5, 6, 7, 8, 9, -32768)
    )
    out, _ = render(pcm, level, "local")
    for edge in range(WIDTH, len(pcm) + 1, WIDTH):
        prefix, stats = render(pcm[:edge], level, "local")
        assert prefix == out[:edge]
        assert render(pcm[:edge] + _frame(32767), level, "local")[0][:edge] == prefix
        assert (prefix, stats) == _oracle(pcm[:edge], level, "local")
    if level == "native":
        assert render(pcm, level, "global")[0] == pcm
        assert render(pcm[:WIDTH], level, "global")[0] != pcm[:WIDTH]


def test_local_window_counts_current_and_exactly_six_earlier_plain_peaks():
    loud = _frame(-32768)
    small = _frame(8192)
    out, stats = render(loud + small * 9, "native", "local")
    # The peak expires at index 7. Boosted samples must not feed back.
    assert out == loud + small * 6 + _frame(24576) * 3
    assert (
        stats["boosted_frames"],
        stats["changed_frames"],
        stats["changed_samples"],
    ) == (3, 3, 3)
    assert render(small, "native", "local")[0] == _frame(24576)


@pytest.mark.parametrize("profile", ["local", "global"])
@pytest.mark.parametrize("peak", [6143, 6144, 6145, 17071, 24575, 24576, 24577])
def test_per_frame_gain_boundaries_and_noninteger_factors(profile, peak):
    pcm = _frame(1, 10, 101, -1000, 3001, -peak)
    out, stats = render(pcm, "native", profile)
    assert (out, stats) == _oracle(pcm, "native", profile)
    assert stats["boosted_frames"] == int(peak < 24576)
    expected = min(4 * peak, 24576) if peak < 24576 else peak
    assert stats["peak_after"] == expected


def test_last_sample_sets_gain_for_the_whole_current_frame_only():
    # Just below unity's boundary, low samples round back to themselves.
    x = _frame(1)[:-2] + struct.pack("<h", 24575)
    raw = x + _frame(-1) + _frame(-32768)
    actual, stats = render(raw, "native", "local")
    assert actual == x[:-2] + struct.pack("<h", 24576) + raw[WIDTH:]
    assert (
        stats["boosted_frames"],
        stats["changed_frames"],
        stats["changed_samples"],
    ) == (2, 1, 1)
    assert render(raw, "native", "global")[0] == raw


@pytest.mark.parametrize("profile", ["plain", "local", "global"])
def test_rails_count_samples_at_both_signed_limits_and_preserve_raw_bytes(profile):
    pcm = _frame(-32768, 32767, -32767, 32441, -32441, 32440, -32440, 0)
    out, s = render(pcm, "native", profile)
    assert pcm == out
    for side in ("before", "after"):
        assert (s["rails_" + side], s["saturated_" + side], s["peak_" + side]) == (
            5,
            2,
            32768,
        )
    assert s["changed_samples"] == s["changed_frames"] == s["boosted_frames"] == 0


@pytest.mark.parametrize("level", ["native", "weak"])
@pytest.mark.parametrize("profile", ["plain", "local", "global"])
def test_zero_gain_accounting_depends_on_factor_not_changed_samples(level, profile):
    out, s = render(bytes(WIDTH * 2), level, profile)
    assert out == bytes(WIDTH * 2)
    assert s["boosted_frames"] == (0 if profile == "plain" else 2)
    assert s["changed_samples"] == s["changed_frames"] == 0


@pytest.mark.parametrize(
    "bad",
    [
        None,
        False,
        123,
        "marker",
        b"",
        bytes(WIDTH - 2),
        bytes(WIDTH - 1),
        bytes(WIDTH + 1),
        bytes(WIDTH + 2),
        bytearray(WIDTH),
        memoryview(bytes(WIDTH)),
    ],
)
def test_invalid_pcm_is_rejected_without_input_text(bad):
    with pytest.raises(Invalid, match="^ag350_pcm$"):
        render(bad, "native", "local")


@pytest.mark.parametrize(
    "bad", [None, True, 0, ["marker"], b"local", "marker", "local ", "Native"]
)
def test_invalid_option_is_rejected_without_input_text(bad):
    raw = _frame(11)
    with pytest.raises(Invalid, match="^ag350_level$"):
        render(raw, bad, "plain")
    with pytest.raises(Invalid, match="^ag350_profile$"):
        render(raw, "native", bad)
