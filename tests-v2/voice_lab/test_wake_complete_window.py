"""WN5-E. Artificial ramps and scheduled Silero outputs, without any weights."""

import numpy as np
import pytest

from experiment import Invalid
import wake_complete_window as w

F, B = 1280, 512
STRONG = np.float32(0.35)
ACTIVE = np.float32(0.20)
QUIET = np.nextafter(ACTIVE, np.float32(0))


def _ramp(n):
    return np.arange(n, dtype="<i2").tobytes()


def _last(frame):
    return ((frame + 1) * F) // B - 1


class Script:
    """Key peaks by block rather than by the frame under test."""

    def __init__(self, blocks, limit, source=None):
        self.blocks = blocks
        self.limit = limit
        self.source = source
        self.calls = 0

    def run(self, outputs, feeds):
        i = self.calls
        assert i < self.limit, "read beyond the decision"
        self.calls += 1
        assert outputs == ["output", "stateN"]
        assert set(feeds) == {"input", "state", "sr"}
        if self.source is not None:
            assert feeds["sr"].shape == () and feeds["sr"].dtype == np.int64
            assert feeds["sr"] == 16000
            assert feeds["state"].shape == (2, 1, 128)
            assert feeds["state"].dtype == np.float32 and (feeds["state"] == i).all()
            feed = feeds["input"]
            assert feed.dtype == np.float32 and feed.shape == (1, 576)
            assert np.array_equal(feed[0], self.source[i * B : i * B + 576])
        return np.array([[self.blocks.get(i, 0)]], np.float32), feeds["state"] + 1


def _script(n, peaks, consumed):
    vad = Script({_last(i): v for i, v in peaks.items()}, consumed * F // B)
    trace, clip = w.window(vad, _ramp(n * F))
    assert trace["consumed"] == consumed and vad.calls == vad.limit
    assert trace["reason"] in w.REASONS
    assert (trace["result"] == "closed") == (clip is not None)
    if clip is None:
        assert trace["end"] is None and trace["result"] == "abstain"
    return trace, clip


def test_block_ownership_every_hf5_position_and_half_block_remainder():
    n = 25 * F
    raw = _ramp(n)
    pcm = np.frombuffer(raw, dtype="<i2")
    for i in range(n // B + 1):
        blocks = {i: STRONG}
        witness = Script(blocks, n // B)
        trace, clip = w.window(witness, raw)
        ref = w.front._first(Script(blocks, n // B), pcm)
        peaks = w.front.hf.peaks(Script(blocks, n // B), pcm)
        np.testing.assert_array_equal(
            list(w._peaks(Script(blocks, n // B), pcm)), peaks
        )
        assert trace["first"] == ref == (((i + 1) * B - 1) // F if i < n // B else None)
        assert trace["reason"] == ("sparse" if i < n // B else "no_vad")
        assert trace["voiced"] == int(i < n // B) and clip is None
        assert witness.calls * B == n - 256


@pytest.mark.parametrize("f", [0, 1, 3, 7, 114])
def test_exact_trace_cold_context_three_frame_tail_and_invisible_suffix(f):
    raw = _ramp((f + 51) * F)
    source = np.frombuffer(raw, dtype="<i2").astype("<f4") / np.float32(32768)
    source[0] = -1
    raw = b"\x00\x80" + raw[2:]
    consumed = f + 27
    blocks = {_last(i): STRONG for i in range(f, f + 3)}
    blocks[_last(f + 27)] = STRONG
    vad = Script(blocks, consumed * F // B, np.pad(source, (64, 0)))
    trace, clip = w.window(vad, raw)
    assert vad.calls == vad.limit
    left = max(f - 3, 0)
    assert trace == dict(
        first=f,
        start=left,
        last=f + 2,
        close=f + 14,
        decision=f + 26,
        end=f + 6,
        voiced=3,
        consumed=consumed,
        samples=len(source),
        pad=0,
        extra=0,
        result="closed",
        reason="ok",
    )
    assert clip.dtype == np.float32 and clip.flags.owndata and clip.base is None
    np.testing.assert_array_equal(clip, source[left * F : (f + 6) * F])
    alternate = raw[: consumed * F * 2] + b"\xff" * (len(raw) - consumed * F * 2)
    repeated, other = w.window(Script(blocks, vad.limit), alternate)
    assert repeated == trace
    np.testing.assert_array_equal(other, clip)


def test_distinct_frames_count_and_quiet_before_the_third_cannot_close():
    # Blocks 2, 3 and 4 all end in the second frame.
    raw = _ramp(65 * F)
    blocks = {i: STRONG for i in (2, 3, 4, _last(2))}
    trace, clip = w.window(Script(blocks, len(raw) // (2 * B)), raw)
    assert trace["first"] == 1 and trace["voiced"] == 2 and trace["reason"] == "sparse"
    assert trace["close"] is None and clip is None
    blocks[_last(40)] = STRONG
    trace, clip = w.window(Script(blocks, len(raw) // (2 * B)), raw)
    assert trace["first"] == 1 and trace["last"] == 40 and trace["voiced"] == 3
    assert trace["close"] == 52 and trace["decision"] == 64
    assert len(clip) == 44 * F


@pytest.mark.parametrize(
    "pos,peak,decision,last,reason",
    [
        (14, QUIET, 26, 2, "ok"),
        (14, ACTIVE, 38, 14, "ok"),
        (14, np.nextafter(STRONG, np.float32(0)), 38, 14, "ok"),
        (15, ACTIVE, 15, 2, "continued"),
        (26, ACTIVE, 26, 2, "continued"),
        (26, STRONG, 26, 2, "continued"),
        (27, STRONG, 26, 2, "ok"),
    ],
)
def test_before_close_restarts_quiet_after_close_only_vetoes(
    pos, peak, decision, last, reason
):
    hits = {
        0: STRONG,
        1: STRONG,
        2: STRONG,
        pos: peak,
        42: STRONG,
        43: STRONG,
        44: STRONG,
    }
    trace, _ = _script(80, hits, decision + 1)
    assert trace["first"] == 0 and trace["decision"] == decision
    assert trace["last"] == last and trace["close"] == last + 12
    assert trace["voiced"] == 3 + int(pos <= decision and peak >= STRONG)
    assert trace["reason"] == reason


@pytest.mark.parametrize(
    "n,reason",
    [
        (3, "no_close"),
        (14, "no_close"),
        (15, "short_guard"),
        (26, "short_guard"),
        (27, "ok"),
    ],
)
def test_exact_end_of_input(n, reason):
    trace, _ = _script(n, dict.fromkeys(range(3), STRONG), n)
    assert trace["reason"] == reason and trace["decision"] == n - 1
    assert trace["close"] == (14 if n >= 15 else None)


@pytest.mark.parametrize("f", [0, 1, 8, 17])
@pytest.mark.parametrize(
    "duration,reappears,reason",
    [
        (76, False, "ok"),
        (76, True, "continued"),
        (77, False, "deadline"),
        (100, False, "deadline"),
    ],
)
def test_last_budget_frame_resolves_before_expiry(f, duration, reappears, reason):
    hits = dict.fromkeys(range(f, f + duration), STRONG)
    if reappears:
        hits[f + 99] = ACTIVE
    trace, _ = _script(f + 130, hits, f + 100)
    assert (
        trace["first"] == f
        and trace["decision"] == f + 99
        and trace["reason"] == reason
    )
    assert trace["end"] == (f + 79 if reason == "ok" else None)
    assert trace["consumed"] * F // B - f * F // B == 250


def test_no_rearming_or_deadline_extension_by_fit():
    for n, reason in ((99, "sparse"), (100, "deadline")):
        trace, _ = _script(n, {0: STRONG}, n)
        assert trace["reason"] == reason
    blocks = {_last(i): STRONG for i in range(77)}
    trace, clip = w.window(Script(blocks, 250), _ramp(77 * F), fit=True)
    assert trace["consumed"] == 100 and trace["reason"] == "deadline" and clip is None


@pytest.mark.parametrize("missing", [0, 1, 511, 1279])
def test_only_fit_can_add_silence_and_reports_every_pad(missing):
    n = 3 * F - missing
    raw = _ramp(n)
    blocks = {_last(i): STRONG for i in range(3)}
    source = np.frombuffer(raw, dtype="<i2").astype("<f4") / np.float32(32768)
    vad = Script(blocks, 27 * F // B, np.pad(source, (64, missing + 32 * F)))
    trace, clip = w.window(vad, raw, fit=True)
    assert trace["samples"] == n and trace["extra"] == 32 and trace["pad"] == missing
    assert trace["consumed"] == 27 and trace["result"] == "closed"
    np.testing.assert_array_equal(clip, np.pad(source, (0, 6 * F - n)))
    if missing:
        with pytest.raises(Invalid, match="wn5e_pcm"):
            w.window(None, raw)
    else:
        external, none = w.window(Script(blocks, 3 * F // B), raw)
        assert none is None and external["reason"] == "no_close"


@pytest.mark.parametrize(
    "fit,samples,calls", [(False, 1024 * F, 2560), (True, 320000, 705)]
)
def test_no_crossing_exhausts_only_the_admitted_pcm(fit, samples, calls):
    vad = Script({}, calls)
    trace, clip = w.window(vad, bytes(2 * samples), fit=fit)
    assert vad.calls == calls and clip is None
    assert trace["reason"] == "no_vad" and trace["voiced"] == 0
    assert all(
        trace[k] is None for k in ("first", "start", "last", "close", "decision", "end")
    )
    with pytest.raises(Invalid, match="wn5e_pcm"):
        w.window(None, bytes(2 * (samples + F)), fit=fit)


def test_bad_api_input_cannot_be_a_valid_abstention():
    for raw, fit in (
        (None, False),
        (b"", True),
        (b"1", True),
        (bytes(F * 2), 0),
        (bytearray(F * 2), False),
        (bytes(640002), True),
    ):
        with pytest.raises(Invalid, match="wn5e_pcm"):
            w.window(None, raw, fit=fit)


@pytest.mark.parametrize(
    "fault", ["shape", "dtype", "nan", "high", "negative", "state", "missing"]
)
def test_invalid_final_silero_response_cannot_certify_the_guard(fault):
    class Bad(Script):
        def run(self, outputs, feeds):
            score, state = super().run(outputs, feeds)
            if self.calls == self.limit:
                if fault == "missing":
                    return None
                if fault == "shape":
                    score = score[0]
                elif fault == "dtype":
                    state = state.astype(np.float64)
                elif fault == "state":
                    state[0, 0, 11] = np.inf
                else:
                    score[0, 0] = {"nan": np.nan, "high": 1.01, "negative": -0.01}[
                        fault
                    ]
            return score, state

    vad = Bad({_last(i): STRONG for i in range(3)}, 27 * F // B)
    with pytest.raises(Invalid, match="wn5e_vad"):
        w.window(vad, _ramp(27 * F))
    assert vad.calls == vad.limit
