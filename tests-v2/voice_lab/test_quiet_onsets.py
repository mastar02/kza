"""QD6 boundary, transition and replay checks on synthetic doubles only."""

from copy import deepcopy

import numpy as np
import pytest

import quiet_onsets as q
from experiment import Invalid
from test_quiet_floor import Front, heads
from test_quiet_tones import FakeVad

S = q.t.Scene(1000, 22, "steady", 0)
STEP = q.Case("seen", "white", "step", S)
FADE = STEP._replace(edge="fade")


def tones():
    return [s for s in q.t.grid() if s.level == 22 and s.hz in q.BELOW][:22]


def scores(n=q.N):
    return {k: np.zeros(n, dtype="<f4") for k in q.PENDING}


def packed(values):
    return {k: x[q.PENDING[k] :].tobytes().hex() for k, x in values.items()}


def reference():
    hot = tones()
    cold = {}
    signals = hot + [s._replace(hz=q.BELOW[s.hz]) for s in hot]
    signals.extend(q.t.Scene(0, level, bg, 0) for bg, level in q.FLOORS.items())
    for scene in signals:
        s = q.t.waveform(scene)
        pcm = s.astype("<f4") / 32768
        raw = scores(q.t.FRAMES)
        if scene in hot:
            raw["primary"][15] = 1.0
        p = packed(raw)
        vad = p.pop("vad")
        record = {"vad": vad, **{arm: p for arm in q.t.ARMS}}
        cold[scene] = dict(
            s16=q.t.q.qf._sha(s), trace=record, events=q.t.evaluate(record, pcm)
        )
    return cold


def test_matched_grid_budget_and_negative_controls():
    c = q.grid(tones())
    assert len(c) == 421
    assert sum(case.kind == "seen" for case in c) == 132
    assert len({case.tone for case in c if case.kind == "shift"}) == 22
    assert {case.tone.hz for case in c if case.kind == "shift"} == {1037, 3037, 7087}
    assert {case.tone.hz for case in c if case.kind == "neighbor"} == {733, 2700, 6000}
    assert [case.background for case in c[:3]] == ["zero", "white", "mains"]


def test_no_control_or_late_crossing_can_be_selected():
    cold = reference()
    assert q.positives(cold) == tones()
    cold[S]["events"]["primary"]["arms"]["A"]["bands"]["all"]["first"] = 19
    with pytest.raises(Invalid, match="selection"):
        q.positives(cold)


def test_step_and_fade_have_exact_context_and_suffix():
    floors = q.backgrounds()
    step = q.mixture(STEP, floors)
    ramp = q.mixture(FADE, floors)
    base = floors["white"]
    stop = q.START + q.FADE * q.FRAME
    assert q.frozen_at(base) is None
    np.testing.assert_array_equal(step[: q.START], base[: q.START])
    np.testing.assert_array_equal(ramp[: q.START + 1], base[: q.START + 1])
    np.testing.assert_array_equal(ramp[stop - 1 :], step[stop - 1 :])
    u = stop - 257
    w = np.sin(np.pi * (u - q.START) / (stop - q.START - 1) / 2) ** 2
    assert ramp[u] == round(w * int(step[u]) + (1 - w) * int(base[u]))
    assert not np.array_equal(ramp[q.START : stop], step[q.START : stop])
    assert q.frozen_at(step) is None
    assert q.frozen_at(q.mixture(q.Case("long", "tone", "none", S), floors)) == 75
    assert q.frozen_at(floors["zero"]) == 75


@pytest.mark.parametrize("edge", q.EDGES)
@pytest.mark.parametrize("head", q.t.GATES)
def test_history_and_exact_memory_bound_are_both_checked(edge, head):
    case = STEP._replace(edge=edge)
    floors = q.backgrounds()
    wave = q.mixture(case, floors)
    ref = {S: scores()}
    now = scores()
    boundary = q.HISTORY + case.ramp + q.t.q.BOUND[head] - 1
    now[head][boundary - 1] = 1
    now["vad"][boundary] = 0.8

    def check():
        q.check_transition(case, wave, now, floors["white"], scores(), ref)

    check()
    now[head][boundary] = -0.0
    with pytest.raises(Invalid, match="convergence"):
        check()
    now["vad"][q.HISTORY - 1] = 0.4
    with pytest.raises(Invalid, match="history"):
        check()
    now["vad"][q.HISTORY - 1] = 0
    wave[q.START + case.ramp * q.FRAME] += 1
    with pytest.raises(Invalid, match="tone"):
        check()


def test_fresh_onset_uses_first_absolute_and_real_previous_frame():
    s = scores()
    s["primary"][[63, 64, 65, 97, 130]] = 1
    info = q.profile(s["primary"], 0.4, 26, np.full(q.N, 50))
    assert info["first"] == 64 and info["carried"]
    assert info["highs"] == [1, 2, 34, 67] and info["rises"] == [34, 67]
    assert info["rises_after32"] == [67]
    assert info["rises_after_memory"] == [34, 67]


def event(primary=(65,), probe=(), vad=(), control=False, case=STEP):
    wave = q.mixture(
        case, {"white": np.resize(np.arange(47, dtype="<i2"), q.N * q.FRAME)}
    )
    s = scores()
    s["primary"][np.array(primary, dtype=int) - 1] = np.float32(0.4)
    s["probe"][np.array(probe, dtype=int) - 1] = np.float32(0.9)
    s["vad"][np.array(vad, dtype=int) - 1] = np.float32(0.2)
    background = scores()
    background["primary"][-1] = float(control)
    return q.events(case, wave, wave.astype("<f4") / 32768, s, background)


def test_first_high_vetoes_and_inclusive_quiet_boundaries():
    assert event(vad=(50,))["witness"]
    assert event(vad=(50,))["first_level"]["run"] == 15
    assert not event(vad=(51,))["witness"]
    assert not event(vad=(65,))["witness"]
    assert not event(primary=(16, 65))["new"]
    assert not event(primary=(64, 65))["new"]
    assert not event(primary=(65, 116), vad=(65,))["witness"]
    assert not event(control=True)["new"]
    assert not event(probe=(136,))["witness"]
    assert event(probe=(136,))["new"]
    assert not event(primary=())["new"]
    assert event(primary=(90,))["settled"]
    assert not event(primary=(97,), case=FADE)["settled"]
    assert event(primary=(98,), case=FADE)["settled"]


def test_warm_pattern_requires_two_nonzero_frequencies_and_backgrounds():
    def row(hz, bg):
        return dict(
            case=dict(
                kind="seen", background=bg, origin_hz=hz, edge="step", tone=S._asdict()
            ),
            events=event(),
        )

    a, b = row(1000, "white"), row(3000, "mains")
    for second in (row(3000, "zero"), row(1000, "mains"), row(3000, "white")):
        assert not q.summarize([a, second])["criteria"]["seen"]["warm_pattern"]
    groups = q.summarize([a, b])
    assert groups["criteria"]["seen"]["warm_pattern"]
    assert not groups["criteria"]["neighbor"]["warm_pattern"]
    assert groups["groups"]["transitions"]["new"] == 2


@pytest.mark.parametrize("key", q.PENDING)
def test_trace_rejects_malformed_length_nan_and_missing_channels(key):
    bad = packed(scores())
    bad[key] = bad[key][:-1]
    with pytest.raises(Invalid, match="format"):
        q.decode(bad)
    bad[key] = "0000c07f" + bad[key][7:]
    with pytest.raises(Invalid, match="range"):
        q.decode(bad)
    del bad[key]
    with pytest.raises(Invalid, match="keys"):
        q.decode(bad)


def test_one_pass_across_boundary_even_for_silero():
    class Continuous(FakeVad):
        def run(self, outputs, feed):
            assert feed["state"][0, 0, 0] == self.calls
            self.calls += 1
            return np.asarray([0.3], np.float32), feed["state"] + 1

    vad, stream = Continuous(), Front()
    pcm = q.mixture(FADE, q.backgrounds()).astype("<f4") / 32768
    bits = q.t.vad.silero(Continuous(), pcm)
    assert len(bits) == 136
    assert all(type(x) is int and x == 0x3E99999A for x in bits)
    trace = q.infer_one(pcm, (vad, stream, heads()))
    assert trace["vad"] == "9a99993e" * 136
    observed = q.decode(trace)
    assert vad.calls == 340 and stream.calls == [136]
    assert np.all(observed["vad"] == np.float32(0.3))


def test_complete_grid_replay_integrity_and_budget(monkeypatch):
    cold = reference()
    hot = {cold[s]["s16"] for s in tones()}

    def fake(pcm, _):
        trace = scores()
        n = (pcm[: q.t.SAMPLES] * 32768).astype("<i2")
        if q.t.q.qf._sha(n) in hot:
            trace["primary"][15] = 1
        return packed(trace)

    monkeypatch.setattr(q, "infer_one", fake)
    result = q.campaign(cold, model="double")
    assert result["calls_onnx"] == 361218
    assert result["frames"] == 57256
    assert result["groups"]["transitions"]["waves"] == 396
    assert result["groups"]["long"]["primary_early"] == 22
    assert result["groups"]["all"]["witness"] == 0
    rows = deepcopy(result["rows"])
    assert q.sealed.encode(result) == q.sealed.encode(q.campaign(cold, saved=rows))
    with pytest.raises(Invalid, match="mode"):
        q.campaign(cold, saved=rows[1:])
    rows[0]["events"]["new"] = True
    with pytest.raises(Invalid, match="saved_row"):
        q.campaign(cold, saved=rows)
    rows[0]["trace"]["vad"] = "0000803f" * q.N
    with pytest.raises(Invalid, match="cold_control"):
        q.campaign(cold, saved=rows)
