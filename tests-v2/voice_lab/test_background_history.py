"""CM1019. Phase, context, state, timing and receipts for synthetic Silero trials."""

from types import SimpleNamespace

import numpy as np
import pytest

import background_history as h
import causal_voice
from experiment import Invalid

F = 1280


def samples(n=8):
    # Every index is identifiable, including the last unscored half-window.
    return (np.arange(n * F, dtype=np.float32) + 1) / np.float32(32768)


class Recording:
    """Supply a step as in trial_voice, without loading a model."""

    _scalar = True
    _session = None

    def __init__(self):
        self._voice = self
        self.seen = []

    def _step(self, session, inputs, stop):
        assert session is None and not stop()
        assert inputs["sr"].shape == () and inputs["sr"].item() == 16000
        buf, state = inputs["input"], inputs["state"]
        assert buf.shape == (1, 576) and state.shape == (2, 1, 128)
        assert state.dtype == buf.dtype == np.float32
        assert np.all(state == len(self.seen))
        self.seen.append(buf[0].copy())
        state += 1
        return len(self.seen) / 32


@pytest.mark.parametrize("frame", [1, 2, 3, 4])
@pytest.mark.parametrize("n", [1, 2, 3])
@pytest.mark.parametrize(
    "arm", ["phase", "edge", "pre1", "pre2", "pre4", "pre8", "pre16"]
)
def test_real_edge_belongs_to_its_final_frame(frame, n, arm):
    reader = Recording()
    pcm = samples()
    saved = pcm.copy()
    start, stop = frame * F, (frame + n) * F
    result = h._history(reader, pcm, start, stop, arm)
    assert np.array_equal(pcm, saved)
    initial = max(0, frame - (int(arm[3:]) if arm.startswith("pre") else 0)) * F
    offset = initial // 512 * 512
    assert result == tuple(
        (end - offset) // 512 / 32 for end in range(start + F, stop + 1, F)
    )
    assert len(reader.seen) == (stop - offset) // 512
    for i, chunk in enumerate(reader.seen):
        a = offset + i * 512
        # Phase alone knows no signal before start. Other arms use local
        # PCM context without the recurrent state of the missing history.
        expected = np.zeros(576, np.float32)
        left = max(a - 64, 0, start if arm == "phase" else 0)
        expected[left - (a - 64) :] = pcm[left : a + 512]
        assert np.array_equal(chunk, expected)


@pytest.mark.parametrize(
    "a,b,arm",
    [
        (0, 0, "phase"),
        (1, F, "phase"),
        (-F, F, "edge"),
        (0, F + 640, "phase"),
        (0, 10 * F, "edge"),
        (0, F, "pre0"),
        (0, F, True),
        (False, F, "pre1"),
        (0, float(F), "phase"),
    ],
)
def test_refuse_bad_windows(a, b, arm):
    with pytest.raises(Invalid, match="cm1019_window"):
        h._history(Recording(), samples(), a, b, arm)


def test_vote_identity_and_sustained_are_different():
    pcm = np.zeros(6 * F, dtype=np.float32)
    pcm[2 * F :] = np.float32(197 / 32768)
    live = (0.5, 0.1, 0.5, 0.5, 0.5, 0.49)
    cold = (0.1, 0.5, 0.49, 0.5, 0.5, 0.5)
    a = h._votes(pcm, live)
    b = h._votes(pcm, cold)
    assert a == ((True, False, True, True, True, False), 3, 3)
    assert b == ((False, True, False, True, True, True), 3, 3)
    assert h._contrast(a, b) == dict(
        clips=1,
        frames=6,
        flips=4,
        different_mask=1,
        different_count=0,
        changed_zero=0,
        fewer=0,
        more=0,
        changed_sustained=0,
        delta=0,
    )
    q = h._votes(pcm, (0.501, 0.49, 0.49, 0.49, 0.49, 0.49))
    assert q[1:] == (0, 0) and h._contrast(a, q)["changed_sustained"] == 1
    assert h._contrast(q, h._votes(pcm, (0.1,) * 6))["changed_zero"] == 1
    assert h._votes(pcm, (0.49, 0.49, 0.5, 0.1, 0.5, 0.5))[1:] == (3, 2)


def test_counts_cannot_replace_a_correct_mask_length():
    s = samples(3)
    with pytest.raises(Invalid, match="cm1019_size"):
        h._votes(s, (0.1, 0.1))
    with pytest.raises(Invalid, match="cm1019_size"):
        h._votes(s[:-1], (0.1, 0.1, 0.1))


def test_full_history_must_recover_native_scores_even_when_votes_are_identical():
    r = Recording()
    r.peaks = lambda _: (2 / 32,)
    r._measure = lambda *a: SimpleNamespace(frames=1, voiced=0, strong=0, longest=0)
    with pytest.raises(Invalid, match="cm1019_parity"):
        h._measure(r, samples(1), (0.07,), 0, F, False)


def test_wrong_trial_frame_count_is_rejected():
    r = Recording()
    r.peaks = lambda _: (2 / 32,)
    r._measure = lambda *a: SimpleNamespace(frames=2, voiced=0, strong=0, longest=0)
    with pytest.raises(Invalid, match="cm1019_trial"):
        h._measure(r, samples(1), (2 / 32,), 0, F, False)


def test_native_pcm_contract_rejects_non_s16():
    s = samples(1)
    s[1] = 1e-6
    with pytest.raises(ValueError, match="ft56v_pcm"):
        causal_voice._validate(s)


@pytest.fixture
def replica(monkeypatch):
    wave = samples(2)
    clip = dict(start=0, end=F, kind=1)
    raw = (wave * 32768).astype("<i2").tobytes()
    key = "synthetic-a"
    native = (SimpleNamespace(vad=2 / 32), SimpleNamespace(vad=5 / 32))
    fake = SimpleNamespace(
        cases={key: {}},
        waves={key: raw},
        frames={key: native},
        events={"normal": {key: {"clips": [clip]}}},
        binding=lambda: h._BANK,
    )
    monkeypatch.setattr(h, "_source", lambda root: fake)
    monkeypatch.setattr(
        h.bg.frames, "measure", lambda *a: dict(partial=False, ambiguous=False)
    )
    monkeypatch.setattr(h.bg.panel, "_groups", lambda *a: ("all", "requests"))

    class Reader:
        def __init__(self, root):
            self._voice = Recording()
            self._session = None
            self._scalar = True
            self._voice._measure = lambda *a: SimpleNamespace(
                frames=1, voiced=0, strong=0, longest=0
            )

        def peaks(self, pcm):
            return (2 / 32, 5 / 32)[: len(pcm) // F]

    monkeypatch.setattr(h.causal, "Reader", Reader)
    return fake


def test_a_missing_case_fails_even_if_all_measured_scores_agree(replica, tmp_path):
    # Fake steps must reset like the model, not count calls between arms.
    def step(self, session, inputs, stop):
        inputs["state"] += 1
        return float(inputs["state"][0, 0, 0]) / 32

    import unittest.mock

    with (
        unittest.mock.patch.object(Recording, "_step", step),
        pytest.raises(Invalid, match="cm1019_inventory"),
    ):
        h._pass(tmp_path, False)


def test_missing_delivery_still_requires_full_native_parity(replica, tmp_path):
    k = next(iter(replica.cases))
    replica.events["normal"][k]["clips"] = []
    replica.frames[k][-1].vad += 1e-6
    with pytest.raises(Invalid, match="cm1019_native"):
        h._pass(tmp_path, True)


@pytest.mark.parametrize("why", ["partial", "ambiguous"])
def test_drop_or_fill_incomplete_clips_is_forbidden(
    replica, tmp_path, monkeypatch, why
):
    monkeypatch.setattr(
        h.bg.frames,
        "measure",
        lambda *a: {k: k == why for k in ("partial", "ambiguous")},
    )
    with pytest.raises(Invalid, match="cm1019_clip"):
        h._pass(tmp_path, False)


@pytest.mark.parametrize("mismatch", ["score", "reload", "ok"])
def test_reopen_and_direction_are_both_checked(tmp_path, monkeypatch, mismatch):
    calls = []

    def trial(root, reverse):
        calls.append(reverse)
        return dict(
            groups={},
            observations_sha256=("b" if mismatch == "score" and reverse else "a") * 64,
        )

    monkeypatch.setattr(h, "_pass", trial)
    monkeypatch.setattr(h.bg.inputs, "prepare", lambda _: object())
    if mismatch == "ok":
        monkeypatch.setattr(h, "_source", lambda p: calls.append("reopen"))
        r = h.evaluate(tmp_path)
        assert r["synthetic_only"] and r["reverse_equal"]
        assert (
            not r["independent_validation"]
            and not r["production_authorized_by_report"]
            and not r["physical_actions_measured"]
        )
        assert calls == [False, True, "reopen"]
    else:
        with pytest.raises(
            Invalid, match="cm1019_" + ("order" if mismatch == "score" else "source")
        ):
            h.evaluate(tmp_path)
        assert calls == [False, True]


@pytest.mark.parametrize(
    "change", ["ok", "count", "total", "changed", "pcm", "collision", "group"]
)
def test_small_bank_reaches_the_real_pair_and_guards_each_seal(
    change, replica, monkeypatch, tmp_path
):
    key = next(iter(replica.cases))
    replica.events["normal"][key]["clips"].append(dict(start=F, end=2 * F, kind=5))

    def step(self, session, inputs, stop):
        inputs["state"] += 1
        return float(inputs["state"][0, 0, 0]) / 32

    monkeypatch.setattr(Recording, "_step", step)
    # The double receives 2 blocks at cold start. With frame 1's 256
    # pending samples it receives 3 blocks, or 5 with a full prefix.
    monkeypatch.setattr(h, "_WAVES", 1, raising=False)
    monkeypatch.setattr(h, "_FRAMES", 2 + int(change == "total"), raising=False)
    monkeypatch.setattr(h, "_N", 2 + int(change == "count"))
    reason = "inventory"
    if change == "changed":
        replica.binding = lambda: "0" * 64
    if change == "pcm":
        saved = h._measure

        def corrupt(reader, pcm, *args):
            out = saved(reader, pcm, *args)
            pcm[0] = 0
            return out

        monkeypatch.setattr(h, "_measure", corrupt)
        reason = "pcm"
    if change in ("group", "collision"):
        labels = ("all", "requests", "odd") if change == "collision" else ("controls",)
        monkeypatch.setattr(h.bg.panel, "_groups", lambda *a: labels)
        reason = "groups"
    if change != "ok":
        with pytest.raises(Invalid, match="cm1019_" + reason):
            h.evaluate(tmp_path)
    else:
        report = h.evaluate(tmp_path)
        assert report["frames"] == 2 and report["waves"] == 1
        assert len(
            report["observations_sha256"]
        ) == 64 and key.encode() not in h.encode(report)
        for arm in h._POLICIES:
            assert report["groups"]["all"][arm]["clips"] == 2
            for k in ("primary", "even", "odd", "multirate"):
                assert report["groups"][k][arm]["clips"] == 1


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -0.01, 1.01])
def test_worker_rejects_invalid_score_before_maximum(value):
    voice = causal_voice._worker()

    class Model:
        def run(self, names, inputs):
            assert inputs["sr"].shape == (1,)
            return [np.asarray([value], dtype=np.float32), inputs["state"].copy()]

    r = SimpleNamespace(_session=Model(), _voice=voice, _scalar=False)
    with pytest.raises(ValueError):
        h._history(r, samples(1), 0, F, "phase")


@pytest.mark.parametrize("start,reason", [(1, "parity"), (2, "phase")])
def test_grid_anchored_history_and_even_phase_are_checked(start, reason, monkeypatch):
    r = Recording()
    r._measure = lambda *a: SimpleNamespace(frames=1, voiced=0, strong=0, longest=0)
    r.peaks = lambda _: (0.1,)

    def fake(reader, pcm, a, b, arm):
        return ((0.11 if arm == "pre1" else 0.1),) if start == 1 else (0.11,)

    monkeypatch.setattr(h, "_history", fake)
    with pytest.raises(Invalid, match="cm1019_" + reason):
        h._measure(r, samples(4), (0.1,) * 4, start * F, (start + 1) * F, False)
