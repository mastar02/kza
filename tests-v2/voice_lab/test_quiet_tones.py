"""QD5 synthetic fixtures. No model or recording access."""

from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import pytest

import quiet_tones as t
from experiment import Invalid
from test_quiet_floor import heads

WITNESS = t.Scene(3000, 22, "steady", 0)
SECOND = t.Scene(733, 22, "modulated", 1)
ZERO = t.Scene(0, 0, "zero", 0)


def test_grid_waveforms_and_budget():
    cases = t.grid()
    assert cases[0] == t.Scene(50, 1, "steady", 0)
    assert cases[7] == t.Scene(50, 1, "modulated", 3)
    assert cases[767] == t.Scene(7050, 130, "modulated", 3)
    assert cases[768] == ZERO
    assert len(cases) * t.FRAMES * 3 == 207240
    assert len(cases) * t.SAMPLES // 512 == 172700
    for case in (WITNESS, SECOND, cases[-1], ZERO):
        x = t.waveform(case)
        assert x.dtype == np.dtype("<i2") and x.shape == (t.SAMPLES,)
        np.testing.assert_array_equal(t.waveform(case), x)
    assert not t.waveform(ZERO).any()
    np.testing.assert_array_equal(
        t.waveform(cases[-1]), t.q.qf.waveform("pulsed", 130)[: t.SAMPLES]
    )


def test_native_all_s16_values_signed_zero_and_controlled_alias():
    t.domain_check()
    data = np.arange(-32768, 32768, dtype=np.int32)
    x = t.native(data.astype("<f4") / np.float32(32768))
    np.testing.assert_array_equal(x, data - np.sign(data))
    assert np.signbit(x[32767]) and not np.signbit(x[32768])
    _, arms = t.inputs(t.waveform(WITNESS))
    y = t.harmonic(arms)
    assert y["A"] == pytest.approx(0.35160942)
    assert y["B"] == pytest.approx(0.02254202)
    assert y["C"] == pytest.approx(0.02163634)


def test_energy_matching_uses_only_current_block_preserves_every_input():
    n = t.waveform(SECOND)
    n[: t.FRAME] = 0
    n[t.FRAME : 2 * t.FRAME] = -1
    pcm, arms = t.inputs(n)
    for data in [pcm, *arms.values()]:
        assert data.dtype == np.float32 and not data.flags.writeable
    np.testing.assert_array_equal(pcm * 32768, n)
    np.testing.assert_array_equal(arms["B"], n)
    np.testing.assert_allclose(
        t.energy(arms["C"]), t.energy(arms["A"]), rtol=2e-7, atol=0
    )
    assert not arms["C"][: 2 * t.FRAME].any()
    n[3 * t.FRAME :] = 32767
    _, changed = t.inputs(n)
    assert changed["C"][: 3 * t.FRAME].tobytes() == arms["C"][: 3 * t.FRAME].tobytes()
    for bad in (n[:-1], n.astype(np.float32), n[:, None]):
        with pytest.raises(Invalid, match="qd5_s16"):
            t.inputs(bad)


class Mel:
    def __init__(self):
        self.frames = []

    def run(self, _, feed):
        self.frames.append(feed["input"].copy())
        return [np.zeros((8, 32), np.float32)]


class FakeVad:
    def __init__(self):
        self.calls = 0

    def get_inputs(self):
        return [SimpleNamespace(name=n, shape=[]) for n in ("sr", "input", "state")]

    def run(self, outputs, feed):
        assert feed["state"][0, 0, 0] == self.calls % 220
        assert feed["input"].shape == (1, 576)
        assert feed["sr"].item() == 16000
        self.calls += 1
        levels = [0.10, 0.05, 0.0, 0.3, 0.2]
        return np.array([levels[(self.calls - 1) % 5]], np.float32), feed["state"] + 1


def doubles():
    stream = object.__new__(t.q.qf.contrast.Stream)
    stream.mel = Mel()
    stream.embed = SimpleNamespace(run=lambda *args: [np.zeros(96, np.float32)])
    return FakeVad(), stream, heads()


@pytest.mark.parametrize("i,order", [(0, "ABC"), (1, "BCA"), (2, "CAB")])
def test_only_mel_changes_all_overlaps_preserved_silero_runs_once(i, order):
    pcm, arms = t.inputs(t.waveform(SECOND))
    model = doubles()
    trace = t.observe(pcm, arms, i, model)
    assert model[0].calls == 220
    np.testing.assert_array_equal(
        t.decode(trace["vad"]), np.array([0.1, 0.3] * 44, "<f4")
    )
    frames = model[1].mel.frames
    assert len(frames) == 3 * t.FRAMES
    for j, k in enumerate(order):
        x = np.pad(arms[k], (480, 0))
        for frame in range(t.FRAMES):
            start = frame * t.FRAME
            assert (
                frames[j * t.FRAMES + frame].tobytes()
                == x[start : start + 480 + t.FRAME].tobytes()
            )


def test_mel_rejects_wrong_sign_bit_even_in_overlap():
    _, arms = t.inputs(t.waveform(WITNESS))
    mel = t.MelInput(Mel(), arms["A"], arms["B"])
    x = np.pad(arms["A"], (480, 0))[None, :1760]
    x[0, 0] = -0.0
    with pytest.raises(Invalid, match="alignment"):
        mel.run(None, {"input": x})


def test_warm_and_low_require_all_samples_and_current_frame_inclusive():
    rms = np.full(t.FRAMES, 0.004, np.float32)
    vad = np.full(t.FRAMES, np.nextafter(np.float32(0.2), np.float32(0)), np.float32)
    mask = t.windows(rms, vad)
    assert [t.first(v) for v in mask.values()] == [1, 15, 26, 47]
    vad[31] = np.float32(0.2)
    rms[46] = np.nextafter(rms[46], np.float32(1))
    mask = t.windows(rms, vad)
    assert not mask["low15"][31:61].any()
    assert mask["low15"][61]
    assert t.first(mask["warm_low15"]) == 62


def row(case=WITNESS, primary=(), probe=(), other=(), equal=()):
    def encode(which, positions):
        data = np.zeros(t.FRAMES, dtype="<f4")
        for i in positions:
            data[i - 1] = t.GATES[which]
        return data[t.q.WINDOWS[which] - 1 :].tobytes().hex()

    trace = {"vad": bytes(4 * t.FRAMES).hex()}
    for key, positions in zip(t.ARMS, (primary, other, equal), strict=True):
        trace[key] = {
            "primary": encode("primary", positions),
            "probe": encode("probe", probe if key == "A" else ()),
        }
    return {
        "scene": case._asdict(),
        "events": t.evaluate(trace, np.zeros(t.SAMPLES, dtype="<f4")),
        "s16": "toy",
    }


def test_steady_high_is_not_new_rise_at_band_boundary_or_initial_witness():
    r = row(primary=[46, 47, 50])
    a = r["events"]["primary"]["arms"]["A"]["bands"]
    assert a["warm_low15"] == dict(first=47, rises=1, high=2, first_qualified=False)
    assert a["all"] == dict(first=46, rises=2, high=3, first_qualified=True)
    assert t.witness(r, "low15")
    assert not t.witness(r, "warm_low15")


def test_pair_preserves_opposite_deltas_and_shifts_even_with_equal_totals():
    rows = [
        row(primary=[47]),
        row(other=[47]),
        row(primary=[47, 52], other=[52, 72]),
        row(primary=[72], other=[53]),
        row(),
    ]
    result = t.totals(rows)
    ab = result["warm_low15"]["primary"]["AB"]
    assert ab == dict(
        left_only_frames=3,
        right_only_frames=3,
        both=2,
        neither=1,
        earlier_left=1,
        earlier_right=1,
        left_only=1,
        right_only=1,
    )
    assert t.decision(rows)["blocked_by_new_crossing"]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"primary": [47], "other": [16]},
        {"primary": [47], "probe": [88]},
        {"primary": [47], "equal": [88]},
        {"primary": [46, 47]},
        {"primary": []},
    ],
)
def test_any_rival_or_prior_defeats_witness(kwargs):
    assert not t.witness(row(**kwargs), "warm_low15")


def test_witness_requires_distinct_frequencies_both_profiles_and_no_controls():
    one = row(primary=[47])
    two = row(SECOND, primary=[88])
    plain = row(SECOND._replace(profile="steady"), primary=[47])
    ctrl = row(ZERO, primary=[47])
    assert not t.decision([one, plain, ctrl])["synthetic_pattern"]
    assert not t.decision([one, one])["synthetic_pattern"]
    positive = t.decision([one, two, ctrl])
    assert positive["synthetic_pattern"] and positive["warm_low15"] == 2
    assert not positive["replacement_authorized"]


@pytest.mark.parametrize(
    "bad",
    [
        "0",
        [],
        "00000000" * 87,
        "ff" * 352,
        "01000000" * 87 + "0000c07f",
        "000080bf" * 88,
        "00000040" * 88,
    ],
)
def test_trace_binary_length_and_range_rejected(bad):
    with pytest.raises(Invalid):
        t.decode(bad)


def test_replay_verifier_rejects_changed_inputs_order_repetitions_and_incomplete_rows(
    monkeypatch,
):
    monkeypatch.setattr(t, "grid", lambda: [WITNESS, SECOND, ZERO])
    rows = t.measure(model=doubles())["rows"]
    assert t.measure(saved=rows)["rows"] == rows
    for bad in (rows[1:], rows[::-1], rows * 2):
        with pytest.raises(Invalid):
            t.measure(saved=bad)
    bad = deepcopy(rows)
    bad[0]["pcm"] = "0" * 64
    with pytest.raises(Invalid, match="mismatch"):
        t.measure(saved=bad)
    bad = deepcopy(rows)
    bad[-1]["trace"]["B"]["probe"] = "0000803f" * 77
    with pytest.raises(Invalid, match="inconsistent_repeat"):
        t.measure(saved=bad)
    bad = deepcopy(rows)
    del bad[0]["trace"]["A"]["probe"]
    with pytest.raises(Invalid, match="heads"):
        t.measure(saved=bad)


def test_full_report_double_sealed_verifier_never_decodes(monkeypatch):
    monkeypatch.setattr(t, "grid", lambda: [WITNESS, SECOND, ZERO])
    monkeypatch.setattr(t, "source", lambda: {"fixture": "test"})
    with TemporaryDirectory(prefix="qd5-test-") as tmp:
        root = Path(tmp).resolve()
        assets = root / "assets"
        assets.mkdir()
        stamp = assets / "synthetic"
        stamp.write_bytes(b"fixture")
        monkeypatch.setattr(
            t, "models", lambda _: ({stamp: t.exp.digest(stamp)}, stamp)
        )
        monkeypatch.setattr(
            t, "infer", lambda *a: ("0" * 64, t.measure(model=doubles()))
        )
        args = SimpleNamespace(assets=assets, report=root / "report.json", verify=None)
        result = t.execute(args)
        assert result["signals"] == 3
        monkeypatch.setattr(t, "infer", lambda *a: pytest.fail("rerun"))
        with pytest.raises(Invalid, match="target"):
            t.execute(args)
        args.verify = result["sha256"]
        assert result == t.execute(args)
        old = t.sealed.parse(args.report.read_bytes())
        old["criterion"]["replacement_authorized"] = True
        args.report.write_bytes(t.sealed.encode(old))
        with pytest.raises(Invalid, match="invalid_pin"):
            t.execute(args)
        args.verify = t.exp.digest(args.report)
        with pytest.raises(Invalid, match="mismatch"):
            t.execute(args)


@pytest.mark.parametrize("head", ["primary", "probe"])
def test_gate_is_exact_f32_and_veto_is_per_head(head):
    full = np.ones(t.FRAMES, dtype=bool)
    gate = np.float32(t.GATES[head])
    values = np.resize(
        np.array([np.nextafter(gate, np.float32(0)), gate], dtype=np.float32),
        t.FRAMES,
    )
    data, _ = t.events(values, head, {"all": full})
    assert data["bands"]["all"] == dict(
        first=2, high=44, rises=44, first_qualified=True
    )
    # An addition confined to the probe in C must also block further work.
    r = row()
    r["events"][head]["pairs"]["AC"]["all"]["right_only"] = 1
    assert t.decision([r])["blocked_by_new_crossing"]


def test_null_result_is_explicit_for_tones_controls_and_both_heads():
    summary = t.summarize([row(), row(ZERO)])
    assert not summary["criterion"]["synthetic_pattern"]
    assert not summary["criterion"]["blocked_by_new_crossing"]
    for key in ("tones", "controls", "tone/3000/22/steady", "control/zero/0"):
        data = summary["groups"][key]
        assert data["warm_low15"]["eligible"] == 42
        for head in t.GATES:
            assert data["all"][head]["A"]["any_high"] == 0
            assert data["low15"][head]["AB"]["neither"] == 1
