"""No model, service or household data. Only small synthetic fixtures."""

import hashlib
import math
import wave
from types import SimpleNamespace

import experiment as exp
import pytest
import wake_signal as w

np = pytest.importorskip("numpy")


def peaks(**kw):
    data = dict(
        recipe=w.RECIPE,
        primary_peak=w.GATES["primary"],
        probe_peak=w.GATES["probe"],
        primary_frame=12,
        probe_frame=97,
    )
    return SimpleNamespace(**(data | kw))


def test_f32_inclusive_and_tail():
    result = w.scores(peaks())
    assert all(h["crossed"] for h in result.values())
    lower = {
        head + "_peak": float(np.nextafter(np.float32(value), np.float32(0)))
        for head, value in w.GATES.items()
    }
    assert not any(h["crossed"] for h in w.scores(peaks(**lower)).values())
    assert w.GATES["probe"] < 0.9 < w.f32(0.90001)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"primary_frame": 0},
        {"probe_frame": 98},
        {"primary_frame": True},
        {"probe_peak": 1},
        {"primary_peak": float("nan")},
        {"probe_peak": math.inf},
        {"probe_peak": 1.5},
        {"recipe": "other"},
    ],
)
def test_invalid_peak_cannot_be_treated_as_a_miss(kwargs):
    with pytest.raises(exp.Invalid):
        w.scores(peaks(**kwargs))


def fixture():
    x = np.zeros(w.SAMPLES, dtype=np.float32)
    x[200:300] = 0.25
    x[-1] = -0.125
    return x


def item():
    return dict(
        id="synth",
        request=True,
        named=True,
        profile="near",
        onset=200,
        end=w.SAMPLES + 1,
        samples=w.SAMPLES + 1280,
        sha256="0" * 64,
    )


def test_same_verified_prefix_and_no_symlink(tmp_path):
    case = item()
    pcm = fixture()
    path = tmp_path / "synth.wav"
    with wave.open(str(path), "wb") as f:
        f.setparams((1, 2, 16000, case["samples"], "NONE", ""))
        f.writeframes((pcm * 32768).astype("<i2").tobytes() + b"\xff" * 2560)
    case["sha256"] = exp.digest(path)
    assert np.array_equal(w.reference(tmp_path, case), pcm)
    with pytest.raises(exp.Invalid, match="changed_wave"):
        w.reference(tmp_path, case | {"sha256": "1" * 64})
    moved = path.rename(tmp_path / "other.wav")
    path.symlink_to(moved)
    with pytest.raises(exp.Invalid, match="missing_wave"):
        w.reference(tmp_path, case)


@pytest.mark.parametrize("offset", range(3))
def test_equal_audio_rotated_views_tail_and_separate_denominators(offset):
    seen = []
    original = fixture()

    def run(pcm):
        seen.append(pcm.copy())
        return peaks()

    row = w.observe(SimpleNamespace(evaluate=run), item(), original, offset)
    assert row["order"] == list(w.VIEWS[offset:] + w.VIEWS[:offset])
    assert np.array_equal(original, fixture())
    assert len(seen) == 3
    for name, signal in zip(row["order"], seen, strict=True):
        expected = original if name == "neutral" else w.dsp.transform(original, name)[0]
        assert np.array_equal(expected, signal)
        assert (
            row["views"][name]["pcm_sha256"]
            == hashlib.sha256(expected.astype("<f4").tobytes()).hexdigest()
        )
    result = w.by_group([row])
    assert result["request"]["end_outside"] == 1
    assert result["request"]["views"]["peak"]["probe"]["tail_above"] == 1
    assert result["request"]["views"]["peak"]["primary"]["tail_peak"] == 0
    assert result["unaddressed"]["views"]["neutral"]["ms"]["p50"] is None


def test_model_must_not_write_to_its_input():
    def run(pcm):
        pcm[-1] = 0
        return peaks()

    with pytest.raises(exp.Invalid, match="modified_input"):
        w.observe(SimpleNamespace(evaluate=run), item(), fixture(), 0)


def test_labels_cannot_disappear():
    with pytest.raises(exp.Invalid, match="unknown_group"):
        w.by_group([{"group": "typo"}])
    with pytest.raises(exp.Invalid, match="unnamed"):
        w.group(item() | {"named": False})
    with pytest.raises(exp.Invalid, match="missing_label"):
        w.group(item() | {"named": 1})


def observed(label, a, b):
    def shape(flag):
        return dict(
            ms=10.0,
            heads=w.scores(peaks(probe_peak=float(flag), probe_frame=5 + int(flag))),
        )

    return dict(
        group=label,
        end_outside=False,
        views=dict(neutral=shape(a), peak=shape(b), hp100=shape(a)),
    )


def test_no_tradeoff_between_misses_gains_and_extra_controls():
    good = observed("request", False, True)
    lost = observed("request", True, False)
    expected = observed("addressed_control", False, True)
    unsafe = observed("unaddressed", False, True)
    good_bank = dict(groups=w.by_group([good]))
    d = {
        "tune": good_bank,
        "guard": dict(groups=w.by_group([expected])),
        "holdout": good_bank,
    }

    def choice():
        return w.decision(d, "probe", "peak")

    assert choice()["additional_lab_test_only"]
    assert choice()["new_addressed_controls"] == 1
    assert not w.decision(d, "primary", "peak")["additional_lab_test_only"]
    assert not w.decision(d, "probe", "hp100")["additional_lab_test_only"]
    d["guard"] = dict(groups=w.by_group([unsafe]))
    assert not choice()["additional_lab_test_only"] and choice()["new_unaddressed"] == 1
    d["guard"] = dict(groups=w.by_group([expected]))
    d["tune"] = dict(groups=w.by_group([good, good, lost]))
    assert not choice()["additional_lab_test_only"] and choice()["lost_requests"] == 1
    assert d["tune"]["groups"]["request"]["views"]["peak"]["probe"]["shifted"] == 3
    d.pop("holdout")
    with pytest.raises(exp.Invalid, match="incomplete_evidence"):
        choice()


def test_invalid_output_never_overwritten(tmp_path, monkeypatch):
    monkeypatch.setattr(w, "source", lambda: {})
    paths = {label: tmp_path / label for label in (*w.BANKS, "assets")}
    for path in paths.values():
        path.mkdir()
    destination = tmp_path / "result"
    destination.mkdir()
    marker = destination / "keep"
    marker.write_text("original")
    alias = tmp_path / "symlink"
    alias.symlink_to(tmp_path / "absent", target_is_directory=True)
    for output in (
        destination,
        alias,
        paths["guard"] / "inside",
        paths["assets"] / "inside",
    ):
        with pytest.raises(exp.Invalid, match="^invalid_output$"):
            w.run(SimpleNamespace(output=output, jobs=1, **paths))
    assert not alias.exists() and alias.is_symlink()
    assert (
        w.main(
            [
                str(destination),
                "--tune",
                str(tmp_path / "tune"),
                "--guard",
                str(tmp_path / "guard"),
                "--holdout",
                str(tmp_path / "holdout"),
                "--assets",
                str(tmp_path / "assets"),
            ]
        )
        == 2
    )
    assert marker.read_text() == "original"
