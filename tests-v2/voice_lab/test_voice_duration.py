"""VQ1 numeric controls. All sources here are invented arrays or toy grids."""

import json
import tempfile
from pathlib import Path

import numpy as np
import pytest

import voice_duration as vq
from experiment import Invalid


def tone(count=1):
    return np.tile(0.06 * np.sin(np.arange(320) * 2 * np.pi * 7 / 320), count)


def motif():
    rng = np.random.default_rng(774)
    freq = rng.integers(1, 13, 25) * 10 + 4
    return (0.04 * np.sin(2 * np.pi * freq[:, None] * np.arange(320) / 320)).ravel()


def test_partial_blocks_and_low_level_sensitivity_keep_edges_disjoint():
    x = np.r_[np.zeros(640), tone(5), np.full(8000, 0.002), tone(7), np.zeros(161)]
    m = vq._features([x])
    assert m["low60_pct"] == pytest.approx(100 * 801 / len(x))
    assert m["edge60_ms"] == m["edge48_ms"] == 801 / 16
    assert m["longest_active60_ms"] == 740
    assert m["longest_active48_ms"] == 140
    assert m["longest_inside48_ms"] == m["inside48_ms"] == 500
    assert m["gaps500_48"] == 1 and not m["gaps500_60"]
    for db in (60, 48):
        assert (
            sum(m[f"{key}{db}_ms"] for key in ("inside", "active", "edge")) == m["ms"]
        )
        assert (
            vq._energy(np.array([10 ** (-db / 20)]), np.array([0, 320]), db)["active"]
            == 320
        )
    assert vq._features([np.zeros(700)])["edge60_ms"] == 700 / 16


def test_recurrence_requires_motion_and_nonoverlap_separate_from_steady_tone():
    changing = motif()
    m = vq._features([np.r_[changing, changing * 0.8]])
    assert m["repeat_cos"] == pytest.approx(1) and m["stable_ms"] < 500
    assert vq._features([changing, changing])["repeat_cos"] is None
    assert vq._features([np.r_[changing, changing[:-1]]])["repeat_cos"] is None
    assert vq._features([tone(62)])["stable_ms"] == 1240
    assert vq._features([tone(62)])["repeat_cos"] is None
    assert vq._features([np.zeros(320 * 62)])["repeat_cos"] is None
    assert (
        vq._features([np.tile(np.r_[changing[: 19 * 320], np.zeros(6 * 320)], 2)])[
            "repeat_cos"
        ]
        is None
    )
    assert vq._features([tone(13), tone(14)])["stable_ms"] == 280


def test_decompose_equal_elapsed_time_as_waiting_or_active_and_match_by_text():
    speech = tone(25)
    gap = np.r_[speech, np.zeros(16000), speech]
    long = tone(100)
    baseline = tone(50)
    rows = {
        i: {
            v: vq._item([part], 10, 1.0)
            for v, part in enumerate((x, baseline, baseline))
        }
        for i, x in enumerate((gap, long))
    }
    result = vq._panel(rows, 3)
    assert result["v0_ratio"]["ms_adjusted"] == dict(n=2, median=2.0, ge_1_5=2)
    assert result["v0_ratio"]["active60_ms_adjusted"] == dict(n=2, median=1.5, ge_1_5=1)
    extra = result["v0_mean_extra_ms_letter"]
    assert extra["ms_adjusted"] == 100
    assert extra["active60_ms_adjusted"] == extra["inside60_ms_adjusted"] == 50
    assert result["by_voice"]["0"]["with_gap500_48"] == 1
    assert vq._letters("¿Cómo está, che?") == 11
    assert vq._item([baseline], 10, 1.25)["ms_adjusted"] == 80
    del rows[0][2]
    with pytest.raises(Invalid, match="vq1_pairs"):
        vq._panel(rows, 3)
    silent = vq._item([np.zeros(710)], 4, 1.0)
    panel = vq._panel({0: {i: silent for i in (0, 1, 2)}}, 3)
    assert panel["v0_ratio"]["active60_ms_adjusted"] == dict(n=0, median=None, ge_1_5=0)


def guard_pcm(seed):
    # Independent finite impulse response. Terms after 256 are below 1e-21.
    raw = np.random.default_rng(seed).normal(size=7680)
    mix = np.convolve(raw, 0.82 ** np.arange(256))[: len(raw)]
    mix *= 0.00055 / np.std(mix)
    mix[1920:5120] += tone(10)
    return np.floor(mix * 32768).astype("<i2")


def test_noise_check_requires_expected_seed_and_valid_margins():
    r = dict(onset=1920, end=5120, seed=1948)
    pcm = guard_pcm(r["seed"]) / 32768
    (x,), maximum = vq._clean("guard", 0, r, pcm)
    assert maximum <= 1.00001
    np.testing.assert_allclose(x, tone(10), atol=1.01 / 32768, rtol=0)
    with pytest.raises(Invalid, match="vq1_floor"):
        vq._clean("guard", 0, dict(r, seed=1949), pcm)
    pcm[-1] = 0.01
    with pytest.raises(Invalid, match="vq1_floor"):
        vq._clean("guard", 0, r, pcm)


def synth(voice, text, scale):
    n = 110 if text == vq.hf.BACKGROUND else 15 + voice + len(text) % 7
    if voice == 0 and text == "Nexa":
        n = 270  # Inject a known 5.4-second first fragment independent of ASR.
    return np.r_[np.zeros(13), tone(n), np.zeros(12)]


def write_guard(folder):
    rows = []
    for v, (name, _, speed) in enumerate(vq.corpus.VOICES["guard"]):
        for i, (text, _) in enumerate(vq.corpus.phrases("guard")):
            for j, profile in enumerate(("near", "far", "pause", "overlap")):
                seed = 10000 * (v + 1) + 100 * i + j
                wav = vq.ea.bank.to_wave(guard_pcm(seed).tobytes())
                key = f"guard-{v}-{i:03}-{j}"
                (folder / (key + ".wav")).write_bytes(wav)
                rows.append(
                    dict(
                        id=key,
                        schema="nexa-synthetic-v1",
                        split="guard",
                        seed=seed,
                        voice=name,
                        length_scale=speed,
                        profile=profile,
                        request=False,
                        text=text,
                        onset=1920,
                        end=5120,
                        pause_ms=0,
                        samples=7680,
                        sha256=vq.sha(wav),
                    )
                )
    return b"".join(map(vq.encode, rows))


def write_hf2(folder):
    waves = {}
    for case in vq.hf.grid():
        row, pcm = vq.hf.render(case, synth)
        data = vq.ea.bank.to_wave(pcm)
        (folder / (case.key + ".wav")).write_bytes(data)
        waves[case.key] = dict(metadata=row, sha256=vq.sha(data))
    return vq.encode(
        dict(
            schema="nexa-fresh-bank-v1",
            synthetic_only=True,
            production_authorized_by_report=False,
            recipe=vq.hf.recipe(),
            waves=waves,
        )
    )


def write_ea2(folder):
    raw = []
    for row, wav in vq.ea.waves(synth):
        (folder / (row["id"] + ".wav")).write_bytes(wav)
        raw.append(vq.encode(row))
    return b"".join(raw)


def test_full_cross_bank_synthetic_probe_does_not_depend_on_asr(monkeypatch):
    with tempfile.TemporaryDirectory(prefix="vq1-toy-") as tmp:
        root = Path(tmp).resolve()
        for name, make in [
            ("ea2", write_ea2),
            ("guard", write_guard),
            ("hf2", write_hf2),
        ]:
            manifest = root / vq.BANKS[name][0]
            manifest.parent.mkdir(parents=True)
            raw = make(manifest.parent)
            manifest.write_bytes(raw)
            monkeypatch.setitem(vq.PINS, name, vq.sha(raw))
        report = vq.run(root)
        assert not (
            report["uses_asr"]
            or report["opens_reserve"]
            or report["production_authorized_by_report"]
        )
        data = vq.encode(report)
        assert not any(
            word in data
            for word in (
                b"tune-ea2-",
                b"guard-0-",
                b"hf2-0-",
                b"Nexa",
                b".wav",
                str(root).encode(),
            )
        )
        banks = json.loads(data)["banks"]
        for k, (count, dry) in {
            "ea2": (1296, 48),
            "guard": (576, 144),
            "hf2": (512, 128),
        }.items():
            assert banks[k]["waves"] == count and banks[k]["dry_waves"] == dry
            assert banks[k]["max_margin_s16"] <= 1.01
        assert set(banks["guard"]["panels"]) == {"control"}
        assert set(banks["guard"]["panels"]["control"]["by_voice"]) == {"0", "1", "2"}
        for key, n in {
            "name": 1,
            "fragments": 15,
            "request": 6,
            "request_body": 6,
            "control": 6,
        }.items():
            assert banks["ea2"]["panels"][key]["by_voice"]["0"]["n"] == n
        assert banks["hf2"]["panels"]["request"]["by_voice"]["2"]["n"] == 12
        assert banks["hf2"]["panels"]["control"]["by_voice"]["0"]["n"] == 20
        requests = banks["ea2"]["geometry"]["request"]
        assert requests["far_echo"]["0"]["n"] == 54
        assert sum(profile["0"]["beyond_5s"] for profile in requests.values()) == 162
        assert not any(
            profile[v]["beyond_5s"]
            for profile in requests.values()
            for v in ("1", "2", "3")
        )
        assert banks["ea2"]["panels"]["name"]["by_voice"]["0"]["stable_500ms"] == 1
        # This waveform is not selected for signal analysis. It must still verify.
        other = root / "ea2-bank-a" / "tune-ea2-0002.wav"
        other.write_bytes(b"changed")
        with pytest.raises(Invalid, match="hf1_wav_changed"):
            vq.run(root)


@pytest.mark.parametrize("fault", ["replace", "link", "hardlink"])
def test_unverified_manifests_fail_before_loading_pcm(tmp_path, monkeypatch, fault):
    root = tmp_path.resolve()
    path = root / vq.BANKS["ea2"][0]
    path.parent.mkdir()
    path.write_bytes(b"synthetic")
    if fault == "link":
        path.symlink_to(path.rename(root / "copy"))
    if fault == "hardlink":
        (root / "copy").hardlink_to(path)
    monkeypatch.setattr(vq, "_bank", lambda *_: pytest.fail("unsealed inputs"))
    with pytest.raises(Invalid, match="vq1_(manifest|pin)"):
        vq.run(root)


def test_no_text_or_path_in_errors(tmp_path, monkeypatch, capsys):
    def fail(*args):
        raise Invalid("sensitive value")

    monkeypatch.setattr(vq, "run", fail)
    assert vq.main([str(tmp_path)]) == 1
    assert capsys.readouterr() == ("", "vq1_failed\n")


def test_final_manifest_drift_rejects_all_banks(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    for kind, (relative, _, _) in vq.BANKS.items():
        path = root / relative
        path.parent.mkdir(parents=True)
        path.write_bytes(kind.encode())
        monkeypatch.setitem(vq.PINS, kind, vq.sha(path.read_bytes()))
    seen = []

    def drain(kind, path, raw):
        seen.append(kind)
        if kind == "guard":
            (root / vq.BANKS["ea2"][0]).write_bytes(b"changed")
        return {}

    monkeypatch.setattr(vq, "_bank", drain)
    with pytest.raises(Invalid, match="^vq1_pin$"):
        vq.run(root)
    assert seen == ["ea2", "hf2", "guard"]
