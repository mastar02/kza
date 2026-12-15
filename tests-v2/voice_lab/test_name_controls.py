"""No model inference, downloads, or live signals."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

import initial_ctc as ctc
import name_controls as nc


def dummy_synth(text, gap):
    marker = 1 + sum(map(ord, text)) % 254
    pcm = bytes((marker, 0)) * 3200
    return bytes(nc.PAD * 32) + pcm + bytes(gap * 32)


def test_fixed_disjoint_grid_and_exact_counterfactuals():
    assert len(set(nc.grid())) == 12
    layout = list(nc.layout())
    assert len(layout) == len(set(k for k, _, _ in layout)) == 44
    assert {nc.pause(v, t, 0) for v, t, _ in nc.grid()} == {640, 1120, 1760, 2400}
    assert {n for n, _, _ in nc.SPEAKERS} == nc.CONFIG.keys()
    for v, t, _ in nc.grid():
        data = nc.pack(v, t, dummy_synth)
        assert data.keys() == {k for k, _, _ in layout}
        nc.check_pack(v, t, data)
        assert len(data[nc.POSITIVE]) - len(data["Nexa-clipped_name"]) == 120 * 32
        for i in range(6):
            full = data[f"lead-{i}-pause"]
            partial = data[f"lead-{i}-partial"]
            removed = data[f"lead-{i}-removed"]
            assert removed == data[nc.POSITIVE]
            assert full.endswith(partial) and partial.endswith(removed)
            assert len(full) > len(partial) > len(removed)
            assert len(partial) == (100 + nc.pause(v, t, i) + 200 + 640) * 32

    data["lead-1-removed"] = data["Nexo-whole"]
    with pytest.raises(ctc.Invalid, match="incorrect_context_pair"):
        nc.check_pack(v, t, data)


def test_distinguishes_missing_context_from_complete_false_positives():
    rows = [
        (
            group,
            view,
            view in ("partial", "removed", "clipped_name")
            or group in ("Nexa", "Alexa"),
        )
        for _, group, view in nc.layout()
    ]
    report = nc.summarize(rows, bool)
    assert report["whole_name_recall"]["hits"] == 1
    assert report["intact_false_initial_name"] == ctc.measure.rate(1, 21)
    assert report["names"]["Nexo"]["clipped_name"]["hits"] == 1
    assert report["context"]["quote"]["pause"]["hits"] == 0
    assert report["context"]["negation"]["removed"]["hits"] == 3
    assert report["newly_detected_after_cut"]["negation"][
        "removed"
    ] == ctc.measure.rate(3, 3)


def valid_fit():
    return {
        "schema": "nexa-initial-ctc-v1",
        "status": "completed",
        "stage": "done",
        "synthetic_only": True,
        "model": "char",
        "artifacts": ctc.PINS["char"],
        "runtime": {"threads": 2},
        "source": {
            "dirty": False,
            "runners": {
                "tests-v2/voice_lab/initial_ctc.py": nc.corpus.digest(
                    Path(ctc.__file__)
                )
            },
        },
        "banks": {
            split: {"split": split, "cases": count, "manifest_sha256": ctc.BANKS[split]}
            for split, count in [("tune", 348), ("guard", 576)]
        },
        "fit": ctc.tune([ctc.Trial("tune", True, True, None, "near", 0.76, True)]),
        "results": {
            "tune": {
                "posterior": {
                    "name_recall": ctc.measure.rate(1, 114),
                    "false_initial_name": ctc.measure.rate(0, 234),
                }
            }
        },
    }


def test_requires_original_fitted_point_and_pinned_implementation():
    assert nc.check_fit(valid_fit()) == 0.7
    fit = valid_fit()
    fit["fit"]["selected"] = fit["fit"]["sweep"][1]
    with pytest.raises(ctc.Invalid, match="changed_selection"):
        nc.check_fit(fit)
    fit = valid_fit()
    fit["results"]["tune"]["posterior"]["name_recall"]["hits"] = 2
    with pytest.raises(ctc.Invalid, match="inconsistent_selection"):
        nc.check_fit(fit)
    fit = valid_fit()
    fit["fit"]["sweep"][2]["named_hits"] = 2
    with pytest.raises(ctc.Invalid, match="invalid_sweep"):
        nc.check_fit(fit)
    fit = valid_fit()
    fit["source"]["dirty"] = True
    with pytest.raises(ctc.Invalid, match="unknown_fit"):
        nc.check_fit(fit)
    fit = valid_fit()
    fit["fit"] = ctc.tune([ctc.Trial("tune", True, True, None, "near", 0, False)])
    fit["results"]["tune"]["posterior"] = None
    assert nc.check_fit(fit) is None


class FakePiper:
    @staticmethod
    def load(path):
        return object()


@pytest.fixture
def frozen(tmp_path, monkeypatch):
    voices = tmp_path / "voices"
    voices.mkdir()
    bank = tmp_path / "generated"
    monkeypatch.setattr(nc, "grid", lambda: [(0, 0, "controls-0-0-")])
    monkeypatch.setattr(nc, "source", lambda: {"git": "1" * 40})
    monkeypatch.setattr(nc, "synthesizer", lambda *args: dummy_synth)
    monkeypatch.setitem(
        sys.modules,
        "onnxruntime",
        SimpleNamespace(__version__="fake", disable_telemetry_events=lambda: None),
    )
    monkeypatch.setitem(sys.modules, "piper_tts", SimpleNamespace(PiperVoice=FakePiper))
    monkeypatch.setattr(nc.importlib.metadata, "version", lambda name: "fake")
    voice = voices / (nc.SPEAKERS[0][0] + ".onnx")
    voice.write_bytes(b"placeholder")
    monkeypatch.setattr(
        nc, "voice_hashes", lambda: {voice.name: nc.corpus.digest(voice)}
    )
    assert nc.main(["freeze", str(voices), str(bank)]) == 0
    manifest = nc.corpus.digest(bank / "manifest.json")
    assert json.loads((bank / "run.json").read_text())["manifest_sha256"] == manifest
    fit = tmp_path / "fit"
    fit.mkdir()
    nc.dump(fit / "run.json", valid_fit())
    models = tmp_path / "char"
    models.mkdir()
    for name in ctc.PINS["char"]:
        (models / name).write_bytes(b"placeholder")
    return [
        "score",
        str(bank),
        str(tmp_path),
        str(fit),
        str(tmp_path / "out"),
        "--manifest-sha256",
        manifest,
        "--fit-sha256",
        nc.corpus.digest(fit / "run.json"),
    ]


def test_pinned_replay_real_wave_io_and_fake_engine(frozen, monkeypatch):
    seen = []

    def fake(model, paths, threads, run):
        run["runtime"] = {"threads": threads}

        def score(pcm):
            seen.append(pcm)
            return 0.73, True

        return score

    monkeypatch.setattr(ctc, "Engine", fake)
    assert nc.main(frozen) == 0
    assert len(seen) == 44 and seen.count(seen[0]) == 7
    run = json.loads((Path(frozen[4]) / "run.json").read_text())
    assert run["results"]["cases"] == 44
    assert run["results"]["posterior"]["intact_false_initial_name"] == ctc.measure.rate(
        21, 21
    )
    assert run["cutoff"] == 0.7
    with pytest.raises(SystemExit):
        nc.main(frozen)


@pytest.mark.parametrize("tamper", ["grid", "wav", "fit", "manifest"])
def test_fails_before_engine_for_changed_inputs(frozen, monkeypatch, tamper):
    bank = Path(frozen[1])
    if tamper == "wav":
        next(bank.glob("*.wav")).write_bytes(b"changed")
    elif tamper == "fit":
        frozen[-1] = "0" * 64
    elif tamper == "manifest":
        frozen[6] = "0" * 64
    else:
        path = bank / "manifest.json"
        manifest = json.loads(path.read_text())
        manifest["waves"].popitem()
        path.write_text(json.dumps(manifest))
        frozen[6] = nc.corpus.digest(path)
    monkeypatch.setattr(ctc, "Engine", lambda *args: pytest.fail("model must not load"))
    assert nc.main(frozen) == 2
    run = json.loads((Path(frozen[4]) / "run.json").read_text())
    assert run["reason"] in ("invalid_control_grid", "hash_mismatch")
    assert "results" not in run


@pytest.mark.parametrize("reason", ["changed_runtime", "different_identical_suffix"])
def test_rejects_inconsistent_model(frozen, monkeypatch, reason):
    def fake(model, paths, threads, run):
        run["runtime"] = {"threads": 4 if reason == "changed_runtime" else threads}
        scores = iter([0.8] + [0.1] * 43)
        return lambda pcm: (next(scores), True)

    monkeypatch.setattr(ctc, "Engine", fake)
    assert nc.main(frozen) == 2
    run = json.loads((Path(frozen[4]) / "run.json").read_text())
    assert run["reason"] == reason
    assert "results" not in run
