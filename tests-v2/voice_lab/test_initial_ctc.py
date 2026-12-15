"""Offline tests of the prefix grammar and synthetic-only runner."""

import itertools
import json
import wave
from types import SimpleNamespace

import pytest

import initial_ctc as ctc

TOKENS = {"<pad>": 0, **{s: i for i, s in enumerate("nexakcséá|ɛɡɣzɑɐlouidtr", 1)}}


def ids(text):
    return [0 if s == "_" else TOKENS[s] for s in text]


@pytest.mark.parametrize(
    "kind,path,hit",
    [
        ("char", "___||nneexxaa||_no", True),
        ("char", "n_e_x_a___", True),
        ("char", "néksá|no", True),
        ("char", "necsa", True),
        ("char", "", False),
        ("char", "___|___", False),
        ("char", "n_nexa", False),
        ("char", "alexa|", False),
        ("char", "nexo|", False),
        ("char", "nexus|", False),
        ("char", "nexas|", False),
        ("char", "next|", False),
        ("char", "no|_____nexa|", False),
        ("char", "le|dice|nexa|", False),
        ("ipa", "_n_eksa_no", True),
        ("ipa", "nɛɣzɐ", True),
        ("ipa", "neksas", True),  # No word boundary in this inventory.
        ("ipa", "neksus", False),
        ("ipa", "neks_o", False),
        ("ipa", "aleksa", False),
        ("ipa", "no___neksa", False),
    ],
)
def test_initial_only(kind, path, hit):
    prefix = ctc.Prefix(kind, TOKENS)
    raw = ids(path)
    assert prefix.greedy(raw) is hit
    assert prefix.posterior([{i: 1.0} for i in raw]) == float(hit)


def test_posterior_matches_independent_enumeration_with_blank_and_repeats():
    prefix = ctc.Prefix("char", TOKENS)
    frames = [
        {"_": 0.5, "|": 0.4, "o": 0.1},
        {"n": 0.7, "_": 0.3},
        {"n": 0.6, "_": 0.4},
        {"e": 0.9, "o": 0.1},
        {"x": 0.9, "_": 0.1},
        {"a": 0.8, "e": 0.2},
        {"a": 0.4, "|": 0.3, "_": 0.3},
        {"s": 0.5, "_": 0.5},
    ]
    oracle = 0.0
    for raw in itertools.product(*frames):
        collapsed = "".join(k for k, _ in itertools.groupby(raw) if k != "_")
        if collapsed.lstrip("|").split("|", 1)[0] == "nexa":
            mass = 1.0
            for row, token in zip(frames, raw, strict=True):
                mass *= row[token]
            oracle += mass
    sparse = [
        {ids(k)[0]: p for k, p in row.items() if ids(k)[0] in prefix.columns}
        for row in frames
    ]
    assert 0 < oracle < 0.9
    assert prefix.posterior(sparse) == pytest.approx(oracle)


def test_counts_without_promoting_negated_name():
    named = ctc.Trial("tune", True, False, None, "near", 0.95, True)
    uncalled = ctc.Trial("tune", False, False, "nexus", "far", 0.12, False)
    request = ctc.Trial("tune", True, True, None, "near", 0.41, True)
    rows = [named, uncalled, request]
    assert ctc.tune(rows)["selected"] == {
        "cutoff": 0.4,
        "named_hits": 2,
        "false_hits": 0,
    }
    negative = ctc.Trial("guard", False, False, "later_mention", "far", 1, True)
    with pytest.raises(ctc.Invalid, match="not_tune"):
        ctc.tune([*rows, negative])
    assert ctc.tune([uncalled])["selected"] is None
    report = ctc.metrics([*rows, negative], lambda row: row.greedy)
    assert report["name_recall"]["hits"] == 2
    assert report["request_recall"]["n"] == report["named_controls"]["n"] == 1
    assert report["false_initial_name"]["hits"] == 1
    assert report["false_by_group"]["alexa"]["pct"] is None
    assert report["false_by_group"]["later_mention"]["hits"] == 1
    assert report["by_profile"]["far"]["name_recall"]["pct"] is None
    assert ctc.group("No le digas Nexa") == "negation_before_name"
    assert ctc.group("Ella dijo Nexa") == "later_mention"
    assert ctc.group("¡Néxo!") == "nexo"


def test_model_shape_and_invalid_logits_without_runtime():
    np = pytest.importorskip("numpy")
    engine = ctc.Engine.__new__(ctc.Engine)
    engine.np = np
    engine.width = len(TOKENS)
    engine.prefix = ctc.Prefix("char", TOKENS)
    logits = np.full((1, 5, engine.width), -1000, dtype=np.float32)
    logits[0, range(5), ids("nexa|")] = 1000

    def fake_run(output, feed):
        assert output == ["logits"]
        x = feed["input_values"]
        assert x.shape == (1, 1680) and x.dtype == np.float32
        assert np.isfinite(x).all() and np.max(abs(x)) == 0
        return [logits]

    engine.session = SimpleNamespace(run=fake_run)
    assert engine(bytes(3360)) == (1.0, True)
    logits[0, 0, 0] = np.nan
    with pytest.raises(ctc.Invalid, match="invalid_logits"):
        engine(bytes(3360))
    logits = logits[:, :-1, :].copy()
    logits.fill(0)
    with pytest.raises(ctc.Invalid, match="invalid_logits"):
        engine(bytes(3360))


def test_denies_unknown_bank_assets_and_links(tmp_path):
    sample = tmp_path / "model"
    sample.write_bytes(b"x")
    link = tmp_path / "alias"
    link.symlink_to(sample)
    with pytest.raises(ctc.Invalid, match="invalid_file"):
        ctc.checked_bytes(link, ctc.experiment.digest(sample))
    with pytest.raises(ctc.Invalid, match="hash_mismatch"):
        ctc.checked_bytes(sample, "0" * 64)
    with pytest.raises(ctc.Invalid, match="unknown_bank"):
        ctc.validate(tmp_path, "other")
    (tmp_path / "guard").mkdir()
    (tmp_path / "guard" / "manifest.jsonl").write_text("{}")
    with pytest.raises(ctc.Invalid, match="unknown_manifest"):
        ctc.validate(tmp_path, "guard")


def test_whole_waves_and_frozen_threshold(tmp_path, monkeypatch):
    monkeypatch.setattr(ctc, "source", lambda: {"git": "1" * 40})
    for folder in ("tune", "guard", "char"):
        (tmp_path / folder).mkdir()
    for name in ctc.PINS["char"]:
        (tmp_path / "char" / name).write_bytes(b"fake")
    for split in ("tune", "guard"):
        path = tmp_path / split
        manifest = path / "manifest.jsonl"
        manifest.write_text(split)
        monkeypatch.setitem(ctc.BANKS, split, ctc.experiment.digest(manifest))
        with wave.open(str(path / "id.wav"), "wb") as f:
            f.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
            f.writeframes(bytes(2560))

    def synthetic(path):
        row = {
            "text": "Nexa, marcador privado"
            if path.name == "tune"
            else "Un marcador privado",
            "split": path.name,
            "named": path.name == "tune",
            "profile": "near",
            "request": False,
            "sha256": ctc.experiment.digest(path / "id.wav"),
        }
        return {"id": row}, {
            "split": path.name,
            "manifest_sha256": ctc.BANKS[path.name],
        }

    monkeypatch.setattr(ctc.experiment, "validate_bank", synthetic)
    calls = []

    def fake(pcm):
        calls.append(pcm)
        return (0.71 if len(calls) == 1 else 0.8), True

    monkeypatch.setattr(ctc, "Engine", lambda *args: fake)
    args = [str(tmp_path), str(tmp_path), str(tmp_path / "out"), "--model", "char"]
    assert ctc.main(args) == 0
    assert calls == [bytes(2560)] * 2
    report = (tmp_path / "out" / "run.json").read_text()
    assert "privado" not in report and str(tmp_path) not in report
    run = json.loads(report)
    assert run["fit"]["selected"]["cutoff"] == 0.7
    assert run["results"]["guard"]["posterior"]["false_initial_name"]["hits"] == 1
    with pytest.raises(SystemExit):
        ctc.main(args)

    def faulty(*args):
        raise OSError("sensible")

    monkeypatch.setattr(ctc, "Engine", faulty)
    args[2] = str(tmp_path / "failed")
    assert ctc.main(args) == 2
    report = (tmp_path / "failed" / "run.json").read_text()
    assert "sensible" not in report and "results" not in json.loads(report)
