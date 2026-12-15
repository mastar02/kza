"""Offline probability, control and evidence checks. No ONNX runtime needed."""

import hashlib
import itertools
import json
import math
import wave
from dataclasses import replace
from types import SimpleNamespace

import pytest

import ctc_crops as c

VOCAB = {"<pad>": 0, **{x: i for i, x in enumerate("nɛekɡɣszaɑɐlʃoiujtp", 1)}}


def frame(token):
    return 0 if token == "_" else VOCAB[token]


def evidence(text, limit=None):
    graph = c.Boundary(VOCAB)
    graph.limit = len(text) if limit is None else limit
    return graph.posterior([{frame(t): 1.0} for t in text])


@pytest.mark.parametrize(
    "path",
    [
        "neksa",
        "__nn_eekksssaaa",
        "nɛɣzɑ",
        "neksap",
        "neksasi",
        "neksass___a",
        "neksa_________sp",
    ],
)
def test_does_not_strip_following_word(path):
    e = evidence(path)
    assert e.base == e.anchored == 1 and e.coda[-1] == 0
    assert c.Rule(0.025, 8, 1)(e)


@pytest.mark.parametrize("path", ["neksas", "neksaaa_sssp", "neksa___s______a"])
def test_attached_s_before_consonant_or_pause(path):
    e = evidence(path)
    assert c.baseline(e)
    assert e.coda[-1] == 1
    assert not c.Rule(0.025, 8, 1)(e)


@pytest.mark.parametrize(
    "path",
    [
        "neksja",
        "neksia",
        "neksus",
        "nekso",
        "nekst",
        "aleksa",
        "aneksa",
        "nesa",
        "neta",
    ],
)
def test_rival_mass_is_disjoint(path):
    e = evidence(path)
    assert e.rival == 1 and e.base == 0


def test_competing_margin_and_soft_coda_match_path_enumeration():
    # Ambiguous final alignment with an alternate Nexia path and a vowel
    # following /s/. Paths that never form the word must lose their mass.
    frames = [
        {"n": 0.6, "o": 0.4},
        {"e": 1},
        {"k": 1},
        {"s": 1},
        {"j": 0.7, "a": 0.3},
        {"a": 0.75, "_": 0.25},
        {"_": 0.8, "s": 0.2},
        {"s": 0.5, "_": 0.5},
        {"a": 0.55, "p": 0.45},
    ]
    p_base = p_rival = p_coda = 0.0
    for raw in itertools.product(*frames):
        p = math.prod(f[t] for f, t in zip(frames, raw, strict=True))
        collapse = "".join(k for k, _ in itertools.groupby(raw) if k != "_")
        p_base += p * collapse.startswith("neksa")
        p_rival += p * collapse.startswith("neksja")
        p_coda += (
            p * collapse.startswith("neksas") * (not collapse.startswith("neksasa"))
        )
    graph = c.Boundary(VOCAB)
    graph.limit = len(frames)
    score = graph.posterior([{frame(k): v for k, v in f.items()} for f in frames])
    assert score.base == pytest.approx(p_base)
    assert score.anchored == pytest.approx(p_base)
    assert score.rival == pytest.approx(p_rival)
    assert score.coda[-1] == pytest.approx(p_coda)
    assert 0 < p_coda < p_base < p_rival
    assert c.baseline(score) and not c.Rule(0.025, 8, 1)(score)


def test_preceding_activity_only_vetoes_later_starts():
    levels = [4] * 30 + [30000] * 4 + [4] * 50
    cut = c.first_gap(levels)
    assert cut == 30 + 4 + c.QUIET_STEPS
    assert c.first_gap([4] * 30 + [30000] + [4] * 50) == 81
    assert evidence("_" * (cut - 1) + "neksa", cut).anchored == 1
    late = evidence("_" * cut + "neksa", cut)
    assert late.base == 1 and late.anchored == 0
    assert not c.Rule(0.025, 0, 0.25)(late)


def test_reuses_original_normalization_and_prefix_mass_without_loading_models():
    np = pytest.importorskip("numpy")
    engine = c.Engine.__new__(c.Engine)
    model = c.ctc.Engine.__new__(c.ctc.Engine)
    engine.model = model
    model.np = np
    model.width = len(VOCAB)
    pcm = np.arange(3200, dtype="<i2").tobytes()
    rng = np.random.default_rng(592)
    logits = rng.normal(size=(1, c.ctc.steps(len(pcm) // 2), len(VOCAB))).astype(
        np.float32
    )
    feeds = []

    def run(outputs, feed):
        feeds.append(feed["input_values"])
        return [logits]

    model.session = SimpleNamespace(run=run)
    model.prefix = c.ctc.Prefix("ipa", VOCAB)
    baseline, _ = model(pcm)
    model.prefix = c.Boundary(VOCAB)
    assert engine(pcm).base == baseline
    np.testing.assert_array_equal(feeds[0], feeds[1])


def test_fit_uses_real_requests_only_and_never_sacrifices_one_to_recover_another():
    hit = evidence("neksa")
    fail = evidence("neksas")
    first = c.Trial("tune", True, True, "", "near", (hit,), (False,))
    named = replace(first, request=False, clips=(fail,))
    missing = replace(first, clips=(), cut=())
    negative = replace(
        first,
        named=False,
        request=False,
        group="nexas",
        clips=(fail, hit),
        cut=(False, True),
    )
    rows = [first, named, replace(negative, clips=(fail,), cut=(False,))]
    fitted = c.fit(rows, [first, named, negative])
    assert fitted["selected"] and len(fitted["sweep"]) == 125
    chosen = c.Rule(**fitted["selected"])
    metrics = c.summarize([missing, named, negative], chosen)
    assert (
        metrics["request_first_all"]["n"] == 1
        and metrics["request_first_published"]["n"] == 0
    )
    assert metrics["request_not_published"] == 1
    assert metrics["named_nonorders"]["n"] == 1
    assert metrics["false_initial_published"]["hits"] == 0
    assert metrics["extra_clip_hits"] == metrics["false_any_clip"]["hits"] == 1
    assert c.fit([first], [replace(first, clips=(fail,))])["selected"] is None
    with pytest.raises(c.Invalid, match="not_tune"):
        c.fit([first], [replace(first, split="holdout")])
    with pytest.raises(c.Invalid, match="no_tune_requests"):
        c.fit([named], [named])


def test_control_twin_and_partial_context_are_separate(monkeypatch):
    monkeypatch.setattr(c.controls, "grid", lambda: [(0, 0, "test")])
    frames = {
        k: (b"a" if g == "Nexa" or view == "removed" else b"b")
        for k, g, view in c.controls.layout()
    }
    monkeypatch.setattr(c.controls, "read_pack", lambda *_: frames)

    def run():
        return c.score_controls(
            lambda pcm: evidence("neksa" if pcm == b"a" else "nekso"),
            None,
            None,
            {"base": c.baseline},
            {},
        )

    report = run()["base"]
    assert report["intact_false_initial_name"] == c.measure.rate(0, 21)
    assert report["context"]["negation"]["partial"] == c.measure.rate(0, 3)
    assert report["context"]["quote"]["removed"] == c.measure.rate(3, 3)
    assert report["twin_name_hit"] == c.measure.rate(1, 1)
    frames["lead-0-removed"] = b"b"
    with pytest.raises(c.Invalid, match="inconsistent_twins"):
        run()


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dump(path, data):
    path.write_text(json.dumps(data) + "\n")
    return digest(path)


@pytest.fixture
def frozen(tmp_path, monkeypatch):
    inputs = {}
    args = [str(tmp_path), str(tmp_path), str(tmp_path / "result")]
    monkeypatch.setattr(c, "source", lambda: {"git": "1" * 40})
    for split in c.BANKS:
        bank = tmp_path / split
        bank.mkdir()
        src = tmp_path / ("capture-" + split)
        src.mkdir()
        key = split + "-0-000-0"
        wav = bank / (key + ".wav")
        with wave.open(str(wav), "wb") as out:
            out.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
            out.writeframes(b"\x01\x00" * 1280 + b"\x02\x00" * 1280)
        case = {
            "id": key,
            "sha256": digest(wav),
            "samples": 2560,
            "split": split,
            "request": split != "guard",
            "named": split != "guard",
            "text": "Nexo" if split == "guard" else "Nexa",
            "profile": "near",
        }
        pin = dump(bank / "manifest.jsonl", case)
        monkeypatch.setitem(c.BANKS, split, pin)
        inputs[split] = (
            {key: case},
            {"manifest_sha256": pin, "split": split, "cases": 1},
        )
        clips = [{"start": 1280, "end": 2560}] if split != "holdout" else []
        if split == "guard":
            clips.append({"start": 0, "end": 1280, "leading_speech_cut": True})
        capture = dump(
            src / "capture.jsonl", {"id": key, "sha256": digest(wav), "clips": clips}
        )
        exp, measure = next(iter(c.RUNNERS.items()))
        runners = {
            "tests-v2/voice_lab/experiment.py": exp,
            "tests-v2/voice_lab/measure.py": measure,
            **{
                "tests-v2/voice_lab/" + name: digest(c.experiment.LAB / name)
                for name in ("corpus.py", "recognize.py")
            },
        }
        path = src / "run.json"
        pin = dump(
            path,
            {
                "source": {"git": "1" * 40, "runners": runners},
                "capture": {},
                "models": {},
                "artifacts": {"capture.jsonl": capture},
            },
        )
        args.extend(["--" + split, str(path), pin])

    monkeypatch.setattr(c.experiment, "validate_bank", lambda path: inputs[path.name])

    def fake_ref(path, *args):
        index = path.with_name("run.json")
        prior = json.loads(index.read_text())
        return {
            "run_sha256": digest(index),
            "capture_sha256": prior["artifacts"]["capture.jsonl"],
        }

    monkeypatch.setattr(c.experiment, "frozen_reference", fake_ref)
    monkeypatch.setattr(c.controls, "load_bank", lambda *_: {})
    monkeypatch.setattr(c.controls, "grid", lambda: [(0, 0, "mock")])
    monkeypatch.setattr(
        c.controls,
        "read_pack",
        lambda *_: {k: bytes(800) for k, _, _ in c.controls.layout()},
    )
    (tmp_path / "ipa").mkdir()
    for name in c.PINS:
        path = tmp_path / "ipa" / name
        path.write_bytes(b"synthetic placeholder")
        monkeypatch.setitem(c.PINS, name, digest(path))
    calls = []

    class FakeEngine:
        def __init__(self, paths, threads, profile):
            self.threads = threads

        def __call__(self, pcm):
            calls.append((self.threads, pcm))
            return evidence("neksa")

    monkeypatch.setattr(c, "Engine", FakeEngine)
    args.extend(["--controls", str(tmp_path / "controls"), "0" * 64])
    return tmp_path, args, calls


def test_cli_uses_exact_native_pcm_both_profiles_and_keeps_missing_cases(
    frozen, monkeypatch
):
    root, args, calls = frozen
    seen = []
    fit = c.fit

    def audit(full, native):
        seen.append(len(calls))
        return fit(full, native)

    monkeypatch.setattr(c, "fit", audit)
    assert c.main(args) == 0
    assert seen == [2]
    assert len(calls) == 96
    assert calls[1] == (1, b"\x02\x00" * 1280)
    assert calls[3] == (1, b"\x01\x00" * 1280)
    assert [p for t, p in calls if t == 1] == [p for t, p in calls if t == 2]
    text = (root / "result" / "run.json").read_text()
    assert str(root) not in text
    report = json.loads(text)
    assert report["production_authorized_by_report"] is False
    for p in report["profiles"].values():
        assert p["holdout"]["inference_ms"]["n"] == 0
        assert p["holdout"]["calibrated"]["request_not_published"] == 1
        assert p["guard"]["calibrated"]["extra_clip_hits"] == 1
        assert p["controls"]["calibrated"]["decision_differences_vs_first_profile"] == 0
    with pytest.raises(SystemExit):
        c.main(args)


@pytest.mark.parametrize(
    "bad",
    ["pin", "experiment", "capture", "manifest", "crop", "wav", "model", "policy"],
)
def test_rejects_tampering_before_inference(frozen, bad):
    root, args, calls = frozen
    src = root / "capture-tune"
    index = src / "run.json"
    if bad == "pin":
        args[5] = "9" * 64
    elif bad in ("experiment", "crop", "policy"):
        prior = json.loads(index.read_text())
        if bad == "experiment":
            prior["source"]["runners"]["tests-v2/voice_lab/experiment.py"] = "8" * 64
        elif bad == "policy":
            prior["capture"] = {"threshold": 0.123}
        else:
            path = src / "capture.jsonl"
            data = json.loads(path.read_text())
            data["clips"][0]["start"] = True
            prior["artifacts"]["capture.jsonl"] = dump(path, data)
        args[5] = dump(index, prior)
    else:
        target = {
            "capture": src / "capture.jsonl",
            "manifest": root / "tune" / "manifest.jsonl",
            "wav": next((root / "tune").glob("*.wav")),
            "model": root / "ipa" / "vocab.json",
        }[bad]
        with target.open("ab") as out:
            out.write(b" ")
    assert c.main(args) == 2
    assert not calls
    report = json.loads((root / "result" / "run.json").read_text())
    assert "profiles" not in report and "fit" not in report


def test_excludes_other_splits_and_duplicate_profiles(frozen):
    root, args, calls = frozen
    with pytest.raises(c.Invalid, match="unsupported_split"):
        c.native(root, "other", None)
    with pytest.raises(SystemExit):
        c.main([*args, "--threads", "2", "2"])
    assert not calls
