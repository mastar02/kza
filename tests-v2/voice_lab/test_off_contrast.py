"""Synthetic CTC paths, matched controls and end-to-end CLI with no real models."""

import itertools
import json
import math
import os
import sys
from collections import Counter
from dataclasses import asdict, replace
from types import SimpleNamespace

import pytest

import off_contrast as lab
import off_contrast_bank as bank
from off_contrast_probe import Probe
from test_verb_ctc import VOCAB


def fake_frames(path):
    return [{0 if c == "_" else VOCAB[c]: 1.0} for c in path]


def score(path, limit=None):
    probe = Probe(VOCAB)
    probe.limit = len(path) if limit is None else limit
    return probe.posterior(fake_frames(path))


@pytest.mark.parametrize(
    "path,match",
    [
        ("neksa_apaɣalalus", "split"),
        ("neksa_apaɡamelalus", "split"),
        ("neksapaɣalalus", "shared"),
        ("neksaapaɣalalus", "shared"),
        ("neksa_apaɣa", "terminal"),
        ("neksa_apaɣaɾlalus", "rhotic"),
        ("neksa_apaɣaðo", "dental"),
        ("neksa_apaɣada", "dental"),
        ("neksanolaapaɣes", "negative"),
        ("neksanoapaɣes", "negative"),
        ("neksa_apara", "rival"),
        ("neksapapa", "rival"),
        ("neksatapaβa", "rival"),
        ("neksa_apɾende", "rival"),
        ("neksapɾende", "rival"),
        ("neksaensende", "rival"),
        ("neksaestaapaɣaða", "rival"),
        ("neksarepetiapaɣa", "rival"),
    ],
)
def test_anchored_form_and_carried_uncertainty(path, match):
    e = score(path)
    assert e.named and getattr(e, match) == 1
    assert e.decisions()["separated"] == (match == "split")
    assert e.decisions()["broad"] == (
        match in ("split", "shared", "terminal", "rhotic")
    )


def test_cannot_identify_an_omitted_context_or_a_homophone():
    assert score("neksapaɣal") == score("neksaapaɣal")
    assert score("neksa_apaɣaɾl").decisions()["separated"] is False
    # No leap to intent. A later retraction is outside this local cue.
    assert score("neksa_apaɣalalusmekoɾno").decisions()["separated"]
    assert not score("noneksa_apaɣal").named
    assert not score("aleksapaɣal").named
    assert not score("__neksa_apaɣal", limit=1).named


def test_path_mass_matches_exhaustive_repetition_blank_and_overlap():
    distribution = [
        {"n": 0.6, "X": 0.4},
        *({k: 1.0} for k in "eksa"),
        {"_": 0.6, "a": 0.4},
        {"a": 0.5, "_": 0.5},
        {"p": 1},
        {"a": 1},
        {"ɣ": 0.8, "ɾ": 0.2},
        {"a": 1},
        {"_": 0.45, "a": 0.3, "ɾ": 0.15, "d": 0.1},
        {"_": 0.1, "a": 0.1, "X": 0.6, "d": 0.2},
    ]
    exact = Counter()
    for raw in itertools.product(*distribution):
        p = math.prod(row[c] for row, c in zip(distribution, raw, strict=True))
        text = "".join(t for t, _ in itertools.groupby(raw) if t != "_")
        if not text.startswith("neksa"):
            continue
        exact["anchor"] += p
        if "paɾa" in text:
            exact["rival"] += p
        else:
            prefix = "neksaapaɣa" if text.startswith("neksaa") else "neksapaɣa"
            suffix = text[len(prefix) :]
            key = {"": "terminal", "d": "dental", "ɾ": "rhotic"}.get(
                suffix[:1], "split" if text.startswith("neksaa") else "shared"
            )
            exact[key] += p
    probe = Probe(VOCAB)
    probe.limit = 20
    frames = [
        {0 if c == "_" else VOCAB[c]: p for c, p in row.items() if c != "X"}
        for row in distribution
    ]
    scores = probe.boundary(frames)
    assert scores.pop("anchor") == pytest.approx(exact["anchor"])
    for key, mass in scores.items():
        assert mass == pytest.approx(exact[key] / exact["anchor"], abs=1e-12)


def test_margin_and_invalid_score_contract():
    e = replace(score("neksa_apaɣal"), split=0.8, shared=0.2)
    assert e.decisions()["broad"] and not e.decisions()["separated"]
    for bad in ({"shared": 0.3}, {"split": float("nan")}, {"previous": 1}):
        with pytest.raises(lab.Invalid):
            replace(e, **bad)


def test_grid_has_no_speaker_leak_or_duplicate_voice_profile_keys():
    cases = list(bank.grid())
    assert len(cases) == len({c.key for c in cases}) == 960
    assert Counter(c.split for c in cases) == {"fit": 576, "validation": 384}
    assert Counter(c.form for c in cases) == dict.fromkeys(bank.FORMS, 240)
    voices = [{v[0] for v in xs} for xs in bank.SPEAKERS.values()]
    assert not voices[0] & voices[1] and voices[0] | voices[1] == set(bank.CONFIG)
    assert len(bank.pins()) == 10 and all(
        len(bytes.fromhex(h)) == 32 for h in bank.pins().values()
    )
    for a, b in zip(cases[::2], cases[1::2], strict=True):
        assert replace(a, target=False) == b
        assert (a.words() == b.words()) == (a.group == "removed_quote")
    cross = [{c.words() for c in cases if c.split == s} for s in bank.SPEAKERS]
    assert cross[0] & cross[1] == {("Nexa", "apagá la luz"), ("Nexa", "pagá la luz")}


def test_synthesis_shares_conditions_and_never_trims_from_annotations(monkeypatch):
    np = pytest.importorskip("numpy")
    calls = []

    def mix(speech, background, seed, profile, pause):
        calls.append((seed, profile, pause, len(speech)))
        return np.ones(86 * 1280, dtype=np.float32) * 0.5, {"onset": 1, "end": 8}

    monkeypatch.setattr(bank.corpus, "mix", mix)
    pauses = {}
    for case in bank.grid():
        if case.voice != 0 or case.split != "fit" or case.profile != "pause":
            continue
        raw = bank.render(case, lambda _: np.zeros(1024, dtype=np.float32), None)
        assert raw == b"\x00\x40" * 2560
        pauses.setdefault(case.form, set()).add(calls[-1][2])
    assert calls[::2] == calls[1::2]
    assert all(times == {160, 320, 480, 720} for times in pauses.values())


def turbo_read(text):
    return dict(
        text=text,
        model_id="whisper-v3-turbo",
        avg_logprob=-0.1,
        no_speech_prob=0.01,
        compression_ratio=0.75,
    )


def test_no_alias_or_payment_conflation_in_turbo():
    case = next(bank.grid())
    for text, kind in [
        ("Nexa, a pagar la luz", "a_pagar"),
        ("Nexa, pagá la luz", "payment"),
        ("Nexa, a parar", "a_parar"),
        ("Nexa, no apagues", "other"),
        ("Nexo, apagá", "other"),
        ("Nexa, prendé", "on"),
        ("", "empty"),
    ]:
        result = lab.transcript(case, turbo_read(text))
        assert not result["starts_off"] and result["form"] == kind
    assert lab.transcript(case, turbo_read("Nexa, apagá la luz"))["exact"]
    with pytest.raises(lab.Invalid):
        lab.transcript(case, dict(turbo_read(""), avg_logprob=float("nan")))


@pytest.fixture
def pipeline(tmp_path, monkeypatch):
    # Use a balanced miniature subset and synthetic S16 frames, never a real voice.
    source = [
        c
        for c in bank.grid()
        if c.pair in (0, 3, 22) and c.voice == 0 and c.profile == "near"
    ]
    monkeypatch.setattr(bank, "grid", lambda: iter(source))
    monkeypatch.setattr(
        lab.exp, "version", lambda cmd: "a" * 40 if "rev-parse" in cmd else ""
    )
    monkeypatch.setattr(bank, "version", lambda _: "mock")
    monkeypatch.setitem(
        sys.modules,
        "onnxruntime",
        SimpleNamespace(disable_telemetry_events=lambda: None),
    )
    assets = tmp_path / "assets"
    (assets / "voices").mkdir(parents=True)
    testpins = {}
    for name in bank.pins():
        path = assets / "voices" / name
        path.write_bytes(b"fixture")
        testpins[name] = lab.exp.digest(path)
    monkeypatch.setattr(bank, "pins", lambda: testpins)
    monkeypatch.setattr(bank, "voice", lambda *a: lambda _: "")

    def render(case, *a):
        return (
            bytes([1 if case.target or case.group == "removed_quote" else 2, 0]) * 1280
        )

    monkeypatch.setattr(bank, "render", render)
    calls = []
    yes, no = score("neksa_apaɣal"), score("neksa_apaɾal")

    def load_ipa(args, run):
        assert os.environ["CUDA_VISIBLE_DEVICES"] == ""
        run["model"] = lab.crops.PINS

        def run_ipa(raw):
            calls.append(("ipa", raw))
            return yes if raw[0] == 1 else no

        return run_ipa, lambda: True

    def load_turbo(args, run):
        assert os.environ["CUDA_VISIBLE_DEVICES"] == "0"

        def decode(raw):
            calls.append(("turbo", raw))
            return turbo_read(
                "Nexa, apagá la luz" if raw[0] == 1 else "Nexa, pagá la luz"
            )

        return decode, lambda: True

    monkeypatch.setattr(lab, "ipa_engine", load_ipa)
    monkeypatch.setattr(lab, "turbo_engine", load_turbo)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    root = tmp_path / "waves"
    assert lab.main(list(map(str, ["freeze", assets, root]))) == 0
    pin = lab.exp.digest(root / "manifest.json")

    def execute(stage, code=0, manifest=pin):
        out = tmp_path / stage
        command = [stage, assets, root, out, "--sha256", manifest]
        if stage == "turbo":
            prior = tmp_path / "score/run.json"
            command += ["--ipa", prior, lab.exp.digest(prior)]
        result = lab.main(list(map(str, command)))
        run = lab.exp.read_json(out / "run.json")
        assert result == code, run
        return run

    return root, calls, execute


def test_neutral_turbo_is_an_independent_pass_on_exact_same_pcm(pipeline):
    root, calls, run = pipeline
    ipa = run("score")
    compared = run("turbo")
    assert not ipa["supported"] and not ipa["production_authorized_by_report"]
    assert (
        ipa["timing"]["pcm16_sequence_sha256"]
        == compared["timing"]["pcm16_sequence_sha256"]
    )
    assert len(calls) == 24 and [x[1] for x in calls[:12]] == [x[1] for x in calls[12:]]
    for split in ("fit", "validation"):
        report = compared["reports"][split]
        assert report["primary"]["pairs"] == 1
        assert report["contrast/removed_quote"]["methods"]["separated"] == {"both": 1}
        assert report["all"]["methods"]["turbo"] == {"both": 1, "target_only": 2}
    with pytest.raises(SystemExit):
        run("score")


@pytest.mark.parametrize("fault", ["wave", "manifest", "pin", "receipt", "ipa", "gpu"])
def test_reject_tampering_or_wrong_device_before_decode(pipeline, monkeypatch, fault):
    root, calls, run = pipeline
    if fault in ("ipa", "gpu"):
        run("score")
        calls.clear()
        if fault == "ipa":
            with (root.parent / "score/scores.jsonl").open("ab") as f:
                f.write(b" ")
        else:
            monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
        rejected = run("turbo", 2)
    elif fault == "pin":
        rejected = run("score", 2, "9" * 64)
    else:
        path = {
            "wave": sorted(root.glob("*.wav"))[-1],
            "manifest": root / "manifest.json",
            "receipt": root / "run.json",
        }[fault]
        if fault == "receipt":
            path.write_text(json.dumps(dict(lab.exp.read_json(path), status="failed")))
        else:
            with path.open("ab") as f:
                f.write(b"x")
        rejected = run("score", 2)
    assert calls == [] and rejected["status"] == "failed" and "reports" not in rejected


def test_pairing_and_multiplicity_are_strict():
    e = asdict(score("neksa_apaɣal"))
    rows = [dict(id=c.key, wave="one", ipa=e) for c in bank.grid()]
    for bad in [rows[:-1], rows[::-1], rows + [rows[0]]]:
        with pytest.raises(lab.Invalid, match="unpaired_rows"):
            lab.summarize(bad)
    i = next(i for i, c in enumerate(bank.grid()) if c.group == "removed_quote")
    rows[i]["ipa"] = asdict(score("neksa_apara"))
    with pytest.raises(lab.Invalid, match="changed_twin"):
        lab.summarize(rows)


def test_no_compensation_for_lost_targets_or_new_crossings():
    certain = score("neksa_apaɣal")
    none = score("neksapɾende")

    def pair(before, after):
        def item(old, new):
            return {"ipa": asdict(replace(certain if new else none, previous=old))}

        return item(before[0], after[0]), item(before[1], after[1])

    gain = pair((True, True), (True, False))
    assert lab.improved(lab.paired([gain]))
    for loss in [
        pair((True, False), (False, False)),
        pair((False, False), (False, True)),
    ]:
        result = lab.paired([gain, gain, loss])
        assert not lab.improved(result)


def test_ctc_adapter_exercises_full_softmax_without_onnx():
    np = pytest.importorskip("numpy")
    engine = lab.crops.Engine.__new__(lab.crops.Engine)
    model = lab.ctc.Engine.__new__(lab.ctc.Engine)
    engine.model = model
    model.np, model.width = np, 392
    model.prefix = Probe(VOCAB)
    pcm = bytes(16000 * 2)
    count = lab.ctc.steps(len(pcm) // 2)
    logits = np.full((1, count, 392), -90, dtype=np.float32)
    for i, t in enumerate("neksa_apaɣal".ljust(count, "_")):
        logits[0, i, 0 if t == "_" else VOCAB[t]] = 0

    def run(outputs, feed):
        assert tuple(feed) == ("input_values",) and feed["input_values"].shape == (
            1,
            16000,
        )
        return [logits]

    model.session = SimpleNamespace(run=run)
    result = engine(pcm)
    assert result.split == pytest.approx(1.0) and result.decisions()["separated"]


def test_turbo_adapter_uses_neutral_fp16_on_the_full_signed_grid(tmp_path, monkeypatch):
    np = pytest.importorskip("numpy")
    model = tmp_path / "models" / "whisper-v3-turbo"
    model.mkdir(parents=True)
    for item in ("model.bin", "tokenizer.json", "config.json"):
        (model / item).write_bytes(b"synthetic")
    monkeypatch.setattr(lab, "version", lambda _: "test")
    monkeypatch.setattr(lab.contrast_names, "decoder", lambda opts: lambda pcm: pcm)
    run = {}
    decode, valid = lab.turbo_engine(SimpleNamespace(assets=tmp_path.resolve()), run)
    assert run["options"] == dict(
        engine="turbo",
        mode="frozen",
        beam=5,
        precision="float16",
        device="cuda",
        cpu_threads=2,
        prompt=None,
        hints=False,
        vocabulary=None,
        vad=False,
    )
    raw = np.array([-32768, -1, 0, 1, 32767], dtype="<i2").tobytes()
    pcm = decode(raw)
    assert pcm.dtype == np.float32 and (pcm * 32768).astype("<i2").tobytes() == raw
    assert valid()
    (model / "tokenizer.json").write_bytes(b"changed")
    assert not valid()
