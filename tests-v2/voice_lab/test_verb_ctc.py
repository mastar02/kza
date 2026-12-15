"""Offline, synthetic contracts for the IPA verb diagnostic. No real model."""

import itertools
import json
import math
from collections import Counter
from dataclasses import replace
from types import SimpleNamespace

import pytest

import corpus
import test_experiment
import test_name_controls
import verb_ctc as v
from verb_ctc_phonemes import Contains, Detector, Evidence

cli = test_experiment.cli
control_bank = test_name_controls.frozen
SOURCE = v.controls.source
VOCAB = {
    "<pad>": 0,
    **{c: i for i, c in enumerate("nɛekɡɣszaɑɐlʃoiujtpβbɸfvɾrɹʁɪmŋɲdðɟθəɔwʎʝ", 1)},
}


def score(path):
    d = Detector(VOCAB)
    d.limit = len(path)
    return d.posterior([{0 if c == "_" else VOCAB[c]: 1.0} for c in path])


@pytest.mark.parametrize(
    "path,expected",
    [
        ("__nɛksa_pɾenðe", "prender"),
        ("neksa_ensende", "encender"),
        ("neksapaɣa", "apagar"),
        ("neksa_apaɡame", "apagar"),
        ("neksanoprendas", "abstain"),
        ("neksaapaɣalaluzmejɔɾno", "abstain"),
        ("neksaestaapaɣada", "abstain"),
        ("neksakomoprende", "abstain"),
        ("neksaprendeoapaɣa", "abstain"),
        ("neksafrasepɾende", "abstain"),
        ("neksa_aprende", "abstain"),
        ("aleksaprende", "abstain"),
        ("neksasprende", "abstain"),
        ("prende", "abstain"),
        ("________", "abstain"),
    ],
)
def test_ipa_claim_or_abstention(path, expected):
    assert score(path).choose(0.025, conservative=True) == expected


@pytest.mark.parametrize("patterns", [("no", "ono"), ("nn", "non"), ("nono",)])
def test_ctc_anywhere_matches_enumeration_of_all_collapsed_paths(patterns):
    # Repeats, overlapping hits, other symbols and blanks all consume mass.
    frames = [{"n": 0.32, "o": 0.30, "_": 0.22, "x": 0.16}] * 6
    expected = 0.0
    for path in itertools.product(*frames):
        collapsed = "".join(c for c, _ in itertools.groupby(path) if c != "_")
        if any(pattern in collapsed for pattern in patterns):
            expected += math.prod(
                frame[t] for frame, t in zip(frames, path, strict=True)
            )
    subset = [{0: f["_"], VOCAB["n"]: f["n"], VOCAB["o"]: f["o"]} for f in frames]
    assert Contains(patterns, VOCAB).posterior(subset) == pytest.approx(expected)


def test_tie_threshold_opposite_and_independent_negation():
    e = Evidence(True, 0.8, 0.2, 0, 0, 0)
    assert e.choose(0.1, conservative=False) == v.ABSTAIN
    e = replace(e, encender=0.199, apagar=0.025)
    assert e.choose(0.8, conservative=False) == "prender"
    assert e.choose(0.8, conservative=True) == v.ABSTAIN
    e = score("neksanoapaɣes")
    assert e.no == e.apagar == 1 and e.choose(0.1, conservative=True) == v.ABSTAIN


def test_inventory_is_not_a_binary_task():
    for split, counts in v.COUNTS.items():
        rows = [
            v.label(dict(text=t, expected=k, named=t.startswith("Nexa, ")))
            for t, k in corpus.phrases(split)
        ]
        factor = len(corpus.VOICES[split]) * (2 if split == "tune" else 4)
        targets = Counter(r.target for r in rows * factor)
        assert (sum(targets.values()), targets["on"], targets["off"]) == counts
    with pytest.raises(v.Invalid, match="inconsistent_target"):
        v.label(dict(text="Nexa, apagá", expected="on", named=True))


def training():
    return [
        v.Row("full_tune", v.Label(v.polarity(f), f, f, "absent"), score("neksa" + p))
        for f, p in zip(v.FAMILIES, ("prende", "ensende", "apaɣa"), strict=True)
    ]


def test_fit_is_tune_only_and_cannot_hide_absent_families_or_inversions():
    rows = training()
    assert v.fit(rows)["selected"] == max(v.GRID)
    assert v.fit(rows[1:])["selected"] is None
    assert v.fit(rows + [replace(rows[0], scores=rows[2].scores)])["selected"] is None
    other = replace(rows[0], ref=replace(rows[0].ref, target="other"))
    assert v.fit(rows + [other])["selected"] is None
    for changed in (
        replace(other, source="full_holdout"),
        replace(other, source="native"),
        replace(other, turbo=("on", False)),
    ):
        with pytest.raises(v.Invalid, match="fit_leak"):
            v.fit(rows + [changed])


def test_metrics_separate_turbo_no_pair_and_outside_target():
    a, b, c = training()
    rows = [
        replace(a, turbo=("off", False)),
        replace(b, scores=c.scores, turbo=("on", False)),
        replace(c, scores=score("neksanoapaɣes"), turbo=("off", True)),
    ]
    item = v.summary(rows, 0.025)["conservative"]
    assert item["outcomes"] == {"correct": 1, "inverted": 1, "abstained": 1}
    assert item["by_target_turbo_to_ipa"] == {
        "on/off->on": 1,
        "on/on->off": 1,
        "off/off->abstain": 1,
    }
    assert not v.summary([a], 0.025)["lexical"].get("turbo_to_ipa")


@pytest.fixture
def study(cli, control_bank, monkeypatch):
    """Native v2 evidence, manifests and silent WAVs via existing test doubles."""
    monkeypatch.setattr(v.controls, "source", SOURCE)
    root = cli.root
    argv = [root, cli.assets, root / "result"]
    sizes = {"tune": 3, "guard": 1, "holdout": 1}
    monkeypatch.setattr(
        v.exp,
        "expected_grid",
        lambda s, *_: {f"{s}-0-{i:03}-0" for i in range(sizes[s])},
    )
    monkeypatch.setitem(
        v.crops.RUNNERS,
        v.exp.digest(v.exp.LAB / "experiment.py"),
        v.exp.digest(v.exp.LAB / "measure.py"),
    )
    for split, n in sizes.items():
        cli.bank = test_experiment.bank(root / split, split)
        manifest = cli.bank / "manifest.jsonl"
        for i in range(1, n):
            extra = test_experiment.bank(root / str(i), split, i)
            with manifest.open("ab") as sink:
                sink.write((extra / "manifest.jsonl").read_bytes())
            wav = next(extra.glob("*.wav"))
            wav.rename(cli.bank / wav.name)
        monkeypatch.setitem(v.crops.BANKS, split, v.exp.digest(manifest))
        monkeypatch.setitem(
            v.COUNTS,
            split,
            (n, 2, 1) if split == "tune" else (n, int(split == "holdout"), 0),
        )
        cli.silent = split == "holdout"
        cli.run(name="capture-" + split, code=3 if split == "tune" else 0)
        index = root / ("capture-" + split) / "run.json"
        argv.extend(["--" + split, index, v.exp.digest(index)])
    argv.extend(["--controls", control_bank[1], control_bank[6]])
    ipa = cli.assets / "ipa"
    ipa.mkdir()
    for name in v.crops.PINS:
        path = ipa / name
        path.write_text(json.dumps(VOCAB) if name == "vocab.json" else "dummy")
        monkeypatch.setitem(v.crops.PINS, name, v.exp.digest(path))
    calls = []

    class Fake:
        def __init__(self, paths, threads, run):
            self.model = SimpleNamespace()

        def __call__(self, pcm):
            assert type(pcm) is bytes
            calls.append(pcm)
            return score("neksaprende")

    monkeypatch.setattr(v.crops, "Engine", Fake)
    return root, list(map(str, argv)), calls


def test_integrated_study_freezes_before_native_or_controls(study, monkeypatch):
    root, args, calls = study
    fit = v.fit

    def check(rows):
        assert len(calls) == len(rows) == 3
        return fit(rows)

    monkeypatch.setattr(v, "fit", check)
    assert v.main(args) == 0
    run = json.loads((root / "result/run.json").read_text())
    assert run["blocked"] and not run["production_authorized_by_report"]
    assert run["fit"]["selected"] is None and run["cutoff"] == 0.025
    results = run["reports"]
    assert results["native_holdout"]["unpublished_wav"] == {"on": 1}
    assert results["native_guard"]["marked_cut"]["n"] == 1
    assert results["controls"]["by_group"]["negation/partial"]["n"] == 3
    assert results["controls"]["no_evidence"]["removed->0"] == 3
    assert results["controls"]["conservative"]["outcomes"] == {"probe_called": 44}
    assert results["native_guard"]["all_clips"]["conservative"]["polarity_matrix"] == {
        "other->on": 1
    }
    assert len(calls) == 3 + 3 + 1 + 1 + 1 + 44
    with pytest.raises(SystemExit):
        v.main(args)


@pytest.mark.parametrize(
    "fault", ["pin", "reads", "manifest", "controls", "recipe", "wav"]
)
def test_tampering_fails_before_inference(study, fault):
    root, args, calls = study
    index = root / "capture-tune/run.json"
    if fault == "pin":
        args[5] = "a" * 64
    elif fault == "recipe":
        data = json.loads(index.read_text())
        data["decoder"]["hints"] = True
        index.write_text(json.dumps(data))
        args[5] = v.exp.digest(index)
    else:
        path = {
            "reads": root / "capture-guard/reads.jsonl",
            "manifest": root / "holdout/manifest.jsonl",
            "wav": next((root / "tune").glob("*.wav")),
            "controls": root / "generated/manifest.json",
        }[fault]
        with path.open("ab") as f:
            f.write(b" ")
    assert v.main(args) == 2 and not calls
    run = json.loads((root / "result/run.json").read_text())
    assert "reports" not in run and "fit" not in run


def test_inference_adapter_goes_from_pcm_to_all_probes_without_transcript():
    np = pytest.importorskip("numpy")
    engine = v.crops.Engine.__new__(v.crops.Engine)
    model = v.ctc.Engine.__new__(v.ctc.Engine)
    engine.model = model
    model.np = np
    model.width = len(VOCAB)
    model.prefix = Detector(VOCAB)
    pcm = np.arange(8000, dtype="<i2").tobytes()
    steps = v.ctc.steps(len(pcm) // 2)
    logits = np.full((1, steps, len(VOCAB)), -90.0, dtype=np.float32)
    for t, c in enumerate("neksanoapaɣes".ljust(steps, "_")):
        logits[0, t, 0 if c == "_" else VOCAB[c]] = 0.0
    model.session = SimpleNamespace(run=lambda outputs, feed: [logits])
    evidence = engine(pcm)
    assert evidence.named
    assert evidence.no == evidence.apagar == 1
    assert evidence.choose(0.025, conservative=True) == v.ABSTAIN


def test_temporary_ambiguity_is_not_resolvable_from_collapsed_ipa():
    assert score("neksaprende") == score("neksaaprende")
    assert score("neksa_aprende").rival == 1


def test_failed_revalidation_discards_calibration_and_aggregates(study, monkeypatch):
    root, args, calls = study
    original = v.control_rows

    def change(*a):
        summary = original(*a)
        (root / "capture-guard/reads.jsonl").write_text("{}")
        return summary

    monkeypatch.setattr(v, "control_rows", change)
    assert v.main(args) == 2 and calls
    run = json.loads((root / "result/run.json").read_text())
    assert run["stage"] == "validation"
    assert not {"reports", "fit", "blocked", "cutoff"} & run.keys()
