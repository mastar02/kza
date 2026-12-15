"""No weights. Synthetic arithmetic, dummy audio, and authenticated CLI contracts."""

import json
import math
from pathlib import Path

import experiment as exp
import measure
import pytest
import test_name_controls as control_tests
import test_wake_contrast as v1_tests
import wake_contrast as lab
import wake_contrast_fit as fit
import wake_contrast_v2 as kw

v1_command = v1_tests.command
control_bank = control_tests.frozen


@pytest.mark.parametrize("rate", [0.8463, 1.0, 1.1663])
@pytest.mark.parametrize("peak", [0, 1, -2, -1])
def test_refined_triples_inside_support_even_at_an_edge(rate, peak):
    row = v1_tests.track(rate=rate)
    valid = [i for i, y, _ in fit.examples(row) if y]
    scores = [-2.0] * (fit.STEPS - fit.WINDOW + 1)
    scores[-1] = 12  # Outside the permitted support.
    scores[valid[peak]] = 4
    old = [i for i, y, _ in fit.examples(row, scores) if y]
    assert bool(set(old) - set(valid)) == (peak in (0, -1))
    selected = kw.refine(row, scores)
    hits = [(i, w) for i, y, w in fit.examples(row, selected) if y]
    expected = valid[:3] if peak >= 0 else valid[-3:]
    assert hits == [(i, 2.0) for i in expected]
    assert valid[peak] in expected
    assert kw.refine(v1_tests.track(role="rival"), scores) is scores


def test_logistic_root_known_solution_and_separate_class_means():
    assert kw.balanced_cut([0], [0]) == pytest.approx(math.log(2))
    assert kw.balanced_cut([-2] * 4, [-2] * 75) == pytest.approx(-2 + math.log(2))
    positive = [-0.2, 0.7, 3.8]
    negative = [-6.0, -4.0, -0.8, 0.7]
    root = kw.balanced_cut(positive, negative)
    assert kw.balanced_cut(positive * 15, negative) == pytest.approx(root)
    assert kw.balanced_cut(positive, negative * 7) == pytest.approx(root)
    assert kw.balanced_cut(positive, [x + 1 for x in negative]) > root

    def loss(x):
        pos = sum(math.log1p(math.exp(x - v)) for v in positive)
        neg = sum(math.log1p(math.exp(v - x)) for v in negative)
        return pos / len(positive) + 2 * neg / len(negative)

    assert all(loss(root) < loss(root + d) for d in (-1, -0.001, 0.001, 1))


@pytest.mark.parametrize(
    "pos,neg", [([], [0]), ([0], []), ([math.nan], [0]), ([0], [math.inf])]
)
def test_no_cut_without_complete_finite_classes(pos, neg):
    with pytest.raises(exp.Invalid):
        kw.balanced_cut(pos, neg)


def trials():
    return [
        v1_tests.track(v, role=role)
        for v in range(3)
        for role in (*kw.ROLES, "ambient", "ambient")
    ]


def test_median_resists_one_atypical_voice_and_zero_bounds_the_cut():
    rows = trials()
    peaks = [25 if row.voice == 1 and row.role == "initial" else 0 for row in rows]
    cut, info = kw.cutoff(rows, peaks)
    assert info["folds"][1]["root"] > info["folds"][0]["root"]
    assert cut == pytest.approx(math.log(2))
    assert kw.cutoff(rows, [-3.0] * len(rows))[0] == 0
    with pytest.raises(exp.Invalid, match="missing_controls"):
        kw.cutoff(rows[:-2], peaks[:-2])


@pytest.mark.parametrize("high,hits", [([3, 3, -1], 0), ([12, 3, -1], 1)])
def test_worst_voice_ambient_floor_is_strict_even_for_tied_scores(high, hits):
    rows = trials()
    peaks = [0.0] * len(rows)
    ambient = [
        i for i, row in enumerate(rows) if row.voice == 2 and row.role == "ambient"
    ]
    for i, value in zip(ambient, high, strict=True):
        peaks[i] = value
    cut, info = kw.cutoff(rows, peaks)
    assert cut == pytest.approx(3.002)
    rates = info["folds"][-1]["calibration_crossings"]
    assert rates["ambient"] == measure.rate(hits, 3)
    assert rates["initial"]["hits"] == 0  # No hidden recall-based fallback.


@pytest.fixture
def fold_inputs(monkeypatch):
    np = pytest.importorskip("numpy")
    items = [fit.Utterance(role, "synthetic", i) for i, role in enumerate(kw.ROLES)]
    monkeypatch.setattr(fit, "inventory", lambda: items)
    rows = [
        fit.Track(v, i, item.role, p, fit.FRAME * 30, 1.0)
        for v in range(3)
        for i, item in enumerate(items)
        for p in fit.PROFILES
    ]
    x = np.zeros((len(rows), fit.STEPS, fit.WIDTH), dtype="f4")
    for i, row in enumerate(rows):
        x[i, :, 0] = row.voice
        x[i, :, 1] = 2 if row.role == "initial" else -2
    return x, rows


def test_excluded_predictions_before_full_refit_and_intercept(fold_inputs, monkeypatch):
    np = pytest.importorskip("numpy")
    x, tracks = fold_inputs
    calls = []

    def estimate(vectors, subset):
        assert vectors[:, 0, 0].tolist() == [row.voice for row in subset]
        voices = sorted({row.voice for row in subset})
        calls.append(voices)
        weight = np.zeros(fit.WINDOW * fit.WIDTH)
        weight[1] = 1
        return (weight, 10.0 if len(voices) == 3 else 0.0), []

    monkeypatch.setattr(kw, "estimate", estimate)
    (_, b), stats = kw.calibrate(x, tracks)
    assert calls == [[1, 2], [0, 2], [0, 1], [0, 1, 2]]
    cut = kw.balanced_cut([2], [-2])
    assert stats["held_out_logit_cut"] == pytest.approx(cut)
    assert b == pytest.approx(10 + math.log(9) - cut)
    for fold in stats["folds"]:
        assert fold["calibration_crossings"]["ambient"]["hits"] == 0
        assert fold["calibration_crossings"]["initial"]["hits"] == 3
    assert len(stats["held_out_peaks_sha256"]) == 64


def test_reject_leaked_voice_or_duplicate_before_estimate(fold_inputs, monkeypatch):
    x, tracks = fold_inputs
    monkeypatch.setattr(
        kw, "estimate", lambda *args: pytest.fail("leaked into training")
    )
    with pytest.raises(exp.Invalid, match="incomplete_training_grid"):
        kw.calibrate(x, [*tracks[:-1], tracks[0]])
    monkeypatch.setattr(fit, "folds", lambda rows: [(list(range(1, len(rows))), [0])])
    with pytest.raises(exp.Invalid, match="speaker_leakage"):
        kw.calibrate(x, tracks)


def test_replay_keeps_history_but_excludes_lead_peaks(monkeypatch):
    np = pytest.importorskip("numpy")
    seen = []

    def frontend(samples):
        assert len(samples) == 42 * fit.FRAME
        assert samples[30 * fit.FRAME] == 0.5
        assert np.all(samples[: 30 * fit.FRAME] == 0)
        return np.arange(1, 43)

    def head(window):
        seen.append(window[-1])
        return 0.99 if window[-1] <= 30 else 0.95 if window[-1] in (31, 33) else 0

    monkeypatch.setattr(lab, "Stream", lambda _: frontend)
    monkeypatch.setattr(lab, "detector", lambda _: head)
    pair = kw.Pair({lab.REFERENCE: None}, None)
    row = pair(b"\x00\x40" * (fit.FRAME + 1), padded=True)
    assert seen == list(range(31, 43)) * 2
    assert (
        row["reference"]
        == row["candidate"]
        == {"first": 1, "peak_frame": 1, "peak": 0.95}
    )


class Always:
    heads = ("reference", "candidate")

    def __call__(self, pcm, padded):
        assert isinstance(pcm, bytes) and padded
        return {"reference": {"first": None}, "candidate": {"first": 5}}


def test_counterfactuals_keep_lost_context_separate_from_intact_rivals(control_bank):
    run = {}
    kw.evaluate_controls(Always(), Path(control_bank[1]), control_bank[6], run)
    assert run["diagnostic_only"] and len(run["cases"]) == 44
    assert run["metrics"]["candidate"]["whole_rivals"] == measure.rate(9, 9)
    assert run["metrics"]["reference"]["whole_rivals"] == measure.rate(0, 9)
    stats = run["metrics"]["candidate"]
    assert stats["intact_false_initial_name"] == measure.rate(21, 21)
    assert stats["context"]["negation"]["removed"] == measure.rate(3, 3)
    assert stats["context"]["quote"]["partial"] == measure.rate(3, 3)


def test_inconsistent_identical_context_suffix_fails(control_bank):
    class Unstable(Always):
        step = 0

        def __call__(self, pcm, padded):
            self.step += 1
            return {"candidate": {"first": self.step}}

    with pytest.raises(exp.Invalid, match="identical_suffix_drift"):
        kw.evaluate_controls(Unstable(), Path(control_bank[1]), control_bank[6], {})


@pytest.fixture
def cmd(v1_command, monkeypatch):
    # Only replace the artifact writer in the CLI. The v1 fixture supplies
    # tiny dummy voice files, immutable frontend pins, and a stub runtime.
    monkeypatch.setattr(lab, "HEAD", kw.HEAD)
    monkeypatch.setattr(kw, "version", lab.version)
    monkeypatch.setattr(kw, "train", lab.train)
    monkeypatch.setattr(lab, "main", kw.main)
    return v1_command


def test_cli_training_has_no_reference_head_or_evaluation_path(cmd):
    (cmd.assets / "models/wakeword" / lab.REFERENCE).unlink()
    data = cmd.invoke("fit", "fit")
    assert data["state"] == "complete"
    assert data["schema"] == kw.SCHEMA
    assert lab.REFERENCE not in data["inputs"]
    assert data["recipe"]["threshold"] == 0.9
    assert data["recipe"]["calibration"]["negative_cost"] == 2
    with pytest.raises(SystemExit):
        kw.arguments(["fit", "assets", "out", "--bank", "unused", "0" * 64])


@pytest.mark.parametrize(
    "tamper,error",
    [
        ("threshold", "unqualified_reference"),
        ("v1", "unqualified_reference"),
        ("runner", "unqualified_reference"),
        ("root", "reference_sha256"),
        ("candidate", "candidate_changed"),
        ("frontend", "candidate_changed"),
        ("missing", "qualification_required"),
        ("blocked", "unqualified_reference"),
        ("other_head", "qualification_mismatch"),
        ("other_fit", "qualification_mismatch"),
        ("failed_tune", "qualification_mismatch"),
        ("controls", "unqualified_reference"),
    ],
)
def test_no_reserved_read_with_unqualified_or_changed_evidence(
    cmd, tamper, error, monkeypatch
):
    original = cmd.invoke("fit", "fit")
    if tamper == "candidate":
        cmd.index.with_name(kw.HEAD).write_bytes(b"other")
    if tamper == "frontend":
        cmd.index.with_name("melspectrogram.onnx").write_bytes(b"other")
    if tamper == "threshold":
        original["recipe"]["threshold"] = 0.91
    if tamper == "v1":
        original["schema"] = lab.SCHEMA
    if tamper == "runner":
        original["source"]["contrast"]["wake_contrast_v2.py"] = "f" * 64
    cmd.index.write_text(json.dumps(original))
    pin = "0" * 64 if tamper == "root" else lab.digest(cmd.index)
    extra = []
    if tamper in ("blocked", "other_head", "other_fit", "failed_tune", "controls"):
        index = cmd.root / "previous" / "run.json"
        index.parent.mkdir()
        qualified = dict(
            original,
            operation="controls" if tamper == "controls" else "compare",
            state="blocked" if tamper == "blocked" else "complete",
            bank={"split": "tune", "manifest_sha256": kw.ctc.BANKS["tune"]},
            inputs={**lab.FRONT, lab.REFERENCE: lab.P12},
            metrics=v1_tests.counters(hits=97 if tamper == "failed_tune" else 98),
            head_sha256="f" * 64
            if tamper == "other_head"
            else original["artifacts"][kw.HEAD],
            fit_sha256="1" * 64 if tamper == "other_fit" else pin,
        )
        index.write_text(json.dumps(qualified))
        extra = ["--qualified", index, lab.digest(index)]
    monkeypatch.setattr(
        kw, "Pair", lambda *_: pytest.fail("loaded before qualification")
    )
    monkeypatch.setattr(kw, "evaluate_bank", lambda *_: pytest.fail("read reserve"))
    data = cmd.invoke(
        "compare",
        "out",
        "--fit",
        cmd.index,
        pin,
        "--bank",
        cmd.root / "guard",
        "1" * 64,
        *extra,
        code=2,
    )
    assert data["error"] == error


def test_controls_cannot_be_redirected_to_an_evaluation_bank(cmd, monkeypatch):
    cmd.invoke("fit", "fit")
    monkeypatch.setattr(kw, "Pair", lambda *_: pytest.fail("unexpected model"))
    data = cmd.invoke(
        "controls",
        "out",
        "--fit",
        cmd.index,
        lab.digest(cmd.index),
        "--controls",
        cmd.root / "holdout",
        "1" * 64,
        code=2,
    )
    assert data["error"] == "invalid_control_path"


def test_second_pass_changes_only_the_positive_anchor(monkeypatch):
    np = pytest.importorskip("numpy")
    tracks = [v1_tests.track(), v1_tests.track(role="rival")]
    x = np.zeros((2, fit.STEPS, fit.WIDTH), dtype="f4")
    valid = [step for step, positive, _ in fit.examples(tracks[0]) if positive]
    x[0, valid[0], 0] = 9
    x[1, 17, 0] = 4
    calls = []

    def logistic(view, rows, selectors):
        calls.append(selectors)
        weight = np.zeros(fit.WINDOW * fit.WIDTH)
        weight[0] = len(calls)
        return (weight, len(calls)), {}

    monkeypatch.setattr(fit, "logistic", logistic)
    head, _ = kw.estimate(x, tracks)
    assert calls[0] is None and head[1] == head[0][0] == 1.5
    assert [i for i, yes, _ in fit.examples(tracks[0], calls[1][0]) if yes] == valid[:3]
    assert list(fit.examples(tracks[1], calls[1][1]))[-1] == (17, False, 2.5)


def test_qualified_same_fit_rechecked_after_evaluation(cmd, monkeypatch):
    fitted = cmd.invoke("fit", "fit")
    pin = lab.digest(cmd.index)
    played = []

    class Pair:
        def __init__(self, paths, candidate):
            assert lab.digest(candidate) == fitted["artifacts"][kw.HEAD]
            self.times = {"candidate": [], "reference": []}

    def simulation(pair, root, manifest, run):
        assert not root.exists()  # Double only. No external evaluation WAV access.
        played.append(root.name)
        report = v1_tests.counters()
        run.update(
            bank={"split": root.name, "manifest_sha256": manifest},
            metrics=report,
            blockers=lab.blockers(root.name, report),
        )

    monkeypatch.setattr(kw, "Pair", Pair)
    monkeypatch.setattr(kw, "evaluate_bank", simulation)
    tune = cmd.invoke(
        "compare",
        "paired",
        "--fit",
        cmd.index,
        pin,
        "--bank",
        cmd.root / "tune",
        kw.ctc.BANKS["tune"],
    )
    assert tune["state"] == "complete"
    prior = cmd.root / "paired" / "run.json"
    trial = cmd.invoke(
        "compare",
        "independent",
        "--fit",
        cmd.index,
        pin,
        "--bank",
        cmd.root / "guard",
        kw.ctc.BANKS["guard"],
        "--qualified",
        prior,
        lab.digest(prior),
    )
    assert trial["state"] == "complete"
    assert trial["fit_sha256"] == pin and trial["qualified_sha256"] == lab.digest(prior)
    assert played == ["tune", "guard"]


@pytest.mark.parametrize("changed", ["wav", "manifest"])
def test_changed_control_pack_is_rejected(control_bank, changed):
    path = Path(control_bank[1])
    name = "manifest.json" if changed == "manifest" else "controls-0-0-Nexa-whole.wav"
    (path / name).write_bytes(b"changed")
    with pytest.raises(exp.Invalid, match="hash_mismatch"):
        kw.evaluate_controls(Always(), path, control_bank[6], {})
