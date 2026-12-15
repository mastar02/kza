"""Pure and model-free exercises of contrast training, evidence and split gates."""

import json
import math
import os
import sys
from collections import Counter
from types import SimpleNamespace as NS

import experiment as exp
import measure
import pytest
import wake_contrast as lab
import wake_contrast_fit as fit


def track(voice=0, role="initial", item=0, rate=1.0):
    return fit.Track(voice, item, role, "direct", 30 * fit.FRAME + 100, rate)


def test_predeclared_inventory_and_balanced_hard_pairs():
    items = fit.inventory()
    assert len(items) == len({i.text for i in items}) == 172
    assert Counter(i.role for i in items) == {
        "initial": 64,
        "rival": 64,
        "ambient": 20,
        "isolated": 12,
        "mention": 12,
    }
    assert (
        fit.recipe()["inventory_sha256"]
        == "143a8dfbfc58179fe0d029bac4629fb974898481e9e9ebfa5739a3b5556587e0"
    )
    assert len(fit.VOICES) == len(fit.PROFILES) == 3
    for i, row in enumerate(items):
        assert (measure.words(row.text)[0] == "nexa") == (row.role == "initial")
        if row.role == "initial":
            rival = items[i + 1]
            assert rival.pair == row.pair and rival.role == "rival"
            assert rival.text.partition(" ")[2] == row.text.partition(" ")[2]
    assert {r.text for r in items if r.role == "isolated"} == set(fit.RIVALS)


def test_folds_hold_out_a_whole_voice_including_negative_windows():
    tracks = [
        track(v, role, i)
        for v in range(3)
        for role in ("initial", "rival")
        for i in range(4)
    ]
    seen = []
    for train, test in fit.folds(tracks):
        seen.extend(test)
        assert set(train).isdisjoint(test)
        assert len({tracks[i].voice for i in test}) == 1
        assert not {tracks[i].voice for i in test} & {tracks[i].voice for i in train}
    assert sorted(seen) == list(range(len(tracks)))
    with pytest.raises(exp.Invalid):
        list(fit.folds(tracks[8:]))


@pytest.mark.parametrize("rate", [0.8463, 1.0, 1.1663])
def test_anchor_timing_and_refinement_never_use_an_unrelated_late_peak(rate):
    row = track(rate=rate)
    samples = list(fit.examples(row))
    initial = [step for step, positive, _ in samples if positive]
    assert 4 <= len(initial) <= 8
    for step, positive, _ in samples:
        t = ((step + fit.WINDOW) * fit.FRAME - row.onset) / fit.HZ
        if positive:
            assert 0.56 * rate <= t <= 1.04 * rate
        else:
            assert t <= 0.16 or t >= 1.75 * rate
    scores = [-3] * (fit.STEPS - fit.WINDOW + 1)
    scores[initial[1]] = 10
    scores[-1] = 20
    new = list(fit.examples(row, scores))
    assert [s for s, pos, _ in new if pos] == initial[:3]
    hard = list(fit.examples(track(role="rival"), scores))
    assert all(not pos for _, pos, _ in hard)
    assert hard[-1] == (len(scores) - 1, False, 2.5)


def test_calibration_limited_by_pooled_floor_then_by_the_worst_voice():
    rows = [track(v) for v in range(3) for _ in range(100)]
    assert fit.cutoff(rows, list(range(100)) * 3) == 3
    assert fit.cutoff(rows, list(range(300))) == 6
    rows.append(track(role="rival"))
    assert fit.cutoff(rows, list(range(300)) + [1e9]) == 6
    with pytest.raises(exp.Invalid):
        fit.cutoff(rows, [math.nan] * len(rows))
    with pytest.raises(exp.Invalid):
        fit.cutoff(rows[:200], range(200))


def test_stable_onset_ignores_isolated_click_and_rejects_silence():
    np = pytest.importorskip("numpy")
    pcm = np.zeros(1600, dtype="f4")
    with pytest.raises(exp.Invalid):
        fit.onset_index(pcm)
    pcm[0] = 0.45
    pcm[800:1200] = 0.10
    assert fit.onset_index(pcm) == 800
    pcm[799] = np.nan
    with pytest.raises(exp.Invalid):
        fit.onset_index(pcm)


def test_matched_conditions_and_repeatable_pcm(monkeypatch):
    np = pytest.importorskip("numpy")
    monkeypatch.setitem(
        sys.modules,
        "scipy.signal",
        NS(lfilter=lambda a, b, x: x, resample_poly=lambda x, p, q: x),
    )
    t = np.arange(8000)
    raw = np.sin(t / 10).astype("f4") * 0.2
    rates = []
    for profile in range(3):
        x, onset, rate = fit.augment(raw, 1, 2, 12, profile)
        assert x.dtype == np.float32 and x.shape == (fit.STEPS * fit.FRAME,)
        assert 30 * fit.FRAME <= onset < 31 * fit.FRAME
        assert np.array_equal(x, fit.augment(raw, 1, 2, 12, profile)[0])
        twin, t_onset, t_rate = fit.augment(-raw, 1, 2, 12, profile)
        assert (t_onset, t_rate) == (onset, rate)
        assert np.array_equal(x[:onset], twin[:onset])
        assert np.array_equal(x * 32768, np.rint(x * 32768))
        rates.append(rate)
    assert sorted(rates) == [0.91, 1, 1.09]


def test_exact_block_frontend_overlap_initial_history_and_reset(monkeypatch):
    np = pytest.importorskip("numpy")
    seen, histories = [], []

    def mel(_, batch):
        seen.append(batch["input"].copy())
        return [np.full((1, 8, 32), 10, dtype="f4")]

    def embed(_, batch):
        histories.append(batch["input_1"].reshape(76, 32).copy())
        return [np.full((1, 96), 5, dtype="f4")]

    monkeypatch.setattr(
        lab, "session", lambda path: NS(run=mel if "mel" in path else embed)
    )
    stream = lab.Stream({n: n for n in lab.FRONT})
    pcm = np.linspace(-1.1, 1.1, 12 * fit.FRAME, dtype="f4")
    result = stream(pcm)
    assert np.all(result == 5) and result.shape == (12, 96)
    assert seen[0].shape == (1, 1760)
    assert np.all(seen[0][:, :480] == 0)
    assert np.array_equal(
        seen[0][0, 480:], np.trunc(np.clip(pcm[:1280], -1, 1) * 32767)
    )
    assert np.array_equal(seen[0][:, -480:], seen[1][:, :480])
    assert np.all(histories[0][:-8] == 1) and np.all(histories[0][-8:] == 3)
    assert np.all(histories[1][-16:] == 3)
    stream(pcm)
    assert np.array_equal(histories[0], histories[12])
    with pytest.raises(exp.Invalid, match="invalid_pcm"):
        stream(pcm[:-1])


def test_calibration_excludes_held_out_speaker_and_folds_bias_into_head(monkeypatch):
    np = pytest.importorskip("numpy")
    rows = [track(v, r) for v in range(3) for r in ("initial", "rival")]
    x = np.zeros((len(rows), fit.STEPS, fit.WIDTH), dtype="f4")
    for i, t in enumerate(rows):
        x[i, :, 0] = t.voice
        x[i, :, 1] = 3 if t.role == "initial" else -3
    training = []

    def estimate(vectors, tracks):
        assert [t.voice for t in tracks] == vectors[:, 0, 0].tolist()
        training.append(sorted({t.voice for t in tracks}))
        w = np.zeros(fit.WINDOW * fit.WIDTH)
        w[1] = 1
        return (w, 0), [{"examples": len(tracks)}]

    monkeypatch.setattr(fit, "estimate", estimate)
    head, result = fit.calibrate(x, rows)
    assert training == [[1, 2], [0, 2], [0, 1], [0, 1, 2]]
    assert result["held_out_logit_cut"] == 3
    assert head[1] == pytest.approx(math.log(9) - 3)
    for row in result["folds"]:
        assert row["calibration_crossings"]["initial"]["hits"] == 1
        assert row["calibration_crossings"]["rival"]["hits"] == 0


def test_both_logistic_passes_use_only_their_fold_and_fold_scaling_into_weights(
    monkeypatch,
):
    np = pytest.importorskip("numpy")
    x = np.zeros((2, fit.STEPS, fit.WIDTH), dtype="f4")
    x[0, :, 1] = 9
    x[1, :, 1] = -3
    seen = []

    class Scale:
        def __init__(self, copy):
            assert copy is False

        def fit_transform(self, matrix):
            self.mean_ = np.ones(matrix.shape[1])
            self.scale_ = np.ones_like(self.mean_) * 2
            return (matrix - self.mean_) / self.scale_

    class Model:
        def __init__(self, **kwargs):
            assert kwargs["alpha"] > 0

        def fit(self, matrix, y, sample_weight):
            assert set(matrix[:, 1]) == {4, -2}
            seen.append(max(sample_weight))
            self.coef_ = np.zeros((1, matrix.shape[1]))
            self.coef_[0, 1] = 6
            self.intercept_ = [1]
            self.n_iter_ = np.array([1])

    monkeypatch.setitem(
        sys.modules, "sklearn.linear_model", NS(LogisticRegression=Model)
    )
    monkeypatch.setitem(sys.modules, "sklearn.preprocessing", NS(StandardScaler=Scale))
    monkeypatch.setitem(
        sys.modules, "sklearn.exceptions", NS(ConvergenceWarning=UserWarning)
    )
    head, summary = fit.estimate(x, [track(), track(role="ambient")])
    assert seen == [1, 2.5]
    assert summary[1]["positive_frames"] == 3
    pred = fit.predict(fit.windows(x), head)
    assert pred.shape == (2, fit.STEPS - fit.WINDOW + 1)
    assert pred[0, 0] == 25 and pred[1, 0] == -11


def test_export_checks_all_peak_and_boundary_windows(monkeypatch):
    np = pytest.importorskip("numpy")
    x = np.zeros((6, fit.STEPS, fit.WIDTH), dtype="f4")
    head = np.zeros(fit.WINDOW * fit.WIDTH), 0.0
    monkeypatch.setattr(lab, "detector", lambda _: lambda v: 0.5)
    assert lab.verify_export(None, x, head) == {"windows": 18, "max_abs_error": 0}
    monkeypatch.setattr(lab, "detector", lambda _: lambda v: 0.5001)
    with pytest.raises(exp.Invalid, match="onnx_score_drift"):
        lab.verify_export(None, x, head)


def test_scan_uses_first_equal_gate_and_earliest_peak():
    scores = iter([0.2, lab.GATE_F32, 0.92, 0.92, 0.7])
    frames = list(range(16))

    def head(window):
        assert len(window) == 12
        return next(scores)

    assert lab.scan(frames, head) == {"first": 13, "peak": 0.92, "peak_frame": 14}
    assert lab.scan(frames, lambda _: lab.GATE_F32 - 1e-7)["first"] is None
    with pytest.raises(exp.Invalid):
        lab.scan(frames, lambda _: math.nan)


def test_metrics_do_not_confuse_named_nonorders_with_false_names_or_hide_regressions():
    cases = {
        k: dict(named=k != "negative", request=k in ("a", "b"), onset=30 * fit.FRAME)
        for k in ("a", "b", "named", "negative")
    }
    rows = {
        k: {"reference": {"first": before}, "candidate": {"first": after}}
        for k, (before, after) in zip(
            cases, [(32, 30), (35, None), (None, 40), (None, 39)], strict=True
        )
    }
    report = lab.metrics(cases, rows)
    assert report["requests"]["lost"] == ["b"]
    assert report["unnamed"]["gained"] == ["negative"]
    assert report["named_nonorders"]["gained"] == ["named"]
    assert report["paired_first_delta_ms"]["p50"] == -160
    assert lab.blockers("tune", report) == [
        "tune_floor",
        "request_regression",
        "premature_crossings",
        "unnamed_regression",
    ]
    with pytest.raises(exp.Invalid):
        lab.metrics(cases, {})


def counters(hits=98, before=15, after=14):
    return {
        "requests": {
            "reference": measure.rate(98, 102),
            "candidate": measure.rate(hits, 102),
        },
        "unnamed": {
            "reference": measure.rate(before, 288),
            "candidate": measure.rate(after, 288),
        },
        "timing": {k: {"premature": 0} for k in ("reference", "candidate")},
    }


def test_fixed_gates_require_actual_reduction_and_tune_floor():
    assert lab.blockers("guard", counters()) == []
    assert lab.blockers("guard", counters(98, 17, 15)) == ["guard_no_gain"]
    assert lab.blockers("guard", counters(98, 12, 12)) == ["guard_no_gain"]
    assert lab.blockers("tune", counters(hits=97)) == [
        "tune_floor",
        "request_regression",
    ]
    assert lab.blockers("holdout", counters(hits=97)) == ["request_regression"]


@pytest.fixture
def command(tmp_path, monkeypatch):
    state = NS(
        root=tmp_path,
        assets=tmp_path / "assets",
        training=[],
        evaluation=[],
        mutator=None,
    )
    model_dir = state.assets / "models/wakeword"
    model_dir.mkdir(parents=True)
    pins = {}
    for name in (*lab.FRONT, lab.REFERENCE):
        path = model_dir / name
        path.write_bytes(name.encode())
        pins[name] = lab.digest(path)
    monkeypatch.setattr(lab, "P12", pins.pop(lab.REFERENCE))
    monkeypatch.setattr(lab, "FRONT", pins)
    voice_dir = state.assets / "voices"
    voice_dir.mkdir()
    voices = {}
    for name in lab.name_controls.voice_hashes():
        path = voice_dir / name
        path.write_bytes(name.encode())
        voices[name] = lab.digest(path)
    monkeypatch.setattr(lab.name_controls, "voice_hashes", lambda: voices)
    monkeypatch.setattr(lab, "version", lambda name: "1.test")
    monkeypatch.setattr(
        exp, "version", lambda cmd: "a" * 40 if "rev-parse" in cmd else ""
    )
    monkeypatch.setitem(
        sys.modules, "onnxruntime", NS(disable_telemetry_events=lambda: None)
    )
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    monkeypatch.setenv("NEXA_LAB_UNEXPECTED", "input")
    monkeypatch.setattr(
        exp, "validate_bank", lambda path: pytest.fail("unexpected bank access")
    )

    def train(output, paths, run):
        assert set(paths) == set(voices) | set(pins)
        assert os.environ["CUDA_VISIBLE_DEVICES"] == ""
        assert os.environ["OPENBLAS_NUM_THREADS"] == "2"
        assert "NEXA_LAB_UNEXPECTED" not in os.environ
        state.training.append(output)
        for key in pins:
            (output / key).write_bytes(paths[key].read_bytes())
        (output / lab.HEAD).write_bytes(b"candidate")
        run["artifacts"] = {**pins, lab.HEAD: lab.digest(output / lab.HEAD)}
        if state.mutator:
            state.mutator(output)

    monkeypatch.setattr(lab, "train", train)

    def invoke(mode, target, *args, code=0):
        output = tmp_path / target
        assert lab.main(list(map(str, [mode, state.assets, output, *args]))) == code
        assert os.environ["CUDA_VISIBLE_DEVICES"] == "1"
        assert output.stat().st_mode & 0o777 == 0o700
        assert all(not p.stat().st_mode & 0o077 for p in output.iterdir())
        data = exp.read_json(output / "run.json")
        assert not data["production_authorized_by_report"]
        return data

    state.invoke = invoke
    state.index = state.root / "fit" / "run.json"
    return state


def test_fit_cannot_read_a_bank_and_does_not_open_p12(command):
    (command.assets / "models/wakeword" / lab.REFERENCE).unlink()
    data = command.invoke("fit", "fit")
    assert data["state"] == "complete"
    assert data["artifacts"].keys() == {*lab.FRONT, lab.HEAD}
    assert len(command.training) == 1
    assert lab.main(["fit", str(command.assets), str(command.index.parent)]) == 2
    assert len(command.training) == 1


@pytest.mark.parametrize(
    "change", ["weights", "config", "extra_voice", "output", "error"]
)
def test_fit_rejects_wrong_assets_and_drift(command, monkeypatch, change, capsys):
    voices = command.assets / "voices"
    name = fit.VOICES[0][0]
    if change in {"weights", "config"}:
        ext = ".onnx" if change == "weights" else ".onnx.json"
        (voices / (name + ext)).write_bytes(b"unexpected")
    elif change == "extra_voice":
        fake = lab.name_controls.voice_hashes() | {"unknown.onnx": "0" * 64}
        monkeypatch.setattr(lab.name_controls, "voice_hashes", lambda: fake)
    elif change == "output":
        command.mutator = lambda output: (output / lab.HEAD).write_bytes(b"other")
    elif change == "error":

        def fail(_):
            raise ValueError("uncontrolled exception")

        command.mutator = fail
    data = command.invoke("fit", "fit", code=2)
    assert data["state"] == "error"
    assert "uncontrolled exception" not in json.dumps(data) + str(capsys.readouterr())
    assert bool(command.training) == (change in {"output", "error"})


@pytest.mark.parametrize(
    "change,reason",
    [
        ("head", "candidate_changed"),
        ("source", "unqualified_reference"),
        ("gate", "unqualified_reference"),
        ("pin", "reference_sha256"),
        ("split", "unknown_bank"),
        ("missing", "qualification_required"),
        ("blocked", "unqualified_reference"),
        ("other_fit", "qualification_mismatch"),
    ],
)
def test_fail_before_any_bank_on_bad_fit_or_qualification(command, change, reason):
    current = command.invoke("fit", "fit")
    if change == "head":
        command.index.with_name(lab.HEAD).write_bytes(b"changed")
    if change == "source":
        current["source"]["contrast"]["wake_contrast_fit.py"] = "0" * 64
    if change == "gate":
        current["recipe"]["threshold"] = 0.89
    command.index.write_text(json.dumps(current))
    pin = "0" * 64 if change == "pin" else lab.digest(command.index)
    extra = []
    if change in {"blocked", "other_fit"}:
        path = command.root / "qualified" / "run.json"
        path.parent.mkdir()
        data = current | dict(
            operation="compare",
            bank={"split": "tune"},
            fit_sha256="f" * 64,
            head_sha256=current["artifacts"][lab.HEAD],
            metrics=counters(),
            state="blocked" if change == "blocked" else "complete",
        )
        path.write_text(json.dumps(data))
        extra = ["--qualified", path, lab.digest(path)]
    split = "unsupported" if change == "split" else "guard"
    data = command.invoke(
        "compare",
        "out",
        "--fit",
        command.index,
        pin,
        "--bank",
        command.root / split,
        "0" * 64,
        *extra,
        code=2,
    )
    assert data["error"] == reason


def test_comparison_scores_identical_vectors_and_reports_blocked_trial(
    command, monkeypatch
):
    np = pytest.importorskip("numpy")
    from test_experiment import bank

    command.invoke("fit", "fit")
    root = bank(command.root / "tune", "tune")
    index = root / "manifest.jsonl"
    case = exp.read_json(index)
    monkeypatch.setattr(
        exp,
        "validate_bank",
        lambda _: (
            {case["id"]: case},
            {"split": "tune", "manifest_sha256": lab.digest(index)},
        ),
    )
    vectors = np.zeros((24, 96), dtype=np.float32)
    monkeypatch.setattr(lab, "Stream", lambda paths: lambda pcm: vectors)

    def detector(path):
        def head(window):
            assert np.shares_memory(window, vectors)
            return 0.91 if path.name == lab.HEAD else 0.89

        return head

    monkeypatch.setattr(lab, "detector", detector)
    data = command.invoke(
        "compare",
        "out",
        "--fit",
        command.index,
        lab.digest(command.index),
        "--bank",
        root,
        lab.digest(index),
        code=3,
    )
    assert data["state"] == "blocked"
    assert data["fit_sha256"] == lab.digest(command.index)
    assert data["blockers"] == ["tune_floor"]
    assert data["metrics"]["requests"]["gained"] == [case["id"]]
    assert data["cases"][case["id"]]["candidate"]["peak_frame"] == 12


def test_synthesis_uses_only_the_fixed_piper_inventory_and_three_matched_profiles(
    tmp_path, monkeypatch
):
    np = pytest.importorskip("numpy")
    calls = []
    monkeypatch.setitem(sys.modules, "piper_tts", NS(PiperVoice=NS, SynthesisConfig=NS))
    monkeypatch.setitem(
        sys.modules, "piper_tts.config", NS(PiperConfig=NS(from_dict=lambda data: data))
    )
    inventory = fit.inventory()[:2]
    monkeypatch.setattr(fit, "inventory", lambda: inventory)
    paths = {}
    for name, _, _ in fit.VOICES:
        paths[name + ".onnx"] = name
        config = tmp_path / (name + ".onnx.json")
        config.write_text("{}")
        paths[config.name] = config

    def render(tts, text, config):
        calls.append((tts.session, text))
        assert config.noise_scale == config.noise_w_scale == 0
        return np.zeros(1024, dtype="f4")

    monkeypatch.setattr(fit.corpus, "render", render)
    monkeypatch.setattr(fit, "augment", lambda raw, rate, *_: (raw, 500, rate))
    x, tracks, sha = fit.training_set(
        paths, lambda path: path, lambda pcm: np.zeros((76, 96), dtype="f4")
    )
    assert len(calls) == 6 and len(tracks) == 18
    assert x.shape == (18, 76, 96) and len(sha) == 64
    assert {item.text for item in inventory} == {text for _, text in calls}
    assert {item.profile for item in tracks} == set(fit.PROFILES)
