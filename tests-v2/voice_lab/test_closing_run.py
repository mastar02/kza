"""Two-stage WK300 runner with invented opportunities and inference doubles."""

import copy
import json
from types import SimpleNamespace as Obj

import numpy as np
import pytest

import closing_run as run
from experiment import Invalid
from hybrid_run import encode, sha

SEAL = "d" * 64


def _opportunity():
    return dict(
        source="5" * 40,
        seal=SEAL,
        plan=run.evidence.PLAN,
        independent_validation=False,
        synthetic_only=True,
        physical_actions_measured=False,
        training_permitted=True,
        production_authorized_by_report=False,
        drift=0,
        summaries={k: dict(training_permitted=True, veto={}) for k in run.PASSES},
    )


def _fits():
    return dict(
        threshold=0.3,
        **{
            k: dict(reject=dict(scored=6, passed=0), positive=dict(passed=3))
            for k in ("calibration", "held")
        },
    )


@pytest.fixture
def fixed(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    root.chmod(0o700)
    called = []
    base = _opportunity()

    def read(directory, seal):
        assert directory == root and seal == SEAL
        return "rows", copy.deepcopy(base)

    def infer(directory, rows):
        assert directory == root and rows == "rows"
        called.append(rows)
        return dict(next_synthetic_bank=False)

    monkeypatch.setattr(run.evidence, "verify", read)
    monkeypatch.setattr(run, "_compare", infer)
    return root, base, called


@pytest.mark.parametrize("order", run.PASSES)
@pytest.mark.parametrize("rule", ("top", "flag", "veto", "pin", "drift", "status"))
def test_preflight_is_prior_to_loading_any_model(fixed, order, rule):
    root, base, called = fixed
    if rule == "top":
        base["training_permitted"] = 1
    if rule == "flag":
        base["summaries"][order]["training_permitted"] = False
    if rule == "veto":
        base["summaries"][order]["veto"]["minor"] = 1
    if rule == "drift":
        base["drift"] = 1
    if rule == "status":
        base["production_authorized_by_report"] = True
    pin = sha(encode(base)) if rule != "pin" else "1" * 64
    with pytest.raises(Invalid):
        run.run(root, "shadow", SEAL, ceiling=pin)
    assert not called and not list(root.iterdir())


def test_report_reproduced_before_and_after_fit(fixed):
    root, base, called = fixed
    ceiling = run.run(root, "roof", SEAL)
    assert not called and ceiling == sha(encode(base))
    assert run.run(root, "roof", SEAL, verify=ceiling) == ceiling
    assert not called
    pin = run.run(root, "fit", SEAL, ceiling=ceiling)
    saved = (root / "wk300-fit.json").read_bytes()
    assert pin == sha(saved)
    result = json.loads(saved)
    assert (
        result["synthetic_only"]
        and result["ceiling"] == ceiling
        and result["seal"] == SEAL
    )
    assert (
        not result["physical_actions_measured"]
        and not result["production_authorized_by_report"]
        and not result["independent_validation"]
    )
    assert run.run(root, "fit", SEAL, ceiling=ceiling, verify=pin) == pin
    for kwargs in ({}, dict(verify=ceiling)):
        with pytest.raises(Invalid):
            run.run(root, "fit", SEAL, ceiling=ceiling, **kwargs)
    assert len(called) == 2 and (root / "wk300-fit.json").read_bytes() == saved


@pytest.mark.parametrize(
    "key,value",
    [
        ("drift", False),
        ("drift", 0.0),
        ("drift", -1),
        ("synthetic_only", 1),
        ("synthetic_only", False),
        ("physical_actions_measured", True),
        ("independent_validation", True),
        ("seal", "3" * 64),
        ("plan", "0" * 64),
    ],
)
def test_scope_is_authenticated_before_first_output(fixed, key, value, capsys):
    root, base, called = fixed
    base[key] = value
    assert run.main([str(root), "ceiling1", "--acquisition", SEAL]) == 1
    assert capsys.readouterr() == ("", "wk300_status\n")
    assert not called and not list(root.iterdir())


def test_veto_is_a_report_and_never_a_fit(fixed):
    root, base, called = fixed
    base["training_permitted"] = False
    pin = run.run(root, "veto", SEAL)
    assert pin == sha(encode(base))
    with pytest.raises(Invalid):
        run.run(root, "shadow", SEAL, ceiling=pin)
    assert not called


def test_recapture_and_verify_reject_drift(fixed, monkeypatch):
    root, base, called = fixed
    pin = run.run(root, "saved", SEAL)
    base["source"] = "b" * 40
    with pytest.raises(Invalid, match="wk300_regression"):
        run.run(root, "saved", SEAL, verify=pin)

    def swap(root, rows):
        base["source"] = "c" * 40
        return {}

    monkeypatch.setattr(run, "_compare", swap)
    with pytest.raises(Invalid, match="wk300_acquisition_changed"):
        run.run(root, "changed", SEAL, ceiling=sha(encode(base)))
    assert not (root / "wk300-changed.json").exists()


def _row(key, close):
    return Obj(key=key, split="ref", digest="e" * 64, window=Obj(close=close))


def test_all_closures_are_scored_including_cancellations(monkeypatch):
    rows = [_row("none", None), _row("young", 11), _row("cancel", 12), _row("ok", 16)]
    seen = []

    def pcm(root, split, key, digest):
        assert split == "ref" and digest == "e" * 64
        seen.append(key)
        return key

    monkeypatch.setattr(run.evidence, "pcm", pcm)
    monkeypatch.setattr(
        run.features,
        "vector",
        lambda s, raw, t: np.array([float(t)]) if t >= 12 else None,
    )
    monkeypatch.setattr(run.ridge, "score", lambda m, x: float(x[0]))
    scores, digest = run._scores(None, None, None, rows)
    assert seen == ["young", "cancel", "ok"]
    assert scores == {"none": None, "young": None, "cancel": 12.0, "ok": 16.0}
    assert run._scores(None, None, None, reversed(rows)) == (scores, digest)
    with pytest.raises(Invalid, match="wk300_position_duplicate"):
        run._scores(None, None, None, rows + rows)
    monkeypatch.setattr(run.features, "vector", lambda *a: None)
    with pytest.raises(Invalid, match="wk300_availability"):
        run._scores(None, None, None, rows)
    monkeypatch.setattr(run.features, "vector", lambda *a: np.ones(1))
    with pytest.raises(Invalid, match="wk300_availability"):
        run._scores(None, None, None, rows)


@pytest.mark.parametrize("part", ("calibration", "held"))
@pytest.mark.parametrize(
    "kind,field,value,reason",
    [
        ("reject", "scored", 0, "no_negatives"),
        ("reject", "passed", 1, "control"),
        ("positive", "passed", 0, "no_positives"),
    ],
)
def test_negatives_and_headroom_needed_in_every_unfitted_split(
    part, kind, field, value, reason
):
    report = _fits()
    assert not run._controls(report)
    report[part][kind][field] = value
    assert run._controls(report) == [part + "_" + reason]


@pytest.mark.parametrize(
    "issue",
    (
        "none",
        "environment",
        "fit",
        "reserve",
        "control",
        "assets",
        "vectors",
        "judgment",
    ),
)
def test_two_stages_and_separate_read_orders(tmp_path, monkeypatch, issue):
    monkeypatch.setenv("VECLIB_MAXIMUM_THREADS", "1")
    model = Obj(threshold=0.3)
    sequence = ["1", "2", "3"]
    rows = {k: [_row(v, 12) for v in sequence] for k in run.PASSES}
    train = tuple((Obj(key=j), j) for j in sequence)
    training_order = []
    scoring_order = []
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        monkeypatch.setenv(name, "1")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1" if issue == "environment" else "")

    def load(root, pin, producer):
        assert pin == run.TRAINING and producer == run.PRODUCER
        return train

    def read(stream, vad, key):
        training_order.append(key)
        return 16, np.array([float(key)])

    def fresh():
        return {"p": int(issue == "assets" and len(training_order) > 3)}

    def fit(entries):
        report = _fits()
        if issue == "fit" and len(training_order) > 3:
            report["held"]["positive"]["passed"] = 2
        if issue == "reserve":
            report["held"]["reject"]["passed"] = 1
        if issue == "control":
            report["calibration"]["reject"]["scored"] = 0
        return model, report

    def vector(stream, key, t):
        scoring_order.append(key)
        return np.array(
            [float(key) + int(issue == "vectors" and len(scoring_order) > 3)]
        )

    def judge(a, b, t):
        assert (
            list(b["forward"]) == sequence
            and list(b["reverse"]) == sequence[::-1]
            and a == rows
        )
        assert t == 0.3
        return {
            "advance": issue != "judgment",
            "veto": {"control_positive": 1} if issue == "judgment" else {},
        }

    monkeypatch.setattr(run.bank, "verified", load)
    monkeypatch.setattr(run.wake, "fixed_inputs", lambda path, _: ({}, fresh(), ()))
    monkeypatch.setattr(run.wake, "Stream", lambda paths: "stream")
    monkeypatch.setattr(run.front, "engine", lambda r: "vad")
    monkeypatch.setattr(run.exp, "digest", lambda p: run.front.hf.VAD)
    monkeypatch.setattr(run.features, "training", read)
    monkeypatch.setattr(run.features, "vector", vector)
    monkeypatch.setattr(run.evidence, "pcm", lambda r, s, k, d: k)
    monkeypatch.setattr(run.ridge, "fit", fit)
    monkeypatch.setattr(run.ridge, "score", lambda m, v: float(v[0]))
    monkeypatch.setattr(run.scoring, "report", judge)
    if issue in ("environment", "fit", "assets"):
        with pytest.raises(Invalid):
            run._compare(tmp_path, rows)
        if issue == "environment":
            assert not training_order and not scoring_order
        return
    detail = run._compare(tmp_path, rows)
    assert training_order == scoring_order == sequence + sequence[::-1]
    assert detail["next_synthetic_bank"] is (issue == "none")
    assert "advance" not in detail["assessment"]
    assert detail["fit"]["closed"] == 3
    assert (detail["score_pins"]["forward"] == detail["score_pins"]["reverse"]) is (
        issue != "vectors"
    )
    assert bool(detail["veto"]) is (issue in ("control", "reserve", "vectors"))


def test_invalid_label_does_not_print_private_paths_or_publish(fixed, capsys):
    root, _, called = fixed
    assert run.main([str(root), "../unsafe", "--acquisition", SEAL]) == 1
    assert capsys.readouterr() == ("", "wk300_invalid\n")
    assert not called and not list(root.iterdir())
    assert run.main([str(root), "ceiling1", "--acquisition", SEAL]) == 0
    out, err = capsys.readouterr()
    assert not err and out.strip() == sha((root / "wk300-ceiling1.json").read_bytes())
