"""CPU-only end-to-end tests. Every neural evaluation is an explicit stub."""

import json
import os
from importlib import import_module
from pathlib import Path

import experiment as exp
import initial_ctc
import phase_repeat_inputs as inventory
import pytest
import recognize
import test_phase_repeat as fixture
from nbest import fingerprint

np = pytest.importorskip("numpy")
lab = import_module("rival_ctc")
inputs = import_module("rival_ctc_inputs")
sample = import_module("test_rival_ctc_text")
grid = fixture.grid
cli, native_source, h90 = fixture.cli, fixture.native_source, fixture.h90


def test_native_shadow_rebound_to_exact_first_crop(h90, monkeypatch):
    from types import SimpleNamespace

    pin = exp.digest(h90.native)
    monkeypatch.setitem(inventory.PINS, "tune", pin)
    monkeypatch.setitem(inventory.COUNTS, "tune", 1)
    args = SimpleNamespace(tune=(h90.bank, h90.native, pin))
    recipe = dict(
        source=inventory.source(), archive_options=fixture.settings(h90.assets)
    )
    first, info, cases = inputs.reference(args, "tune", recipe)
    rows = list(first())
    assert len(rows) == len(cases) == info["rows"] == 1
    assert rows[0][0]["native"]["kind"] == 1
    assert rows[0][0]["input"]["clip"] == 0


@pytest.fixture
def demo(grid, tmp_path, monkeypatch):
    folder = grid.assets / "char"
    folder.mkdir()
    (folder / "model_int8.onnx").write_bytes(b"stub")
    (folder / "vocab.json").write_text(json.dumps(lab.paths.VOCAB))
    monkeypatch.setitem(
        initial_ctc.PINS, "char", {p.name: exp.digest(p) for p in folder.iterdir()}
    )
    original = inventory.reference
    z = sample.sharp()
    pcm = np.arange(400 + (len(z) - 1) * 320, dtype=np.float32) / 32768
    digest = recognize.pcm_digest(pcm)

    def reference(split, params, src, settings):
        if split != "tune":
            assert (grid.out / "freeze.json").exists() or list(
                tmp_path.glob(".rival-ctc-*/results/freeze.json")
            )
        entries, rows, meta, cases = original(split, params, src, settings)
        shadow = []
        for i, row in enumerate(rows):
            row.update(samples=len(pcm), pcm_f32le_sha256=digest)
            if cases is None:
                if i == 1:
                    row["reference"].update(
                        group="Nexo", named=False, text="Nexo, apagá la luz"
                    )
                if i >= 2:
                    row["reference"].update(
                        group="quote", named=None, text=None, view="removed"
                    )
            else:
                case = cases[row["id"]]
                case["expected"] = (
                    "none" if split == "guard" else "on" if i == 1 else "off"
                )
                if i == 1 and split != "guard":
                    case["text"] = row["reference"]["text"] = fixture.ON
                if i == 3:
                    row.update(id=rows[0]["id"], clip=1)
                native = dict(
                    id=row["id"],
                    clip=row["clip"],
                    kind=5 if i == 1 else 1,
                    solo=True,
                    shadow="",
                    leading_speech_cut=False,
                )
                row["original_row_sha256"] = fingerprint(native)
                shadow.append(json.dumps(native) + "\n")
        if cases is not None:
            path = Path(params[1]).with_name("reads.jsonl")
            if not path.exists():
                path.parent.mkdir()
                path.write_text("".join(shadow))

        def samples():
            for row, _ in entries():
                x = pcm.copy()
                if grid.fault == "pcm" and split == "guard":
                    x[0] = -1
                yield row, x

        return samples, rows, dict(meta, inputs_sha256=fingerprint(rows)), cases

    class Engine:
        def __init__(self, kind, files, threads, run):
            import platform

            assert os.environ["CUDA_VISIBLE_DEVICES"] == ""
            assert not any(k.startswith("NEXA_") for k in os.environ)
            assert not grid.checked and threads == 2 and kind == "char"
            grid.loads.append(kind)
            run["runtime"] = dict(
                provider="CPUExecutionProvider",
                threads=2,
                numpy="2.0",
                onnxruntime="2.0",
                python=platform.python_version(),
                arch=platform.machine(),
            )
            self.session = self

        def run(self, names, data):
            assert names == ["logits"] and data["input_values"].shape == (1, len(pcm))
            grid.calls.append(len(pcm))
            if grid.fault == "throw":
                raise RuntimeError("private synthetic marker")
            if grid.fault == "nonfinite":
                return (z[None, ...] * np.nan,)
            if grid.fault == "weight":
                (folder / "model_int8.onnx").write_bytes(b"changed")
            return (z[None, ...],)

    monkeypatch.setattr(inventory, "reference", reference)
    monkeypatch.setattr(initial_ctc, "Engine", Engine)
    grid.out = tmp_path / "rival"
    grid.args[0] = str(grid.out)
    return grid


def verify(demo):
    return lab.main([*demo.args, "--verify", exp.digest(demo.out / "run.json")])


def test_one_session_frozen_before_validation_and_same_pcm_without_labels(
    demo, monkeypatch
):
    before = os.environ.copy()
    assert lab.main(demo.args) == 0
    assert before == os.environ and demo.loads == ["char"] and len(demo.calls) == 4
    assert demo.checked == list(inputs.ORDER) * 2
    saved = exp.read_json(demo.out / "run.json")
    assert (
        not saved["actions_measured"] and not saved["production_authorized_by_report"]
    )
    assert not saved["eligibility"]["merits_further_testing"]
    assert saved["freeze_sha256"] == exp.digest(demo.out / "freeze.json")
    assert all(not p.stat().st_mode & 0o077 for p in [demo.out, *demo.out.iterdir()])
    tune = saved["splits"]["tune"]
    assert (
        tune["inferences"] == 1 and tune["measured"] == 3 and tune["later_clips"] == 1
    )
    assert tune["groups"]["requests"]["not_delivered"] == 1
    assert (
        tune["groups"]["target_on"]["sources"]["turbo"]["views"]["final"]["inverted"]
        == 1
    )
    assert tune["timing"]["infer_ms"]["n"] == 1 and tune["timing"]["score_ms"]["n"] == 3
    controls = saved["splits"]["controls"]
    assert set(controls["groups"]["all"]["sources"]) == {"turbo"}
    assert "exact" not in controls["groups"]["damaged"]["turbo_rates"]["final"]
    rates = tune["groups"]["target_off"]["turbo_rates"]["final"]["exact"]
    assert rates["all"]["n"] == 3 and rates["delivered"]["n"] == 2
    rows = list(
        map(inventory.parse, (demo.out / "controls.jsonl").read_text().splitlines())
    )
    assert [r["reused"] for r in rows] == [False, True, True, True]
    assert len({fingerprint(r["observation"]) for r in rows}) == 1
    assert len({r["logits_sha256"] for r in rows}) == 1
    assert lab.main(demo.args) == 2
    monkeypatch.setattr(initial_ctc, "Engine", lambda *_: pytest.fail("loaded ONNX"))
    assert verify(demo) == 0
    assert lab.main([*demo.args, "--verify", "0" * 64]) == 2


@pytest.mark.parametrize(
    "fault",
    [
        "weight",
        "bad_pin",
        "nonfinite",
        "throw",
        "partial",
        "final",
        "pcm",
        "vocab",
        "wrong_model",
    ],
)
def test_no_partial_evidence_or_hidden_model_fallback(demo, fault, capsys):
    demo.fault = fault
    if fault == "bad_pin":
        demo.args[-1] = "0" * 64
    elif fault == "wrong_model":
        (demo.assets / "char/model_int8.onnx").write_bytes(b"wrong")
    elif fault == "vocab":
        (demo.assets / "char/vocab.json").write_text("{}")
    assert lab.main(demo.args) == 2
    if fault in ("bad_pin", "wrong_model", "vocab"):
        assert not demo.loads and not demo.checked
    if fault in ("nonfinite", "throw"):
        assert demo.checked == ["tune"]
    if demo.out.exists():
        assert [p.name for p in demo.out.iterdir()] == ["run.json"]
        assert exp.read_json(demo.out / "run.json")["state"] == "error"
    assert "private synthetic marker" not in str(capsys.readouterr())


@pytest.mark.parametrize(
    "fault",
    [
        "score",
        "freeze",
        "shadow",
        "model",
        "timing",
        "reused",
        "logits",
        "extra",
        "summary",
        "permission",
        "result",
        "order",
        "words",
    ],
)
def test_cpu_replay_recomputes_under_replaced_outer_digests(demo, fault):
    assert lab.main(demo.args) == 0
    result = demo.out / "run.json"
    saved = exp.read_json(result)
    file = demo.out / "guard.jsonl"
    binary = demo.out / "guard.f32le"
    rows = list(map(inventory.parse, file.read_text().splitlines()))
    row = rows[0]
    if fault == "score":
        row["observation"]["readings"]["turbo"]["views"]["final"] = False
    elif fault == "freeze":
        path = demo.out / "freeze.json"
        path.write_text("{}")
        saved["freeze_sha256"] = exp.digest(path)
    elif fault == "shadow":
        row["native"]["shadow"] = fixture.OFF
    elif fault == "model":
        saved["protocol"]["odds"] = 2
        saved["protocol_sha256"] = fingerprint(saved["protocol"])
    elif fault == "timing":
        row["timing"]["infer_ms"] = None
    elif fault == "reused":
        row["reused"] = True
    elif fault == "logits":
        binary.write_bytes(bytes(len(binary.read_bytes())))
    elif fault == "extra":
        binary.write_bytes(binary.read_bytes() + b"extra")
    elif fault == "summary":
        saved["splits"]["guard"]["measured"] = 120
    elif fault == "permission":
        saved["production_authorized_by_report"] = True
    elif fault == "result":
        saved["eligibility"]["merits_further_testing"] = True
    elif fault == "order":
        rows.reverse()
    elif fault == "words":
        row["input"]["neutral"]["read"]["text"] = fixture.ON
    del row["row_sha256"]
    row["row_sha256"] = fingerprint(row)
    file.write_text("".join(json.dumps(r) + "\n" for r in rows))
    saved["splits"]["guard"]["rows_sha256"] = exp.digest(file)
    saved["splits"]["guard"]["logits_sha256"] = exp.digest(binary)
    result.write_text(json.dumps(saved))
    assert verify(demo) == 2 and demo.loads == ["char"]


@pytest.mark.parametrize(
    "failure",
    [
        None,
        "mass_only",
        "no_guard_gain",
        "direction_loss",
        "inversion",
        "no_positive",
        "no_intact_gain",
    ],
)
def test_require_both_banks_and_impact_from_the_margin_itself(failure):
    import copy

    stable = dict(right_direction=3, exact=1, inverted=0)
    group = dict(
        sources=dict(turbo=dict(views=dict(prefix=stable.copy(), final=stable.copy())))
    )
    control = dict(
        sources=dict(
            turbo=dict(
                views=dict(prefix=dict(kept=5), final=dict(kept=1)),
                vetoes=dict(rivals_alone=1),
            )
        )
    )
    splits = {
        s: dict(
            archived=count,
            groups=copy.deepcopy(
                dict(
                    target_on=group,
                    target_off=group,
                    all=control,
                    intact_negative=control,
                )
            ),
        )
        for s, count in inventory.COUNTS.items()
    }
    other = splits["holdout"]["groups"]["target_off"]["sources"]["turbo"]["views"][
        "final"
    ]
    if failure == "mass_only":
        for bank in splits.values():
            bank["groups"]["all"]["sources"]["turbo"]["vetoes"]["rivals_alone"] = 0
    elif failure in ("no_guard_gain", "no_intact_gain"):
        bank = "guard" if failure == "no_guard_gain" else "controls"
        splits[bank]["groups"]["all"]["sources"]["turbo"]["views"]["final"]["kept"] = 5
    elif failure == "inversion":
        other["inverted"] = 1
    elif failure == "direction_loss":
        other["right_direction"] = 2
    elif failure == "no_positive":
        other["exact"] = 0
    assert lab.score.eligibility(splits)["merits_further_testing"] is (failure is None)
