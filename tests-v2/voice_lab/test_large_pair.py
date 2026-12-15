"""End-to-end synthetic fixtures. No GPU, ASR or private input required."""

import json
import os
from pathlib import Path

import contrast_names
import experiment as exp
import large_pair as lab
import large_pair_inputs as inputs
import phase_repeat
import phase_repeat_inputs as inventory
import pytest
import recognize
import test_phase_repeat as fixture
from nbest import fingerprint

grid = fixture.grid
cli, native_source, h90 = fixture.cli, fixture.native_source, fixture.h90


def test_shadow_matches_the_authenticated_h90_record(h90, monkeypatch):
    pin = exp.digest(h90.native)
    monkeypatch.setitem(inventory.PINS, "tune", pin)
    monkeypatch.setitem(inventory.COUNTS, "tune", 1)
    _, rows, _, _ = inventory.reference(
        "tune",
        (h90.bank, h90.native, pin),
        inputs.source(),
        fixture.settings(h90.assets),
    )
    evidence = inputs.shadows(h90.native, rows)
    assert len(evidence) == 1 and evidence[0]["kind"] == 1
    path = h90.native.with_name("reads.jsonl")
    row = exp.read_json(path)
    row["shadow"] = "incorrect"
    path.write_text(json.dumps(row))
    with pytest.raises(exp.Invalid, match="wrong_shadow"):
        inputs.shadows(h90.native, rows)


@pytest.fixture
def demo(grid, monkeypatch, tmp_path):
    original = inventory.reference

    def reference(split, params, source, options):
        entries, rows, meta, cases = original(split, params, source, options)
        if cases is not None:
            path = Path(params[1]).with_name("reads.jsonl")
            records = []
            for i, row in enumerate(rows):
                cases[row["id"]]["expected"] = "none" if split == "guard" else "off"
                r = dict(
                    id=row["id"],
                    clip=0,
                    shadow=fixture.OFF,
                    shadow_ms=123,
                    kind=1 if i % 2 else 5,
                    leading_speech_cut=False,
                    solo=True,
                )
                records.append(json.dumps(r) + "\n")
                row["original_row_sha256"] = fingerprint(r)
            if not path.exists():
                path.parent.mkdir()
                path.write_text("".join(records))
        return entries, rows, dict(meta, inputs_sha256=fingerprint(rows)), cases

    monkeypatch.setattr(inventory, "reference", reference)
    assert phase_repeat.main(grid.args) == 0
    prior = grid.out / "run.json"
    monkeypatch.setattr(inputs.archive, "PREVIOUS", exp.digest(prior))
    monkeypatch.setattr(inputs.archive, "BASE", "e" * 40)
    monkeypatch.setattr(inputs, "ARCHIVE_AUX", {})
    opts = contrast_names.decoder_options(grid.assets, "plain")
    opts.engine = "large"
    weights = exp.fingerprint(exp.artifact_files(opts, {}))
    monkeypatch.setattr(inputs, "LARGE", weights[inputs.MODEL])
    grid.out = tmp_path / "pair"
    grid.repeat = prior
    grid.args = [str(grid.out), "--repeat", str(prior), *grid.args[1:]]
    grid.calls.clear()
    grid.loads.clear()
    grid.checked.clear()
    turbo = contrast_names.decoder

    def large(opts):
        assert opts.precision == "int8_float16" and opts.engine == "large"
        assert opts.beam == 5 and opts.device == "cuda" and opts.cpu_threads == 2
        decode = turbo(opts)

        def read(pcm):
            item = decode(pcm)
            if grid.fault != "wrong_model":
                item["model_id"] = inputs.MODEL
            item.setdefault("latency_ms", 1)
            return item

        return read

    monkeypatch.setattr(contrast_names, "decoder", large)
    return grid


def verify(demo):
    return lab.main([*demo.args, "--verify", exp.digest(demo.out / "run.json")])


def test_cli_exact_inventory_and_cpu_verification(demo, monkeypatch):
    before = os.environ.copy()
    assert lab.main(demo.args) == 0
    assert os.environ == before and len(demo.loads) == 1 and len(demo.calls) == 18
    assert demo.checked == list(inventory.COUNTS) * 2
    assert [len(x) for x in demo.calls] == [16000, 48000] + [4] * 16
    saved = exp.read_json(demo.out / "run.json")
    assert saved["state"] == "complete" and not saved["actions_measured"]
    assert not saved["production_authorized_by_report"]
    assert not saved["eligibility"]["primary_merits_further_testing"]
    assert saved["protocol_sha256"] == fingerprint(saved["protocol"])
    assert fixture.OFF not in json.dumps(saved, ensure_ascii=False)
    assert all(not p.stat().st_mode & 0o077 for p in [demo.out, *demo.out.iterdir()])
    groups = saved["splits"]["tune"]["groups"]
    assert groups["requests_off_kind_5"]["metrics"]["agrees_exact"]["hits"] == 2
    controls = saved["splits"]["controls"]
    assert not controls["shadow_measured"]
    assert "agrees" not in controls["groups"]["nonrequests"]["metrics"]
    assert lab.main(demo.args) == 2
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES")
    monkeypatch.setattr(contrast_names, "decoder", lambda _: pytest.fail("loaded ASR"))
    monkeypatch.setattr(recognize, "gpu_mib", lambda: pytest.fail("measured GPU"))
    assert verify(demo) == 0
    assert demo.checked == list(inventory.COUNTS) * 4
    assert lab.main([*demo.args, "--verify", "0" * 64]) == 2


@pytest.mark.parametrize(
    "fault",
    [
        "gpu",
        "large",
        "shadow",
        "prior",
        "repeat",
        "pin",
        "throw",
        "mutate",
        "wrong_model",
        "nonfinite",
        "partial",
        "final",
        "weight",
        "old_runner",
    ],
)
def test_fail_closed_without_partial_publication(demo, fault, monkeypatch, capsys):
    demo.fault = fault
    if fault == "gpu":
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    elif fault == "large":
        (demo.assets / "models" / inputs.MODEL / "model.bin").write_bytes(b"changed")
    elif fault == "shadow":
        p = Path(demo.args[demo.args.index("--guard") + 2]).with_name("reads.jsonl")
        p.write_text(p.read_text().replace("123", "124"))
    elif fault == "prior":
        demo.repeat.write_text("{}")
    elif fault == "repeat":
        demo.repeat.with_name("controls.jsonl").write_text("{}")
    elif fault == "pin":
        demo.args[-1] = "0" * 64
    elif fault == "old_runner":
        monkeypatch.setattr(
            inputs, "ARCHIVE_AUX", {"tests-v2/voice_lab/TIME_ORIGIN.md": "0" * 64}
        )
    assert lab.main(demo.args) == 2
    if fault in ("gpu", "large", "shadow", "prior", "repeat", "pin", "old_runner"):
        assert not demo.loads
    if demo.out.exists():
        assert [p.name for p in demo.out.iterdir()] == ["run.json"]
        saved = exp.read_json(demo.out / "run.json")
        assert saved["state"] == "error" and "splits" not in saved
        assert "private synthetic marker" not in json.dumps(saved)
    assert "private synthetic marker" not in str(capsys.readouterr())


@pytest.mark.parametrize(
    "fault",
    [
        "shadow",
        "model",
        "archive",
        "context",
        "status",
        "summary",
        "order",
        "protocol",
        "sha",
        "short",
        "timing",
        "score",
        "denominator",
        "permission",
    ],
)
def test_recompute_even_after_outer_hash_replacement(demo, fault):
    assert lab.main(demo.args) == 0
    result = demo.out / "run.json"
    report = exp.read_json(result)
    path = demo.out / "guard.jsonl"
    rows = list(map(inventory.parse, path.read_text().splitlines()))
    r = rows[0]
    if fault == "shadow":
        r["native"]["shadow"] = "missing"
    elif fault == "model":
        r["views"]["large"]["read"]["model_id"] = "wrong"
    elif fault == "archive":
        r["views"]["turbo"]["read"]["text"] = "wrong"
    elif fault == "context":
        r["contrast"]["vetoes"].append("unobserved")
    elif fault == "status":
        report["eligibility"]["primary_merits_further_testing"] = True
    elif fault == "summary":
        report["splits"]["guard"]["blocked_rows"] = 5
    elif fault == "order":
        rows.reverse()
    elif fault == "protocol":
        report["protocol"]["options"]["large"]["beam"] = 7
        report["protocol_sha256"] = fingerprint(report["protocol"])
    elif fault == "sha":
        r["input"]["pcm_f32le_sha256"] = "0" * 64
    elif fault == "short":
        rows.pop()
    elif fault == "timing":
        r["views"]["large"]["cpu_ms"] = -1
    elif fault == "score":
        r["views"]["large"]["read"]["no_speech_prob"] = 1.01
    elif fault == "denominator":
        report["splits"]["tune"]["asr"]["large"]["no_read"] = 1
    elif fault == "permission":
        report["production_authorized_by_report"] = True
    del r["row_sha256"]
    r["row_sha256"] = fingerprint(r)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    report["splits"]["guard"]["views_sha256"] = exp.digest(path)
    result.write_text(json.dumps(report))
    assert verify(demo) == 2 and len(demo.loads) == 1
