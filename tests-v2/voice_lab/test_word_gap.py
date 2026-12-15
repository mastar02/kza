"""Synthetic fixture only. Both decoders are substituted before every CLI call."""

import copy
import json
import os

import pytest
import ctc_crops
import experiment as exp
import phase_repeat as phase
import phase_repeat_inputs as inventory
import test_phase_repeat as fixture
import test_word_gap_signal as signal
import word_gap as lab
import word_gap_inputs as inputs
import word_gap_recheck as replay
from nbest import fingerprint

np = pytest.importorskip("numpy")
grid = fixture.grid


@pytest.fixture
def demo(grid, monkeypatch, tmp_path):
    reference = inventory.reference
    samples = signal.pcm().astype(np.float32) / 32768

    def longer(*args):
        entries, rows, info, cases = reference(*args)
        for row in rows:
            row.update(samples=len(samples), pcm_f32le_sha256=lab.audio.digest(samples))

        def replaced():
            for actual, (row, _) in zip(rows, entries(), strict=True):
                assert row["id"] == actual["id"]
                yield copy.deepcopy(actual), samples.copy()

        return replaced, rows, dict(info, inputs_sha256=fingerprint(rows)), cases

    monkeypatch.setattr(inventory, "reference", longer)
    assert phase.main(grid.args) == 0
    grid.repeat = grid.out / "run.json"
    monkeypatch.setattr(inputs, "PREVIOUS", exp.digest(grid.repeat))
    monkeypatch.setattr(inputs, "BASE", "e" * 40)
    grid.abstain = False
    grid.placements = 0

    class Stub:
        def __init__(self, paths, run):
            assert set(paths) == set(ctc_crops.PINS)
            run["runtime"] = "test"

        def __call__(self, pcm):
            assert np.array_equal(samples, pcm)
            grid.placements += 1
            return signal.locate("neksapa") if grid.abstain else signal.locate()

    monkeypatch.setattr(lab.audio, "Engine", Stub)
    grid.out = tmp_path / "gap"
    grid.args = [str(grid.out), "--repeat", str(grid.repeat), *grid.args[1:]]
    grid.checked.clear()
    grid.calls.clear()
    grid.loads.clear()
    (grid.assets / "ipa").mkdir()
    weights = {}
    for key in ctc_crops.PINS:
        file = grid.assets / "ipa" / key
        file.write_bytes(b"stub")
        weights[key] = exp.digest(file)
    monkeypatch.setattr(ctc_crops, "PINS", weights)
    return grid


def reread(demo):
    path = demo.out / "run.json"
    return replay.main([str(path), exp.digest(path), *demo.args[1:]])


@pytest.mark.parametrize("abstain", [False, True])
def test_complete_stubs_and_cpu_replay_even_with_zero_insertions(demo, abstain):
    demo.abstain = abstain
    before = os.environ.copy()
    assert lab.main(demo.args) == 0
    assert os.environ == before
    assert len(demo.loads) == 1 and demo.checked == list(inventory.COUNTS) * 2
    assert demo.placements == 16
    assert len(demo.calls) == 2 + 16 * (1 if abstain else 3)
    report = exp.read_json(demo.out / "run.json")
    assert report["state"] == "complete"
    assert not report["eligibility"]["merits_further_testing"]
    assert report["protocol_sha256"] == fingerprint(report["protocol"])
    assert (
        not report["production_authorized_by_report"] and not report["actions_measured"]
    )
    assert fixture.OFF not in json.dumps(report, ensure_ascii=False)
    assert not demo.out.stat().st_mode & 0o077
    assert all(not p.stat().st_mode & 0o077 for p in demo.out.iterdir())
    for split in inventory.COUNTS:
        data = report["splits"][split]
        assert data["decodes"] == (4 if abstain else 12)
        assert data["timing"]["arms"]["gap"]["decode_ms"]["n"] == (0 if abstain else 4)
        assert data["coverage"]["groups"]["all"]["inserted"] == (0 if abstain else 4)
        path = demo.out / (split + ".jsonl")
        for i, line in enumerate(path.read_text().splitlines()):
            row = inventory.parse(line)
            assert row.pop("row_sha256") == fingerprint(row)
            assert row["order"] == (["neutral"] if abstain else list(lab.CYCLE[i]))
            for key, view in row["views"].items():
                assert (
                    view["recomposed_f32le_sha256"] == row["input"]["pcm_f32le_sha256"]
                )
                assert view["inherited"] is (abstain and key != "neutral")
                if view["inherited"]:
                    assert view["read"] == row["views"]["neutral"]["read"]
                    assert view["latency_ms"] is None
    assert lab.main(demo.args) == 2
    os.environ.pop("CUDA_VISIBLE_DEVICES")
    try:
        assert reread(demo) == 0
    finally:
        os.environ.update(before)
    assert demo.placements == 32 and len(demo.loads) == 1
    assert demo.checked == list(inventory.COUNTS) * 4


@pytest.mark.parametrize(
    "fault",
    [
        "throw",
        "nonfinite",
        "mutate",
        "weight",
        "partial",
        "final",
        "gpu",
        "ipa",
        "repeat",
        "repeat_rows",
        "bad_pin",
    ],
)
def test_no_partial_output_or_unpinned_model(demo, fault, monkeypatch, capsys):
    demo.fault = fault
    if fault == "gpu":
        monkeypatch.delenv("CUDA_VISIBLE_DEVICES")
    if fault == "ipa":
        (demo.assets / "ipa/vocab.json").write_bytes(b"corrupt")
    if fault == "repeat":
        demo.repeat.write_text("{}")
    if fault == "repeat_rows":
        demo.repeat.with_name("controls.jsonl").write_text("{}")
    if fault == "bad_pin":
        demo.args[-1] = "0" * 64
    assert lab.main(demo.args) == 2
    if fault in ("gpu", "ipa", "repeat", "repeat_rows", "bad_pin"):
        assert not demo.loads and not demo.placements
    if demo.out.exists():
        assert [p.name for p in demo.out.iterdir()] == ["run.json"]
        report = exp.read_json(demo.out / "run.json")
        assert report["state"] == "error" and "splits" not in report
        assert "private synthetic marker" not in json.dumps(report)
    assert "private synthetic marker" not in str(capsys.readouterr())


@pytest.mark.parametrize(
    "fault",
    [
        "cause",
        "score",
        "inherited",
        "order",
        "hash",
        "decision",
        "rows",
        "summary",
        "model",
    ],
)
def test_replay_checks_abstention_even_when_outer_hashes_recomputed(demo, fault):
    demo.abstain = True
    assert lab.main(demo.args) == 0
    result = demo.out / "run.json"
    report = exp.read_json(result)
    path = demo.out / "controls.jsonl"
    rows = list(map(inventory.parse, path.read_text().splitlines()))
    row = rows[0]
    if fault == "cause":
        row["boundary"]["reason"] = "initial_alignment"
    elif fault == "score":
        row["contrasts"]["prefix_to_gap"]["vetoes"].append("invented")
    elif fault == "inherited":
        row["views"]["prefix"]["read"]["text"] = fixture.ON
    elif fault == "order":
        row["order"].append("gap")
    elif fault == "hash":
        row["views"]["neutral"]["recomposed_f32le_sha256"] = "b" * 64
    elif fault == "decision":
        report["eligibility"]["merits_further_testing"] = True
    elif fault == "rows":
        rows.pop()
    elif fault == "summary":
        report["splits"]["controls"]["coverage"]["groups"]["all"]["inserted"] = 1
    elif fault == "model":
        demo.abstain = False
    del row["row_sha256"]
    row["row_sha256"] = fingerprint(row)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    report["splits"]["controls"]["views_sha256"] = exp.digest(path)
    result.write_text(json.dumps(report))
    assert reread(demo) == 2 and len(demo.loads) == 1
