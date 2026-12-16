"""Exercise the pinned DN1 runner with synthetic archives and an in-process stub."""

import json
import os

import pytest

import denoise_clips as lab
import experiment as exp
import nbest
import phase_repeat_inputs as inputs
import recognize
import test_phase_repeat as fixtures

np = pytest.importorskip("numpy")
rows, dsp = lab.rows, lab.dsp
grid, cli, native_source, h90 = (
    fixtures.grid,
    fixtures.cli,
    fixtures.native_source,
    fixtures.h90,
)
control_bank, plain_controls = fixtures.control_bank, fixtures.plain_controls


def verify_args(s):
    return s.args + ["--verify", exp.digest(s.out / "run.json")]


def test_one_model_balanced_order_complete_publication_and_cpu_verify(
    grid, monkeypatch
):
    s = grid
    before = os.environ.copy()
    assert lab.main(s.args) == 0
    assert os.environ == before
    assert len(s.loads) == 1 and s.checked == list(inputs.COUNTS) * 2
    assert len(s.calls) == 2 + 2 * 16
    assert all(not x.any() for x in s.calls[:2])
    assert [len(x) for x in s.calls[:2]] == list(lab.repeat.WARMUP)
    assert {p.name for p in s.out.iterdir()} == lab.NAMES | {"run.json"}
    assert s.out.stat().st_mode & 0o777 == 0o700
    report = exp.read_json(s.out / "run.json")
    assert report["state"] == "complete"
    assert (
        report["actions_measured"] is report["production_authorized_by_report"] is False
    )
    assert report["protocol"]["recipe"]["dn1"] == dsp.RECIPE
    assert not report["criterion"]["justifies_another_measurement"]
    for split in inputs.COUNTS:
        summary = report["splits"][split]
        assert summary["gpu_sample_max_mib"] == 512
        assert summary["unchanged_pcm"] == 4
        assert summary["timing"]["dn1"]["prepare_ms"]["n"] == 4
        path = s.out / (split + ".jsonl")
        assert exp.digest(path) == summary["views_sha256"]
        parsed = [inputs.parse(line) for line in path.read_text().splitlines()]
        assert [r["order"] for r in parsed] == [
            ["neutral", "dn1"],
            ["dn1", "neutral"],
        ] * 2
    before_files = {p.name: exp.digest(p) for p in s.out.iterdir()}
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES")
    monkeypatch.setattr(
        recognize, "gpu_mib", lambda: pytest.fail("GPU polling during verification")
    )
    monkeypatch.setattr(
        lab.plain, "decoder", lambda opts: pytest.fail("model load during verification")
    )
    assert lab.main(verify_args(s)) == 0
    assert len(s.calls) == 34 and s.checked == list(inputs.COUNTS) * 4
    assert lab.main(s.args) == 2
    assert before_files == {p.name: exp.digest(p) for p in s.out.iterdir()}


@pytest.mark.parametrize(
    "fault", ["throw", "weight", "final", "partial", "nonfinite", "mutate", "device"]
)
def test_failure_never_publishes_partial_reads_or_exception_details(
    grid, fault, monkeypatch, capsys
):
    grid.fault = fault
    if fault == "device":
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    assert lab.main(grid.args) == 2
    assert {p.name for p in grid.out.iterdir()} == {"run.json"}
    raw = (grid.out / "run.json").read_text()
    assert inputs.parse(raw)["state"] == "error"
    out = capsys.readouterr()
    for marker in ("private synthetic marker", fixtures.OFF, "Traceback"):
        assert marker not in raw + out.out + out.err
    assert lab.main(verify_args(grid)) == 2


@pytest.mark.parametrize("fault", ["pin", "overlap", "missing", "duplicate_bank"])
def test_unpaired_inventory_never_loads_the_decoder(grid, fault):
    args = grid.args
    pos = args.index("--guard")
    if fault == "missing":
        del args[pos : pos + 4]
        with pytest.raises(SystemExit):
            lab.main(args)
    else:
        if fault == "pin":
            args[pos + 3] = inputs.PINS["holdout"]
        elif fault == "overlap":
            args[0] = str(grid.assets / "output")
        else:
            args[pos + 1] = args[args.index("--tune") + 1]
        assert lab.main(args) == 2
    assert not grid.loads and not grid.out.exists()


@pytest.mark.parametrize(
    "fault",
    [
        "foreign",
        "partial",
        "repeat",
        "reorder",
        "missing",
        "foreign_file",
        "linked",
        "wrong_pin",
        "duplicates",
        "overflow_json",
        "signals",
        "archive",
        "order",
        "changes",
        "summary",
        "protocol",
        "extra_field",
        "bool_index",
        "elapsed",
        "cost",
    ],
)
def test_reject_crossed_or_changed_bundles_even_with_updated_outer_pins(grid, fault):
    s = grid
    assert lab.main(s.args) == 0
    root = s.out
    path = root / "tune.jsonl"
    index = root / "run.json"
    data = exp.read_json(index)
    lines = path.read_text().splitlines()
    if fault == "missing":
        path.unlink()
    elif fault == "foreign_file":
        (root / "untracked").touch()
    elif fault == "linked":
        other = root.parent / "copy"
        path.rename(other)
        path.symlink_to(other)
    elif fault == "wrong_pin":
        assert lab.main(s.args + ["--verify", "0" * 64]) == 2
        return
    elif fault == "summary":
        data["criterion"]["failures"] = []
    elif fault == "protocol":
        data["protocol"]["recipe"]["dn1"]["hop_samples"] += 1
        data["protocol_sha256"] = nbest.fingerprint(data["protocol"])
    else:
        if fault == "foreign":
            lines = (root / "guard.jsonl").read_text().splitlines()
        elif fault == "partial":
            lines.pop()
        elif fault == "repeat":
            lines[-1] = lines[0]
        elif fault == "reorder":
            lines.reverse()
        elif fault == "duplicates":
            lines[0] = '{"index":0,' + lines[0][1:]
        elif fault == "overflow_json":
            lines[0] = '{"other":1e999,' + lines[0][1:]
        else:
            row = inputs.parse(lines[0])
            row.pop("row_sha256")
            if fault == "signals":
                row["views"]["dn1"]["signal"]["pcm16le_sha256"] = "c" * 64
            elif fault == "archive":
                row["archive"]["read"]["text"] = fixtures.ON
            elif fault == "changes":
                row["changes"]["archive"]["vetoes"] = ["bogus"]
            elif fault == "order":
                row["order"].reverse()
            elif fault == "extra_field":
                row["more"] = None
            elif fault == "bool_index":
                row["index"] = False
            elif fault == "elapsed":
                row["views"]["dn1"]["latency_ms"] += 1
            elif fault == "cost":
                row["views"]["neutral"]["cpu_ms"] = -1
            row["row_sha256"] = nbest.fingerprint(row)
            lines[0] = json.dumps(row)
        path.write_text("\n".join(lines) + "\n")
        data["splits"]["tune"]["views_sha256"] = exp.digest(path)
    index.write_text(json.dumps(data))
    assert lab.main(verify_args(s)) == 2
    assert len(s.loads) == 1


def test_raw_h90_reader_rejects_crossed_or_incomplete_manifests(h90, monkeypatch):
    s = h90
    pin = exp.digest(s.native)
    monkeypatch.setitem(inputs.PINS, "tune", pin)
    monkeypatch.setitem(inputs.COUNTS, "tune", 1)
    params = s.bank, s.native, pin
    src = lab.source()
    options = fixtures.settings(s.assets)
    ref = inputs.reference("tune", params, src, options)
    actual = list(rows.inventory(ref, "tune"))
    assert len(actual) == 1 and len(actual[0][2]) == 12800
    with pytest.raises(exp.Invalid):
        inputs.reference("guard", params, src, options)
    (s.bank / "manifest.jsonl").write_bytes(b"")
    with pytest.raises(exp.Invalid):
        inputs.reference("tune", params, src, options)
    assert not s.decodes


def test_raw_plain_controls_reject_missing_or_crossed_manifest(
    plain_controls, monkeypatch
):
    s = plain_controls
    pin = exp.digest(s.archive)
    path = s.bank / "manifest.json"
    monkeypatch.setattr(inputs, "CONTROL_MANIFEST", exp.digest(path))
    monkeypatch.setitem(inputs.PINS, "controls", pin)
    monkeypatch.setitem(inputs.COUNTS, "controls", 44)
    params = s.bank, s.archive, pin
    src = lab.source()
    options = fixtures.settings(s.assets)
    ref = inputs.reference("controls", params, src, options)
    assert len(list(rows.inventory(ref, "controls"))) == 44
    out = s.bank.parent / "synthetic-views.jsonl"
    sha = rows.generate(out, "controls", ref, "p", lambda _: fixtures.read("")["read"])
    summary = rows.replay(out, "controls", ref, "p", sha)
    assert summary["intact_controls"]["archive"]["clips"] == 22
    cohorts = summary["against"]["archive"]["groups"]
    assert cohorts["damaged"]["name"]["n"] == 22
    assert cohorts["rivals"]["name"]["n"] == 18
    assert cohorts["context"]["name"]["n"] == 24
    path.write_text("{}")
    with pytest.raises(exp.Invalid):
        inputs.reference("controls", params, src, options)
    assert not s.calls


def test_a_nontrivial_mask_is_paired_to_the_exact_decoder_input(tmp_path, monkeypatch):
    monkeypatch.setattr(recognize, "gpu_mib", lambda: None)
    monkeypatch.setitem(inputs.COUNTS, "tune", 2)
    pcm = (
        np.random.default_rng(71).integers(-2000, 2000, 27_019).astype(np.float32)
        / 32768
    )
    audio = [pcm, pcm[::-1].copy()]
    expected = [fixtures.data(f"tune-{i}", x) for i, x in enumerate(audio)]
    cases = {r["id"]: dict(r["reference"], sha256=r["sha256"]) for r in expected}

    def entries():
        return zip(expected, audio, strict=True)

    meta = dict(inputs_sha256=nbest.fingerprint(expected), rows=2)
    seen = []

    def decode(x):
        seen.append(x.copy())
        return fixtures.read(fixtures.OFF)["read"] | {"latency_ms": 4}

    reference = entries, expected, meta, cases
    path = tmp_path / "tune.jsonl"
    sha = rows.generate(path, "tune", reference, "p", decode)
    result = rows.replay(path, "tune", reference, "p", sha)
    assert result["unchanged_pcm"] == 0
    assert [x.tobytes() for x in seen] == [
        pcm.tobytes(),
        dsp.prepare(audio[0], "dn1")[0].tobytes(),
        dsp.prepare(audio[1], "dn1")[0].tobytes(),
        audio[1].tobytes(),
    ]
    assert len(seen) == 4 and result["asr"]["dn1"]["wer_pct"] == 0
