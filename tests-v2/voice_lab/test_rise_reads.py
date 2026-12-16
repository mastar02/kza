"""No weights or devices. Real geometry and crop code over synthetic markers."""

import json
from types import SimpleNamespace

import experiment as exp
import pytest
import recognize
import rise_reads as cli
import rise_reads_inputs as inputs
import test_experiment as fake
import test_rise_compare as native
from paired_brain_io import lines

pair, setup, sample = native.pair, native.setup, native.sample


def acquire(sample, tmp_path):
    result = native.cli.run(sample)
    return SimpleNamespace(
        compare=sample.output,
        base=sample.base,
        variant=sample.variant,
        sha256=result["report_sha256"],
        changes_sha256=result["changes_sha256"],
        assets=tmp_path / "assets0",
        output=tmp_path / "output",
        **{k: getattr(sample, k) for k in inputs.SPLITS},
    )


def command(a):
    result = [
        a.compare,
        a.base,
        a.variant,
        a.assets,
        a.output,
        "--sha256",
        a.sha256,
        "--changes-sha256",
        a.changes_sha256,
    ]
    for k in inputs.SPLITS:
        result.extend(("--" + k, getattr(a, k)))
    return list(map(str, result))


@pytest.fixture
def model(tmp_path, monkeypatch):
    folder = tmp_path / "assets0" / "models" / exp.WHISPER["turbo"]
    folder.mkdir(parents=True)
    pins = {}
    for name in inputs.MODEL:
        path = folder / name
        path.write_text(name)
        pins[name] = exp.digest(path)
    monkeypatch.setattr(inputs, "MODEL", pins)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    calls = []
    start = []

    def runtime(assets):
        start.append(assets)

        def decode(pcm):
            calls.append(recognize.pcm_digest(pcm))
            return dict(
                model_id="whisper-v3-turbo",
                text="marcador sin eco " + str(len(calls)),
                latency_ms=1.2,
                compression_ratio=1.0,
                avg_logprob=-0.2,
                no_speech_prob=0.01,
            )

        return decode, dict(load_ms=1, packages={})

    monkeypatch.setattr(cli, "_runtime", runtime)
    return SimpleNamespace(folder=folder, calls=calls, start=start)


def test_real_grid_and_alternation(sample, model, tmp_path, capsys):
    args = acquire(sample, tmp_path)
    result = cli.run(args)
    assert result["eligible"] == 2 and result["excluded"] == 0
    assert not result["geometry_veto"] and len(model.start) == 1
    rows = list(lines(args.output / "cases.jsonl"))
    assert [r["split"] for r in rows] == ["tune", "pairs"]
    assert [r["clock"] for r in rows] == ["late", "early"]
    assert [r["order"] for r in rows] == [["base", "variant"], ["variant", "base"]]
    assert model.calls == [
        r["readings"][a][k]
        for r in rows
        for a in r["order"]
        for k in ("pcm_f32le_sha256", "padded_pcm_f32le_sha256")
    ]
    for arm, path in cli.DECISIONS.items():
        data = list(lines(args.output / path))
        assert result["artifacts"][path] == exp.digest(args.output / path)
        for row, decision in zip(rows, data, strict=True):
            assert decision["clip"] == row["ordinal"] and decision["id"] == row["id"]
            assert decision["samples"] == row["arms"][arm]["samples"]
            assert decision["command_tail"] == row["arms"][arm][row["clock"]]
            assert decision["reread_padding_ms"] == 320
            assert len(decision["reads"]) == 2
            assert row["readings"][arm]["decision_sha256"] == cli.fingerprint(decision)
    assert "marcador sin eco" not in str(rows) + str(result)
    args.output = tmp_path / "again"
    capsys.readouterr()
    assert cli.main(command(args)) == 0
    assert json.loads(capsys.readouterr().out)["eligible"] == 2
    assert cli.main(command(args)) == 2


def uncertain(group, side, tails):
    tails[0]["clips"][0]["reads"][1]["state"] = "unknown"


def test_pair_uses_early_even_when_late_is_quiet(sample, model, tmp_path):
    for a in inputs.ARMS:
        native.mutate(sample, "pairs", uncertain, arm=a)
    sample.reference = None
    args = acquire(sample, tmp_path)
    result = cli.run(args)
    assert not result["geometry_veto"]
    for path in cli.DECISIONS.values():
        assert list(lines(args.output / path))[1]["command_tail"] == "unknown"
    assert (
        list(lines(args.output / "cases.jsonl"))[1]["arms"]["base"]["late"] == "quiet"
    )


def test_blockers_and_different_early_never_invoke_asr(sample, model, tmp_path):
    def blocked(group, side, tails):
        group[0]["clips"][0]["leading_speech_cut"] = True

    native.mutate(sample, "tune", blocked)
    native.mutate(sample, "pairs", uncertain)
    args = acquire(sample, tmp_path)
    result = cli.run(args)
    assert result["geometry_veto"] and result["waves_with_blockers"] == 1
    assert result["eligible"] == 0 and result["excluded"] == 2
    assert not model.calls and not model.start
    reasons = [r["reasons"] for r in lines(args.output / "skipped.jsonl")]
    assert "cut_boundary" in reasons[0] and reasons[1] == ["different_early_tail"]
    for path in cli.DECISIONS.values():
        assert not (args.output / path).read_bytes()


@pytest.mark.parametrize(
    "fault",
    [
        "report",
        "pin",
        "cases",
        "changes",
        "pcm",
        "added",
        "ordinal",
        "tail",
        "wav",
        "commit",
        "model",
        "extras",
        "symlink",
        "gpu",
        "root",
        "during",
        "during_wave",
        "corrupt_input",
        "decoder",
    ],
)
def test_invalid_evidence_never_published(
    sample, model, tmp_path, monkeypatch, capsys, fault
):
    args = acquire(sample, tmp_path)
    wave = next(args.pairs.glob("*.wav"))
    weights = model.folder / "model.bin"
    if fault == "report":
        args.sha256 = "0" * 64
    elif fault == "pin":
        args.changes_sha256 = "0" * 64
    elif fault in {"cases", "changes"}:
        with (args.compare / (fault + ".jsonl")).open("a") as f:
            f.write("{}\n")
    elif fault in {"pcm", "added", "ordinal"}:
        path = args.compare / "changes.jsonl"
        changes = list(lines(path))
        if fault == "added":
            changes.append(changes[-1])
        elif fault == "ordinal":
            changes[-1]["ordinal"] = True
        else:
            changes[-1]["variant"]["pcm_f32le_sha256"] = "a" * 64
        fake.write(path, *changes)
        args.changes_sha256 = exp.digest(path)
        run = args.compare / "run.json"
        fake.write(
            run,
            exp.read_json(run)
            | dict(changes_sha256=args.changes_sha256, changes=len(changes)),
        )
        args.sha256 = exp.digest(run)
    elif fault == "tail":
        native.mutate(sample, "pairs", uncertain)
    elif fault == "wav":
        wave.write_bytes(b"invalid")
    elif fault == "commit":
        (args.base / "commit").write_text("b" * 40)
    elif fault == "model":
        weights.write_text("invalid")
    elif fault == "extras":
        (model.folder / "surprise").write_text("unknown")
    elif fault == "symlink":
        path = tmp_path / "outside"
        weights.rename(path)
        weights.symlink_to(path)
    elif fault == "gpu":
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    elif fault == "root":
        args.output = args.base / "attempt"
    else:
        load = cli._runtime

        def runtime(assets):
            decode, meta = load(assets)

            def altered(pcm):
                result = decode(pcm)
                if fault == "decoder":
                    result["avg_logprob"] = float("nan")
                elif fault == "during":
                    weights.write_text("invalid")
                elif fault == "during_wave":
                    wave.write_bytes(b"invalid")
                else:
                    pcm[0] += 0.05
                return result

            return altered, meta

        monkeypatch.setattr(cli, "_runtime", runtime)
    capsys.readouterr()
    assert cli.main(command(args)) == 2 and not args.output.exists()
    captured = capsys.readouterr()
    assert (
        not captured.out
        and "marcador" not in captured.err
        and str(tmp_path) not in captured.err
    )
    if fault not in {"during", "during_wave", "decoder", "corrupt_input"}:
        assert not model.start
