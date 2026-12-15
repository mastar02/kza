"""Offline v2 and Rust-cache doubles. All grids use short synthetic silence."""

import json
import shutil
from copy import deepcopy
from pathlib import Path

import pytest

import experiment as exp
import measure
import rebind_reads as lab
import recognize
import test_experiment as fake

cli = fake.cli


@pytest.fixture
def archive(cli, monkeypatch):
    def create(split="tune", *, probe=True, silent=False, multiple=False):
        cli.bank = fake.bank(cli.root / split, split)
        if multiple:
            other = fake.bank(cli.root / "other", split, 1)
            for wav in other.glob("*.wav"):
                shutil.copy(wav, cli.bank)
            with (cli.bank / "manifest.jsonl").open("ab") as out:
                out.write((other / "manifest.jsonl").read_bytes())
            keys = set(recognize.indexed(cli.bank / "manifest.jsonl"))
            monkeypatch.setattr(exp, "expected_grid", lambda *_: keys)
        cli.silent = silent
        folder = cli.root / "native"
        cli.index = folder / "run.json"

        def adapt(stage):
            if stage == "synthetic_capture":
                path = folder / "capture.jsonl"
                events = recognize.indexed(path)
                for event in events.values():
                    event.update(
                        peak=0.5,
                        secondary=0.0,
                        max_wake_ms=2.0,
                        threshold=lab.THRESHOLD,
                        dropped=0,
                        guard=0,
                    )
                    if multiple:
                        event.update(detected=2, selected=2)
                        first = event["clips"][0]
                        first["end"] = 6400
                        event["clips"].append(
                            first
                            | dict(start=6400, end=12800, kind=5, shadow="fixture")
                        )
                fake.write(path, *events.values())
            elif stage == "recognize.py":
                path = folder / "reads.jsonl"
                rows = measure.rows_by_clip(path)
                for row in rows.values():
                    for read in row["reads"]:
                        read["latency_ms"] = 9
                fake.write(path, *rows.values())

        flags = (
            ["--probe", cli.assets / "models/wakeword/extra.onnx", "--probe-min", 0.9]
            if probe
            else []
        )
        cli.mutate = adapt
        run = cli.run(*flags, name="native", code=3 if multiple else 0)
        del run["capture"]["settle_ms"]
        fake.write(cli.index, run)
        monkeypatch.setitem(
            lab.SOURCES, fake.HEAD, exp.digest(exp.LAB / "recognize.py")
        )
        monkeypatch.setitem(lab.BANKS, split, run["bank"]["manifest_sha256"])
        for kind in ("wake", "probe"):
            if kind in run["models"]:
                monkeypatch.setitem(lab.H90_MODELS, kind, run["models"][kind]["sha256"])
        cli.calls.clear()
        cli.output = cli.root / "bound"
        cli.capture = cli.root / "replay.jsonl"
        cli.sidecar = Path(str(cli.capture) + ".cache.json")
        cli.events = list(recognize.indexed(folder / "capture.jsonl").values())
        for event in cli.events:
            for entry in event["trace"]:
                entry[2] = 1.5
            event["max_wake_ms"] = 1.5
            for i, clip in enumerate(event["clips"]):
                clip.update(
                    leading_speech_cut=False,
                    command_tail=("unknown", "continued")[i],
                    shadow_ms=11 + i,
                )
        request = dict(
            format=lab.CACHE,
            manifest=run["bank"]["manifest_sha256"],
            adapter=[exp.digest(exp.ROOT / p) for p in lab.ADAPTERS],
            arch=run["dependencies"]["arch"],
            ort=run["models"]["onnxruntime"]["sha256"],
            vad=run["models"]["vad"]["sha256"],
            rate=16000,
            frame=1280,
            bank=True,
            primary=lab.PRIMARY,
            probe=lab.PROBE if probe else None,
        )
        cli.report = dict(
            schema=lab.CACHE,
            mode="read",
            cases=len(cli.events),
            frames=10 * len(cli.events),
            cache_sha256="8" * 64,
            requested=deepcopy(request),
            stored=deepcopy(request | {"probe": lab.PROBE}),
            policy=dict(
                threshold=lab.THRESHOLD,
                probe_min=lab.PROBE_MIN if probe else None,
                probe_delay_ms=0,
                settle_ms=0,
            ),
            trace_wake_timing="recorded_native_ms",
            recorded_wake_sum_ms=15.0 * len(cli.events),
            replay_lookup_sum_ms=1.0,
            pipeline_wall_sum_ms=10.0,
            parakeet="live",
        )
        return cli

    return create


def argv(data):
    fake.write(data.capture, *data.events)
    data.report["capture_sha256"] = exp.digest(data.capture)
    fake.write(data.sidecar, data.report)
    return list(
        map(
            str,
            [
                data.bank,
                data.output,
                "--native",
                data.index,
                exp.digest(data.index),
                "--capture",
                data.capture,
                exp.digest(data.capture),
                "--report-sha256",
                exp.digest(data.sidecar),
            ],
        )
    )


def run(data, *, error=False, args=None):
    initial = {p.name: exp.digest(p) for p in data.index.parent.iterdir()}
    assert lab.main(argv(data) if args is None else args) == (2 if error else 0)
    result = exp.read_json(data.output / "rebind.json")
    assert result["state"] == ("error" if error else "complete"), result.get("error")
    assert not result["asr_measured"] and not result["timings_measured"]
    assert not result["production_authorized_by_report"]
    assert data.output.stat().st_mode & 0o777 == 0o700
    assert all(not path.stat().st_mode & 0o077 for path in data.output.iterdir())
    assert {p.name for p in data.output.iterdir()} == (
        {"rebind.json"} if error else {"rebind.json", "reads.jsonl"}
    )
    assert not data.calls
    assert initial == {p.name: exp.digest(p) for p in data.index.parent.iterdir()}
    return result


@pytest.mark.parametrize("probe", [True, False])
def test_identical_multiclip_pcm_keeps_both_hypotheses_and_new_marks(archive, probe):
    data = archive(probe=probe, multiple=True)
    report = run(data)
    assert report["clips"] == report["changed_onset_flags"] == 4
    assert report["command_tail"] == {"unknown": 2, "continued": 2, "quiet": 0}
    assert report["reads_sha256"] == exp.digest(data.output / "reads.jsonl")
    assert report["asr_timing"] == "historical" and report["shadow_ms"] == "new_capture"
    assert "latency_ms" not in json.dumps(report)
    old = measure.rows_by_clip(data.index.with_name("reads.jsonl"))
    bound = measure.rows_by_clip(data.output / "reads.jsonl")
    assert list(bound) == list(old)
    for key, row in bound.items():
        i = key[1]
        assert row == old[key] | dict(
            leading_speech_cut=False,
            command_tail=("unknown", "continued")[i],
            shadow_ms=11 + i,
        )
    args = argv(data)
    assert lab.main(args) == 2
    assert exp.digest(data.output / "reads.jsonl") == report["reads_sha256"]


@pytest.mark.parametrize("split", ["tune", "guard", "holdout"])
def test_complete_grid_with_no_clips_stays_empty(archive, split):
    data = archive(split, silent=True)
    result = run(data)
    assert result["clips"] == 0 and not (data.output / "reads.jsonl").read_bytes()


@pytest.mark.parametrize(
    "field,change",
    [
        ("start", 1),
        ("end", 6399),
        ("kind", True),
        ("kind", 5),
        ("solo", 1),
        ("solo", False),
        ("shadow", "new"),
        ("score", 0.60001),
        ("rms", 0.100001),
        ("command_tail", "invalid"),
        ("leading_speech_cut", 0),
        ("shadow_ms", False),
        ("shadow_ms", -1),
        ("unexpected_marker", True),
    ],
)
def test_reject_any_change_outside_explicit_onset_tail_and_elapsed_time(
    archive, field, change
):
    data = archive(multiple=True)
    data.events[0]["clips"][0][field] = change
    run(data, error=True)


@pytest.mark.parametrize("field", ["command_tail", "leading_speech_cut", "shadow_ms"])
def test_never_default_new_marks(archive, field):
    data = archive()
    del data.events[0]["clips"][0][field]
    run(data, error=True)


@pytest.mark.parametrize(
    "mutation",
    [
        lambda e: e.reverse(),
        lambda e: e.pop(),
        lambda e: e.append(e[0]),
        lambda e: e[1].update(sha256="b" * 64),
        lambda e: e[0].update(threshold=0.4),
        lambda e: e[0].update(max_wake_ms=2),
        lambda e: e[0]["clips"].reverse(),
        lambda e: e[0]["clips"].pop(),
        lambda e: e[0]["clips"].append(e[0]["clips"][0]),
        lambda e: e[0]["trace"][0].__setitem__(0, 0.1),
        lambda e: e[0]["trace"][0].__setitem__(1, False),
        lambda e: e[0]["trace"][0].__setitem__(2, -1),
        lambda e: e[0].update(detected=3),
    ],
)
def test_reject_wave_order_multiplicity_and_full_trace_changes(archive, mutation):
    data = archive(multiple=True)
    mutation(data.events)
    run(data, error=True)


@pytest.mark.parametrize(
    "section,key,value",
    [
        ("policy", "threshold", 0.41),
        ("policy", "probe_min", 0.9),
        ("policy", "probe_delay_ms", 480),
        ("policy", "settle_ms", False),
        ("requested", "bank", 1),
        ("requested", "adapter", []),
        ("requested", "manifest", "f" * 64),
        ("requested", "primary", lab.PROBE),
        ("requested", "ort", "0" * 64),
        ("stored", "probe", None),
        ("stored", "vad", "1" * 64),
        (None, "mode", "write"),
        (None, "frames", 9),
        (None, "cases", True),
        (None, "recorded_wake_sum_ms", 0),
        (None, "trace_wake_timing", "native_ms"),
        (None, "replay_lookup_sum_ms", None),
        (None, "pipeline_wall_sum_ms", False),
        (None, "parakeet", "cached"),
    ],
)
def test_reject_incompatible_or_unmeasured_cache(archive, section, key, value):
    data = archive()
    (data.report if section is None else data.report[section])[key] = value
    run(data, error=True)


@pytest.mark.parametrize(
    "what",
    [
        "native",
        "reads.meta.json",
        "capture.jsonl",
        "reads.jsonl",
        "report.json",
        "receipts.jsonl",
        "bank",
        "capture",
        "sidecar",
        "alias",
    ],
)
def test_external_sha_and_every_native_artifact_are_required(archive, what):
    data = archive()
    args = argv(data)
    if what == "alias":
        source = data.sidecar.rename(data.sidecar.with_suffix(".backup"))
        data.sidecar.symlink_to(source)
    else:
        path = {
            "native": data.index,
            "bank": data.bank / "manifest.jsonl",
            "capture": data.capture,
            "sidecar": data.sidecar,
        }.get(what, data.index.with_name(what))
        with path.open("ab") as handle:
            handle.write(b" ")
    run(data, error=True, args=args)


def test_mid_run_change_leaves_only_sanitized_failure(archive, monkeypatch, capsys):
    data = archive()
    original = lab.native.write_rows

    def mutate(path, rows):
        original(path, rows)
        data.sidecar.write_text("private-marker")

    monkeypatch.setattr(lab.native, "write_rows", mutate)
    result = run(data, error=True)
    assert "private-marker" not in json.dumps(result) + capsys.readouterr().out


@pytest.mark.parametrize(
    "change",
    [
        lambda prior, meta: prior["capture"].update(primary_only=True),
        lambda prior, meta: prior["capture"].update(probe_min=None),
        lambda prior, meta: prior["models"]["wake"].update(sha256="d" * 64),
        lambda prior, meta: prior["source"]["runners"].update({lab.WORKER: "e" * 64}),
        lambda prior, meta: meta["packages"].update(ctranslate2="unknown"),
        lambda prior, meta: meta.update(device="cpu"),
        lambda prior, meta: meta.update(rows=True),
        lambda prior, meta: (
            prior["decoder"].update(beam=1),
            meta["options"].update(beam=1),
        ),
        lambda prior, meta: (
            prior["decoder"].update(hints=0),
            meta["options"].update(hints=0),
        ),
        lambda prior, meta: (
            prior["source"].update(git="0" * 40),
            meta.update(git="0" * 40),
        ),
    ],
)
def test_rehashing_meta_does_not_allow_a_different_recipe(archive, change):
    data = archive()
    meta_path = data.index.with_name("reads.meta.json")
    meta, prior = exp.read_json(meta_path), exp.read_json(data.index)
    change(prior, meta)
    fake.write(meta_path, meta)
    prior["artifacts"]["reads.meta.json"] = exp.digest(meta_path)
    fake.write(data.index, prior)
    run(data, error=True)


def test_denied_bank_fails_before_reading_manifest_or_waveforms(archive, monkeypatch):
    data = archive()
    args = argv(data)
    args[0] = str(data.root / "unregistered")
    monkeypatch.setattr(
        lab.native, "reference", lambda *_: pytest.fail("unexpected bank read")
    )
    assert run(data, error=True, args=args)["error"] == "unregistered_bank"


@pytest.mark.parametrize(
    "mutation",
    [
        lambda row: row.update(challenge="forced_acoustic_hit"),
        lambda row: row.update(reread_ms=-1),
        lambda row: row["reads"][0].update(latency_ms=True),
        lambda row: row["reads"][1].update(extra=True),
        lambda row: row.update(shadow_ms=1),
    ],
)
def test_no_additional_or_missing_historical_evidence(archive, mutation):
    data = archive()
    ref = lab.native.reference(data.bank, data.index, exp.digest(data.index))
    mutation(next(iter(ref.reads.values())))
    with pytest.raises(exp.Invalid):
        lab.rebind(ref, {e["id"]: e for e in data.events})
