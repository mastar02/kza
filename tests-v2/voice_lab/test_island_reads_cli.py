"""Drive the signed replay CLI with marker tones and deterministic dummy reads."""

import struct
import wave
from pathlib import Path

import experiment as exp
import island_reads as lab
import island_reads_inputs as inputs
import pytest
import recognize
import speech_islands as islands
import test_experiment as fake
import test_speech_islands_cli as markers

pair = markers.pair
setup = markers.setup
ASR = "Nexa, prendé la luz"
SECRET = "synthetic-only untrusted text"


def readings(root, capture):
    for key, row in recognize.indexed(capture).items():
        with wave.open(str(root / (key + ".wav")), "rb") as wav:
            for i, c in enumerate(row["clips"]):
                n = c["end"] - c["start"]
                wav.setpos(c["start"])
                samples = struct.unpack(f"<{n}h", wav.readframes(n))
                yield dict(
                    schema="nexa-synthetic-v1",
                    id=key,
                    clip=i,
                    sha256=row["sha256"],
                    start=c["start"],
                    end=c["end"],
                    samples=n,
                    pcm_f32le_sha256=recognize.pcm_digest(s / 32768 for s in samples),
                    latency_ms=0.5,
                    cpu_ms=0.2,
                    reads=[
                        dict(
                            text=ASR,
                            compression_ratio=1.0,
                            avg_logprob=-0.2,
                            no_speech_prob=0.0,
                            latency_ms=0,
                            model_id="whisper-v3-turbo",
                        )
                    ],
                )


@pytest.fixture
def signed(tmp_path, setup, monkeypatch):
    monkeypatch.setattr(inputs, "ORIGIN", fake.HEAD)
    original = setup(fault=markers.marker_events)[1:]
    assert islands.main(original) == 0
    root = Path(original[0])
    run = root / "run.json"
    bank = Path(original[original.index("--bank") + 1])
    out = tmp_path / "analysis"
    args = [str(out), *original[1:], "--islands", str(root), exp.digest(run)]
    for name in lab.ALL:
        capture = (
            Path(original[original.index("--" + name) + 1])
            if name in lab.METHODS
            else root / (name + ".jsonl")
        )
        reads = tmp_path / ("reads-" + name + ".jsonl")
        meta = reads.with_suffix(".meta.json")
        rows = list(readings(bank, capture))
        if name == "named":
            rows[-1]["reads"][0]["text"] = SECRET
        fake.write(reads, *rows)
        fake.write(
            meta,
            dict(
                git=fake.HEAD,
                runner=exp.digest(exp.LAB / "recognize.py"),
                manifest=exp.digest(bank / "manifest.jsonl"),
                capture=exp.digest(capture),
                packages={
                    k: "1.0"
                    for k in (
                        "numpy",
                        "psutil",
                        "soundfile",
                        "ctranslate2",
                        "faster-whisper",
                    )
                },
                mode="frozen",
                device="cuda",
                load_ms=12,
                rows=len(rows),
                options=dict(
                    frozen=True,
                    engine="turbo",
                    device="cuda",
                    precision="float16",
                    beam=5,
                    cpu_threads=2,
                    pad=0,
                    vad=False,
                    hints=False,
                ),
                rss_sample_max_mib=256,
                gpu_sample_max_mib=None,
            ),
        )
        args.extend(
            ["--reads-" + name, str(reads), exp.digest(reads), exp.digest(meta)]
        )
    return args


def test_complete_replay_counts_contacts_without_disclosing_transcripts(signed):
    out = Path(signed[0])
    status = lab.main(signed)
    run = exp.read_json(out / "run.json")
    assert status == 0 and run["state"] == "complete", run
    assert run["cases_sha256"] == exp.digest(out / "cases.jsonl")
    assert run["protocol_sha256"] == lab.fingerprint(run["protocol"])
    assert not run["actions_measured"] and not run["production_authorized_by_report"]
    assert not run["protocol"]["weights_verified_by_postanalysis"]
    assert not run["protocol"]["loaded_worker_verified_by_postanalysis"]
    assert all(
        f.stat().st_mode & 0o777 == 0o600
        and all(
            marker not in f.read_text()
            for marker in (ASR, SECRET, "private synthetic", str(out.parent))
        )
        for f in out.iterdir()
    )
    result = run["result"]["overall"]
    assert result["wavs"] == 5 and result["two_requests"] == 0
    assert result["methods"]["current"]["first"]["requests"]["all"]["exact"] == 4
    data = result["methods"]["speech"]
    assert data["total"]["requests"]["all"]["n"] == 5
    assert data["first"]["requests"]["all"]["wer_pct"] == 40
    assert data["first"]["requests"]["whole_only"]["wer_pct"] == 0
    assert data["second"]["controls"]["any_contact"]["risk_verb"] == 5
    assert data["second"]["controls"]["whole_only"]["literal_change_phrase"] == 3
    assert result["versus_current"]["speech"]["first"]["exact"] == dict(
        gained=1, lost=2
    )
    assert result["identical_crops"]["speech__named"] == dict(shared=8, changed=1)
    assert run["result"]["by_gap"]["24"]["wavs"] == 1
    assert lab.main(signed) == 2


def rejected(args, code):
    out = Path(args[0])
    assert lab.main(args) == 2
    assert [p.name for p in out.iterdir()] == ["run.json"]
    result = out / "run.json"
    run = exp.read_json(result)
    assert run["state"] == "error" and run["error"] == code and "result" not in run
    assert ASR not in result.read_text() and SECRET not in result.read_text()


@pytest.mark.parametrize(
    "change,code",
    [
        ("missing", "frozen_clip_order"),
        ("duplicate", "duplicate_slot"),
        ("order", "frozen_clip_order"),
        ("slot", "frozen_clip_order"),
        ("start", "frozen_crop_mismatch"),
        ("end", "frozen_crop_mismatch"),
        ("samples", "frozen_crop_mismatch"),
        ("sha", "frozen_crop_mismatch"),
        ("pcm", "frozen_pcm_mismatch"),
        ("bool", "bad_asr_row"),
        ("extra", "bad_asr_row"),
        ("reread", "bad_asr_row"),
        ("model", "bad_turbo_read"),
        ("nan", "bad_turbo_read"),
        ("stale_pin", "invalid_pin"),
        ("duplicate_field", "duplicate_field"),
    ],
)
def test_reject_missing_substituted_or_mutated_slots_even_if_repinned(
    signed, change, code
):
    i = signed.index("--reads-speech") + 1
    path = Path(signed[i])
    meta_path = path.with_suffix(".meta.json")
    items = list(inputs.read_slots(path).values())
    row = items[0]
    if change == "missing":
        items.pop()
    elif change == "duplicate":
        items.append(row)
    elif change == "order":
        items.reverse()
    elif change == "slot":
        row["clip"] = 5
    elif change in ("start", "end", "samples"):
        row[change] += 1
    elif change == "sha":
        row["sha256"] = items[1]["sha256"]
    elif change == "pcm":
        row["pcm_f32le_sha256"] = items[1]["pcm_f32le_sha256"]
    elif change == "bool":
        row["clip"] = False
    elif change == "extra":
        row["posts"] = []
    elif change == "reread":
        row["reads"].append(row["reads"][0])
    elif change == "model":
        row["reads"][0]["model_id"] = "whisper-large-v3"
    elif change == "nan":
        row["reads"][0]["avg_logprob"] = float("nan")
    elif change == "stale_pin":
        row["reads"][0]["text"] = SECRET
    fake.write(path, *items)
    if change == "duplicate_field":
        path.write_text(
            path.read_text().replace('{"schema":', '{"clip": 1, "schema":', 1)
        )
    fake.write(meta_path, exp.read_json(meta_path) | {"rows": len(items)})
    if change != "stale_pin":
        signed[i + 1] = exp.digest(path)
    signed[i + 2] = exp.digest(meta_path)
    rejected(signed, code)


@pytest.mark.parametrize(
    "field,value",
    [
        ("runner", "f" * 64),
        ("manifest", "f" * 64),
        ("git", "f" * 40),
        ("capture", "f" * 64),
        ("device", "cpu"),
        ("mode", "native"),
        ("rows", False),
        ("options.hints", True),
        ("options.beam", 1),
        ("options.vad", 0),
        ("options.prompt", SECRET),
        ("options.cpu_threads", 4),
        ("options.precision", "float32"),
        ("options.frozen", 1),
        ("packages.numpy", "1.1"),
        ("meta_pin", 1),
    ],
)
def test_wrong_decoder_or_metadata_even_with_good_rows(signed, field, value):
    i = signed.index("--reads-named") + 1
    path = Path(signed[i]).with_suffix(".meta.json")
    meta = exp.read_json(path)
    if "." in field:
        parent, key = field.split(".")
        meta[parent][key] = value
    else:
        meta[field] = value
    fake.write(path, meta)
    if field != "meta_pin":
        signed[i + 2] = exp.digest(path)
    rejected(
        signed,
        {"packages.numpy": "different_packages", "meta_pin": "invalid_pin"}.get(
            field, "bad_asr_metadata"
        ),
    )


@pytest.mark.parametrize(
    "wrong", ["cases", "named", "source", "islands_pin", "other_capture"]
)
def test_source_binding_recomputed_beyond_external_digests(signed, wrong):
    i = signed.index("--islands") + 1
    root = Path(signed[i])
    run = exp.read_json(root / "run.json")
    if wrong == "source":
        run["source"]["runners"]["tests-v2/voice_lab/recognize.py"] = "1" * 64
    elif wrong == "islands_pin":
        signed[i + 1] = "1" * 64
        return rejected(signed, "invalid_pin")
    elif wrong == "other_capture":
        # Swap all three ASR inputs of two methods. Each triple is valid on
        # its own, but its metadata belongs to the other native capture.
        a, b = [signed.index("--reads-" + name) + 1 for name in ("current", "h90")]
        signed[a : a + 3], signed[b : b + 3] = signed[b : b + 3], signed[a : a + 3]
        return rejected(signed, "bad_asr_metadata")
    else:
        path = root / (wrong + ".jsonl")
        rows = list(recognize.indexed(path).values())
        if wrong == "cases":
            rows[0]["methods"]["current"]["positions"]["first"]["status"] = "absent"
        else:
            rows[0]["clips"][0]["start"] += 1
        fake.write(path, *rows)
        if wrong == "cases":
            run["cases_sha256"] = exp.digest(path)
        else:
            run["crops_sha256"]["named"] = exp.digest(path)
    fake.write(root / "run.json", run)
    signed[i + 1] = exp.digest(root / "run.json")
    rejected(signed, "changed_islands")


def test_reject_alias_or_output_inside_inputs(signed):
    i = signed.index("--reads-current") + 1
    name = signed.index("--reads-h90") + 1
    copy = signed.copy()
    copy[i : i + 3] = signed[name : name + 3]
    assert lab.main(copy) == 2 and not Path(copy[0]).exists()
    signed[0] = str(Path(signed[signed.index("--islands") + 1]) / "post")
    assert lab.main(signed) == 2 and not Path(signed[0]).exists()


@pytest.mark.parametrize("count", [0, 4, 5])
def test_explicit_secondary_hints_requires_all_five_fixed_vocabularies(signed, count):
    signed.append("--hints")
    for name in lab.ALL[:count]:
        i = signed.index("--reads-" + name) + 1
        path = Path(signed[i]).with_suffix(".meta.json")
        meta = exp.read_json(path)
        meta["options"]["hints"] = True
        fake.write(path, meta)
        signed[i + 2] = exp.digest(path)
    if count != len(lab.ALL):
        return rejected(signed, "bad_asr_metadata")
    assert lab.main(signed) == 0
    protocol = exp.read_json(Path(signed[0]) / "run.json")["protocol"]
    assert protocol["options"] == inputs.OPTIONS | {"hints": True}
    assert inputs.OPTIONS["hints"] is False
    assert "preregistration" not in protocol
    assert protocol["borrowed_scoring_protocol"] == lab.PREREGISTRATION
    assert protocol["secondary_exploratory"] is True
    assert protocol["hints_utf8_sha256"] == inputs.bank.digest(recognize.HINTS.encode())
