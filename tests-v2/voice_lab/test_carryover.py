"""Two complete miniature signed banks. No external files, inference or devices."""

import json
import struct
import wave
from types import SimpleNamespace

import carryover as lab
import experiment as exp
import pytest
import rebind_reads as binder
import test_bridge_proof as proof
import test_experiment as fake
from test_causal_cover import bits, digest

N, S = proof.N, proof.S


def build(root, split, monkeypatch, fault):
    root.mkdir()
    bank = fake.bank(root / split, split)
    manifest = bank / "manifest.jsonl"
    wav = next(bank.glob("*.wav"))
    levels = [850 if 24 <= i <= 44 else 10 for i in range(N)]
    with wave.open(str(wav), "wb") as out:
        out.setparams((1, 2, 16000, 0, "NONE", ""))
        out.writeframes(b"".join(struct.pack("<h", x) * S for x in levels))
    case = exp.read_json(manifest) | dict(
        onset=24 * S, end=45 * S, samples=N * S, sha256=exp.digest(wav)
    )
    fake.write(manifest, case)
    pin = exp.digest(manifest)
    monkeypatch.setitem(binder.BANKS, split, pin)
    reports = {k: proof.sidecar(k, pin, N) for k in proof.lab.METHODS}
    if fault == "mixed_model":
        for item in reports.values():
            for field in ("stored", "requested"):
                item[field]["vad"] = "e" * 64
    events = {k: proof.capture(case, k) for k in proof.lab.METHODS}
    for name, event in events.items():
        if name != "current":
            event["clips"][0]["start"] = 18 * S
        if name == "h90":
            event["trace"][24][1] = 0.25
            event["trace"][34][1] = binder.PROBE_MIN
    pcm = [struct.pack("<f", x / 32768) * S for x in levels]
    signal = dict(
        id=case["id"],
        wav=case["sha256"],
        pcm=digest(b"".join(pcm)),
        frames=list(map(digest, pcm)),
    )
    scores = [
        dict(
            primary=bits(p),
            bank=bits(0.25),
            probe=bits(m if m > 0.25 else 0.0),
            vad=bits(0.8 if 24 <= i <= 44 else 0.1),
            native_wake_ms=bits(t),
        )
        for i, (p, m, t) in enumerate(events["h90"]["trace"])
    ]
    if fault == "frame":
        signal["frames"][12] = "a" * 64
    if fault == "deferred_vad":
        scores[24]["vad"] = bits(0.1)
    if fault == "hidden_probe":
        scores[33]["probe"] = bits(0.93)
    record = dict(
        key=reports["h90"]["stored"], waves=[dict(signal=signal, scores=scores)]
    )
    raw = json.dumps(record, separators=(",", ":")).encode()
    archive = root / "signals.json"
    fake.write(archive, dict(sha256=digest(raw), bank=record))
    for side in reports.values():
        side["cache_sha256"] = exp.digest(archive)
    sample = SimpleNamespace(
        root=root,
        output=root / "proof",
        events=events,
        reports=reports,
        case=case,
        bank=bank,
    )
    proof.invoke(sample)
    run = sample.output / "run.json"
    detail = run.with_name("cases.jsonl")
    if fault == "forged_row":
        fake.write(detail, exp.read_json(detail) | {"verified_extra": 1})
        fake.write(run, exp.read_json(run) | {"cases_sha256": exp.digest(detail)})
    if fault == "blocked":
        fake.write(run, exp.read_json(run) | {"state": "blocked"})
    if fault == "totals":
        data = exp.read_json(run)
        data["result"]["entries"] += 1
        fake.write(run, data)
    if fault == "runner":
        data = exp.read_json(run)
        data["protocol"]["source"]["runners"]["extra"] = "0" * 64
        data["protocol_sha256"] = lab.fingerprint(data["protocol"])
        fake.write(run, data)
    run_pin = exp.digest(run)
    if fault == "wrong_pin":
        run_pin = "2" * 64
    if fault == "unbound_cache":
        archive.write_bytes(archive.read_bytes() + b" ")
    if fault == "replaced_capture":
        fake.write(root / "subordinate.jsonl", events["h90"])
    return [
        bank,
        run,
        run_pin,
        *(root / (k + ".jsonl") for k in proof.lab.METHODS),
        archive,
    ]


@pytest.fixture
def inputs(tmp_path, monkeypatch):
    monkeypatch.setattr(
        exp, "version", lambda cmd: fake.HEAD if "rev-parse" in cmd else ""
    )
    monkeypatch.setattr(exp, "expected_grid", lambda split, *_: {f"{split}-0-000-0"})

    def forbid(*_, **__):
        pytest.fail("attempted inference or rebind")

    monkeypatch.setattr(exp, "invoke", forbid)
    monkeypatch.setattr(binder, "rebind", forbid)
    monkeypatch.setattr(binder, "execute", forbid)

    def prepare(fault=None):
        tune = build(tmp_path / "a", "tune", monkeypatch, None)
        guard = build(tmp_path / "b", "guard", monkeypatch, fault)
        output = tmp_path / "result"
        argv = [output, "--tune", *tune, "--guard", *guard]
        return output, list(map(str, argv))

    return prepare


def test_complete_two_schedules_pinned_outputs_and_no_exposure(inputs):
    output, argv = inputs()
    status = lab.main(argv)
    run = exp.read_json(output / "run.json")
    assert status == 0 and run["state"] == "complete", run
    assert run["counterexample"]  # 10 quiet frames before the isolated endpoint
    assert not any(
        run[k]
        for k in (
            "production_authorized_by_report",
            "continuous_inference",
            "publications_measured",
            "actions_measured",
            "service_latency_measured",
        )
    )
    assert len(run["profiles"]) == 12
    p = run["profiles"][0]
    assert p["requests"]["trace_ready"] == p["controls"]["trace_ready"] == 1
    assert p["early_extra"] == 2
    assert p["checks"]["lost_full"] == 0
    assert run["protocol_sha256"] == lab.fingerprint(run["protocol"])
    detail = output / "cases.jsonl"
    assert run["cases_sha256"] == exp.digest(detail)
    assert len(detail.read_text().splitlines()) == 24
    assert output.stat().st_mode & 0o777 == 0o700
    for path in output.iterdir():
        assert "private synthetic" not in path.read_text()
        assert str(output.parent) not in path.read_text()
        assert path.stat().st_mode & 0o777 == 0o600
    assert lab.main(argv) == 2
    other = output.parent / "other"
    assert lab.main([str(other), *argv[1:]]) == 0
    assert run == exp.read_json(other / "run.json")


@pytest.mark.parametrize(
    ("fault", "reason"),
    [
        ("wrong_pin", "invalid_pin"),
        ("unbound_cache", "invalid_pin"),
        ("replaced_capture", "invalid_pin"),
        ("blocked", "invalid_bridge_proof"),
        ("runner", "invalid_bridge_proof"),
        ("forged_row", "different_bridge_result"),
        ("totals", "different_bridge_result"),
        ("frame", "cache_frame"),
        ("hidden_probe", "cache_trace"),
        ("deferred_vad", "unconfirmed_native_tail"),
        ("mixed_model", "different_models"),
    ],
)
def test_fail_closed_on_mismatched_provenance_or_trace(inputs, fault, reason):
    output, argv = inputs(fault)
    assert lab.main(argv) == 2
    assert [p.name for p in output.iterdir()] == ["run.json"]
    report = exp.read_json(output / "run.json")
    assert report["state"] == "error" and report["error"] == reason
    assert "profiles" not in report


def test_internal_failure_drops_partial_evidence(inputs, monkeypatch):
    output, argv = inputs()
    original = lab.audit.summarize

    def broken(rows):
        if rows[0]["target"] is not None:
            raise KeyError("late_ordinary")
        return original(rows)

    monkeypatch.setattr(lab.audit, "summarize", broken)
    assert lab.main(argv) == 2
    assert [p.name for p in output.iterdir()] == ["run.json"]
    result = exp.read_json(output / "run.json")
    assert result["error"] == "replay_internal_error"
    assert result["state"] == "error" and "profiles" not in result


def test_a_verified_window_requires_native_publication():
    streams = {name: {"clip": {"clips": []}} for name in lab.proof.METHODS}
    with pytest.raises(exp.Invalid, match="verified_without_clip"):
        lab.inputs.entry({"id": "clip"}, streams, None, True)


def test_no_holdout_blind_or_overlapping_input(inputs):
    output, argv = inputs()
    for name in ("holdout", "blind"):
        argv[2] = str(output.parent / name)
        assert lab.main(argv) == 2
        assert exp.read_json(output / "run.json")["error"] == "wrong_split_or_report"
        output, argv[0] = output.parent / name, str(output.parent / name)
    argv[-1] = argv[-2]
    assert lab.main(argv) == 2 and not output.exists()
