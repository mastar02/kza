"""End-to-end cache and reader contract with five gaps and marker tones only."""

import struct
import sys
import wave
from pathlib import Path
from types import SimpleNamespace

import experiment as exp
import flow_pairs_bank as bank
import pytest
import rebind_reads as binder
import recognize
import speech_islands as lab
import test_experiment as fake
import test_flow_pairs as gen
import test_flow_pairs_analysis as pairs

F = bank.FRAME
setup = pairs.setup


@pytest.fixture
def pair(tmp_path, monkeypatch):
    monkeypatch.setattr(
        exp, "version", lambda cmd: fake.HEAD if "rev-parse" in cmd else ""
    )
    monkeypatch.setattr(exp, "expected_grid", lambda split, *_: {f"{split}-0-000-0"})
    parts = []
    for split, sign in (("tune", 1), ("guard", -1)):
        root, case = gen.source(tmp_path, split, monkeypatch)
        path = root / (case["id"] + ".wav")
        blocks = []
        for i in range(case["samples"] // F):
            value = sign * (2200 if 30 <= i < 35 else 11)
            blocks.append(
                struct.pack("<h", sign * (i + 1)) + struct.pack("<h", value) * (F - 1)
            )
        with wave.open(str(path), "wb") as out:
            out.setparams((1, 2, 16000, 0, "NONE", ""))
            out.writeframes(b"".join(blocks))
        case.update(sha256=exp.digest(path))
        manifest = root / "manifest.jsonl"
        fake.write(manifest, case)
        monkeypatch.setitem(binder.BANKS, split, exp.digest(manifest))
        parts.append((root, bank.read(root, case)))
    (a, x), (b, y) = parts
    monkeypatch.setattr(
        bank, "plan", lambda cases: [("control_last", x.case["id"], y.case["id"])]
    )
    monkeypatch.setattr(bank, "PAIRS", 1)
    monkeypatch.setattr(bank, "TOTAL", len(bank.GAPS))
    return a, b, x, y


def marker_events(events, reports, archive):
    for i, (gap, record) in enumerate(zip(bank.GAPS, archive["waves"], strict=True)):
        for n, score in enumerate(record["scores"]):
            vad = 0.8 if 30 <= n < 35 or 35 + gap <= n < 40 + gap else 0.01
            primary = 0.60 if n == 31 else 0.01
            probe = 0.95 if n == 36 + gap else 0.01
            score.update(
                primary=pairs.bits(primary),
                probe=pairs.bits(probe),
                vad=pairs.bits(vad),
            )
            for k, rows in events.items():
                event = rows[i]
                extra = max(0.25, probe) if k == "h90" else 0.25
                event["trace"][n] = [primary, extra, 1.5]
                event["secondary"] = 0.95 if k == "h90" else 0.25


@pytest.mark.parametrize("writer", [True, False])
def test_bound_cache_report_and_frozen_reader_contract(setup, writer, monkeypatch):
    args = setup(writer=writer, fault=marker_events)[1:]
    root = Path(args[0])
    status = lab.main(args)
    run = exp.read_json(root / "run.json")
    assert status == 0 and run["state"] == "complete", run
    assert not any(
        run[k]
        for k in (
            "actions_measured",
            "native_candidate_publication",
            "asr_measured",
            "service_latency_measured",
            "production_authorized_by_report",
        )
    )
    assert lab.fingerprint(run["protocol"]) == run["protocol_sha256"]
    assert exp.digest(root / "cases.jsonl") == run["cases_sha256"]
    assert all(
        f.stat().st_mode & 0o777 == 0o600 and "private synthetic" not in f.read_text()
        for f in root.iterdir()
    )
    total = run["result"]["overall"]
    assert total["wavs"] == 5 and total["two_requests"] == 0
    assert not any(total["diagnostics"].values())
    assert total["methods"]["speech"]["shapes"]["mixed"] == 2
    assert total["methods"]["speech"]["first"]["whole"] == 3
    assert total["methods"]["named"]["second"]["exposed"] == 5
    assert total["methods"]["named"]["evidence"] == dict(primary=5, probe=3)
    assert total["methods"]["speech"]["decision_after_end_ms"]["p50"] == 1020
    assert total["methods"]["named"]["quiet_s"] == (8 * 10 + 4 + 8) * 0.08
    assert total["methods"]["named"]["after_crop_s"] == 8 * 0.64
    assert total["methods"]["named"]["post24"]["activity"] == 1
    for candidate in ("speech", "named"):
        comparison = total["versus"][candidate]
        assert set(comparison) == set(lab.METHODS)
        delta = comparison["current"]
        assert delta["first"]["gained"] == 1 and delta["first"]["lost"] == 2
        assert delta["second"]["new_exposure"] == 5 and delta["counterexample"]
    assert set(run["result"]["by_gap"]) == {"4", "8", "24", "40", "96"}

    # Use the real reader. Only its optional soundfile loader is replaced
    # with the standard-library mono S16 decoder for these synthetic fixtures.
    class Samples(list):
        ndim = 1

    def decode(path, dtype):
        assert dtype == "float32"
        with wave.open(str(path), "rb") as wav:
            n = wav.getnframes()
            values = struct.unpack(f"<{n}h", wav.readframes(n))
            return Samples(v / 32768 for v in values), 16000

    monkeypatch.setitem(sys.modules, "soundfile", SimpleNamespace(read=decode))
    for name in ("speech", "named"):
        path = root / (name + ".jsonl")
        assert exp.digest(path) == run["crops_sha256"][name]
        captures = recognize.indexed(path)
        assert len(captures) == 5
        assert all(
            x.keys() == {"id", "sha256", "clips"}
            and all(c.keys() == {"start", "end"} for c in x["clips"])
            for x in captures.values()
        )
        cuts = list(recognize.bank(Path(args[args.index("--bank") + 1]), path))
        assert len(cuts) == 8
        assert all(
            len(pcm) == c["end"] - c["start"] and c["end"] % F == c["start"] % F == 0
            for _, _, c, pcm in cuts
        )
    assert lab.main(args) == 2


@pytest.mark.parametrize("fault", ["pin", "vad", "cache", "policy", "position", "wave"])
def test_compromised_input_produces_no_candidate_manifests(setup, fault):
    def change(events, reports, archive):
        marker_events(events, reports, archive)
        if fault == "vad":
            archive["waves"][0]["scores"][0]["vad"] = pairs.bits(float("nan"))
        elif fault == "cache":
            archive["waves"][0]["scores"][31]["primary"] = pairs.bits(0.91)
        elif fault == "policy":
            reports["subordinate"]["policy"].pop("probe_subordinate")
        elif fault == "position":
            events["current"].reverse()

    args = setup(fault=change)[1:]
    if fault == "pin":
        args[-1] = "1" * 64
    if fault == "wave":
        folder = Path(args[args.index("--bank") + 1])
        with next(folder.glob("*.wav")).open("ab") as f:
            f.write(b" ")
    assert lab.main(args) == 2
    folder = Path(args[0])
    assert {f.name for f in folder.iterdir()} == {"run.json"}
    assert exp.read_json(folder / "run.json")["state"] == "error"
