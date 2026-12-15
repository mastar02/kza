"""Paced synthetic marker waves and signed dummy transcriptions only."""

from itertools import groupby
from pathlib import Path

import experiment as exp
import flow_pairs
import island_reads_inputs as frozen
import paced_brain as lab
import paced_brain_inputs as inputs
import pytest
import test_experiment as fake
import test_flow_clock as clock
import test_island_reads_cli as markers
import test_paired_brain as old
import test_session_brain as session
from ablate_transcript import fingerprint

pair, setup = clock.pair, clock.setup


@pytest.fixture
def signed(monkeypatch, setup, tmp_path):
    original = setup(fault=clock.paced)
    assert flow_pairs.main(original) == 0

    def value(key):
        return Path(original[original.index("--" + key) + 1])

    flow = Path(original[1])
    bank = value("bank")
    monkeypatch.setattr(inputs, "ORIGIN", fake.HEAD)
    monkeypatch.setattr(inputs, "FLOW", exp.digest(flow / "run.json"))
    monkeypatch.setattr(inputs, "CASES", exp.digest(flow / "cases.jsonl"))
    monkeypatch.setattr(inputs, "BANK", exp.digest(bank / "run.json"))
    monkeypatch.setattr(inputs, "CACHE", exp.digest(value("cache")))
    args = [tmp_path / "out", "--flow", flow]
    for key in ("tune", "guard", "cache", "bank"):
        args.extend(["--" + key, value(key)])
    for name in inputs.METHODS:
        cap = value(name)
        reads = tmp_path / (name + ".reads.jsonl")
        rows = list(markers.readings(bank, cap))
        meta = reads.with_suffix(".meta.json")
        fake.write(reads, *rows)
        fake.write(
            meta,
            dict(
                git=fake.HEAD,
                runner=exp.digest(exp.LAB / "recognize.py"),
                manifest=exp.digest(bank / "manifest.jsonl"),
                capture=exp.digest(cap),
                packages=dict.fromkeys(frozen.PACKAGES, "1.0"),
                mode="frozen",
                device="cuda",
                load_ms=2,
                rows=len(rows),
                options=frozen.OPTIONS,
                rss_sample_max_mib=256,
                gpu_sample_max_mib=None,
            ),
        )
        args.extend(["--" + name, cap, reads, exp.digest(reads), exp.digest(meta)])
    # No malformed input below may reach Cargo, even if a validator regresses.
    monkeypatch.setattr(exp, "invoke", lambda *_: pytest.fail("premature simulation"))
    return list(map(str, args))


def wire(monkeypatch, mutate=None):
    isolated = old.wire(monkeypatch)
    fallback = exp.invoke

    def invoke(cmd, env):
        if cmd[-1] != lab.session.RUST:
            return fallback(cmd, env)
        assert "--offline" in cmd and "--locked" in cmd
        assert "NEXA_LAB_UNUSED" not in env and env["NEXA_LAB_CONCURRENCY"] == "4"
        p = Path(env["NEXA_LAB_DECISIONS"])
        groups = [list(g) for _, g in groupby(old.lines(p), lambda r: r["id"])]
        reports = [
            session.batch(
                g,
                env["NEXA_LAB_POLICY"],
                env["NEXA_LAB_TREATMENT"],
                list(bytes.fromhex(exp.digest(p))),
                env.get("NEXA_LAB_SUGGESTION"),
                min(4, len(groups)),
            )
            for g in groups
        ]
        if mutate:
            mutate(reports)
        fake.write(Path(env["NEXA_LAB_RECEIPTS"]), *reports)
        return 0

    monkeypatch.setattr(exp, "invoke", invoke)
    return isolated


def test_paced_grid_only_and_position_wer(signed, monkeypatch):
    isolated = wire(monkeypatch)
    out = Path(signed[0])
    status = lab.main(signed)
    result = exp.read_json(out / "run.json")
    assert status == 0 and result["state"] == "complete", result
    assert len(isolated) == 9
    assert len(result["steps"]) == 27
    assert result["protocol_sha256"] == fingerprint(result["protocol"])
    assert result["protocol"]["flow"]["clock"] == "paced"
    assert result["protocol"]["options"]["hints"] is False
    assert not result["production_authorized_by_report"]
    assert not result["service_latency_measured"]
    assert all(exp.digest(out / n) == d for n, d in result["artifacts"].items())
    assert len(result["artifacts"]) == 31
    assert out.stat().st_mode & 0o777 == 0o700
    assert all(p.stat().st_mode & 0o777 == 0o600 for p in out.iterdir())
    assert len(list(old.lines(out / "cases.jsonl"))) == 3 * 3 * 5
    for profile in ("silent", "turn_off", "turn_on"):
        data = result["profiles"][profile]["overall"]
        assert set(data["arms"]) == {"isolated", "single", "repeat"}
        assert set(data["comparisons"]) == {"isolated_to_single", "single_to_repeat"}
        repeat = data["arms"]["repeat"]["methods"]["subordinate"]
        assert repeat["deliveries"]["redelivered"] == 6
        assert repeat["deliveries"]["replay_violation"] == 0
        assert repeat["clips"]["control_admissions"] == 1
        assert ["repeat", "subordinate", "control_or_uncertain_effect"] in data[
            "alerts"
        ]
    wer = result["lexical"]["overall"]["current"]["first"]["requests"]
    assert wer["whole_only"]["n"] == 4 and wer["whole_only"]["wer_pct"] == 0
    assert wer["all"]["n"] == 5 and wer["all"]["wer_pct"] == 20
    gap = result["lexical"]["by_gap"]["24"]["current"]["first"]["requests"]
    assert gap["whole_only"]["wer_pct"] is None and gap["all"]["wer_pct"] == 100
    for name in inputs.METHODS:
        rows = list(old.lines(out / f"{name}.decisions.jsonl"))
        original = list(old.lines(Path(signed[signed.index("--" + name) + 2])))
        for bound, r in zip(rows, original, strict=True):
            assert bound["paired_source"]["method"] == name
            assert all(bound[k] == v for k, v in r.items())
    assert lab.main(signed) == 2


def fails(args):
    assert lab.main(args) == 2
    folder = Path(args[0])
    assert [p.name for p in folder.iterdir()] == ["run.json"]
    result = exp.read_json(folder / "run.json")
    assert result["state"] == "error"
    assert "profiles" not in result and "lexical" not in result
    assert markers.ASR not in str(result) and str(folder.parent) not in str(result)


@pytest.mark.parametrize(
    "fault",
    [
        "legacy",
        "clock",
        "flow",
        "side",
        "cache",
        "sha",
        "meta_pin",
        "cases",
        "order",
        "pcm",
        "missing",
        "repeated",
        "hints",
        "runner",
        "origin",
        "capture",
        "packages",
        "beam",
        "kind",
    ],
)
def test_reject_changed_pins_or_resigned_inconsistencies(signed, monkeypatch, fault):
    i = signed.index("--h90")
    cap, reads = map(Path, signed[i + 1 : i + 3])
    meta = reads.with_suffix(".meta.json")
    f = Path(signed[signed.index("--flow") + 1])
    if fault in ("legacy", "clock"):
        run = exp.read_json(f / "run.json")
        p = run["protocol"]
        if fault == "legacy":
            p["clock"] = "accelerated"
        else:
            p["h90"]["source_clock"]["late_us"]["max"] += 1
        run["protocol_sha256"] = fingerprint(p)
        fake.write(f / "run.json", run)
        monkeypatch.setattr(inputs, "FLOW", exp.digest(f / "run.json"))
    elif fault in ("flow", "side", "cache", "cases"):
        path = {
            "flow": f / "run.json",
            "side": Path(str(cap) + ".cache.json"),
            "cache": Path(signed[signed.index("--cache") + 1]),
            "cases": f / "cases.jsonl",
        }[fault]
        path.write_bytes(path.read_bytes() + b" ")
    elif fault in ("sha", "meta_pin"):
        signed[i + (3 if fault == "sha" else 4)] = "0" * 64
    elif fault in ("order", "pcm", "missing", "repeated", "kind"):
        rows = list(old.lines(reads))
        if fault == "order":
            rows.reverse()
        elif fault == "missing":
            rows.pop()
        elif fault == "repeated":
            rows[-1] = rows[0]
        elif fault == "kind":
            rows[0]["kind"] = 1
        else:
            rows[0]["pcm_f32le_sha256"] = "0" * 64
        fake.write(reads, *rows)
        signed[i + 3] = exp.digest(reads)
    else:
        m = exp.read_json(meta)
        if fault in ("hints", "beam"):
            m["options"][fault] = 0 if fault == "hints" else 5.0
        elif fault == "origin":
            m["git"] = frozen.ORIGIN
        elif fault == "packages":
            m["packages"]["numpy"] = "2.0"
        else:
            m[fault] = "0" * 64
        fake.write(meta, m)
        signed[i + 4] = exp.digest(meta)
    fails(signed)


def test_changed_receipts_publish_only_error(signed, monkeypatch):
    wire(monkeypatch, lambda reports: reports.pop())
    fails(signed)


def test_replay_post_without_a_receipt_keeps_evidence_and_loses_credit(
    signed, monkeypatch
):
    def replay(reports):
        wave = reports[0]
        if (wave["policy"], wave["treatment"]) == ("current", "repeat"):
            first, duplicate = wave["deliveries"]
            duplicate["posts"] = first["posts"]
            wave["totals"]["posts"] += 1

    wire(monkeypatch, replay)
    assert lab.main(signed) == 0
    report = exp.read_json(Path(signed[0]) / "run.json")
    overall = report["profiles"]["silent"]["overall"]
    counts = overall["arms"]["repeat"]["methods"]["current"]["deliveries"]
    assert counts["replay_violation"] == counts["replay_posts"] == 1
    assert ["repeat", "current", "replay_violation"] in overall["alerts"]
    delta = overall["comparisons"]["single_to_repeat"]["current"]
    assert delta["first"]["requests"]["lost"] == 1


def test_changed_source_during_simulation_does_not_publish(signed, monkeypatch):
    path = Path(signed[signed.index("--guard") + 1]) / "manifest.jsonl"
    wire(monkeypatch, lambda _: path.write_text("{}"))
    fails(signed)
