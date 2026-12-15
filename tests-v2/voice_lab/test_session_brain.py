"""End-to-end publication checks with signed synthetic tones, not a live service."""

import os
from itertools import groupby
from pathlib import Path
from types import SimpleNamespace

import experiment as exp
import paired_brain as original
import pytest
import session_brain as lab
import session_inputs as inputs
import session_receipts as proof
import test_experiment as fake
import test_paired_brain as old
from ablate_transcript import fingerprint

pair, setup, signed = old.pair, old.setup, old.signed


def batch(rows, policy, treatment, sha, suggestion, peak):
    clock = proof.BASE
    house = proof.HOUSE
    deliveries = []
    for row in rows:
        end = proof.BASE + (row["end"] + 15) // 16
        start = proof.BASE + row["start"] // 16
        wake = min(end, start + 2000)
        clock = max(clock, end)
        meta = dict(
            utterance_id=f'{row["id"]}-{row["clip"]}',
            now_ms=clock,
            start_ms=start,
            wake_ms=wake,
            replay=False,
            turn=True,
            skip=None,
            request_ids=[f'test-{row["clip"]}'],
            wire_sha256=proof.wire_sha256(row, start, wake),
            before=house,
            after=house | {"light": "on"},
            tts_events=2,
            speech_parts=1,
            playback_frames=2,
            cancel_calls=0,
            tail_queries=1,
        )
        first = old.marker(
            id=row["id"],
            clip=row["clip"],
            command_tail=row["command_tail"],
            suggestion=suggestion,
            input_sha256=sha,
            max_in_flight=peak,
            session=meta,
        )
        deliveries.append(first)
        house = meta["after"]
        if treatment == "repeat":
            second = first | dict(
                admitted=False,
                reason=None,
                tail_checked=False,
                path=None,
                posts=[],
                confirmed=False,
                receipts=[],
                reads_used=0,
                reads_requested=0,
                reply="",
                playback="silent",
                session=meta
                | dict(
                    replay=True,
                    turn=False,
                    skip="duplicate_captures",
                    request_ids=[],
                    tts_events=0,
                    speech_parts=0,
                    playback_frames=0,
                    tail_queries=0,
                    before=house,
                ),
            )
            deliveries.append(second)
    counts = dict.fromkeys(proof.SKIPS, 0)
    counts["duplicate_captures"] = len(deliveries) - len(rows)
    return dict(
        id=rows[0]["id"],
        policy=policy,
        treatment=treatment,
        base_ms=proof.BASE,
        deliveries=deliveries,
        skips=counts,
        final=house,
        totals=dict(posts=len(rows), receipts=len(rows), llm_calls=0),
    )


def fixture(monkeypatch, signed, tmp_path, damage=None):
    isolated = old.wire(monkeypatch)
    assert original.main(signed) == 0
    root = Path(signed[0])
    bank = Path(signed[signed.index("--bank") + 1])
    monkeypatch.setattr(inputs, "PAIRED", exp.digest(root / "run.json"))
    monkeypatch.setattr(inputs, "CASES", exp.digest(root / "cases.jsonl"))
    monkeypatch.setattr(inputs, "BANK", exp.digest(bank / "run.json"))
    monkeypatch.setattr(inputs, "HISTORICAL", fake.HEAD)
    out = tmp_path / "sessions"
    args = [
        str(out),
        "--paired",
        str(root),
        inputs.PAIRED,
        "--bank",
        str(bank),
        inputs.BANK,
    ]
    isolated.clear()
    baseline = exp.invoke
    calls = []

    def invoke(cmd, env):
        if cmd[-1] != lab.RUST:
            return baseline(cmd, env)
        assert "--offline" in cmd and "--locked" in cmd and "--exact" in cmd
        assert "NEXA_LAB_UNUSED" not in env and env["NEXA_LAB_CONCURRENCY"] == "4"
        assert env["CARGO_TARGET_DIR"] == str(exp.ROOT / "target")
        p = Path(env["NEXA_LAB_DECISIONS"])
        assert p.read_bytes() == (root / p.name).read_bytes()
        method, treatment = env["NEXA_LAB_POLICY"], env["NEXA_LAB_TREATMENT"]
        suggestion = env.get("NEXA_LAB_SUGGESTION")
        calls.append((method, treatment, suggestion))
        groups = [list(g) for _, g in groupby(old.lines(p), lambda r: r["id"])]
        reports = [
            batch(
                g,
                method,
                treatment,
                list(bytes.fromhex(exp.digest(p))),
                suggestion,
                min(4, len(groups)),
            )
            for g in groups
        ]
        if damage:
            damage(reports)
        fake.write(Path(env["NEXA_LAB_RECEIPTS"]), *reports)
        return 0

    monkeypatch.setattr(exp, "invoke", invoke)
    return args, out, isolated, calls


def test_pinned_source_and_exact_27_runs_with_signed_marker_pair(
    signed, tmp_path, monkeypatch
):
    args, out, isolated, calls = fixture(monkeypatch, signed, tmp_path)
    assert lab.main(args) == 0
    report = exp.read_json(out / "run.json")
    assert (
        report["state"] == "complete" and not report["production_authorized_by_report"]
    )
    assert len(report["steps"]) == 27
    assert (
        len(set(isolated)) == len(isolated) == 9 and len(set(calls)) == len(calls) == 18
    )
    assert fingerprint(report["protocol"]) == report["protocol_sha256"]
    assert report["protocol"]["historical"]["run_sha256"] == inputs.PAIRED
    assert len(report["artifacts"]) == 31
    assert all(
        exp.digest(out / name) == sha for name, sha in report["artifacts"].items()
    )
    assert all(p.stat().st_mode & 0o777 == 0o600 for p in out.iterdir())
    assert len(old.lines(out / "cases.jsonl")) == 60
    for profile in report["profiles"].values():
        overall = profile["overall"]
        assert len(overall["comparisons"]) == 3
        assert all(t["wavs"] == 5 for t in overall["arms"].values())
        views = overall["arms"]["repeat"]["methods"]
        assert views["current"]["deliveries"]["populated_wavs"] == 4
        assert views["subordinate"]["deliveries"]["multiple_publications"] == 1
        assert views["subordinate"]["deliveries"]["duplicate_skip"] == 6
        assert views["subordinate"]["deliveries"]["same_post_different_id"] == 1
        assert views["subordinate"]["deliveries"]["replay_violation"] == 0
        assert (
            profile["by_gap"]["24"]["arms"]["single"]["methods"]["current"]["clips"][
                "n"
            ]
            == 0
        )
    assert lab.main(args) == 2


@pytest.mark.parametrize(
    "fault",
    [
        "pair_pin",
        "bank_pin",
        "wave",
        "hints",
        "partial",
        "duplicate",
        "different_pcm",
        "different_method",
        "history",
    ],
)
def test_reject_mismatched_archive_before_cargo(signed, tmp_path, monkeypatch, fault):
    args, out, isolated, calls = fixture(monkeypatch, signed, tmp_path)
    root, bank = Path(args[2]), Path(args[5])
    if fault == "pair_pin":
        args[3] = "a" * 64
    elif fault == "bank_pin":
        args[6] = "b" * 64
    elif fault == "wave":
        next(bank.glob("*.wav")).write_bytes(b"changed")
    else:
        run = exp.read_json(root / "run.json")
        if fault == "hints":
            run["protocol"]["options"]["hints"] = True
            run["protocol_sha256"] = fingerprint(run["protocol"])
        elif fault == "history":
            run["profiles"]["silent"]["overall"]["wavs"] = 0
        else:
            name = "current.decisions.jsonl"
            rows = old.lines(root / name)
            if fault == "partial":
                rows.pop()
            elif fault == "duplicate":
                rows.append(rows[-1])
            elif fault == "different_pcm":
                rows[0]["pcm_f32le_sha256"] = "1" * 64
            else:
                rows[0]["paired_source"]["method"] = "h90"
            fake.write(root / name, *rows)
            run["artifacts"][name] = exp.digest(root / name)
        fake.write(root / "run.json", run)
        args[3] = exp.digest(root / "run.json")
        monkeypatch.setattr(inputs, "PAIRED", args[3])
    assert lab.main(args) == 2 and not isolated and not calls
    assert [p.name for p in out.iterdir()] == ["run.json"]
    report = exp.read_json(out / "run.json")
    assert (
        report["state"] == "error"
        and "artifacts" not in report
        and "profiles" not in report
    )


def test_bad_receipt_discards_all_previously_completed_stages(
    signed, tmp_path, monkeypatch
):
    def fault(rows):
        if rows[0]["treatment"] == "repeat":
            rows[0]["deliveries"].pop()

    args, out, isolated, calls = fixture(monkeypatch, signed, tmp_path, fault)
    assert lab.main(args) == 2 and len(isolated) == 3 and len(calls) == 4
    assert [p.name for p in out.iterdir()] == ["run.json"]


def test_error_only_does_not_publish_exception_data(monkeypatch, tmp_path, capsys):
    def fail(args, work):
        (work / "partial").write_text("example transcript")
        raise RuntimeError("example transcript")

    monkeypatch.setattr(lab, "execute", fail)
    out = tmp_path / "out"
    args = [
        str(out),
        "--bank",
        str(tmp_path / "b"),
        inputs.BANK,
        "--paired",
        str(tmp_path / "p"),
        inputs.PAIRED,
    ]
    assert lab.main(args) == 2
    assert [p.name for p in out.iterdir()] == ["run.json"]
    streams = capsys.readouterr()
    assert (
        "example transcript"
        not in (out / "run.json").read_text() + streams.out + streams.err
    )


@pytest.fixture
def long_clips(monkeypatch):
    # The short marker clips often finish before another fixture opens its
    # database. Exercise the unchanged overlap check on longer inputs.
    import test_flow_pairs_analysis as sample

    native = sample.native

    def longer(case, label, name):
        event = native(case, label, name)
        for item in event["clips"]:
            if not item["shadow"]:
                item["start"] = 2 * sample.F
        return event

    monkeypatch.setattr(sample, "native", longer)


@pytest.mark.skipif(
    os.environ.get("KZA_SESSION_GRID_TEST") != "1",
    reason="requires explicit opt-in to 27 CPU-only Cargo runs with local fixtures",
)
def test_short_matrix_through_all_real_cargo_stages(
    long_clips, signed, tmp_path, monkeypatch
):
    # Historical evidence here is a synthetic marker archive. All three NEW
    # treatments, including the isolated reference, use the actual Rust harness.
    invoke = exp.invoke
    args, out, _, _ = fixture(monkeypatch, signed, tmp_path)
    monkeypatch.setattr(exp, "invoke", invoke)
    monkeypatch.setenv("CARGO_BUILD_JOBS", "1")
    parsed = SimpleNamespace(output=out, paired=args[2:4], bank=args[5:7])
    run = lab.execute(parsed, inputs.prepare(parsed))
    assert len(run["steps"]) == 27 and all(s["exit"] == 0 for s in run["steps"])
    for panel in run["profiles"].values():
        actual = panel["overall"]["arms"]
        for method in lab.METHODS:
            single = actual["single"]["methods"][method]
            repeat = actual["repeat"]["methods"][method]
            assert repeat["deliveries"]["duplicate_skip"] == single["clips"]["n"]
            assert repeat["deliveries"]["replay_violation"] == 0
            assert repeat["clips"]["posts"] == single["clips"]["posts"]
