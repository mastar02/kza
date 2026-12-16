"""Synthetic control of realignment, chronology and prior-run pins."""

import json
from types import SimpleNamespace

import experiment as exp
import pytest
import rise_compare_clock as cli
import rise_compare_inputs as inputs
import test_experiment as fake
import test_rise_compare as main
from paired_brain_io import lines

pair, setup, sample = main.pair, main.setup, main.sample


def stamp(root, study, monkeypatch):
    acq = study["protocol"]["acquisition"]
    acq["current"] = dict(
        capture_sha256=exp.digest(root.history / "cur.jsonl"),
        tail_sha256=exp.digest(root.history / "cur.jsonl.tails.jsonl"),
    )
    study["protocol"]["acquisition_protocol_sha256"] = cli.fingerprint(acq)
    study["protocol_sha256"] = cli.fingerprint(study["protocol"])
    path = root.session / "run.json"
    fake.write(path, study)
    monkeypatch.setattr(cli, "SESSION", exp.digest(path))


@pytest.fixture
def archive(sample, tmp_path, monkeypatch):
    primary = main.cli.run(sample)
    args = SimpleNamespace(
        primary=sample.output,
        pairs=sample.pairs,
        history=tmp_path / "history",
        session=tmp_path / "session",
        output=tmp_path / "review",
        report_sha256=primary["report_sha256"],
    )
    args.history.mkdir()
    args.session.mkdir()
    events = list(lines(sample.base / "pairs.jsonl"))
    queries = list(lines(sample.base / "pairs.jsonl.tails.jsonl"))
    events[0]["clips"][0]["shadow_ms"] += 100
    queries[0]["clips"][0]["reads"][1].update(state="unknown", started_us=255001)
    fake.write(args.history / "cur.jsonl", *events)
    fake.write(args.history / "cur.jsonl.tails.jsonl", *queries)
    audit = inputs.audit
    tail = inputs.tail
    study = dict(
        schema="nexa-synthetic-session-tail-v1",
        scope="synthetic_pairs_only",
        state="complete",
        production_authorized_by_report=False,
        physical_actions_measured=False,
        asr_measured=False,
        service_latency_measured=False,
        continuous_playback_measured=False,
        source=dict(git=audit.TAIL_GIT, dirty=False),
        protocol=dict(
            preregistration=audit.session_tail.PREREGISTRATION,
            native_only=audit.METHODS,
            mock_profiles=audit.PROFILES,
            concurrency=audit.proof.CONCURRENCY,
            serial_per_wave=True,
            follow_up_links=False,
            stt_reads_per_delivery=1,
            pcm_transport="zeros_of_verified_crop_length",
            clock="maximum_native_crop_end_ceil_ms",
            invocation_bound_ms=2000,
            acquisition=dict(
                clock="paced",
                bank_run_sha256=tail.BANK,
                cache_sha256=tail.CACHE,
                prior_run_sha256=tail.PRIOR,
                prior_cases_sha256=tail.CASES,
                delay_ms=tail.score.DELAYS,
                primary_delay_ms=250,
                retain_us=tail.score.RETAIN_US,
                includes_followups=False,
                acquisition=tail.ACQUISITION,
                preregistration=tail.PREREGISTRATION,
            ),
        ),
    )
    stamp(args, study, monkeypatch)
    return args


def command(a):
    return list(
        map(
            str,
            (
                a.primary,
                a.history,
                a.session,
                a.output,
                "--report-sha256",
                a.report_sha256,
                "--pairs",
                a.pairs,
            ),
        )
    )


def test_250ms_shift_before_variant_included_despite_latency_change(archive, capsys):
    capsys.readouterr()
    assert cli.main(command(archive)) == 0
    message = json.loads(capsys.readouterr().out)
    assert message["report_sha256"] == exp.digest(archive.output / "run.json")
    result = exp.read_json(archive.output / "run.json")
    assert not result["rollout_eligible"] and not result["service_latency_measured"]
    whole = result["overall"]
    assert whole["triple_waves"] == 5 and whole["history_to_base"]["clips"] == 4
    assert result["by_kind"]["control_last"]["overall"] == whole
    assert result["by_kind"]["requests"]["overall"]["waves"] == 0
    assert whole["history_to_base"]["early"]["changed"] == 1
    assert whole["history_to_base"]["late"]["changed"] == 0
    assert whole["base_to_variant"]["early"]["changed"] == 0
    assert whole["triples"]["extended"]["early"] == {"historical_difference_only": 1}
    assert whole["triples"]["extended"]["late"] == {"stable": 1}
    assert whole["triples"]["unchanged"]["clips"] == 3
    assert (
        result["by_gap"]["4"]["history_to_base"]["early"]["start_shift_us"]["p50"]
        == -5000
    )
    assert "Nexa" not in (archive.output / "cases.jsonl").read_text()


@pytest.mark.parametrize(
    ("states", "expected"),
    [
        (("unknown", "unknown", "quiet"), "variant_only"),
        (("continued", "quiet", "continued"), "return_to_history"),
        (("unknown", "quiet", "continued"), "three_states"),
        (("quiet", "quiet", "quiet"), "stable"),
        (("quiet", "continued", "continued"), "historical_difference_only"),
    ],
)
def test_triples_preserve_unknown(states, expected):
    assert cli._trajectory(*states) == expected


@pytest.mark.parametrize("fault", ["count", "geometry", "evidence", "counters"])
def test_drift_excludes_whole_wave_never_changes_primary(archive, monkeypatch, fault):
    capture = archive.history / "cur.jsonl"
    tail = archive.history / "cur.jsonl.tails.jsonl"
    events = list(lines(capture))
    queries = list(lines(tail))
    e, q = events[0], queries[0]
    if fault == "count":
        e["clips"] = []
        q["clips"] = []
    elif fault == "geometry":
        e["clips"][0]["start"] -= main.F
        q["clips"][0]["start"] -= main.F
    elif fault == "evidence":
        e["clips"][0]["shadow"] = "hidden control"
    else:
        e["guard"] += 1
    fake.write(capture, *events)
    fake.write(tail, *queries)
    stamp(archive, exp.read_json(archive.session / "run.json"), monkeypatch)
    cli.run(archive)
    result = exp.read_json(archive.output / "run.json")["overall"]
    assert result["prior_exclusions"] == {fault: 1}
    assert result["history_to_base"]["clips"] == 3
    assert result["base_to_variant"]["clips"] == 4
    assert result["triples"]["extended"]["clips"] == 0
    assert "hidden control" not in (archive.output / "cases.jsonl").read_text()


@pytest.mark.parametrize(
    "fault",
    [
        "pin",
        "study",
        "cases",
        "report",
        "query",
        "archive",
        "trace",
        "source",
        "labels",
        "overlap",
    ],
)
def test_changed_input_never_publishes(archive, monkeypatch, capsys, fault):
    raw = archive.history / "cur.jsonl"
    file = archive.session / "run.json"
    if fault == "pin":
        archive.report_sha256 = "0" * 64
    elif fault == "study":
        run = exp.read_json(file)
        run["protocol"]["acquisition"]["primary_delay_ms"] = 500
        stamp(archive, run, monkeypatch)
    elif fault == "cases":
        (archive.primary / "cases.jsonl").write_text("sentinel")
    elif fault == "report":
        file.write_text("sentinel")
    elif fault == "query":
        (archive.history / "cur.jsonl.tails.jsonl").write_text("sentinel")
    elif fault == "archive":
        raw.write_text("sentinel")
    elif fault == "trace":
        events = list(lines(raw))
        events[0]["trace"][0][0] = 0.2
        fake.write(raw, *events)
        stamp(archive, exp.read_json(file), monkeypatch)
    elif fault == "labels":
        path = archive.history / "cur.jsonl.tails.jsonl"
        queries = list(lines(path))
        queries[0]["clips"][0]["reads"][1]["started_us"] = 249999
        fake.write(path, *queries)
        stamp(archive, exp.read_json(file), monkeypatch)
    elif fault == "source":
        snapshot = inputs.source()
        states = iter([snapshot, snapshot | dict(dirty=True)])
        monkeypatch.setattr(inputs, "source", lambda: next(states))
    else:
        archive.output = archive.history / "sentinel"
    capsys.readouterr()
    assert cli.main(command(archive)) == 2
    out, err = capsys.readouterr()
    assert not out and "sentinel" not in err and str(archive.primary) not in err
    assert not archive.output.exists()
