"""Synthetic paired S16 markers. No devices, real speech, verifiers or Brain."""

import wave
from pathlib import Path

import causal_cover_cache as cache
import experiment as exp
import flow_follows as lab
import flow_follows_inputs as inputs
import flow_pairs_bank as bank
import pytest
import recognize
import test_experiment as fake
import test_flow_pairs_analysis as original

pair = original.pair
setup = original.setup
F = bank.FRAME


def item(count, start, data, parent=0):
    samples = len(data) // 4
    return dict(
        ordinal=count,
        normal_before=count,
        parent=parent,
        after_snapshot=False,
        leading_speech_cut=False,
        samples=samples,
        duration_ms=samples // 16,
        pcm_sha256=bank.digest(data),
        matches=1,
        start=start,
        end=start + samples,
    )


def evidence(event, followups):
    return dict(
        id=event["id"],
        sha256=event["sha256"],
        normal=len(event["clips"]),
        late_normal=0,
        missing_parent=sum(f["parent"] is None for f in followups),
        ambiguous=0,
        unmatched=0,
        followups=followups,
    )


def one_method(setup, name="current", *, paced=False, change=None, fault=None):
    old = setup(fault=fault)
    i = old.index("--" + name)
    args = old[1 : old.index("--current")] + old[i : i + 4]
    root = Path(args[args.index("--bank") + 1])
    path = Path(args[-3])
    sidepath = Path(str(path) + ".cache.json")
    reports = []
    events = recognize.indexed(path)
    for key, label in recognize.indexed(root / "zones.jsonl").items():
        row = events[key]
        start = label["zones"][1]["onset"] // F * F
        with wave.open(str(root / (key + ".wav")), "rb") as wav:
            wav.setpos(start)
            pcm = b"".join(
                cache.PCM.pack(*(x / 32768 for x in samples))
                for samples in cache.S16.iter_unpack(wav.readframes(5 * F))
            )
        clips = row["clips"]
        parent = 0 if clips and clips[0]["kind"] == 1 else None
        f = item(len(clips), start, pcm, parent)
        reports.append(evidence(row, [f]))
    side = exp.read_json(sidepath)
    side["follow_report"] = dict(schema=inputs.SCHEMA, cases=reports)
    if paced:
        side["pipeline_wall_sum_ms"] = side["frames"] * 80 + 1
        side["source_clock"] = dict(
            period_us=80_000,
            cases=[dict(id=k, late_us=[2] * v["frames"]) for k, v in events.items()],
        )
    if change:
        change(side, reports, reports[0]["followups"][0])
    fake.write(sidepath, side)
    args[-1] = exp.digest(sidepath)
    return args


@pytest.mark.parametrize(
    "method, paced", [("current", False), ("h90", True), ("subordinate", False)]
)
def test_strict_single_method_and_no_replay_or_actions(setup, method, paced):
    args = one_method(setup, method, paced=paced)
    output = Path(args[0])
    assert lab.main(args) == 0
    run = exp.read_json(output / "run.json")
    assert run["state"] == "complete"
    assert (
        run["actions_measured"] is False
        and run["production_authorized_by_report"] is False
    )
    assert run["protocol"]["followups_are_commands"] is False
    assert run["protocol"]["method"] == method
    assert run["protocol"]["clock"] == ("paced" if paced else "accelerated")
    assert (run["protocol"]["source_clock"] is not None) is paced
    assert run["protocol_sha256"] == lab.fingerprint(run["protocol"])
    path = output / "cases.jsonl"
    assert exp.digest(path) == run["cases_sha256"]
    assert all("private synthetic" not in p.read_text() for p in output.iterdir())
    assert all(p.stat().st_mode & 0o777 == 0o600 for p in output.iterdir())
    overall = run["result"]["overall"]
    assert set(run["result"]["by_gap"]) == set(map(str, bank.GAPS))
    assert (
        overall["selection"]["published"]
        == {"current": 4, "h90": 5, "subordinate": 6}[method]
    )
    assert (
        overall["observed"]["followups"]
        == overall["observed"]["known_control_contacts"]
        == 5
    )
    assert overall["paired"]["excluded_wavs"] == 0
    assert overall["paired"]["without_followups"] == overall["baseline"]
    assert overall["paired"]["with_followups"]["second"]["exposed"] == 5
    if method == "current":
        assert overall["observed"]["missing_parent"] == 1
        assert overall["paired"]["delta"]["second"]["new_exposure"] == 5
    else:
        assert overall["paired"]["delta"]["second"]["new_duplicate"] == 1
    assert len(recognize.indexed(path)) == 5


@pytest.mark.parametrize(
    "change",
    [
        lambda side, rows, f: side.pop("follow_report"),
        lambda side, rows, f: side.update(mode="write"),
        lambda side, rows, f: side["policy"].update(probe_subordinate=True),
        lambda side, rows, f: side["source_clock"]["cases"][0]["late_us"].pop(),
        lambda side, rows, f: side.update(pipeline_wall_sum_ms=side["frames"] * 80),
        lambda side, rows, f: side["follow_report"].update(schema="different"),
        lambda side, rows, f: rows.reverse(),
        lambda side, rows, f: rows.pop(),
        lambda side, rows, f: rows[0].update(normal=True),
        lambda side, rows, f: rows[0].update(missing_parent=1),
        lambda side, rows, f: f.update(text="synthetic"),
        lambda side, rows, f: f.update(parent=True),
        lambda side, rows, f: f.update(parent=1),
        lambda side, rows, f: f.update(start=f["start"] + 1),
        lambda side, rows, f: f.update(duration_ms=True),
        lambda side, rows, f: f.update(samples=f["samples"] - 1),
        lambda side, rows, f: f.update(normal_before=0, ordinal=0),
        lambda side, rows, f: f.update(pcm_sha256="a" * 64),
        lambda side, rows, f: f.update(matches=True),
    ],
)
def test_no_partial_metrics_even_after_repinning(setup, change):
    args = one_method(setup, change=change, paced=True)
    assert lab.main(args) == 2
    output = Path(args[0])
    assert "result" not in exp.read_json(output / "run.json")
    assert not (output / "cases.jsonl").exists()


def test_changed_cache_trace_and_substitution(setup):
    def bad(events, sides, record):
        record["waves"][0]["scores"][0]["probe"] = original.bits(0.99)

    args = one_method(setup, "h90", fault=bad)
    assert lab.main(args) == 2
    assert exp.read_json(Path(args[0]) / "run.json")["error"] == "cache_trace"
    args[0] += "-substituted"
    args[-1] = "0" * 64
    assert lab.main(args) == 2
    assert exp.read_json(Path(args[0]) / "run.json")["error"] == "invalid_pin"


def test_mixing_two_methods_or_reusing_a_destination_is_refused(setup):
    args = one_method(setup)
    with pytest.raises(SystemExit) as stop:
        lab.main(args + ["--h90", *args[-3:]])
    assert stop.value.code == 2
    output = Path(args[0])
    assert not output.exists()
    assert lab.main(args) == 0
    pin = exp.digest(output / "run.json")
    assert lab.main(args) == 2
    assert exp.digest(output / "run.json") == pin


def synthetic():
    event = dict.fromkeys(lab.COUNTERS, 0)
    event.update(
        id="synthetic",
        sha256="a" * 64,
        frames=5,
        detected=2,
        selected=2,
        dropped=1,
        clips=[original.clip(12, 22, kind=1)],
    )
    label = dict(
        pair=1,
        kind="requests",
        gap_frames=4,
        separation_samples=11,
        zones=[
            z | dict(request=True, source=str(i)) for i, z in enumerate(original.ZONES)
        ],
    )
    follow = item(1, F, b"a" * (F * 4))
    return event, label, follow


def test_late_observations_keep_order_and_do_not_link_to_secondary_events():
    event, _, f = synthetic()
    pcm = b"x" * (F * 4) + b"a" * (F * 4) + b"b" * (F * 4 * 3)
    log = evidence(event, [f, f | dict(ordinal=2, after_snapshot=True)])
    inputs.verify_log(log, event, pcm)
    log["followups"][0]["after_snapshot"] = True
    log["followups"][1]["after_snapshot"] = False
    with pytest.raises(exp.Invalid):
        inputs.verify_log(log, event, pcm)
    log["followups"][1]["after_snapshot"] = True
    event["clips"][0]["kind"] = 5
    with pytest.raises(exp.Invalid):
        inputs.verify_log(log, event, pcm)


def test_a_whole_second_follow_is_only_an_acoustic_gain_not_a_resolved_selection():
    event, label, f = synthetic()
    log = evidence(event, [f | dict(start=33, end=55)])
    report = lab.summarize([lab.evaluate(event, log, label)])
    assert report["selection"]["selected_without_publication"] == 1
    assert report["selection"]["unresolved_with_observed_follow_wavs"] == 1
    paired = report["paired"]
    assert paired["without_followups"]["both_whole"] == 0
    assert paired["with_followups"]["both_whole"] == 1
    assert paired["delta"]["second"]["gained_with_parent"] == 1
    assert paired["delta"]["first"]["new_duplicate"] == 0
    log["followups"].append(f | dict(start=21, end=34))
    mixed = lab.summarize([lab.evaluate(event, log, label)])
    assert mixed["observed"]["shapes"]["mixed"] == 1
    assert mixed["paired"]["with_followups"]["both_whole"] == 0
    assert mixed["paired"]["delta"]["total"]["new_duplicate"] == 2
    assert mixed["paired"]["delta"]["first"]["lost"] == 1


def test_ambiguous_or_unmatched_spans_and_late_normals_never_claim_unique_coverage():
    event, label, f = synthetic()
    pcm = b"a" * (F * 4 * 2) + b"b" * (F * 4 * 3)
    for count in [0, 2]:
        log = evidence(event, [f | dict(matches=count, start=None, end=None)])
        log["unmatched" if not count else "ambiguous"] = 1
        if not count:
            log["followups"][0]["pcm_sha256"] = "a" * 64
        inputs.verify_log(log, event, pcm)
        result = lab.summarize([lab.evaluate(event, log, label)])
        assert result["paired"]["excluded_wavs"] == 1
        assert result["baseline"]["wavs"] == 1
        assert result["paired"]["without_followups"]["wavs"] == 0
        assert result["paired"]["with_followups"]["wavs"] == 0
        log["followups"][0]["start"] = 0
        with pytest.raises(exp.Invalid):
            inputs.verify_log(log, event, pcm)
    late = evidence(event, []) | dict(late_normal=1)
    assert not lab.evaluate(event, late, label)["comparable"]
