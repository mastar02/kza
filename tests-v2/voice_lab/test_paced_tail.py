"""Synthetic deadline checks on compact signed marker pairs, without audio services."""

import copy
from pathlib import Path

import experiment as exp
import flow_pairs
import paced_tail as lab
import paced_tail_score as score
import pytest
import test_experiment as fake
import test_flow_clock as clock
from paired_brain_io import lines

pair, setup = clock.pair, clock.setup


def readings(late="unknown", spacing=8_000_000):
    return [
        dict(delay_ms=d, started_us=start, elapsed_us=1000, state=state)
        for d, start, state in (
            (0, 10, "quiet"),
            (250, 250_001, "quiet"),
            (1000, 1_000_000, "unknown"),
            (None, 251_001 + spacing, late),
        )
    ]


def test_expiry_requires_eight_seconds_after_response_and_before_late_start():
    rows = [readings(), readings(spacing=7_999_999), readings("quiet")]
    rows[1][1]["state"] = "continued"
    out = score.moments(rows)
    assert out["n"] == 3
    assert out["reads"]["250"]["started_us"]["p50"] == 250_001
    assert out["reads"]["late"]["states"] == dict(quiet=1, unknown=2, continued=0)
    main = out["to_late"]["250"]
    assert main["compatible_expiry"] == main["compatible_at_precision_limit"] == 1
    assert main["transitions"]["continued"]["unknown"] == 1
    assert out["to_late"]["0"]["compatible_expiry"] == 2
    assert out["to_late"]["1000"]["compatible_expiry"] == 0


def test_concurrent_delays_do_not_impose_finish_order_or_turn_unknown_into_quiet():
    r = readings(spacing=-230_000)
    r[1]["elapsed_us"] = 2_650_000
    r[2]["state"] = "continued"
    out = score.moments([r])
    assert out["reads"]["250"]["over_budget"] == 1
    assert out["to_late"]["1000"]["compatible_expiry"] == 0
    assert out["to_late"]["250"]["late_before_early_finish"] == 1
    assert score.moments([])["reads"]["late"]["elapsed_us"]["max"] is None


def test_every_planned_early_continued_to_quiet_blocks_reference():
    for i in range(3):
        r = readings("quiet")
        r[i]["state"] = "continued"
        assert score.moments([r])["continued_to_quiet"] == 1


def tail(e):
    return dict(
        id=e["id"],
        sha256=e["sha256"],
        clips=[
            {k: c[k] for k in ("start", "end", "kind")}
            | {"reads": readings(c["command_tail"])}
            for c in e["clips"]
        ],
    )


@pytest.mark.parametrize(
    "change",
    [
        lambda r: r.update(delay_ms=250.0),
        lambda r: r.update(delay_ms=True),
        lambda r: r.update(started_us=249_999),
        lambda r: r.update(started_us=250_001.0),
        lambda r: r.update(elapsed_us=False),
        lambda r: r.update(elapsed_us=-1),
        lambda r: r.update(elapsed_us=2**64),
        lambda r: r.update(state=""),
        lambda r: r.update(state="silence"),
        lambda r: r.update(private="text"),
    ],
)
def test_strict_query_fields(change):
    event = dict(
        id="s",
        sha256="0" * 64,
        clips=[dict(start=0, end=1280, kind=1, command_tail="quiet")],
    )
    row = tail(event)
    change(row["clips"][0]["reads"][1])
    with pytest.raises(exp.Invalid):
        lab.observations(row, event)


@pytest.fixture
def signed(monkeypatch, setup, tmp_path):
    original = setup(fault=clock.paced)
    assert flow_pairs.main(original) == 0
    prior = Path(original[1])

    def value(k):
        return Path(original[original.index("--" + k) + 1])

    monkeypatch.setattr(lab, "ORIGIN", fake.HEAD)
    for name, path in [
        ("PRIOR", prior / "run.json"),
        ("CASES", prior / "cases.jsonl"),
        ("BANK", value("bank") / "run.json"),
        ("CACHE", value("cache")),
    ]:
        monkeypatch.setattr(lab, name, exp.digest(path))
    args = [tmp_path / "analysis", "--prior", prior]
    for key in ("tune", "guard", "bank", "cache"):
        args += ["--" + key, value(key)]
    for k in lab.METHODS:
        cap = value(k)
        side = Path(str(cap) + ".cache.json")
        path = Path(str(cap) + ".tails.jsonl")
        fake.write(path, *map(tail, lines(cap)))
        args += [
            "--" + k,
            cap,
            exp.digest(cap),
            exp.digest(side),
            path,
            exp.digest(path),
        ]
    return list(map(str, args))


def run(args):
    out = Path(args[0])
    assert lab.main(args) == 0
    assert [p.name for p in out.iterdir()] == ["run.json"]
    report = exp.read_json(out / "run.json")
    assert report["state"] == "complete" and not report["actions_measured"]
    assert report["protocol_sha256"] == lab.fingerprint(report["protocol"])
    assert "private synthetic" not in str(report) and str(out.parent) not in str(report)
    return report["result"]


def test_verified_subset_no_phantom_delay_or_double_counted_mix(signed):
    result = run(signed)
    assert result["capture_equal"] and not result["blocked_by_reversal"]
    methods = result["overall"]["methods"]
    assert methods["h90"]["published"]["n"] == 5
    assert methods["h90"]["first"]["requests"]["coverage"]["mixed"] == 1
    assert methods["h90"]["second"]["controls"]["coverage"]["mixed"] == 1
    assert methods["subordinate"]["second"]["controls"]["whole"]["n"] == 1
    group = result["by_gap"]["24"]["methods"]["current"]
    assert (
        group["no_publication"] == group["first"]["requests"]["coverage"]["absent"] == 1
    )
    assert group["published"]["reads"]["250"]["started_us"]["n"] == 0
    assert lab.main(signed) == 2


def refresh(args, method, update):
    i = args.index("--" + method)
    cap = Path(args[i + 1])
    side = Path(str(cap) + ".cache.json")
    path = Path(args[i + 4])
    events, meta = list(lines(cap)), exp.read_json(side)
    update(events, meta)
    fake.write(cap, *events)
    fake.write(side, meta | {"capture_sha256": exp.digest(cap)})
    fake.write(path, *map(tail, events))
    args[i + 2], args[i + 3], args[i + 5] = map(exp.digest, (cap, side, path))


def test_prior_label_drift_preserves_within_wave_result_without_causal_claim(signed):
    def drift(events, _):
        events[0]["clips"][0]["command_tail"] = "unknown"
        events[1]["clips"][0]["shadow_ms"] += 12
        events[3]["clips"][0]["start"] += 1280

    refresh(signed, "current", drift)
    result = run(signed)
    assert not result["capture_equal"]
    row = result["overall"]["methods"]["current"]
    assert row["first"]["requests"]["whole"]["to_late"]["250"]["compatible_expiry"] == 1
    prior = row["first"]["requests"]["prior"]
    assert prior["changed_labels"] == 1 and prior["changed_geometry"] == 1
    assert prior["paired_clips"] == 3


def test_late_contradiction_is_valid_blocking_evidence(signed):
    i = signed.index("--current")
    path = Path(signed[i + 4])
    rows = list(lines(path))
    rows[0]["clips"][0]["reads"][2]["state"] = "continued"
    fake.write(path, *rows)
    signed[i + 5] = exp.digest(path)
    result = run(signed)
    assert result["capture_equal"] and result["blocked_by_reversal"]


@pytest.mark.parametrize(
    "fault",
    [
        "missing",
        "wrong_slot",
        "wrong_kind",
        "extra",
        "order",
        "late",
        "duplicate",
        "sha",
        "clock",
        "capture_pin",
        "tail_pin",
        "prior",
    ],
)
def test_hard_fail_even_after_resigning_an_inconsistent_tail(signed, fault):
    i = signed.index("--subordinate")
    path = Path(signed[i + 4])
    rows = list(lines(path))
    clips = rows[1]["clips"]
    if fault == "missing":
        rows.pop()
    elif fault == "wrong_slot":
        clips.reverse()
    elif fault == "wrong_kind":
        clips[0]["kind"] = True
    elif fault == "extra":
        clips.append(copy.deepcopy(clips[0]))
    elif fault == "order":
        clips[0]["reads"].reverse()
    elif fault == "late":
        clips[0]["reads"][-1]["state"] = "continued"
    elif fault == "sha":
        rows[1]["sha256"] = "a" * 64
    elif fault == "clock":
        refresh(signed, "current", lambda _, m: m.pop("source_clock"))
    elif fault == "capture_pin":
        signed[i + 2] = "f" * 64
    elif fault == "prior":
        (Path(signed[2]) / "cases.jsonl").write_text("private synthetic")
    fake.write(path, *rows)
    if fault == "duplicate":
        path.write_text(path.read_text().replace('"kind":', '"kind":1,"kind":'))
    signed[i + 5] = "0" * 64 if fault == "tail_pin" else exp.digest(path)
    assert lab.main(signed) == 2
    failed = exp.read_json(Path(signed[0]) / "run.json")
    assert failed["state"] == "error" and "result" not in failed
    assert "private synthetic" not in str(failed)


def test_overlapping_nominal_order_cannot_conceal_observed_reversal():
    rows = readings()
    rows[0].update(started_us=800_000, state="quiet")
    rows[1]["state"] = "continued"
    # The nominally first read actually started after the continued response.
    assert score.moments([rows])["continued_to_quiet"] == 1


def test_duplicate_is_one_position_and_two_contacts_without_whole_credit(signed):
    def duplicate(events, _):
        event = events[0]
        event["clips"].append(copy.deepcopy(event["clips"][0]))
        event.update(selected=2, detected=2)

    refresh(signed, "current", duplicate)
    current = run(signed)["by_gap"]["4"]["methods"]["current"]
    position = current["first"]["requests"]
    assert position["coverage"]["duplicate"] == position["n"] == 1
    assert position["whole"]["n"] == 0
    assert position["other_contacts"]["n"] == current["published"]["n"] == 2
    assert position["prior"]["paired_clips"] == 0


def test_volatile_shadow_latency_does_not_trigger_label_or_geometry_drift(signed):
    refresh(signed, "current", lambda e, _: e[0]["clips"][0].update(shadow_ms=500))
    assert run(signed)["capture_equal"]


@pytest.mark.parametrize("kind", ["followups", "duration"])
def test_report_cannot_claim_followups_or_more_time_than_the_bank(signed, kind):
    if kind == "followups":
        refresh(signed, "h90", lambda _, side: side.update(follow_report={}))
    else:
        i = signed.index("--h90")
        path = Path(signed[i + 4])
        rows = list(lines(path))
        rows[0]["clips"][0]["reads"][-1]["started_us"] = 10**12
        fake.write(path, *rows)
        signed[i + 5] = exp.digest(path)
    assert lab.main(signed) == 2
    assert exp.read_json(Path(signed[0]) / "run.json")["state"] == "error"
