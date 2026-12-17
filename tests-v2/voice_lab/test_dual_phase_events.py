"""SF-W2-E. Fabricated score traces on the complete MA1 recipe, without audio."""

from copy import deepcopy

import pytest

import dual_phase_events as phase
import ma1_reserve as ma
from experiment import Invalid
from hybrid_run import encode, sha
from rebind_reads import THRESHOLD

F = 1280
SECONDARY = 0.550000011920929


@pytest.fixture(scope="module")
def cases():
    rows = {}
    for case in ma.grid():
        key = case["id"]
        start = case["onset"]
        end = start + 17 * F + 20
        rows[key] = dict(
            **case,
            source_start=start,
            source_end=end,
            end=end,
            samples=ma.ks._samples(end, case["profile"] in ("far", "brisk")),
            clipped=0,
            sha256=sha(key.encode()),
            source_sha256=sha(
                encode([case[k] for k in ("voice", "item", "rate", "pause_ms")])
            ),
        )
    ma.validate_grid(rows)
    return rows


def idle(case):
    n = case["samples"] // F
    return dict(
        id=case["id"],
        sha256=case["sha256"],
        frames=n,
        threshold=THRESHOLD,
        trace=[[0.0, 0.0, 1.0]] * n,
        peak=0.0,
        secondary=0.0,
        max_wake_ms=1.0,
        detected=0,
        selected=0,
        dropped=0,
        incomplete=0,
        no_speech=0,
        guard=0,
        clips=[],
    )


def cross(event, kind=5, *, tick=36):
    score = THRESHOLD if kind == 1 else SECONDARY
    index = int(kind == 5)
    point = event["trace"][tick].copy()
    point[index] = score
    event["trace"][tick] = point
    event[("peak", "secondary")[index]] = score
    return score


def publish(event, kind=5, *, first=16, last=64, tick=36):
    event["detected"] += 1
    event["selected"] += 1
    clip = dict(
        start=first * F,
        end=last * F,
        kind=kind,
        solo=True,
        rms=0.125,
        score=cross(event, kind, tick=tick),
        leading_speech_cut=False,
        command_tail="quiet",
        shadow_ms=0 if kind == 1 else 29,
        shadow="" if kind == 1 else "synthetic-sentinel",
    )
    event["clips"].append(clip)
    return clip


@pytest.fixture(scope="module")
def stream(cases):
    rows = [idle(case) for case in cases.values()]
    publish(rows[0])
    lines = [encode(dict(r, phase_arm="single")) for r in rows]
    return rows, lines


def test_native_order_verified_before_removing_arm_and_restoring_manifest(
    cases, stream
):
    rows, lines = stream
    assert phase.validate(cases, b"".join(lines), "single") == rows
    reverse = b"".join(encode(dict(r, phase_arm="dual")) for r in reversed(rows))
    assert phase.validate(cases, reverse, "dual", reverse=True) == rows
    with pytest.raises(Invalid):
        phase.validate(cases, reverse, "dual")
    with pytest.raises(Invalid):
        phase.validate(cases, b"".join(lines), "single", reverse=1)


@pytest.mark.parametrize(
    "mutation",
    [
        "absent",
        "extra",
        "duplicate",
        "swapped",
        "no_newline",
        "crlf",
        "bad_utf8",
        "duplicate_key",
        "nonfinite",
        "overflow",
        "mix",
        "missing_tag",
    ],
)
def test_stream_is_a_closed_ordered_inventory(cases, stream, mutation):
    rows, template = stream
    lines = template.copy()
    if mutation == "absent":
        lines.pop()
    elif mutation == "extra":
        lines.append(lines[-1])
    elif mutation == "duplicate":
        lines[-1] = lines[0]
    elif mutation == "swapped":
        lines[-1], lines[-2] = lines[-2], lines[-1]
    elif mutation == "no_newline":
        lines[-1] = lines[-1].rstrip()
    elif mutation == "crlf":
        lines[-1] = lines[-1].rstrip() + b"\r\n"
    elif mutation == "bad_utf8":
        lines[0] = lines[0].replace(b"synthetic-sentinel", b"\xff")
    elif mutation == "duplicate_key":
        lines[0] = b'{"phase_arm":"single",' + lines[0][1:]
    elif mutation in ("nonfinite", "overflow"):
        token = b"NaN" if mutation == "nonfinite" else b"1e999"
        lines[0] = lines[0].replace(b'"rms":0.125', b'"rms":' + token)
    elif mutation == "mix":
        lines[-1] = encode(dict(rows[-1], phase_arm="dual"))
    else:
        lines[-1] = encode(rows[-1])
    with pytest.raises(Invalid) as error:
        phase.validate(cases, b"".join(lines), "single")
    assert "synthetic-sentinel" not in str(error.value)


@pytest.mark.parametrize(
    "field,bad",
    [
        ("phase_arm", True),
        ("id", "other"),
        ("sha256", "b" * 64),
        ("threshold", 0.4),
        ("settle_ms", 0),
        ("detected", True),
        ("no_speech", 1),
        ("frames", 21),
        ("secondary", 0.9),
        ("max_wake_ms", 0.5),
        ("clip.start", 16 * F + 1),
        ("clip.end", 26 * F),
        ("clip.kind", 1),
        ("clip.command_tail", "sentinel"),
        ("clip.leading_speech_cut", 0),
        ("clip.shadow_ms", False),
        ("clip.shadow", "bad\ud800text"),
        ("clip.score", 0.75),
        ("clip.unrecognized", 0),
        ("trace.time", -1.0),
    ],
)
def test_native_guards_survive_phase_adapter(cases, stream, field, bad):
    rows, lines = stream
    first = dict(deepcopy(rows[0]), phase_arm="single")
    if field == "trace.time":
        first["trace"][0] = [0.0, 0.0, bad]
    elif field.startswith("clip."):
        first["clips"][0][field[5:]] = bad
    else:
        first[field] = bad
    with pytest.raises(Invalid) as error:
        phase.validate(cases, b"".join([encode(first), *lines[1:]]), "single")
    assert "sentinel" not in str(error.value)


@pytest.mark.parametrize(
    "field,value", [("shadow", "synthetic-sentinel"), ("shadow_ms", 1)]
)
def test_primary_cannot_invent_shadow_work(cases, stream, field, value):
    first = idle(next(iter(cases.values())))
    clip = publish(first, 1)
    first["phase_arm"] = "single"
    rest = b"".join(stream[1][1:])
    assert phase.validate(cases, encode(first) + rest, "single")[0]["clips"] == [clip]
    clip[field] = value
    with pytest.raises(Invalid):
        phase.validate(cases, encode(first) + rest, "single")


def _pair(cases):
    return {name: [idle(c) for c in cases.values()] for name in ("single", "dual")}


def test_paired_first_coverage_and_control_exposure_ignore_only_timers(cases):
    run = _pair(cases)
    a, b = run["single"], run["dual"]
    # Pair zero, four distinct profiles on the same synthetic voice.
    publish(b[0])
    publish(a[1])
    cross(b[1])
    b[1].update(detected=1, selected=1, dropped=1)
    publish(a[2])
    publish(b[2])["leading_speech_cut"] = True
    cross(b[2], tick=33)  # Same peak, earlier evidence only on the dual arm.
    cross(b[3])  # Acoustic evidence without a runtime detection.
    # Other requests. Two partial windows do not repair one another.
    publish(a[4], 1, tick=35)
    publish(b[4], 1, tick=35, last=49)
    publish(b[4], 5, first=52, last=90, tick=65)
    # Pair-zero control added; another control already had a different interval.
    publish(b[80])
    publish(a[84])
    publish(b[84], first=17)
    reverse = deepcopy(run)
    for rows in reverse.values():
        rows[84]["clips"][0]["shadow_ms"] = 45
        rows[84]["trace"][1] = [0.0, 0.0, 90.0]
        rows[84]["max_wake_ms"] = 90.0
    passes = dict(forward=run, reverse=reverse)
    before = sha(encode(passes))
    report = phase.summarize(cases, passes)
    assert sha(encode(passes)) == before
    assert report["synthetic_only"] and report["primary_pass"] == "forward"
    assert report["physical_actions_measured"] is False
    assert report["production_authorized_by_report"] is False
    assert report["independent_validation"] is False
    for arm in ("single", "dual"):
        assert report["between_orders"][arm]["changed"] == 0
    forward, back = (report["passes"][k] for k in ("forward", "reverse"))
    assert forward["groups"] == back["groups"]
    groups = forward["groups"]
    for label in ("requests", "controls"):
        assert [groups[g][label]["n"] for g in ("all", "off_literal", "other")] == [
            320,
            16,
            304,
        ]
    literal = groups["off_literal"]["requests"]
    assert literal["paired"]["published"] == dict(gained=1, lost=1, both=1, neither=13)
    assert literal["paired"]["first_complete_quiet"] == dict(
        gained=1, lost=2, both=0, neither=13
    )
    assert (
        literal["single"]["waves"]["first_full"]
        == literal["dual"]["waves"]["first_full"]
        == 2
    )
    assert literal["first_secondary_crossing"] == dict(
        earlier=1, same=1, later=0, max_shift_frames=3
    )
    assert literal["dual"]["waves"]["secondary_crossing"] == 4
    assert literal["dual"]["waves"]["detected"] == 3
    assert literal["dual"]["counters"]["dropped"] == 1
    other = groups["other"]["requests"]["dual"]
    assert (
        other["waves"]["primary_crossing"] == other["waves"]["secondary_crossing"] == 1
    )
    assert other["waves"]["crossing"] == other["waves"]["multiple"] == 1
    assert other["waves"]["first_early"] == 1 and other["waves"]["complete"] == 0
    assert groups["off_literal"]["controls"]["paired"]["published"]["gained"] == 1
    assert groups["other"]["controls"]["paired"]["published"]["gained"] == 0
    assert groups["other"]["controls"]["new_intervals"] == 1
    assert {
        "lost_request_first_full",
        "lost_request_published",
        "new_control_interval",
        "new_control_secondary_delivery",
        "new_control_published",
        "new_multiple_publication",
    } <= set(report["blockers"])
    assert report["blockers"] == forward["blockers"] == back["blockers"]
    assert forward["costs"]["dual"]["wake_frame_ms"]["n"] == sum(r["frames"] for r in b)
    assert forward["costs"]["dual"]["wake_frame_ms"]["p99"] == 1.0
    assert back["costs"]["dual"]["wake_frame_ms"]["maximum"] == 90.0
    assert back["costs"]["dual"]["wake_frames_over_80_ms"] == 1
    assert back["costs"]["dual"]["verifier_ms"]["maximum"] == 45
    payload = encode(report)
    assert b"synthetic-sentinel" not in payload and b"blind-" not in payload
    assert len(payload) < 128 * 1024


def test_reverse_only_regression_retained_including_scores_below_the_peak(cases):
    run = _pair(cases)
    for rows in run.values():
        publish(rows[0])
        rows[0]["trace"][2] = [0.0, 0.25, 1.0]
        rows[0]["trace"][3] = [0.25, 0.0, 1.0]
        rows[0]["peak"] = 0.25
    back = deepcopy(run)
    back["single"][0]["guard"] = 1
    changed = back["dual"][0]
    changed["clips"][0].update(shadow="other", command_tail="continued")
    changed["trace"][2] = [0.125, 0.125, 1.0]
    report = phase.summarize(cases, dict(forward=run, reverse=back))
    assert report["passes"]["forward"]["blockers"] == []
    assert report["blockers"] == sorted(
        [
            "primary_changed",
            "secondary_decreased",
            "order_changed_single",
            "order_changed_dual",
            "lost_request_first_complete_quiet",
        ]
    )
    drift = report["between_orders"]
    assert drift["single"]["counters_changed"]["guard"] == 1
    assert drift["dual"]["secondary_frames_lower"] == 1
    assert drift["dual"]["primary_frames_changed"] == 1
    assert drift["dual"]["intervals_changed"] == 0
    assert drift["dual"]["clip_fields_changed"]["command_tail"] == 1
    assert drift["dual"]["clip_fields_changed"]["shadow"] == 1


@pytest.mark.parametrize(
    "fault", ["manifest", "order", "arm", "extra", "missing", "tag", "permutation"]
)
def test_summary_rechecks_inventory(cases, stream, fault):
    rows = stream[0]
    passes = {
        k: dict(single=rows.copy(), dual=rows.copy()) for k in ("forward", "reverse")
    }
    if fault == "manifest":
        cases = dict(cases)
        first = next(iter(cases))
        cases[first] = dict(cases[first], request=False)
    elif fault == "order":
        del passes["forward"]
    elif fault == "arm":
        del passes["forward"]["dual"]
    elif fault == "extra":
        passes["forward"]["probe"] = rows
    elif fault == "missing":
        passes["forward"]["single"].pop()
    elif fault == "tag":
        passes["forward"]["single"][0] = dict(rows[0], phase_arm="single")
    else:
        passes["forward"]["single"].reverse()
    with pytest.raises(Invalid):
        phase.summarize(cases, passes)
