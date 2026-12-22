"""Only invented tracing records. No journal, sockets or audio."""

from importlib.util import module_from_spec, spec_from_file_location
from io import BytesIO
import json
from pathlib import Path
import subprocess
import sys
from uuid import UUID

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "deploy/nexa/ambient_counts.py"
SPEC = spec_from_file_location("ambient_counts", SCRIPT)
ac = module_from_spec(SPEC)
SPEC.loader.exec_module(ac)

CANARY = "synthetic-private-do-not-output"
WHEN = "2026-12-19T22:47:36.123456Z"
ROOMS = ("escritorio", "living", "cocina", "hall")
NOISE = (
    "invalid_capture",
    "invalid_scores",
    "empty",
    "no_speech",
    "low_logprob",
    "compression",
)
STATES = (
    "observed",
    "filtered_noise",
    "filtered_media_tv",
    "review_skipped",
    "private_paused",
    "memory_disabled",
    "paused",
    "before_resume",
    "control_changed",
    "cancelled",
    "expired_in_queue",
    "timed_out",
    "failed_closed",
    "dropped",
)


def event(i=1, status="published", room="hall", ms=4000, **extra):
    audio = status in ("published", "publication_failed")
    drop = status == "dropped"
    body = dict(
        message="Ambient segment" if audio else "Ambient observation",
        room_id=room,
        utterance_id=str(UUID(int=i, version=4)),
    )
    if drop:
        body["message"] = "Ambient room worker queue full; dropping utterance"
    else:
        if audio and status == "published":
            body["duration_ms"] = ms
            body["capped"] = ms >= 11440
        if not audio:
            body["queue_ms"] = 0
        body.update(latency_ms=53, status=status)
        if status in ("expired_in_queue", "timed_out"):
            body["code"] = "DeadlineExceeded"
        if status in ("failed_closed", "publication_failed"):
            body["code"] = "ResourceExhausted"
    return dict(
        timestamp=WHEN,
        target="nexa_audiod::runtime" if audio else "nexa_brain::pipeline::turns",
        level="WARN" if drop or "code" in body else "INFO",
        fields={**body, **extra},
    )


def wire(*events):
    return b"".join(
        (item if isinstance(item, bytes) else json.dumps(item).encode()) + b"\n"
        for item in events
    )


def scan(*events):
    return ac.collect(BytesIO(wire(*events)))


def invoke(data, *args):
    return subprocess.run(
        [sys.executable, "-IB", SCRIPT, *args],
        input=data,
        capture_output=True,
        check=False,
    )


def test_real_console_colors_spans_json_and_cli_output():
    uid = str(UUID(int=1, version=4))
    message = (
        f"\x1b[2m{WHEN}\x1b[0m  \x1b[32m INFO\x1b[0m "
        "\x1b[2mnexa_audiod::runtime\x1b[0m\x1b[2m:\x1b[0m Ambient segment "
        f"\x1b[3mroom_id\x1b[0m\x1b[2m=\x1b[0mhall utterance_id={uid} "
        'duration_ms=4000 latency_ms=0 capped=false status="published"'
    ).encode()
    one = (
        f"{WHEN}  INFO tokio-runtime-worker ThreadId( 8) "
        f"session{{case={CANARY}}}:child: nexa_brain::pipeline::turns: "
        f"Ambient observation room_id=hall utterance_id={uid} queue_ms=0 latency_ms=53 "
        'status="filtered_noise" noise_reason="empty"'
    ).encode()
    two = (
        f"WARN nexa_brain::pipeline::turns: Ambient room worker queue full; dropping utterance "
        f"room_id=hall utterance_id={UUID(int=2, version=4)}"
    ).encode()
    unrelated = event(8, "observed")
    unrelated["fields"] = dict(
        message="different record", details=f"Ambient metadata {CANARY}"
    )
    direct = event(2)
    direct["fields"].update(latency_ms="22", duration_ms="4000")
    direct["spans"] = [dict(name=CANARY)]
    proc = invoke(
        wire(b"something else " + CANARY.encode(), unrelated, one, two, message, direct)
    )
    assert proc.returncode == 0 and not proc.stderr
    assert all(
        s.encode() not in proc.stdout
        for s in (uid, WHEN, CANARY, "utterance_id", "room_id", "queue_ms")
    )
    result = json.loads(proc.stdout)
    assert result == scan(
        event(),
        event(1, "filtered_noise", noise_reason="empty"),
        event(2),
        event(2, "dropped"),
    )
    assert result["global"]["paired"] == 2
    assert result["global"]["paired_terminal"]["dropped"] == 1
    assert result["global"]["paired_noise_reason"]["empty"] == 1


def _assert_total(total, rooms):
    for key, value in total.items():
        parts = [r[key] for r in rooms]
        if type(value) is dict:
            _assert_total(value, parts)
        else:
            assert type(value) is int and value >= 0 and value == sum(parts)


def test_all_terminals_and_bounds_of_journal_are_distinct():
    events = []
    for i, status in enumerate(STATES):
        room = ROOMS[i % 4]
        events.extend((event(i, room=room), event(i, status, room)))
    events.extend(
        (
            event(101),
            event(102, "filtered_noise"),
            event(103, "dropped"),
            event(104, "publication_failed"),
        )
    )
    out = scan(*events)
    assert out == scan(*reversed(events))
    counts = out["global"]
    assert set(out) == {"global", "rooms"}
    assert set(out["rooms"]) == set(ROOMS)
    _assert_total(counts, out["rooms"].values())
    assert counts["identities"] == 18 and counts["ambiguous"] == 0
    assert counts["paired_terminal"] == dict.fromkeys(STATES, 1)
    assert counts["terminal"] == dict.fromkeys(STATES, 1) | {
        "filtered_noise": 2,
        "dropped": 2,
    }
    assert counts["noise_reason"] == dict.fromkeys(NOISE, 0) | {"unknown": 2}
    assert counts["paired_noise_reason"]["unknown"] == 1
    assert counts["publication_failed"] == 1
    assert counts["paired"] == 14 and counts["published"] == 15
    assert counts["missing_segment"] == 2 and counts["missing_terminal"] == 1
    assert out["rooms"]["living"]["terminal"]["dropped"] == 1
    assert out["rooms"]["hall"]["paired_terminal"]["dropped"] == 0


def test_all_reasons_and_duration_bands_use_only_the_matched_outcome():
    durations = (800, 4000, 4080, 6960, 7040, 11360, 11440, 12000)
    events = []
    for i, ms in enumerate(durations):
        args = {"noise_reason": NOISE[i]} if i < 6 else {}
        events.extend((event(i, ms=ms), event(i, "filtered_noise", **args)))
    events.extend(
        (
            event(9, ms=6960),
            event(9, "observed"),
            event(10, ms=7040),
            event(11, "observed"),
        )
    )
    counts = scan(*events)["rooms"]["hall"]
    assert counts["paired_noise_reason"] == dict.fromkeys(NOISE, 1) | {"unknown": 2}
    assert counts["duration_ms"] == {
        "le_4000": dict(published=2, observed=0, filtered_noise=2),
        "gt_4000_le_6960": dict(published=3, observed=1, filtered_noise=2),
        "gt_6960": dict(published=5, observed=0, filtered_noise=4),
    }


def test_duplicates_conflicts_and_impossible_pairs_quarantine_all_endpoints():
    events = (
        event(),
        event(1, "observed"),
        event(),
        event(1, ms=800),
        event(2),
        event(2, "filtered_noise"),
        event(2, "dropped"),
        event(3),
        event(3, "observed"),
        event(3, "observed", "living"),
        event(4, "publication_failed"),
        event(4, "observed"),
        event(5),
        event(5, "observed"),
    )
    out = scan(*events)
    assert out == scan(*reversed(events))
    counts = out["global"]
    assert counts["identities"] == 6 and counts["ambiguous"] == 5
    assert counts["duplicate_segments"] == 2 and counts["duplicate_terminals"] == 1
    assert counts["room_conflict"] == 2 and out["rooms"]["living"]["ambiguous"] == 1
    assert (
        counts["paired"] == counts["published"] == counts["terminal"]["observed"] == 1
    )
    assert (
        counts["publication_failed"]
        == counts["missing_segment"]
        == counts["missing_terminal"]
        == 0
    )
    assert (
        sum(counts["noise_reason"].values()) == 0
        and sum(counts["terminal"].values()) == 1
    )


@pytest.mark.parametrize(
    "status,fields",
    [
        ("published", {"room_id": "Hall"}),
        ("published", {"utterance_id": str(UUID(int=12, version=1))}),
        ("published", {"utterance_id": "00000000-0000-4000-7000-000000000001"}),
        ("published", {"utterance_id": str(UUID(int=2, version=4)).replace("-", "")}),
        ("published", {"utterance_id": None}),
        ("published", {"latency_ms": False}),
        ("published", {"latency_ms": -1}),
        ("published", {"duration_ms": 720}),
        ("published", {"duration_ms": 4001}),
        ("published", {"duration_ms": 4000.0}),
        ("published", {"duration_ms": 12080, "capped": True}),
        ("published", {"capped": 0}),
        ("published", {"capped": True}),
        ("published", {"status": "observed"}),
        ("filtered_noise", {"noise_reason": "unknown"}),
        ("filtered_noise", {"noise_reason": None}),
        ("filtered_noise", {"noise_reason": CANARY}),
        ("observed", {"noise_reason": "empty"}),
        ("observed", {"queue_ms": "0x4"}),
        ("observed", {"status": "dropped"}),
        ("observed", {"status": CANARY}),
        ("observed", {"text": CANARY}),
        ("expired_in_queue", {"code": "Unavailable"}),
        ("timed_out", {"code": None}),
        ("failed_closed", {"code": CANARY}),
        ("publication_failed", {"duration_ms": 4000}),
        ("publication_failed", {"capped": False}),
        ("dropped", {"latency_ms": 0}),
        ("dropped", {"code": "ResourceExhausted"}),
        ("dropped", {"status": "dropped"}),
    ],
)
def test_corrupt_endpoint_rejects_scan_with_no_external_message(status, fields):
    item = event(2, status)
    item["fields"].update(fields)
    with pytest.raises(ValueError, match="^invalid$") as err:
        scan(event(), event(1, "observed"), item)
    assert err.value.__context__ is err.value.__cause__ is None


def test_reject_broken_transport_duplicate_keys_wrong_source_or_level_and_extra_fields():
    record = event()
    del record["fields"]["utterance_id"]
    data = wire(event()).replace(b'"hall"', b'"hall", "room_id":"hall"')
    text = (
        f"INFO nexa_audiod::runtime: Ambient segment room_id=hall utterance_id={UUID(int=2, version=4)} "
        'duration_ms=4000 latency_ms=0 capped=false status="published"'
    ).encode()
    assert scan(text)["global"]["published"] == 1
    for bad in (
        record,
        data,
        b'{"fields":{"message":"Ambient observation"',
        text + b" room_id=cocina",
        text + b" " + CANARY.encode(),
        text + b"\xff",
        dict(event(), level="WARN"),
        dict(event(), target="nexa_brain::pipeline::turns"),
        dict(event(), debug=CANARY),
        event(2, "observed", room=CANARY),
    ):
        with pytest.raises(ValueError, match="^invalid$"):
            scan(event(7), bad)


@pytest.mark.parametrize("field", ["MAX_BYTES", "MAX_LINES", "MAX_LINE", "MAX_EVENTS"])
def test_bounded_scan_no_partial_result_on_overflow(monkeypatch, field):
    data = wire(event(), b"ignored", event(1, "observed"))
    exact = dict(
        MAX_BYTES=len(data),
        MAX_LINES=3,
        MAX_LINE=max(map(len, data.splitlines(True))),
        MAX_EVENTS=2,
    )
    monkeypatch.setattr(ac, field, exact[field])
    assert ac.collect(BytesIO(data))["global"]["paired"] == 1
    monkeypatch.setattr(ac, field, exact[field] - 1)
    with pytest.raises(ValueError, match="^invalid$"):
        ac.collect(BytesIO(data))


def test_cli_never_opens_paths_or_returns_external_errors():
    for data, args in (
        (CANARY.encode(), ()),
        (wire(event())[:-1], ()),
        (wire(event()) + CANARY.encode(), ()),
        (wire(event(), b"x" * ac.MAX_LINE), ()),
        (wire(event(), b"bad\x00frame"), ()),
        (wire(event(), b"Ambient room worker queue full"), ()),
        (wire(event(), b"\xff"), ()),
        (wire(event()), (CANARY,)),
        (wire(event(), event(1, "filtered_noise", noise_reason=CANARY)), ()),
    ):
        proc = invoke(data, *args)
        assert proc.returncode == 2 and proc.stdout == proc.stderr == b""


def test_console_warning_and_private_window_outcomes_not_queue_drops():
    fmt = (
        f"\x1b[33m WARN\x1b[0m \x1b[2mnexa_brain::pipeline::turns:\x1b[0m Ambient observation "
        f"room_id=hall utterance_id={UUID(int=1,version=4)} "
        'queue_ms=2204 latency_ms=1 status="expired_in_queue" code=DeadlineExceeded'
    ).encode()
    err = (
        f"WARN nexa_audiod::runtime: Ambient segment room_id=hall utterance_id={UUID(int=2,version=4)} "
        'latency_ms=3332 status="publication_failed" code=ResourceExhausted'
    ).encode()
    out = scan(event(), fmt, err, event(3), event(3, "private_paused"), event(4))
    g = out["global"]
    assert g["publication_failed"] == g["missing_terminal"] == 1
    assert (
        g["paired_terminal"]["expired_in_queue"]
        == g["paired_terminal"]["private_paused"]
        == 1
    )
    assert g["paired_terminal"]["dropped"] == 0
    for bad in (
        fmt.replace(b"DeadlineExceeded", b"Internal"),
        err.replace(b"WARN", b"INFO"),
    ):
        with pytest.raises(ValueError, match="^invalid$"):
            scan(event(), bad)


def test_scan_stops_at_malformed_or_incomplete_queue_warning():
    bad = event(1, "dropped", message="Ambient room worker queue full")
    with pytest.raises(ValueError, match="^invalid$"):
        scan(event(), bad)


def test_failing_reader_never_propagates_original_context():
    class Broken:
        def readline(self, limit):
            raise OSError(CANARY)

    with pytest.raises(ValueError, match="^invalid$") as err:
        ac.collect(Broken())
    assert err.value.__context__ is err.value.__cause__ is None


@pytest.mark.parametrize(
    "data",
    [
        b"",
        b"\n",
        wire(b"unrelated " + CANARY.encode()),
        wire({"fields": {"message": "other"}}),
    ],
)
def test_cli_no_candidates_is_distinct_from_failure(data):
    proc = invoke(data)
    assert proc.returncode == 3 and proc.stdout == proc.stderr == b""


def test_console_exact_format_and_other_messages_cannot_inject_fields():
    common = f"room_id=hall utterance_id={UUID(int=2, version=4)}"
    published = (
        f"INFO nexa_audiod::runtime: Ambient segment {common} "
        'duration_ms=11440 latency_ms=4 capped=true status="published"'
    )
    warning = (
        f"WARN nexa_brain::pipeline::turns: Ambient observation {common} "
        'queue_ms=0 latency_ms=11 status="failed_closed" code=Unavailable'
    )
    assert (
        scan(published.encode(), warning.encode())["global"]["paired_terminal"][
            "failed_closed"
        ]
        == 1
    )
    for bad in (
        published[:-1],
        published.replace('"published"', 'published"'),
        published.replace('"published"', '""published"'),
        published.replace("capped=true", "capped=True"),
        published.replace("capped=true", "capped=1"),
        published.replace("INFO ", "INFO runtime.rs:3601: "),
        published.replace("Ambient segment", "runtime.rs:3601: Ambient segment"),
        published.replace("Ambient segment", 'Other message payload="Ambient segment"'),
        published.replace("INFO ", 'INFO span{payload="Ambient observation"}: '),
        f'INFO nexa_brain::pipeline::turns: Ambient observation {common} queue_ms=0 latency_ms=1 status="filtered_noise" noise_reason="empty',
        warning.split(" code=")[0],
        warning.replace('failed_closed"', "failed_closed"),
        warning.replace("Ambient observation", "Ambient room worker queue full"),
        f"WARN nexa_brain::pipeline::turns: Ambient room worker queue full; dropping utterance {common} code=Unavailable",
        f'WARN nexa_audiod::runtime: Ambient segment {common} latency_ms=4 status="publication_failed" code=Aborted capped=false',
    ):
        with pytest.raises(ValueError, match="^invalid$"):
            scan(event(), bad.encode())


def test_json_marker_without_matching_schema_never_silently_disappears():
    other = event(8, "observed")
    other["fields"] = dict(
        message="different record", details=f"Ambient segment {CANARY}"
    )
    for bad in (other, dict(event(), span={"payload": "Ambient observation"})):
        proc = invoke(wire(event(3), bad))
        assert proc.returncode == 2 and proc.stdout == proc.stderr == b""


@pytest.mark.parametrize("literal", [b"NaN", b"Infinity", b"-Infinity", b"1e9999"])
def test_nonfinite_json_rejects_even_in_ignored_tracing_metadata(literal):
    body = wire(dict(event(5), spans=[dict(name=CANARY, extra=1234567)]))
    assert scan(body)["global"]["published"] == 1
    bad = body.replace(b"1234567", literal)
    with pytest.raises(ValueError, match="^invalid$"):
        scan(event(1), bad)


@pytest.mark.parametrize("ms,capped", [(11360, False), (11440, True)])
def test_exact_cap_transition_after_quiet_trimming(ms, capped):
    item = event(ms=ms)
    item["fields"]["capped"] = capped
    assert scan(item)["global"]["published"] == 1
    item["fields"]["capped"] = not capped
    with pytest.raises(ValueError, match="^invalid$"):
        scan(item)


def test_rust_duration_millis_extremes():
    last = (1 << 64) * 1000 - 1
    for value in (0, last):
        for representation in (value, str(value)):
            assert ac._millis(representation) == value
            assert scan(event(latency_ms=representation))["global"]["published"] == 1
    for bad in (-1, "-1", last + 1, str(last + 1), True, 0.0, "01", "+1", "1.0", "１"):
        with pytest.raises(ValueError, match="^invalid$"):
            scan(event(latency_ms=bad))


def test_no_candidates_can_be_handled_without_masking_malformed_data():
    with pytest.raises(ac.NoCandidates):
        scan()
    with pytest.raises(ValueError) as rejected:
        scan(b"Ambient segment")
    assert type(rejected.value) is ValueError


def test_sgr_must_never_repair_a_field_or_a_damaged_marker():
    json_event = json.dumps(event(1, room="hall")).encode()
    console = (
        f"INFO nexa_audiod::runtime: Ambient segment room_id=hall utterance_id={UUID(int=1, version=4)} "
        'duration_ms=4000 latency_ms=0 capped=false status="published"'
    ).encode()
    for good in json_event, console:
        assert scan(good)["global"]["published"] == 1
        for part in b"hall", b"published", b"Ambient", b"4000":
            bad = good.replace(part, part[:2] + b"\x1b[0m" + part[2:])
            assert bad != good
            with pytest.raises(ValueError, match="^invalid$"):
                scan(event(2), bad)
    for bad in (
        b"\x1b[0m" + json_event,
        console.replace(b'"published"', b"published"),
    ):
        with pytest.raises(ValueError, match="^invalid$"):
            scan(event(2), bad)
