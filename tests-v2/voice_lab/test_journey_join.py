"""Pure FJ1-R transport checks. No speech, clocks, sockets, packages or models."""

import hashlib
import math
import struct
from copy import deepcopy
from itertools import permutations, product

import pytest

import journey_join as j
from experiment import Invalid


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def event(kind, body, us=1):
    return dict(event=kind, us=us, body=body)


def trace(*events):
    return dict(schema="nexa-synthetic-journey-r1", events=list(events))


def begin(pcm="a"):
    return event(
        "asr",
        dict(
            pcm_sha256=digest(pcm),
            samples=99,
            rate=16000,
            beam=5,
            language="es",
            prompt_sha256=digest(""),
            hotwords_sha256=digest(""),
        ),
    )


def answer(index=0, text="¡Buen día!", ms=2):
    return event(
        "asr_end",
        dict(
            start=index,
            text=text,
            latency_ms=ms,
            model=j.MODEL,
            avg_logprob=-0.5,
            compression_ratio=1.0,
            no_speech_prob=0.2,
        ),
    )


def error(index=0, code=14):
    return event("asr_end", dict(start=index, error=code))


def call(pcm="a", text="¡Buen día!", ms=2, status="OK"):
    result = dict(
        status=status,
        elapsed_ns=None if status == "PENDING" else 3_000_000,
        pcm_sha256=digest(pcm),
        pcm_bytes=4 * 99,
        sample_rate=16000,
        mode=1,
        language="es",
        beam_size=5,
        initial_prompt_chars=0,
        hotwords_chars=0,
        initial_prompt_sha256=digest(""),
        hotwords_sha256=digest(""),
        include_wake_rates=False,
        include_trial_voice=False,
        text_sha256=digest(text),
        worker_ms=ms,
        model_id=j.MODEL,
        avg_logprob=-0.5,
        compression_ratio=1.0,
        no_speech_prob=struct.unpack("<f", struct.pack("<f", 0.2))[0],
    )
    if status != "OK":
        result.update(dict.fromkeys(j.RESULT))
    return result


def server(*calls):
    warm = dict(
        call(),
        index=-1,
        pcm_bytes=64000,
        pcm_sha256=hashlib.sha256(bytes(64000)).hexdigest(),
    )
    counts = {
        k: sum(c["status"] == k.upper() for c in calls)
        for k in ("ok", "cancelled", "pending")
    }
    counts["error"] = len(calls) - sum(counts.values())
    return dict(
        schema="nexa-synthetic-journey-command-asr-v1",
        identity=dict(model_id=j.MODEL),
        load_ns=100,
        warmup=warm,
        counts=counts,
        calls=[dict(c, index=i) for i, c in enumerate(calls)],
        inflight=0,
    )


def test_multiple_rows_two_temporal_views_and_no_ambient_claim():
    rows = [
        trace(event("excluded_mode", 2, None)),
        trace(
            event("publication", {}),
            begin(),
            answer(1),
            event("excluded_mode", 3),
            begin("b"),
            answer(4, "otra"),
        ),
        trace(),
    ]
    snap = server(call(), call("b", "otra"))
    before = deepcopy((rows, snap))
    assert j.join(rows, snap) == [
        [],
        [
            dict(start=1, finish=2, call=0, paired=True, reasons=[]),
            dict(start=4, finish=5, call=1, paired=True, reasons=[]),
        ],
        [],
    ]
    assert before == (rows, snap)


def test_overlapping_calls_can_arrive_in_reverse_order_without_using_clocks():
    row = trace(begin(), begin("b"), answer(1), answer(0))
    links = j.join([row], server(call("b"), call()))[0]
    assert [(r["start"], r["finish"], r["call"]) for r in links] == [
        (0, 3, 1),
        (1, 2, 0),
    ]
    assert all(r["paired"] for r in links)


def test_same_pcm_different_replies_bind_by_every_response_field():
    row = trace(
        begin(), begin(), begin(), answer(0), answer(2, ms=1), answer(1, text="otra")
    )
    links = j.join([row], server(call(ms=1), call(text="otra"), call()))[0]
    assert [r["call"] for r in links] == [2, 1, 0]
    assert all(r["paired"] for r in links)


def test_do_not_assign_indistinguishable_bytes_and_results_by_position():
    rows = [trace(begin(), answer()), trace(begin(), answer())]
    links = j.join(rows, server(call(), call()))
    assert (
        links
        == [[dict(start=0, finish=1, call=None, paired=False, reasons=["ambiguous"])]]
        * 2
    )
    with pytest.raises(Invalid, match="fj_rpc_mismatch"):
        j.join(rows, server(call()))
    with pytest.raises(Invalid, match="fj_rpc_extra"):
        j.join(rows, server(call(), call(), call()))


@pytest.mark.parametrize(
    "events",
    [
        [answer()],
        [begin(), answer(1)],
        [begin(), answer(-1)],
        [begin(), answer(False)],
        [begin(), answer(0.0)],
        [begin(), answer(), answer()],
        [begin(), answer(), error()],
        [event("excluded_mode", 2), answer()],
        [event("excluded_mode", 1)],
        [begin(), error(0, False)],
        [begin(), error(0, 0)],
        [begin(), error(0, 17)],
        [begin(), event("asr_end", dict(start=0, error=1, text=""))],
    ],
)
def test_reference_must_be_previous_unique_command_start(events):
    with pytest.raises(Invalid, match="fj_rpc_"):
        j.join([trace(*events)], server())


@pytest.mark.parametrize(
    "field,bad",
    [
        ("samples", True),
        ("samples", 98),
        ("samples", 99.0),
        ("samples", 0),
        ("rate", 16000.0),
        ("beam", 6),
        ("language", "en"),
        ("pcm_sha256", "A" * 64),
        ("pcm_sha256", digest("b")),
        ("prompt_sha256", digest("x")),
        ("hotwords_sha256", digest("x")),
        ("additional", None),
    ],
)
def test_invalid_trace_input_cannot_be_replaced_with_the_server_copy(field, bad):
    row = trace(begin(), answer())
    row["events"][0]["body"][field] = bad
    with pytest.raises(Invalid, match="fj_rpc_"):
        j.join([row], server(call()))


@pytest.mark.parametrize(
    "field,bad",
    [
        ("text", "¡Buen día! "),
        ("text", "\ud800"),
        ("latency_ms", True),
        ("latency_ms", 1),
        ("model", "other"),
        ("avg_logprob", -0.5000001),
        ("compression_ratio", 1.5),
        ("no_speech_prob", 0.5),
        ("avg_logprob", float("nan")),
        ("no_speech_prob", math.inf),
        ("compression_ratio", 1e90),
        ("avg_logprob", 1),
        ("extra", None),
    ],
)
def test_invalid_or_tampered_rust_result_is_a_hard_failure(field, bad):
    row = trace(begin(), answer())
    row["events"][1]["body"][field] = bad
    with pytest.raises(Invalid, match="fj_rpc_"):
        j.join([row], server(call()))


@pytest.mark.parametrize(
    "field,bad",
    [
        ("index", False),
        ("index", 1),
        ("status", "UNKNOWN"),
        ("pcm_bytes", 397),
        ("pcm_bytes", False),
        ("pcm_sha256", digest("b")),
        ("sample_rate", 8000),
        ("mode", True),
        ("mode", 2),
        ("beam_size", 1),
        ("language", "pt"),
        ("include_wake_rates", True),
        ("include_trial_voice", 0),
        ("initial_prompt_chars", False),
        ("hotwords_chars", 1),
        ("initial_prompt_sha256", digest("x")),
        ("hotwords_sha256", digest("x")),
        ("worker_ms", 1),
        ("elapsed_ns", 100),
        ("model_id", "other"),
        ("text_sha256", digest("otra")),
        ("avg_logprob", -0.5 + 1e-13),
        ("compression_ratio", math.nan),
        ("no_speech_prob", 0.3),
        ("text", "not allowed"),
    ],
)
def test_server_evidence_must_be_complete_and_exact(field, bad):
    snap = server(call())
    snap["calls"][0][field] = bad
    with pytest.raises(Invalid, match="fj_rpc_"):
        j.join([trace(begin(), answer())], snap)


def test_quality_compares_wire_bits_including_signed_zero():
    row = trace(begin(), answer())
    row["events"][1]["body"]["avg_logprob"] = -0.0
    snap = server(call())
    snap["calls"][0]["avg_logprob"] = 0.0
    with pytest.raises(Invalid, match="fj_rpc_mismatch"):
        j.join([row], snap)
    snap["calls"][0]["avg_logprob"] = -0.0
    assert j.join([row], snap)[0][0]["paired"]


def test_cardinality_and_warmup_not_optional():
    assert j.join([trace()], server()) == [[]]
    with pytest.raises(Invalid, match="fj_rpc_external"):
        j.join([trace()], server(call()))
    with pytest.raises(Invalid, match="fj_rpc_mismatch"):
        j.join([trace(begin(), answer())], server())
    for value in (False, 1, -1, 0.0):
        snap = server()
        snap["counts"]["ok"] = value
        with pytest.raises(Invalid, match="fj_rpc_counts"):
            j.join([], snap)
    snap = server()
    snap["warmup"]["pcm_sha256"] = digest("a")
    with pytest.raises(Invalid, match="fj_rpc_warmup"):
        j.join([], snap)


def test_missing_transport_is_explicit_even_without_any_handler():
    links = j.join([trace(begin(), error(), begin("b"))], server())[0]
    assert links == [
        dict(
            start=0,
            finish=1,
            call=None,
            paired=False,
            reasons=["client_unavailable", "missing_call"],
        ),
        dict(
            start=2,
            finish=None,
            call=None,
            paired=False,
            reasons=["missing_finish", "missing_call"],
        ),
    ]


@pytest.mark.parametrize("status", ["OK", "UNAVAILABLE", "CANCELLED", "PENDING"])
def test_lost_receipt_is_not_a_success_even_when_server_has_text(status):
    snap = server(call(status=status))
    snap["inflight"] = int(status in ("CANCELLED", "PENDING"))
    assert j.join([trace(begin(), error(0, 4))], snap) == [
        [
            dict(
                start=0,
                finish=1,
                call=0,
                paired=False,
                reasons=["client_deadline_exceeded", "server_" + status.lower()],
            )
        ]
    ]


def test_unfinished_and_completed_duplicates_only_consume_their_own_slots():
    events = trace(begin(), begin(), answer(1))
    links = j.join([events], server(call(status="CANCELLED"), call()))[0]
    assert links[0] == dict(
        start=0,
        finish=None,
        call=0,
        paired=False,
        reasons=["missing_finish", "server_cancelled"],
    )
    assert links[1]["paired"] and links[1]["call"] == 1
    links = j.join([events], server(call(), call()))[0]
    assert all(
        not r["paired"] and r["call"] is None and "ambiguous" in r["reasons"]
        for r in links
    )
    links = j.join([events], server(call()))[0]
    assert (
        links[0]["reasons"] == ["missing_finish", "missing_call"] and links[1]["paired"]
    )


def test_partial_rpc_loss_cannot_be_located_among_identical_attempts():
    result = j.join(
        [trace(begin(), error(), begin(), error(2))], server(call(status="CANCELLED"))
    )[0]
    assert all(
        not r["paired"]
        and r["call"] is None
        and r["reasons"]
        == [
            "client_unavailable",
            "ambiguous",
            "possible_server_cancelled",
            "possible_missing_call",
        ]
        for r in result
    )


def test_unmatched_calls_and_reversed_completed_requests_fail_closed():
    with pytest.raises(Invalid, match="fj_rpc_external"):
        j.join([trace(begin(), error())], server(call("other", status="UNAVAILABLE")))
    with pytest.raises(Invalid, match="fj_rpc_order"):
        j.join(
            [trace(begin(), answer(), begin("b"), answer(2))], server(call("b"), call())
        )
    with pytest.raises(Invalid, match="fj_rpc_order"):
        j.join(
            [trace(begin(), answer()), trace(begin("b"), answer())],
            server(call("b"), call()),
        )


def test_one_pcm_digest_cannot_claim_two_lengths():
    starts = [begin(), begin()]
    starts[1]["body"]["samples"] = 100
    snap = server(call(), dict(call(), pcm_bytes=400))
    with pytest.raises(Invalid, match="fj_rpc_length"):
        j.join([trace(*starts, answer(0), answer(1))], snap)


def test_impossible_duplicate_orders_are_not_hidden_by_ambiguity():
    # Identical starts and replies communicate no identities by themselves.
    # Yet there must be at least one possible order through the transport.
    row = trace(begin(), answer(), begin(), answer(2, "b"), begin(), answer(4))
    with pytest.raises(Invalid, match="fj_rpc_order"):
        j.join([row], server(call(), call(), call(text="b")))
    with pytest.raises(Invalid, match="fj_rpc_order"):
        j.join(
            [trace(begin(), answer(), begin(), error(2))],
            server(call(status="CANCELLED"), call()),
        )


def _possible(starts, ends, want, have):
    """Tiny independent oracle: enumerate all per-call client assignments."""
    for assignment in permutations(range(len(want)), len(have)):
        order = {client: server for server, client in enumerate(assignment)}
        for i, reply in enumerate(want):
            if reply is None:
                continue
            if i not in order or reply != have[order[i]]:
                break
            if any(
                ends[i] < starts[other] and order[i] >= order[other] for other in order
            ):
                break
        else:
            return True
    return False


def test_all_three_attempt_schedules_against_enumerated_transport_possibilities():
    # Three equal PCM payloads. Vary the logical order of the six boundaries,
    # two successful replies, transport failures, and absent server calls.
    checked = 0
    for events in permutations("abcABC"):
        starts = [events.index(k) for k in "abc"]
        ends = [events.index(k) for k in "ABC"]
        if starts != sorted(starts) or any(
            a >= b for a, b in zip(starts, ends, strict=True)
        ):
            continue
        for want in (
            ("x", "y", None),
            ("x", "x", None),
            ("x", None, None),
            ("x", "y", "x"),
        ):
            timeline = [begin() for _ in events]
            for i, word in enumerate(want):
                timeline[ends[i]] = (
                    error(starts[i]) if word is None else answer(starts[i], word)
                )
            row = trace(*timeline)
            for n in range(4):
                for have in product(("x", "y", None), repeat=n):
                    checked += 1
                    snap = server(
                        *(
                            call(status="CANCELLED") if v is None else call(text=v)
                            for v in have
                        )
                    )
                    try:
                        j.join([row], snap)
                        accepted = True
                    except Invalid:
                        accepted = False
                    assert accepted == _possible(starts, ends, want, have), (
                        events,
                        want,
                        have,
                    )
    assert checked == 2400
