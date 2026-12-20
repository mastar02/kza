"""FT63-I. A generated 16-batch campaign and isolated client/server exchanges."""

from collections import Counter
from copy import deepcopy
from types import SimpleNamespace

import pytest

import delivery_echo as echo
from experiment import Invalid
from hybrid_run import encode, sha
import test_delivery_native as source
from test_journey_join import answer, begin, call, event, server

campaign = source.campaign
archive = source.archive
ROOT = source.ROOT
PRIVATE = "sintético-sólo-del-doble"
PAYLOAD = set(
    "kind score solo ambiguous leading_speech_cut rms samples shadow command_tail age_ms bound_age_ms reads trace".split()
)


@pytest.fixture(scope="module")
def sealed(archive):
    specs, cases, pcm, ledger = archive
    batches = {}
    for group in echo.bank._plan(specs):
        for label, pin in group:
            folder = ROOT / ("fj1-" + label)
            _, rows, asr, idx = echo.run.verified(ROOT, folder, pin, cases)
            rows = deepcopy(rows)
            for row in rows:
                for e in row["events"]:
                    if e["event"] == "publication":
                        e["body"].update(continues=False, parent="")
                    if e["us"] is not None:
                        e["us"] += 1500
            batches[folder, pin] = rows, asr, idx

    def verified(root, folder, pin, inventory):
        assert root == ROOT and inventory is cases
        return (cases, *batches[folder, pin])

    def private(root, *, folder):
        assert root == ROOT and folder

    # Replace only the acquisition, source and private filesystem seals.
    # The real batch scorer, f32 wire join, two-pass replay and crop checks run.
    r = echo.replay
    with pytest.MonkeyPatch.context() as m:
        m.setattr(echo.run, "verified", verified)
        m.setattr(r.stage, "private", private)
        m.setattr(echo.offline, "SPECS", specs)
        m.setattr(echo.offline, "_source", lambda: dict(reader=dict(git="1" * 40)))
        m.setattr(r, "SOURCE", sha(encode(dict(reader=dict(git=r.PRODUCER)))))
        groups = [echo.pair._series(ROOT, cases, g)[2] for g in specs]
        baseline = {k: v for g in groups for k, v in g.items()}
        for mod in (echo.bank, echo.offline):
            m.setattr(mod, "BASELINE", sha(encode(baseline)))
        m.setattr(r, "LEDGER", sha(encode(ledger)))
        raw = echo.native.load(ROOT, specs, cases, ledger)
        m.setattr(r, "ORIGINAL", sha(encode(raw)))
        primary = {
            k: dict(text=v, status="ok" if v.strip() else "empty", tokens=None)
            for k, v in raw.items()
        }
        m.setattr(r, "SCORE", sha(encode(echo.offline._score(cases, ledger, primary))))
        yield SimpleNamespace(
            cases=cases,
            pcm=pcm,
            ledger=ledger,
            baseline=baseline,
            primary=primary,
            batches=batches,
            specs=specs,
        )


def test_full_campaign_real_joins_first_even_if_empty_and_no_output(sealed, capsys):
    cases, ledger, baseline, items = echo.load(ROOT)
    assert (
        cases == sealed.cases
        and ledger == sealed.ledger
        and baseline == sealed.baseline
    )
    assert list(items) == list(ledger) == list(baseline) == list(cases)
    assert len(items) == 1204 and sum(x is None for x in items.values()) == 892
    assert (
        Counter(cases[k]["cohort"] for k, v in items.items() if v)
        == source.source.ORDERS
    )
    assert all(
        x.keys() == PAYLOAD and x["trace"]["unrepresentable"] == []
        for x in items.values()
        if x
    )
    a, b, c = list(items.values())[:3]
    assert a["kind"] == 1 and b["kind"] == 5
    assert a["leading_speech_cut"] is True and b["ambiguous"] is True
    assert b["trace"]["prior_publications"] == 1
    assert (
        a["reads"]
        == b["reads"]
        == [
            dict(
                text=source.FIRST,
                avg_logprob=-0.5,
                compression_ratio=1.0,
                no_speech_prob=call()["no_speech_prob"],
            )
        ]
    )
    assert a["shadow"] == "Otra hipótesis" and c["reads"][0]["text"] == ""
    assert (a["age_ms"], a["bound_age_ms"]) == (1, 2)
    assert a["command_tail"] == "quiet" and a["trace"]["tail"] == "quiet"
    control = next(v for k, v in items.items() if v and not cases[k]["request"])
    assert control["command_tail"] == "unknown" and control["trace"]["without_turn"]
    assert control["trace"]["tail"] == "not_required"
    assert source.FIRST.encode() not in encode(a["trace"])
    assert capsys.readouterr() == ("", "")


@pytest.fixture
def exchange(sealed):
    rows, asr, _ = next(iter(sealed.batches.values()))
    row = deepcopy(rows[0])
    row["end_ms"] += 8000
    key = row["case"]["id"]
    entry = sealed.ledger[key]
    baseline = deepcopy(sealed.baseline[key])
    events = row["events"]
    original_events = events[4:]
    turn = next(e for e in original_events if e["event"] == "turn")
    del events[4:]
    baseline["labels"]["tail"] = "missing"
    calls = deepcopy(asr["calls"][:1])

    def read(text, padding=0, us=2000):
        data = bytes(64 * padding) + sealed.pcm[entry["key"]].tobytes()
        start = begin()
        start["body"].update(pcm_sha256=sha(data), samples=len(data) // 4)
        reply = answer(len(events), text)
        events.extend((dict(start, us=us), dict(reply, us=us)))
        calls.append(dict(call(text=text), pcm_sha256=sha(data), pcm_bytes=len(data)))

    def load():
        with echo.run._evidence():
            (joined,) = echo.transport.join([row], server(*calls))
            return echo._item(
                ROOT, sealed.cases[key], row, joined, entry, baseline, sealed.primary
            )

    return SimpleNamespace(
        events=events,
        turn=turn,
        pub=events[1]["body"],
        baseline=baseline,
        load=load,
        calls=calls,
        read=read,
        row=row,
    )


@pytest.mark.parametrize(
    "padding,code", [(0, "same"), (160, "pad160"), (320, "pad320")]
)
def test_only_paired_pre_turn_reread_is_a_second_observation(exchange, padding, code):
    e = exchange
    e.read("Otra", padding)
    e.events.append(e.turn)
    e.read(PRIVATE, 160, 5_002_000)
    e.read("Posterior", 320, 5_002_001)
    actual = e.load()
    assert [r["text"] for r in actual["reads"]] == [source.FIRST, "Otra"]
    assert actual["trace"] == dict(
        tail="missing",
        prior_publications=0,
        live_reread=code,
        post_turn_reads=2,
        reread_differs=True,
        clock_estimated=True,
        missing_capture=False,
        missing_bound=False,
        without_turn=False,
        unrepresentable=[],
    )
    assert actual["command_tail"] == "unknown"
    assert PRIVATE.encode() not in encode(actual) and b"Posterior" not in encode(actual)


def test_never_backfill_from_a_private_retry_even_with_identical_text(exchange):
    e = exchange
    e.events.append(e.turn)
    e.read(source.FIRST, 160, 5_002_000)
    actual = e.load()
    assert len(actual["reads"]) == 1
    assert actual["trace"]["live_reread"] == "none"
    assert actual["trace"]["reread_differs"] is None
    assert actual["trace"]["post_turn_reads"] == 1


@pytest.mark.parametrize(
    "stamp,age,bound",
    [(None, 1, 2), ("captured", None, 2), ("bound", 1, None), ("both", None, None)],
)
def test_shifted_stamps_zero_is_not_a_fresh_publication(exchange, stamp, age, bound):
    e = exchange
    for key in ("captured", "bound"):
        if stamp in (key, "both"):
            e.pub[key + "_ms"] = 0
            e.pub["test_" + key + "_ms"] = 0
    e.events.append(e.turn)
    for item in e.events[1:]:
        item["us"] = 2999
    actual = e.load()
    assert actual["age_ms"] == age
    assert actual["bound_age_ms"] == bound
    assert actual["trace"]["missing_capture"] is (age is None)
    assert actual["trace"]["missing_bound"] is (bound is None)
    assert actual["trace"]["clock_estimated"] is True


@pytest.mark.parametrize(
    "field,reason",
    [
        ("parent", "parent"),
        ("continues", "continuation"),
        ("sub_ms", "future_capture_sub_ms"),
        ("sub_ms_bound", "future_bound_sub_ms"),
        ("drain", "session"),
        ("no_turn", "unplaced_reread"),
        ("between", "unplaced_reread"),
        ("delayed_notice", "unplaced_reread"),
        ("pre_origin", "source_outside_run"),
    ],
)
def test_unrepresentable_publication_keeps_only_closed_trace(exchange, field, reason):
    e = exchange
    if field == "no_turn":
        e.baseline["decisions"] = []
        e.read(PRIVATE, 320)
    elif field == "between":
        e.read(PRIVATE, 320)
        e.events.insert(-1, e.turn)
    elif field == "delayed_notice":
        e.read(PRIVATE, 160, 5_002_000)
        e.events.append(dict(e.turn, us=5_003_000))
    else:
        e.events.append(e.turn)
        if field == "parent":
            e.pub["parent"] = PRIVATE
        if field == "continues":
            e.pub["continues"] = True
        if field == "sub_ms":
            e.events[1]["us"] = 999
        if field == "sub_ms_bound":
            e.pub.update(
                captured_ms=0, test_captured_ms=0, bound_ms=61, test_bound_ms=11
            )
            e.events[1]["us"] = 1
        if field == "drain":
            e.row["drain_timeout"] = True
        if field == "pre_origin":
            e.pub.update(bound_ms=59, test_bound_ms=9)
    out = e.load()
    assert out.keys() == {"trace"}
    assert out["trace"]["unrepresentable"] == [reason]
    assert PRIVATE.encode() not in encode(out)
    assert source.FIRST.encode() not in encode(out)


def _tail(e, code, err=None):
    e.events.extend(
        [
            event("tail", dict(id="utterance", room="escritorio", epoch=0), us=2000),
            event("tail_end", dict(start=4, state=code, error=err), us=2000),
            e.turn,
        ]
    )


@pytest.mark.parametrize(
    "code,category", list(enumerate(("unknown", "quiet", "continued")))
)
def test_only_bound_tail_uses_observed_value(exchange, code, category):
    e = exchange
    _tail(e, code)
    e.baseline["labels"]["tail"] = category
    out = e.load()
    assert out["command_tail"] == out["trace"]["tail"] == category


@pytest.mark.parametrize(
    "code,category", [(4, "expired"), (14, "error"), (None, "incomplete")]
)
def test_failed_or_incomplete_rpc_cannot_stand_in_for_quiet_or_absent(
    exchange, code, category
):
    e = exchange
    _tail(e, None, code)
    if code is None:
        e.events.pop(-2)
    e.baseline["labels"]["tail"] = category
    out = e.load()
    assert out.keys() == {"trace"}
    assert out["trace"]["unrepresentable"] == ["tail_" + category]


@pytest.mark.parametrize(
    "mutate",
    [
        lambda e: e.events[-3]["body"].update(epoch=1),
        lambda e: e.events[-3]["body"].update(id=PRIVATE),
        lambda e: e.events[-3]["body"].update(room="otro"),
        lambda e: e.events[-2]["body"].update(start=5),
        lambda e: e.events[-2]["body"].update(state=True),
        lambda e: e.events[-2]["body"].update(state=3),
        lambda e: e.turn["body"].update(id=PRIVATE),
        lambda e: e.baseline["labels"].update(tail="continued"),
        lambda e: e.baseline["decisions"][0].update(admitted=False),
        lambda e: e.events.append(deepcopy(e.turn)),
    ],
)
def test_rejects_turn_or_tail_substitution_even_if_the_text_matches(exchange, mutate):
    e = exchange
    _tail(e, 1)
    e.baseline["labels"]["tail"] = "quiet"
    mutate(e)
    with pytest.raises(Invalid) as err:
        e.load()
    assert PRIVATE not in str(err.value)


@pytest.mark.parametrize(
    "change",
    [
        dict(captured_ms=62),
        dict(bound_ms=0),
        dict(test_captured_ms=0),
        dict(test_bound_ms=12, bound_ms=62),
        dict(test_bound_ms=False),
        dict(captured_ms=63, test_captured_ms=13),
        dict(shadow="ñ" * 4097),
        dict(shadow="a\0b"),
        dict(shadow_ms=False),
        dict(shadow=None),
        dict(extra=PRIVATE),
        dict(kind=True),
        dict(kind=4),
        dict(continues=0),
        dict(solo=1),
        dict(parent=False),
        dict(rms=-0.00001),
        dict(wake=True),
        dict(wake=1.01),
        dict(wake=float("nan")),
        dict(samples=0),
        dict(rate=8000),
        dict(capture_epoch=True),
    ],
)
def test_rejects_invalid_publication_instead_of_refreshing_or_coercing(
    exchange, change
):
    exchange.pub.update(change)
    exchange.events.append(exchange.turn)
    with pytest.raises(Invalid):
        exchange.load()


@pytest.mark.parametrize(
    "field,value",
    [
        ("avg_logprob", 0.5),
        ("avg_logprob", True),
        ("compression_ratio", -1.0),
        ("compression_ratio", float("inf")),
        ("no_speech_prob", 1.5),
        ("no_speech_prob", -0.5),
    ],
)
def test_quality_is_validated_even_on_a_matching_second_call(exchange, field, value):
    e = exchange
    e.read("otra", 320)
    e.events[-1]["body"][field] = e.calls[-1][field] = value
    e.events.append(e.turn)
    with pytest.raises(Invalid):
        e.load()


@pytest.mark.parametrize(
    "fault", ["pad", "post", "missing", "foreign", "unpaired", "third"]
)
def test_all_rpc_bindings_matter_even_the_ones_not_replayed(exchange, fault):
    e = exchange
    if fault == "post":
        e.events.append(e.turn)
        e.read(PRIVATE, 160, 5_001_999)
    else:
        if fault == "unpaired":
            e.read(source.FIRST)
            e.events[-1]["body"]["latency_ms"] = 1
            e.calls[-1]["worker_ms"] = 1
        else:
            e.read(PRIVATE, 240 if fault == "pad" else 320)
        if fault == "third":
            e.read("exceso", 160)
        if fault == "missing":
            e.calls.pop()
        if fault == "foreign":
            e.events[-2]["body"]["pcm_sha256"] = e.calls[-1]["pcm_sha256"] = "3" * 64
        e.events.append(e.turn)
    with pytest.raises(Invalid) as err:
        e.load()
    assert PRIVATE not in str(err.value)


@pytest.mark.parametrize(
    "fault",
    [
        "source",
        "binary",
        "old_clock",
        "ledger",
        "baseline",
        "primary",
        "other",
        "schedule",
        "reader",
        "order",
        "drift",
    ],
)
def test_never_accept_an_altered_campaign_or_a_new_reader(sealed, monkeypatch, fault):
    s = sealed
    cases, ledger, baseline, primary = deepcopy(
        (s.cases, s.ledger, s.baseline, s.primary)
    )

    def replay(root, pins):
        assert root == ROOT and pins == {}
        return cases, ledger, baseline, dict(turbo=(primary, primary))

    monkeypatch.setattr(echo.replay, "_load", replay)
    k = next(iter(cases))
    if fault == "ledger":
        ledger[k]["begin"] += 1280
    elif fault == "baseline":
        baseline[k]["bits"]["admitted"] = False
    elif fault == "primary":
        primary[ledger[k]["key"]]["text"] = PRIVATE
    elif fault == "order":
        ledger[k] = ledger.pop(k)
    elif fault == "other":
        primary["a" * 64] = dict(text=PRIVATE)
    elif fault == "drift":
        versions = iter(["1" * 40, "2" * 40])
        monkeypatch.setattr(
            echo.offline, "_source", lambda: dict(reader=dict(git=next(versions)))
        )
    else:
        original = echo.run.verified

        def replace(*args):
            corpus, rows, asr, idx = original(*args)
            rows, asr, idx = deepcopy((rows, asr, idx))
            if fault == "source":
                idx["source"]["git"] = "1" * 40
            if fault == "binary":
                idx["binary"]["test"] = echo.inputs.MARGIN_TEST
            if fault == "schedule":
                rows.reverse()
            if fault == "reader":
                asr["identity"]["new"] = True
            if fault == "old_clock":
                rows[0]["events"][1]["body"]["captured_ms"] = 10
            return corpus, rows, asr, idx

        monkeypatch.setattr(echo.run, "verified", replace)
    with pytest.raises(Invalid) as err:
        echo.load(ROOT)
    assert PRIVATE not in str(err.value)
