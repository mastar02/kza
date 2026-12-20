"""FT59-T. Synthetic archives and exact client/server joins, no inference."""

from copy import deepcopy

import pytest

import delivery_native as native
from experiment import Invalid
import function_journey as fj
from hybrid_run import encode, sha
import test_delivery_bank as source
from test_journey_join import answer, begin, call, error, event, server, trace

campaign = source.campaign
ROOT = source.ROOT
FIRST = "  ¡Nexa, no!  "


def _reply(row, call, text, ms):
    body = next(e["body"] for e in row["events"] if e["event"] == "asr_end")
    body.update(text=text, latency_ms=ms)
    call.update(text_sha256=sha(text.encode()), worker_ms=ms)


@pytest.fixture(scope="module")
def archive(campaign):
    specs, _ = campaign
    cases, pcm, ledger, _ = native.bank.load(ROOT, specs)
    _, info = fj._matrix(cases.values())
    original = native.run.verified

    def verified(*args):
        _, rows, calls, index = original(*args)
        if index["options"]["arm"] == "reference":
            rows = [*deepcopy(rows[:3]), *rows[3:]]
            calls = deepcopy(calls)
            # Two distinct WAVs have identical delivered PCM. Their first
            # texts agree, and distinct timings make both RPC joins unique.
            _reply(rows[0], calls["calls"][0], FIRST, 1)
            _reply(rows[1], calls["calls"][1], FIRST, 2)
            _reply(rows[2], calls["calls"][2], "", 2)
            rows[0]["events"][1]["body"]["shadow"] = "Otra hipótesis"
        return cases, rows, calls, index

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(native.inputs, "MATRIX", info["matrix_sha256"])
        patch.setattr(native, "SPECS_SHA256", sha(encode(specs)))
        patch.setattr(native.run, "verified", verified)
        yield specs, cases, pcm, ledger


def test_complete_campaign_preserves_literal_empty_and_first_use(archive, capsys):
    specs, cases, pcm, ledger = archive
    result = native.load(ROOT, specs, cases, ledger)
    assert len(cases) == 1204 and sum(e is not None for e in ledger.values()) == 312
    assert list(result) == list(pcm) and len(result) == 311
    delivered = [(k, e["key"]) for k, e in ledger.items() if e]
    assert delivered[0][1] == delivered[1][1]
    assert result[delivered[0][1]] == FIRST
    assert result[delivered[2][1]] == ""
    assert all(result[key] == cases[k]["text"] for k, key in delivered[3:])
    assert capsys.readouterr() == ("", "")


@pytest.mark.parametrize(
    "problem",
    [
        "pin",
        "label",
        "matrix",
        "gap",
        "order",
        "key",
        "kind",
        "end",
        "complete",
        "cut",
        "ambiguous",
        "extra",
        "absent",
    ],
)
def test_caller_cannot_rebind_any_input(archive, problem):
    specs, cases, _, ledger = archive
    specs, ledger = deepcopy((specs, ledger))
    first = next(iter(cases))
    if problem == "pin":
        specs[2][-1] = "ctl53f12=" + "0" * 64
    elif problem == "label":
        specs[1].reverse()
    elif problem == "matrix":
        cases = {**cases, first: dict(cases[first], text="Canario sintético")}
    elif problem == "gap":
        ledger.popitem()
    elif problem == "order":
        ledger[first] = ledger.pop(first)
    elif problem == "absent":
        ledger[first] = None
    else:
        ledger[first].update(
            {
                "key": dict(key="0" * 64),
                "kind": dict(kind=True),
                "end": dict(end=source.F * 7),
                "complete": dict(complete=1),
                "cut": dict(leading_cut=False),
                "ambiguous": dict(ambiguous=True),
                "extra": dict(result="Canario sintético"),
            }[problem]
        )
    with pytest.raises(Invalid) as err:
        native.load(ROOT, specs, cases, ledger)
    assert "Canario" not in str(err.value)


@pytest.mark.parametrize(
    "problem,reason",
    [
        ("worker", "fj_pair_source"),
        ("binary", "fj_pair_source"),
        ("test", "ft59t_schedule"),
        ("source", "fj_pair_source"),
        ("options", "ft59t_schedule"),
        ("id", "ft59t_schedule"),
        ("ambient", "ft59t_unsolicited"),
        ("conflict", "ft59t_conflict"),
        ("unpaired", "ft59t_rpc"),
        ("server", "fj_rpc_mismatch"),
        ("wrong_clip", "ft59t_read"),
        ("extra", "fj_rpc_extra"),
    ],
)
def test_no_recovery_from_tampered_live_or_baseline_read(
    archive, monkeypatch, problem, reason
):
    specs, cases, _, ledger = archive
    verified = native.run.verified

    def invalid(*args):
        _, rows, asr, index = verified(*args)
        index = deepcopy(index)
        rows = deepcopy(rows)
        calls = asr["calls"]
        if problem == "worker":
            asr["identity"]["revision"] = "wrong"
        elif problem == "binary":
            index["binary"]["sha256"] = "0" * 64
        elif problem == "test":
            index["binary"]["test"] = native.inputs.MARGIN_TEST
        elif problem == "source":
            index["source"]["git"] = "0" * 40
        elif problem == "options":
            index["options"]["scene"] = "tie"
        elif problem == "id":
            rows[0]["case"] = rows[1]["case"]
        elif problem == "ambient":
            # An otherwise legal client/server exchange on a wave with
            # only ambient publication cannot supply a command read.
            start = len(rows[44]["events"])
            rows[44]["events"].extend([begin(), answer(start)])
            calls.append(dict(call(), index=len(calls)))
            asr["counts"]["ok"] += 1
        elif problem == "conflict":
            _reply(rows[1], calls[1], "Otra lectura", 2)
        elif problem == "unpaired":
            _reply(rows[1], calls[1], FIRST, 1)
        elif problem == "server":
            calls[2]["text_sha256"] = sha(b"unexpected")
        elif problem == "wrong_clip":
            calls[2]["pcm_sha256"] = "f" * 64
            rows[2]["events"][2]["body"]["pcm_sha256"] = "f" * 64
        else:
            calls.append(dict(calls[0], index=len(calls)))
            asr["counts"]["ok"] += 1
        return cases, rows, asr, index

    monkeypatch.setattr(native.run, "verified", invalid)
    with pytest.raises(Invalid, match=reason):
        native.load(ROOT, specs, cases, ledger)


@pytest.fixture
def exchange(archive):
    _, cases, pcm, ledger = archive
    key = next(iter(cases))
    entry = ledger[key]
    audio = pcm[entry["key"]].tobytes()
    pub = dict(
        id="trial",
        room="escritorio",
        kind=1,
        pcm_sha256=entry["key"],
        rate=16000,
        samples=len(audio) // 4,
        ambiguous=False,
        leading_speech_cut=True,
    )
    row = trace(event("publication", pub, 0))
    events = row["events"]
    calls = []

    def read(text, pad=0, us=1):
        raw = bytes(64 * pad) + audio
        start = begin()
        start["body"].update(pcm_sha256=sha(raw), samples=len(raw) // 4)
        reply = answer(len(events), text)
        events.extend((dict(start, us=us), dict(reply, us=us)))
        calls.append(dict(call(text=text), pcm_sha256=sha(raw), pcm_bytes=len(raw)))

    def recover():
        (joins,) = native.journey_join.join([row], server(*calls))
        return native._first(ROOT, cases[key], row, joins, entry)

    return events, calls, read, recover


def _turn():
    return event("turn", dict(id="trial", value=dict(admitted=False)), us=2)


@pytest.mark.parametrize("text", ["", "   ", FIRST, "Nexa, ¡cancelá!"])
def test_retry_and_delayed_review_never_supply_primary_text(exchange, text):
    events, _, read, recover = exchange
    read(text)
    read("Alternativa", 320)
    events.append(_turn())
    read("Otro resultado", 160, 5_000_000)
    read("Revisión", 320, 6_000_000)
    assert recover() == text


@pytest.mark.parametrize(
    "problem, reason",
    [
        ("first_pad", "ft59t_read"),
        ("early", "ft59t_read"),
        ("reversed", "ft59t_read"),
        ("third", "ft59t_read"),
        ("unrelated", "ft59t_read"),
        ("after_turn", "ft59t_read"),
        ("error", "ft59t_rpc"),
        ("unfinished", "ft59t_rpc"),
        ("before", "ft59t_rpc"),
        ("late", "ft59t_late"),
        ("overlap", "ft59t_rpc"),
        ("nul", "ft59t_rpc"),
        ("large", "ft59t_rpc"),
        ("missing", "ft59t_delivery"),
    ],
)
def test_rereads_cannot_mask_bad_first_or_unexplained_rpc(exchange, problem, reason):
    events, calls, read, recover = exchange
    if problem != "missing":
        read(
            "x\0" if problem == "nul" else "ñ" * 2049 if problem == "large" else "",
            160 if problem == "first_pad" else 0,
        )
    if problem in ("early", "reversed", "after_turn"):
        events.append(_turn())
        read(
            "posterior",
            {"early": 160, "reversed": 320, "after_turn": 0}[problem],
            4_999_999 if problem == "early" else 5_000_000,
        )
    elif problem == "third":
        read("otra", 160)
        read("tercera", 320)
    elif problem == "unrelated":
        read("alternativa", 80)
    elif problem in ("error", "unfinished"):
        events.pop()
        if problem == "error":
            events.append(error(1))
        calls.clear()
        read("alternativa", 160)
    elif problem == "before":
        events.insert(1, events.pop(0))
        events[2]["body"]["start"] = 0
    elif problem == "late":
        events.insert(2, _turn())
    elif problem == "overlap":
        read("alternativa", 160)
        events[2], events[3] = events[3], events[2]
        events[4]["body"]["start"] = 2
    with pytest.raises(Invalid, match=reason):
        recover()
