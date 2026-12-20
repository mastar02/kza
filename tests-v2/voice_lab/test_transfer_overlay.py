"""FT58-X. Distinct closure clocks, unpaired controls and stale opportunities."""

import pytest

from experiment import Invalid
from hybrid_run import encode
import test_transfer_projection as fixtures
import transfer_overlay as x
from transfer_timing import Evidence, F
from transfer_veto import Tail, Between, Verdict, TAIL

matrix = fixtures.matrix


def tail(c, state="quiet"):
    d = Verdict(state, TAIL, state)
    return Tail(c, TAIL, d, d, d, d, Between(0, False, False))


def test_follow_only_the_first_crop_full_tail_and_exact_pcm():
    case = dict(onset=2 * F, end=5 * F)
    parts = [dict(start=F, end=7 * F, key="y", closed=True)]
    e = Evidence(2, 4, 7, None, None, 4, 10)
    q = tail(10)
    entry = dict(begin=F, end=4 * F, key="x")
    s = x._span(case, parts, e, q, entry)
    assert s["matched"] and not s["identical"]
    assert s["extra"] and not s["regular"]
    assert s["wait"] == (10 + TAIL - 5) * F
    assert not x._span(case, parts, e, q, entry | {"end": 4 * F - 1})["matched"]
    assert x._span(case, parts, e, q, entry | dict(key="y", end=7 * F))["identical"]
    missing = x._span(case, parts, e, q, None)
    assert not missing["matched"] and not missing["identical"]
    assert missing["wait"] == s["wait"] and not missing["stronger_veto"]
    assert (
        x._span(
            case,
            [parts[0] | dict(closed=False)],
            e._replace(closed_at=None),
            None,
            entry,
        )
        == {}
    )
    with pytest.raises(Invalid):
        x._span(case, parts, e._replace(closed_at=None), None, entry)
    for change in ({"end": F}, {"start": 8 * F}, {"start": True}, {"end": 11 * F}):
        with pytest.raises(Invalid):
            x._span(case, [parts[0] | change], e, q, entry)
    for change in ({"end": F}, {"begin": 6 * F}, {"begin": False}, {"begin": -1}):
        with pytest.raises(Invalid):
            x._span(case, parts, e, q, entry | change)
    for left in (7 * F, 9 * F):
        assert not x._span(case, parts, e, q, entry | dict(begin=left, end=left + F))[
            "matched"
        ]
    for bad in (
        None,
        tail(9),
        q._replace(available=12),
        q._replace(original=Verdict("quiet", 12, "quiet")),
    ):
        with pytest.raises(Invalid):
            x._span(case, parts, e, bad, entry)
    with pytest.raises(Invalid):
        x._span(case, [], e, q, entry)


def test_distinguish_coverage_from_first_action_on_the_same_wave(matrix, monkeypatch):
    cases, views, frames, readings, outcomes = matrix
    a = x.timebase.align(cases, views, frames)
    ledger = {}
    base = {}
    for j, (k, c) in enumerate(cases.items()):
        p = views["short"][j][0]
        delivered = c["request"]
        ledger[k] = (
            dict(key=p["key"], begin=p["start"], end=p["end"]) if delivered else None
        )
        base[k] = dict(
            bits=dict(command=delivered, detected=delivered, success=c["goal"] == "f02")
        )
    tails = {
        k: [
            tail(
                e.closed_at,
                "continued" if k == "short" and not c["request"] else "quiet",
            )
            for e, c in zip(entries, cases.values(), strict=True)
        ]
        for k, entries in a.items()
    }
    monkeypatch.setattr(x.veto, "align", lambda *_: tails)

    def report():
        return x.report(None, *matrix, ledger, base)

    out = report()
    assert out["synthetic_only"] and not out["production_authorized_by_report"]
    assert b"Nexa" not in encode(out)
    assert out["cohorts"]["missed"]["n"] == 0
    assert out["cohorts"]["control"]["n"] == 982
    ab = out["arms"]["rnnte+turbo"]
    old = ab["forward"]["short"]
    assert old["off_literal"]["qualified"]["same_pcm"] == 6
    assert old["off_literal"]["qualified"]["quiet"] == 6
    assert old["control"]["uncredited_change"]["continued"] == 982
    assert old["control"]["uncredited_change"]["quiet"] == 0
    assert ab["forward"]["pause"]["off_literal"]["qualified"]["n"] == 0
    assert ab["reverse"]["pause"]["off_literal"]["qualified"]["n"] == 6
    assert ab["reverse"]["pause"]["off_literal"]["qualified"]["same_pcm"] == 0
    assert ab["reverse"]["pause"]["control"]["uncredited_change"]["quiet"] == 982
    ledger[next(iter(ledger))] = None
    with pytest.raises(Invalid):
        report()
    ledger.clear()
    with pytest.raises(Invalid):
        report()
