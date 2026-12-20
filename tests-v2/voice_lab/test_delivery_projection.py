"""FT59-P: fabricated delivery ledgers, including uncovered and risky speech."""

import pytest

import delivery_projection as p
from experiment import Invalid
from hybrid_run import encode, sha
import test_transfer_projection as raw

matrix = raw.matrix


@pytest.fixture
def delivered(matrix, monkeypatch):
    cases, grid, _, inputs, outcomes = matrix
    ledger = {}
    baseline = {}
    for i, (k, c) in enumerate(cases.items()):
        entry = grid["short" if c["cohort"] == "reference" else "pause"][i][0]
        present = c["request"] or c["control"] == "withdrawal"
        ledger[k] = (
            dict(
                key=entry["key"],
                leading_cut=i % 2 == 0,
                complete=i % 3 == 0,
                ambiguous=False,
            )
            if present
            else None
        )
        baseline[k] = dict(
            bits=dict(success=c["goal"] == "f04", command=present, detected=present),
            labels=dict(
                tail="unknown",
                admission="denied",
                denial="none",
                first="denied",
                wake_gate="absent",
            ),
        )
    monkeypatch.setattr(p.replay, "LEDGER", sha(encode(ledger)))
    monkeypatch.setattr(p.replay.offline, "BASELINE", sha(encode(baseline)))
    return cases, ledger, baseline, inputs, outcomes


def test_pair_withdrawals_and_no_interpolation_of_second_reads(delivered):
    out = p.report(*delivered)
    assert out["synthetic_only"] and not out["independent_validation"]
    assert (
        not out["physical_actions_measured"]
        and not out["production_authorized_by_report"]
    )
    assert b"Nexa" not in encode(out)
    assert len(encode(out)) < 2**24
    arm = out["arms"]["rnnte+turbo"]
    a, b = arm["forward"]["groups"], arm["reverse"]["groups"]
    assert a["request"]["readable"] == 222 and a["control"]["absent"] == 950
    assert (
        a["off_literal"]["aligned_light"] == a["off_literal"]["aligned_qualified"] == 6
    )
    assert a["off_literal"]["identical_qualified"] == 0
    assert a["control"]["aligned_light"] == 0
    assert a["control"]["any_accepted_proposal"] == 32
    assert a["control"]["aligned_light_lost"] == 32
    assert b["control"]["aligned_light"] == b["control"]["light_lost_marker"] == 32
    assert b["control"]["uncredited_light"] == 32
    assert b["control"]["aligned_light_both"] == 32
    assert b["control"]["qualified"] == 0
    assert arm["reverse"]["history"]["uncredited_light"]["tail"]["unknown"] >= 32
    assert arm["forward"]["history"]["literal"]["n"] == 6
    assert out["arms"]["turbo"]["forward"] == out["arms"]["turbo"]["reverse"]


def test_empty_agreement_and_a_partial_read_never_count(delivered):
    a, b, c, d, e = delivered
    d["rnnte"][0][raw.P] = raw.sample("")
    # The closed router also receives empty texts, even when unused for scoring.
    key = p.pro.router.key("")
    e[key] = raw.result("")
    f = p.report(a, b, c, d, e)["arms"]["rnnte+turbo"]["forward"]["groups"][
        "off_literal"
    ]
    assert f["unreadable"] == f["empty"] == 6
    assert f["aligned_light"] == f["aligned_qualified"] == 0
    assert f["aligned_qualified_lost"] == f["any_accepted_proposal"] == 6
    assert "empty" in p._arm({}, {}, ["truncated", "empty"])
    assert "truncated" in p._arm({}, {}, ["truncated", "empty"])
    assert p._arm({}, None, [None]) == {"absent"}
    for values in ([], [None], ["empty", "empty", "empty"], ["unknown"]):
        with pytest.raises(Invalid):
            p._arm({}, {}, values)


@pytest.mark.parametrize(
    "defect",
    ["ledger", "read", "history", "command", "extra", "turbo", "hash", "order", "flag"],
)
def test_no_crossed_labels_or_history_for_unrelated_delivery(
    delivered, defect, monkeypatch
):
    a, b, c, d, e = delivered
    k = next(iter(b))
    if defect == "ledger":
        b[k]["ambiguous"] = True
    if defect == "read":
        d["rnnte"][1].pop(raw.P)
    if defect == "history":
        c[k]["labels"]["tail"] = "not recorded"
    if defect == "command":
        c[k]["bits"]["command"] = False
        monkeypatch.setattr(p.replay.offline, "BASELINE", sha(encode(c)))
    if defect == "extra":
        d.pop("rnnte")
    if defect == "turbo":
        d["turbo"] = d["rnnte"]
    if defect == "hash":
        e[p.pro.router.key(raw.T)]["key"] = "g" * 64
    if defect == "order":
        b[k] = b.pop(k)
    if defect == "flag":
        e[p.pro.router.key(raw.U)]["accepted"] = 1
    with pytest.raises(Invalid):
        p.report(*delivered)
