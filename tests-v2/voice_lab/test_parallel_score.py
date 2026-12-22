"""RV394. Synthetic REVIEW receipt pairs, no service, audio or model."""

from copy import deepcopy
import json
from types import SimpleNamespace

import pytest

from experiment import Invalid
from parallel_score import report


def _arm(ns=1_000_000_000):
    return dict(
        status="ok",
        ns=ns,
        base=True,
        rates=True,
        literal=True,
        pair=True,
        invalid=False,
    )


def _session(replica=1):
    samples = tuple(SimpleNamespace(slot=2 * i, request=i % 2 == 0) for i in range(24))
    expected = {s.slot: [2, 0, 1, 2] if s.request else [0, 0, 0, 0] for s in samples}
    rows = [
        dict(
            slot=s.slot,
            order="AB" if (i + replica) % 2 else "BA",
            A=_arm(),
            B=_arm(1_100_000_000),
            equal=dict(core=True, peaks=True, rates=True, literal=True, pair=True),
            started=True,
            marks=expected[s.slot].copy(),
            probe_ns=70_000_000,
        )
        for i, s in enumerate(samples)
    ]
    if replica == 2:
        rows.reverse()
    return samples, rows, replica, expected


@pytest.mark.parametrize("replica", (1, 2))
def test_each_replica_isolates_the_first_synthetic_pair_and_omits_row_fields(replica):
    args = _session(replica)
    rows = args[1]
    rows[0]["B"]["ns"] = 12_000_000_000
    rows[-1]["B"]["ns"] = 800_000_000
    original = deepcopy(args)
    result = report(*args)
    assert result == report(*args) and args == original
    assert result["veto"] == []
    # The fixed synthetic schedule identifies this singleton in each traversal.
    assert result["cold"]["n"] == 1
    assert result["cold"]["blank"] == int(replica == 2)
    assert result["cold"]["delta_ns"]["p50"] == 11_000_000_000
    assert result["warm"]["delta_ns"] == dict(
        n=23, p50=100_000_000, p95=100_000_000, p99=100_000_000
    )
    assert result["overall"]["delta_ns"]["p99"] == 11_000_000_000
    assert result["overall"]["delta_ns"]["p95"] == 100_000_000
    assert result["overall"]["probe_ns"]["n"] == 24
    assert result["overall"]["rv377"]["same"] == 24
    assert result["requests"]["delivered"] == result["controls"]["delivered"] == 12
    assert result["controls"]["blank"] == 12
    assert result["requests"]["blank"] == 0
    assert result["controls"]["B"]["ns"]["p99"] == (
        12_000_000_000 if replica == 2 else 1_100_000_000
    )
    serialized = json.dumps(result, allow_nan=False)
    assert '"slot"' not in serialized and '"marks"' not in serialized


@pytest.mark.parametrize("delta", (500_000_000, 500_000_001, -100_000_000))
def test_signed_nearest_rank_uses_unrounded_paired_warm_delta(delta):
    args = _session()
    # The marginal medians differ by -300 ms, unlike the paired median.
    for i, row in enumerate(args[1][1:]):
        a = 1_000_000_000 if i < 11 else 4_000_000_000
        row["A"]["ns"] = a
        row["B"]["ns"] = a + (delta if i < 12 else -300_000_000)
    result = report(*args)
    assert result["warm"]["delta_ns"]["p50"] == delta
    assert (
        result["warm"]["B"]["ns"]["p50"] - result["warm"]["A"]["ns"]["p50"]
        == -300_000_000
    )
    assert result["veto"] == (["warm_delta"] if delta > 500_000_000 else [])


@pytest.mark.parametrize("missing", (2, 3))
def test_started_without_marks_is_neither_silence_nor_an_rv377_difference(missing):
    args = _session()
    for row in args[1][-missing:]:
        row["marks"] = None
    result = report(*args)
    overall = result["overall"]
    assert overall["started"] == 24 and overall["delivered"] == 24 - missing
    assert overall["started_without_marks_on_valid_rates"] == missing
    assert overall["rv377"]["missing_actual"] == missing
    assert result["veto"] == (["coverage"] if missing == 3 else [])


def test_no_launch_is_saturation_even_with_23_deliveries():
    args = _session()
    args[1][-1].update(marks=None, started=False, probe_ns=None)
    result = report(*args)
    assert result["overall"]["started_without_marks"] == 0
    assert result["overall"]["probe_ns"]["n"] == 23
    assert result["veto"] == ["saturation"]


def test_all_previous_components_compared_even_when_they_remain_present():
    args = _session()
    fields = ("core", "peaks", "rates", "literal", "pair")
    for row, field in zip(args[1], fields):
        row["equal"][field] = False
    result = report(*args)
    assert result["overall"]["changed"] == 5
    assert result["overall"]["differences"] == dict.fromkeys(fields, 1)
    assert set(result["veto"]) == {"changed_" + k for k in fields}


def test_a_lost_pair_and_a_gained_literal_on_one_row_do_not_cancel():
    args = _session()
    r = args[1][-1]
    r["A"]["literal"] = False
    r["B"]["pair"] = False
    r["equal"].update(pair=False, literal=False)
    result = report(*args)
    overall = result["overall"]
    assert overall["changed"] == 1
    assert overall["lost"]["pair"] == overall["gained"]["literal"] == 1
    assert set(result["veto"]) == {"changed_literal", "changed_pair"}


def test_stable_prior_absence_is_preserved_and_not_an_invalid_pair():
    args = _session()
    row = args[1][0]
    for arm in "AB":
        row[arm].update(base=False, rates=False, literal=False, pair=False)
    row["marks"] = None
    args[3][row["slot"]] = None
    result = report(*args)
    assert result["veto"] == []
    assert result["cold"]["rv377"]["both_absent"] == 1
    assert result["cold"]["started_without_marks"] == 1
    assert result["cold"]["started_without_marks_on_valid_rates"] == 0


@pytest.mark.parametrize("reference", ([1, 4, 3, 0], None))
def test_rv377_disagreement_including_measurement_with_no_reference(reference):
    args = _session(2)
    args[3][args[1][-1]["slot"]] = reference
    assert report(*args)["veto"] == ["rv377"]


@pytest.mark.parametrize("arm", "AB")
@pytest.mark.parametrize(
    "failure", ("invalid", "busy", "deadline", "failed", "cancelled")
)
def test_unusable_reply_is_retained_but_never_paired(arm, failure):
    args = _session()
    row = args[1][0]
    if failure == "invalid":
        row[arm]["invalid"] = True
    else:
        row[arm].update(
            status=failure, base=False, rates=False, literal=False, pair=False
        )
    row["equal"] = None
    if arm == "B":
        row["marks"] = None
    result = report(*args)
    cold = result["cold"]
    assert cold["unknown"] == 1 and cold["changed"] == cold["same"] == 0
    assert cold["delta_ns"] == dict(n=0, p50=None, p95=None, p99=None)
    assert result["overall"]["delta_ns"]["n"] == 23
    assert result["veto"] == [failure]
    assert cold[arm]["rpc"]["ok" if failure == "invalid" else failure] == 1
    assert cold[arm]["ns"]["p50"] == row[arm]["ns"]
    assert cold[arm]["invalid"] == int(failure == "invalid")
    other = "B" if arm == "A" else "A"
    for key in ("base", "rates", "literal", "pair"):
        assert cold[arm][key] == 0
        assert cold[other][key] == 1
        assert result["overall"][arm][key] == 23
        assert result["overall"][other][key] == 24
        assert result["overall"]["gained"][key] == result["overall"]["lost"][key] == 0


@pytest.mark.parametrize("arm", "AB")
@pytest.mark.parametrize("status", ("busy", "deadline", "failed", "cancelled"))
def test_transport_error_cannot_also_describe_a_malformed_message(arm, status):
    args = _session()
    row = args[1][-1]
    row[arm].update(status=status, base=False, rates=False, literal=False, pair=False)
    row["equal"] = None
    if arm == "B":
        row["marks"] = None
    assert report(*args)["veto"] == [status]
    row[arm]["invalid"] = True
    with pytest.raises(Invalid, match="^rv394_arm$"):
        report(*args)


@pytest.mark.parametrize(
    "mutation,reason",
    [
        (lambda r: r.update(slot=False), "order"),
        (lambda r: r.update(order="AB"), "order"),
        (lambda r: r.update(extra="synthetic sentinel"), "order"),
        (lambda r: r["B"].update(ns=True), "arm"),
        (lambda r: r["B"].update(ns=0), "arm"),
        (lambda r: r["A"].update(pair=1), "arm"),
        (lambda r: r["A"].update(status="synthetic sentinel"), "arm"),
        (lambda r: r["B"].update(unexpected=None), "arm"),
        (lambda r: r["A"].update(base=False), "arm"),
        (lambda r: r["B"].update(rates=False), "arm"),
        (lambda r: r["A"].update(rates=False, literal=False), "arm"),
        (lambda r: r["B"].update(status="failed"), "arm"),
        (lambda r: r.update(equal=None), "equal"),
        (lambda r: r["B"].update(invalid=True), "equal"),
        (lambda r: r["equal"].update(peaks=1), "equal"),
        (lambda r: r["equal"].pop("pair"), "equal"),
        (lambda r: r["equal"].update(other=True), "equal"),
        (lambda r: r["B"].update(pair=False), "parity"),
        (lambda r: r.update(started=1), "probe"),
        (lambda r: r.update(started=False, marks=None), "probe"),
        (lambda r: r.update(started=False, probe_ns=None), "probe"),
        (lambda r: r.update(probe_ns=0), "probe"),
        (lambda r: r.update(probe_ns=True), "probe"),
        (lambda r: r.update(probe_ns=r["B"]["ns"] + 1), "probe"),
        (lambda r: r.update(probe_ns=None), "probe"),
        (lambda r: (r["B"].update(invalid=True), r.update(equal=None)), "probe"),
        (
            lambda r: (
                r["B"].update(rates=False, literal=False, pair=False),
                r["equal"].update(rates=False, literal=False, pair=False),
            ),
            "probe",
        ),
    ],
)
def test_reject_inconsistent_final_receipt(mutation, reason):
    args = _session()
    mutation(args[1][-1])
    with pytest.raises(Invalid, match=f"^rv394_{reason}$"):
        report(*args)


@pytest.mark.parametrize(
    "bad",
    [
        [False, 0, 0, 0],
        [0, 0, 0, 0.0],
        [0, 1, 0, 0],
        [0, 0, 0],
        [2, 0, 1, 5],
        [1, 0, 1, 1],
        [2, 1, 1, 2],
        [2, 0, 0, 1],
        [2, -1, 0, 0],
        [1, 0, 4, 0],
        (0, 0, 0, 0),
        0,
        False,
        "synthetic sentinel",
    ],
)
@pytest.mark.parametrize("field", ("expected", "marks"))
def test_marks_and_rv377_share_one_closed_domain(bad, field):
    args = _session()
    if field == "expected":
        args[3][0] = bad
    else:
        args[1][0]["marks"] = bad
    with pytest.raises(Invalid, match=f"^rv394_{field}$"):
        report(*args)


@pytest.mark.parametrize(
    "change",
    [
        lambda s, r, e: e.pop(0),
        lambda s, r, e: e.update({False: e.pop(0)}),
        lambda s, r, e: e.update({47: None}),
        lambda s, r, e: r.reverse(),
        lambda s, r, e: r.pop(),
        lambda s, r, e: r.append(r[0]),
        lambda s, r, e: r[0].update(slot=r[-1]["slot"]),
        lambda s, r, e: setattr(s[0], "slot", s[1].slot),
        lambda s, r, e: setattr(s[0], "request", 1),
        lambda s, r, e: setattr(s[0], "request", False),
    ],
)
def test_population_and_expected_cannot_skip_rebind_or_add_a_slot(change):
    s, r, _, e = _session()
    change(s, r, e)
    with pytest.raises(Invalid, match="^rv394_(population|expected|order)$"):
        report(s, r, 1, e)


@pytest.mark.parametrize("replica", (0, True, 1.0, 2, 3))
def test_wrong_replica_cannot_replay_the_forward_calendar(replica):
    s, r, _, e = _session()
    with pytest.raises(Invalid, match="^rv394_(population|order)$"):
        report(s, r, replica, e)


def test_a_formula_in_a_control_stays_a_control_even_if_rv377_agrees():
    samples, rows, replica, expected = _session()
    for row, codes in zip(
        rows[1:6:2], ([2, 0, 1, 2], [2, 0, 2, 4], [1, 4, 3, 0]), strict=True
    ):
        expected[row["slot"]] = codes
        row.update(marks=codes.copy(), probe_ns=row["B"]["ns"])
    result = report(samples, rows, replica, expected)
    assert result["veto"] == []
    assert result["requests"]["n"] == result["controls"]["n"] == 12
    assert result["controls"]["blank"] == 9
    assert result["controls"]["surface"] == dict(
        initial=2, caution=1, formula=1, infinitive=1
    )
    assert result["requests"]["surface"]["formula"] == 12
    assert result["overall"]["surface"]["formula"] == 13


def test_no_valid_cold_or_warm_reply_is_not_a_zero_cost_measurement():
    args = _session()
    for row in args[1]:
        row["A"].update(invalid=True)
        row["B"].update(
            status="deadline", base=False, rates=False, literal=False, pair=False
        )
        row.update(equal=None, started=False, marks=None, probe_ns=None)
    result = report(*args)
    assert result["veto"] == ["deadline", "invalid", "saturation", "coverage"]
    assert result["overall"]["unknown"] == 24
    assert result["overall"]["A"]["invalid"] == 24
    assert result["overall"]["B"]["rpc"]["deadline"] == 24
    assert (
        result["warm"]["delta_ns"]
        == result["overall"]["probe_ns"]
        == dict(n=0, p50=None, p95=None, p99=None)
    )


def test_both_absent_cannot_be_reported_as_a_changed_component():
    args = _session()
    row = args[1][-1]
    for arm in "AB":
        row[arm].update(pair=False)
    row["equal"]["pair"] = False
    with pytest.raises(Invalid, match="^rv394_parity$"):
        report(*args)


def test_partial_wire_response_is_observed_but_does_not_add_reader_coverage():
    pytest.importorskip("grpc")
    pytest.importorskip("google.protobuf")
    from parallel_uds import _arm as project
    from test_private_spanish_uds import reply

    # A malformed pair leaves three positive flags in the original receipt.
    msg = reply()
    msg.wake_replay.spanish_pair.plain.ClearField("address")
    raw, layers = project(SimpleNamespace(samples=5120), "ok", 900_000_000, msg)
    assert layers is None and raw["invalid"] and not raw["pair"]
    assert raw["base"] and raw["rates"] and raw["literal"]
    args = _session()
    args[1][-1].update(B=raw, marks=None, equal=None)
    result = report(*args)
    assert result["veto"] == ["invalid"]
    warm = result["warm"]
    assert warm["B"]["invalid"] == warm["unknown"] == 1
    assert warm["started_without_marks_on_valid_rates"] == 0
    assert warm["B"]["rpc"]["ok"] == warm["B"]["ns"]["n"] == 23
    assert all(warm["B"][k] == 22 for k in ("base", "rates", "literal", "pair"))
    assert raw["base"] and raw["rates"] and raw["literal"]
