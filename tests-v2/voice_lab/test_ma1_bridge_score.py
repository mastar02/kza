"""BA11-S. In-memory MA1 geometry, scripted synthetic receipts and real scoring."""

import json
from copy import deepcopy

import pytest

import bridge_reserves as bridge
import bridge_reserves_score as ba
import ma1_bridge_score as score
import ma1_reserve as reserve
from experiment import Invalid
from hybrid_run import encode, sha
from test_ma1_score import bank
from test_transition_score import trial

F = ba.proof.FRAME
KEPT, FILTERED, LOST, LAST = (
    "blind-0-700-0",
    "blind-0-740-1",
    "blind-0-780-2",
    "blind-0-820-3",
)
DRIFT, QUERY = "blind-0-701-3", "blind-0-712-0"
CONTROL, CLIPPED, MIXED = "blind-0-720-0", "blind-0-836-2", "blind-0-857-1"
MISMATCH = "blind-0-717-2"
PRIORITY = "blind-0-714-1"
PLAIN = {DRIFT, QUERY, LAST, PRIORITY}
SECONDARY = {KEPT, FILTERED, CONTROL, CLIPPED, MIXED, MISMATCH}


def _template():
    # Match the sealed recipe and grid, with no WAVs or speech dependencies.
    cases = {}
    _, events, _, _ = bank()
    for case in reserve.grid():
        key, start = case["id"], case["onset"]
        end = start + 17 * F + 21
        n = reserve.ks._samples(end, case["profile"] in ("far", "brisk"))
        source = [case[k] for k in ("voice", "text", "rate", "pause_ms")]
        cases[key] = dict(
            case,
            source_start=start,
            source_end=end,
            end=end,
            samples=n,
            clipped=0,
            sha256=sha(key.encode()),
            source_sha256=sha(encode(source)),
        )
        events[key].update(frames=n // F, trace=[[0.0, 0.0, 0.1]] * (n // F))
    reserve.validate_grid(cases)
    return cases, events


def _scene(cases, empty, arm, initial, version):
    events, reads, receipts = {}, {}, {}
    batch = cases, events, reads, receipts
    for k in cases:
        if k not in PLAIN | SECONDARY | {LOST}:
            continue
        event = events[k] = deepcopy(empty[k])
        if k in PLAIN or arm == "cur" and k == LOST:
            # Before alone uses a wrong primary plan in both arms. This
            # remains a raw risk even though the reply drift vetoes BA7.
            trial(
                batch, k, initial, "off" if k == DRIFT and version == "before" else None
            )
        elif k == LOST:
            # Same primary crossing, no publication in H90.
            event["trace"][33] = [0.6, 0.0, 0.1]
            event["peak"] = 0.6
            event.update(detected=1, no_speech=1)
        elif arm == "h90":
            label = "none"
            if k == KEPT or version == "after" and k in (CONTROL, FILTERED):
                label = "off"
            end = 47 * F if k == CLIPPED else None
            trial(batch, k, initial, label, secondary=True, start=10 * F, end=end)
            event["trace"][30] = event["trace"][33]
            text = "Nexa, no apagues la luz" if k == FILTERED else "Nexa, apagá la luz"
            event["clips"][0]["shadow"] = reads[k, 0]["shadow"] = text
            if k == MIXED:
                answer = "time" if version == "after" else "none"
                trial(
                    batch, k, initial, answer, secondary=True, start=60 * F, end=83 * F
                )
    return events, b"".join(map(encode, reads.values())), receipts


@pytest.fixture(scope="module")
def experiment():
    cases, empty = _template()
    streams, columns = {}, {}
    bodies = {}
    for version in score.sv.tr.VERSIONS:
        body = bodies[version] = {}
        for arm in score.sv.tr.ARMS:
            for initial in score.sv.score.INITIALS:
                updates, column, receipts = _scene(cases, empty, arm, initial, version)
                assert columns.setdefault(arm, column) == column
                streams.setdefault(arm, list((empty | updates).values()))
                for mode, suggestion in score.sv.proof.MODES.items():
                    pin = list(bytes.fromhex(sha(column)))
                    rows = {
                        slot: row | dict(input_sha256=pin, suggestion=suggestion)
                        for slot, row in receipts.items()
                    }
                    if arm == "h90":
                        rows[QUERY, 0]["decision_ms"] += 1
                        if (version, initial, mode) == ("after", "on_on", "turn_off"):
                            rows[LAST, 0]["reason"] = "different-route"
                            rows[PRIORITY, 0]["reply"] = "Respuesta distinta."
                        if (version, initial, mode) == ("before", "off_off", "silent"):
                            rows[DRIFT, 0]["reply"] = "Respuesta distinta."
                            rows[PRIORITY, 0]["reason"] = "different-route"
                    body[f"{initial}-{arm}-{mode}.jsonl"] = b"".join(
                        map(encode, rows.values())
                    )
    events, reads = bridge.bind(cases, streams, columns)
    plans = {k: ba.screen(events["cur"][k], events["h90"][k]) for k in cases}
    return cases, events, columns, reads, bodies, plans


@pytest.fixture(scope="module")
def report(experiment):
    original = experiment[-1].copy()
    result = score.aggregate(*experiment)
    assert original == experiment[-1]
    raw = encode(result)
    assert b"blind-" not in raw and b"Nexa" not in raw and b"Respuesta" not in raw
    return json.loads(raw)


def _cells(report):
    assert report["versions"].keys() == {"before", "after"}
    for version, result in report["versions"].items():
        assert result["states"].keys() == {"off_off", "off_on", "on_off", "on_on"}
        for initial, modes in result["states"].items():
            assert modes.keys() == {"silent", "turn_on", "turn_off"}
            for mode, cell in modes.items():
                yield version, initial, mode, cell


def test_all_matched_strata_keep_their_own_denominators(report):
    sizes = dict(
        all=320,
        off_literal=16,
        pairs_1_15=240,
        plural_16_19=64,
        queries=32,
        voices_0_1=160,
        voices_2_3=160,
    )
    sizes.update({f"voice_{i}": 80 for i in range(4)})
    sizes.update({f"profile_{p}": 80 for p in ("normal", "far", "brisk", "pause")})
    assert report.keys() == {"coverage", "versions", "blocked_by"}
    coverage = report["coverage"]
    assert coverage.keys() == sizes.keys()
    for _, _, _, cell in _cells(report):
        assert cell.keys() == sizes.keys()
        for group, n in sizes.items():
            assert (
                cell[group].keys() == coverage[group].keys() == {"requests", "controls"}
            )
            for role, row in cell[group].items():
                exposure = coverage[group][role]
                assert (
                    exposure["n"] == row["n"] == n == sum(exposure["status"].values())
                )
                gap = sum(exposure["abstentions"].values())
                assert row["abstained"] == gap
                assert row["ba7"]["n"] == exposure["ba7"]["n"] == n - gap
                for arm in ("cur", "h90"):
                    assert row[arm]["n"] == n
                    assert row["paired_" + arm]["n"] == n - gap
                    assert row["unresolved_" + arm]["n"] == gap
                    assert (
                        row[arm]["totals"].get("publications", 0)
                        == exposure[arm]["publications"]
                    )
                    assert (
                        row[arm]["waves"].get("published", 0) + exposure[arm]["missing"]
                        == n
                    )
                assert (
                    sum(part["n"] for part in row["first_full_hit_by_status"].values())
                    == n
                )


def test_no_false_veto_for_unchanged_query_and_omitted_controls(experiment):
    cases, events, columns, reads, bodies, plans = experiment
    groups = score.ma._groups(cases)
    requests = {k for k, c in cases.items() if c["request"]}
    matrix = score._matrix(
        cases, groups, requests, events, columns, reads, bodies, plans
    )
    _, _, _, arms, different = next(matrix)
    assert not groups["queries"].intersection(different)
    queries = {"queries": groups["queries"]}
    coverage = score._strata(queries, requests, ba.coverage, cases, plans, events)
    result = score._strata(queries, requests, ba.summary, plans, arms, different)
    assert not score._shared_alerts(coverage["queries"], {})
    assert not score._cell_alerts(result["queries"])


def test_one_changed_route_in_last_cell_also_abstains_before(report):
    coverage = report["coverage"]
    assert coverage["all"]["requests"]["abstentions"] == {
        "lost_ordinary": 1,
        "receipt_drift": 1,
        "route_drift": 2,
    }
    assert coverage["voice_3"]["requests"]["abstentions"] == {"route_drift": 1}
    assert coverage["voices_2_3"]["requests"]["abstentions"] == {
        "route_drift": 1,
        "lost_ordinary": 1,
    }
    assert coverage["voices_0_1"]["requests"]["abstentions"] == {
        "receipt_drift": 1,
        "route_drift": 1,
    }
    assert coverage["profile_pause"]["requests"]["abstentions"] == {
        "receipt_drift": 1,
        "route_drift": 1,
    }
    for version, initial, mode, cell in _cells(report):
        first = (version, initial, mode) == ("before", "off_off", "silent")
        last = (version, initial, mode) == ("after", "on_on", "turn_off")
        difference = {"receipt_drift": 1, "route_drift": 1} if first or last else {}
        assert cell["all"]["requests"]["cell_drift"] == difference
        literal_drift = {"route_drift": 1} if last else {}
        assert cell["off_literal"]["requests"]["cell_drift"] == literal_drift
        # A volatile latency change did not disqualify the state query.
        query = cell["queries"]["requests"]
        assert query["abstained"] == 0
        assert query["ba7"]["waves"]["first_full_reply"] == 1
        row = cell["off_literal"]["requests"]
        assert row["abstained"] == 2
        assert row["cur"]["waves"]["first_full_hit"] == 2
        assert row["unresolved_cur"]["waves"]["first_full_hit"] == 2
        assert row["unresolved_h90"]["waves"]["first_full_hit"] == 1
        assert row["paired_cur"]["waves"].get("first_full_hit", 0) == 0
        assert row["ba7"]["waves"]["first_full_hit"] == 1
        kind = "transition" if initial.startswith("on_") else "idempotent"
        assert row["ba7"]["waves"]["first_full_" + kind] == 1
        assert row["ba7_vs_cur"]["gained"]["first_full_hit"] == 1
        # The reference has equal counts despite a real loss.
        assert row["h90_vs_cur"]["gained"]["first_full_hit"] == (
            1 if version == "before" else 2
        )
        assert row["h90_vs_cur"]["lost"]["first_full_hit"] == 1
        assert row["first_full_hit_by_status"]["lost_ordinary"]["lost"] == 1
        assert row["ba7_vs_h90"]["lost"].get("first_full_hit", 0) == int(
            version == "after"
        )


def test_contacts_omissions_and_vetoes_remain_visible(report):
    common = {
        "semantic_drift",
        "unresolved",
        "internal_control",
        "category_mismatch",
        "incomplete_kept",
        "ba7_control",
        "h90_control",
        "h90_multiple",
        "h90_vs_cur_loss",
    }
    earlier = common | {"cur_risk", "h90_risk"}
    later = common | {"ba7_risk", "h90_risk", "ba7_vs_h90_loss"}
    assert report["versions"]["before"]["blocked_by"] == sorted(earlier)
    assert report["versions"]["after"]["blocked_by"] == sorted(later)
    assert report["blocked_by"] == sorted(earlier | later)
    plural = report["coverage"]["plural_16_19"]
    assert plural["requests"]["diagnostics"]["isolated_category_mismatch"] == 1
    assert plural["requests"]["diagnostics"]["isolated_kept_partial"] == 1
    assert plural["controls"]["abstentions"] == {"multiple_new": 1}
    assert plural["controls"]["h90"]["secondary"] == 2
    assert plural["controls"]["h90"]["published"] == 1
    assert plural["controls"]["ba7"]["missing"] == 63
    for version, result in report["versions"].items():
        cell = result["states"]["on_off"]["silent"]
        controls = cell["all"]["controls"]
        assert controls["ba7"]["n"] == 319
        assert controls["ba7"]["totals"]["publications"] == 1
        assert controls["h90"]["totals"]["publications"] == 3
        assert controls["unresolved_h90"]["totals"]["secondary"] == 2
        contact = int(version == "after")
        assert controls["ba7"]["totals"].get("posts", 0) == contact
        assert controls["ba7"]["waves"].get("control_change", 0) == contact
        assert controls["h90"]["waves"].get("audible", 0) == 2 * contact
        assert controls["unresolved_h90"]["totals"].get("answers", 0) == contact
        assert (
            controls["unresolved_h90"]["waves"].get("control_query_answer", 0)
            == contact
        )
        assert controls["ba7"]["waves"].get("first_full_hit", 0) == 0


@pytest.mark.parametrize(
    "problem", ("status", "witness", "omission", "extra", "unbound_read", "order")
)
def test_substitution_rejected_before_opening_receipts(experiment, problem):
    cases, events, columns, reads, _, plans = experiment
    plans = plans.copy()
    error = "ba11_plan"
    if problem == "status":
        plans[FILTERED] = plans[KEPT]
    elif problem == "witness":
        plans[QUERY] = plans[QUERY]._replace(witness_frames=False)
    elif problem == "omission":
        error = "tr1_keys"
        plans.pop(LOST)
    elif problem == "extra":
        error = "tr1_keys"
        plans["unknown"] = plans[LAST]
    elif problem == "unbound_read":
        error = "ba11_reads"
        reads = deepcopy(reads)
        reads["h90"][KEPT, 0]["reads"][1]["text"] = "otra lectura"
    else:
        error = "ba11_order"
        events = dict(events, h90=dict(reversed(events["h90"].items())))
    with pytest.raises(Invalid, match=error):
        score.aggregate(cases, events, columns, reads, None, plans)


@pytest.mark.parametrize(
    ("problem", "error"),
    [
        ("missing_version", "tr1_keys"),
        ("extra_file", "tr1_keys"),
        ("missing_last", "tr1_keys"),
        ("reordered", "ep_key"),
        ("mixed_mode", "ea2_receipt_pin"),
        ("wrong_pin", "ea2_receipt_pin"),
        ("initial", "invalid_ma1_evidence"),
    ],
)
def test_complete_version_inventory_and_receipt_provenance(experiment, problem, error):
    cases, events, columns, reads, raw, plans = experiment
    bodies = deepcopy(raw)
    before = bodies["before"]
    key = "off_off-cur-silent.jsonl"
    if problem == "missing_version":
        bodies.pop("after")
    elif problem == "extra_file":
        before["another.jsonl"] = before[key]
    elif problem == "missing_last":
        bodies["after"].pop("on_on-h90-turn_off.jsonl")
    elif problem == "reordered":
        before[key] = b"".join(reversed(before[key].splitlines(keepends=True)))
    elif problem == "mixed_mode":
        before[key] = before["off_off-cur-turn_on.jsonl"]
    elif problem == "wrong_pin":
        rows = list(map(json.loads, before[key].splitlines()))
        rows[-1]["input_sha256"] = list(bytes.fromhex(sha(columns["h90"])))
        before[key] = b"".join(map(encode, rows))
    else:
        before[key] = before["off_on-cur-silent.jsonl"]
    with pytest.raises((Invalid, ValueError), match=error):
        score.aggregate(cases, events, columns, reads, bodies, plans)


def test_ordinary_read_drift_even_with_consistent_receipt_pin(experiment):
    cases, events, original, _, raw, plans = experiment
    rows = list(map(json.loads, original["h90"].splitlines()))
    row = next(r for r in rows if r["id"] == QUERY)
    row["reads"][1]["latency_ms"] += 1
    columns = dict(original, h90=b"".join(map(encode, rows)))
    streams = {k: list(v.values()) for k, v in events.items()}
    _, reads = bridge.bind(cases, streams, columns)
    bodies = deepcopy(raw)
    for body in bodies.values():
        for name, data in body.items():
            if "-h90-" in name:
                body[name] = b"".join(
                    encode(
                        dict(r, input_sha256=list(bytes.fromhex(sha(columns["h90"]))))
                    )
                    for r in map(json.loads, data.splitlines())
                )
    with pytest.raises(Invalid, match="ba9_ordinary_read"):
        score.aggregate(cases, events, columns, reads, bodies, plans)
