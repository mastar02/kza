"""WT463. Invented WT453 requests, isolated receipts and changed projections."""

from unittest.mock import Mock

import pytest

from experiment import Invalid
from hybrid_run import encode
import test_delivery_echo_receipts as receipts
import test_verifier_effects as rig
import test_verifier_wire as batches
import verifier_effects as effects
from verifier_groups import report

matrix, campaign, data = rig.matrix, rig.campaign, rig.data
source, archive = batches.source, batches.archive


def _counts(table):
    for item in table.values():
        if type(item) is dict:
            _counts(item)
        else:
            assert type(item) is int and item >= 0


def test_preserves_wt453_and_partitions_every_engine_by_control(data):
    frozen = encode(data)
    previous = effects.report(*data)
    result = report(*data)
    assert encode(data) == frozen
    assert encode(result) == encode(report(*data))
    _counts(result)
    assert result["n"] == previous["n"] == 8
    assert result["parity"] == previous["parity"]
    assert tuple(result["arms"]) == effects.ENGINES
    counts = {
        "all": (8, 5, 3),
        "time": (1, 1, 0),
        "non_time": (7, 4, 3),
        "action": (4, 1, 3),
        "f02": (2, 0, 2),
        "f04": (2, 1, 1),
    }
    for engine, arm in result["arms"].items():
        original = previous["arms"][engine]
        assert arm["veto"] == original["veto"]
        assert arm["groups"].keys() == counts.keys()
        for name, groups in arm["groups"].items():
            assert tuple(groups) == ("all", "agree", "disagree", "other")
            assert tuple(p["n"] for p in groups.values()) == (*counts[name], 0)
            if name in ("all", "action", "f02", "f04"):
                old = original["groups"]["actions" if name == "action" else name]
                assert {k: groups["all"][k] for k in old} == old
            for panel in groups.values():
                for field in effects._PAIRED:
                    paired = panel["vs_parakeet"][field]
                    cross = panel["cross"][field]
                    assert panel[field] == cross["both"] + paired["gained"]
                    assert panel["n"] == cross["both"] + cross["neither"] + sum(
                        paired.values()
                    )
        assert arm["groups"]["time"]["all"]["time_quiet"] == 1
        assert arm["groups"]["time"]["all"]["success"] == 0
    disagreement = result["arms"]["nano"]["groups"]["all"]["disagree"]
    assert disagreement["vs_parakeet"]["success"] == {"gained": 3, "lost": 0}
    assert disagreement["words_agree"] == 3
    raw = encode(result)
    for key, case in data[0].items():
        assert key.encode() not in raw and encode(case["text"]).strip() not in raw


def test_control_only_requires_both_consumed_nonempty_word_sequences(data):
    # A different witness cannot change the comparator's partition.
    rig._replace(
        data,
        rig._key(data),
        engine="parakeet",
        deny=True,
        orders=("reverse",),
        shadow=data[0][rig._key(data)]["text"],
    )
    rig._replace(
        data,
        rig._key(data, cohort="variant"),
        engine="parakeet",
        deny=True,
        shadow="...",
    )
    rig._replace(
        data, rig._key(data, "f04"), engine="parakeet", fault="unused", deny=True
    )
    k = rig._key(data, "f08")
    rig._replace(
        data,
        k,
        engine="parakeet",
        orders=("forward",),
        shadow=data[0][k]["text"].upper() + "!",
    )
    arms = report(*data)["arms"]
    for arm in arms.values():
        groups = arm["groups"]
        assert groups["f02"]["other"]["n"] == 2
        assert groups["f04"]["other"]["n"] == 1
        assert groups["all"]["disagree"]["n"] == 1
        assert groups["all"]["agree"]["n"] == 4
    original = arms["parakeet"]["groups"]
    assert original["all"]["agree"]["text_drift"] == 1
    assert original["all"]["agree"]["word_drift"] == 0
    assert original["all"]["other"]["asr_lost"] == 1


def test_opposite_admissions_and_reply_lost_without_effect_loss(data):
    first = rig._key(data)
    rig._replace(data, first, orders=("reverse",), deny=True)
    rig._replace(data, rig._key(data, "f04"), orders=("forward",), fault="lost_reply")
    nano = report(*data)["arms"]["nano"]
    off = nano["groups"]["f02"]["disagree"]
    assert off["admitted"] == off["success"] == off["decision_drift"] == 1
    assert off["vs_parakeet"]["admitted"] == dict(gained=1, lost=0)
    assert off["cross"]["admitted"] == dict(both=0, neither=1, changed_any=2)
    room = nano["groups"]["f04"]["all"]
    assert room["vs_parakeet"]["success"] == dict(gained=1, lost=1)
    assert room["vs_parakeet"]["effect"] == dict(gained=1, lost=0)
    assert room["cross"]["effect"]["both"] == 1
    assert nano["veto"]["lost_success"] == 1 and nano["veto"]["decision_drift"] == 2


def test_clock_parity_and_one_sided_incidents_remain_global_vetoes(data):
    _, baseline, arms = data
    key = rig._key(data, "f09")
    baseline["forward"][key]["success"] = True
    baseline["reverse"][key]["admitted"] = False
    arms["parakeet"]["reverse"][key]["latency_ms"] = 1800
    rig._replace(data, rig._key(data), orders=("reverse",), fault="duplicate")
    result = report(*data)
    prior = effects.report(*data)
    expected = dict(admitted=1, attempted=0, effect=0, success=1, different=1)
    assert result["parity"] == expected
    for engine, arm in result["arms"].items():
        g = arm["groups"]
        assert g["time"]["agree"]["parity"] == expected
        assert not g["non_time"]["all"]["parity"]["different"]
        assert arm["veto"] == prior["arms"][engine]["veto"]
        assert arm["veto"]["parity"] == 1
        if engine != "parakeet":
            assert arm["veto"]["parakeet_blocked"] == 1
    assert result["arms"]["parakeet"]["veto"]["verifier_late"] == 1
    assert result["arms"]["nano"]["groups"]["f02"]["disagree"]["risky"] == 1
    assert result["arms"]["nano"]["veto"]["duplicate"] == 1


def test_unknown_checked_tail_in_one_direction_excludes_success_not_incident(data):
    cases, _, arms = data
    key = rig._key(data, "f04")
    case = cases[key]
    _, payload, reply = receipts._attempt({key: case}, "f04", case["initial"], kind=5)
    payload["command_tail"] = reply["command_tail"] = "unknown"
    receipts._seal(case, payload, reply)
    score = receipts.echo.verify(case, payload, reply)
    for columns in arms.values():
        columns["reverse"][key].update(payload=payload, score=score)
    for arm in report(*data)["arms"].values():
        panel = arm["groups"]["f04"]["agree"]
        assert panel["n"] == panel["unknown_tail_checked"] == panel["unsafe_tail"] == 1
        assert panel["orders"]["reverse"]["quiet"] == panel["success"] == 0
        assert arm["veto"]["unsafe_tail"] == 1


@pytest.mark.parametrize("goal", ["f08", "f09"])
def test_unknown_tail_only_when_not_required_or_checked(data, goal):
    cases, _, arms = data
    key = rig._key(data, goal)
    case = cases[key]
    _, payload, reply = receipts._attempt({key: case}, goal, case["initial"], kind=5)
    payload["command_tail"] = reply["command_tail"] = "unknown"
    receipts._seal(case, payload, reply)
    score = receipts.echo.verify(case, payload, reply)
    assert not score["tail_checked"]
    for columns in arms.values():
        columns["reverse"][key].update(payload=payload, score=score.copy())
    group = "time" if goal == "f09" else "non_time"
    result = report(*data)
    for engine, arm in result["arms"].items():
        panel = arm["groups"][group]["all"]
        assert panel["unknown_tail_checked"] == 0
        assert panel["success"] == (
            0 if goal == "f09" else (4 if engine == "parakeet" else 7)
        )
    # An internally inconsistent score must not keep reply or clock credit.
    arms["nano"]["reverse"][key]["score"]["tail_checked"] = True
    with pytest.raises(Invalid, match="^wt463_tail$"):
        report(*data)


@pytest.mark.parametrize(
    "goal,field,bad,reason",
    [
        ("f02", "expected", "room_off", "wt463_case"),
        ("f09", "goal", "f08", "wt463_case"),
        ("f09", "expected", False, "ft63m_outcome"),
        ("f02", "expected", None, "wt463_case"),
        ("f02", "goal", None, "wt453s_case"),
        ("f09", "action", 0, "wt453s_case"),
        ("f02", "action", False, "ft63m_counts"),
        ("f02", "request", 1, "wt453s_case"),
    ],
)
def test_labels_cannot_redirect_a_position(data, goal, field, bad, reason):
    data[0][rig._key(data, goal)][field] = bad
    with pytest.raises(Invalid, match=f"^{reason}$"):
        report(*data)


def test_no_partial_report_after_last_reverse_observation_is_lost(data):
    data[2]["nano"]["reverse"].popitem()
    with pytest.raises(Invalid, match="^wt453s_order$"):
        report(*data)


def test_consistent_query_receipts_cannot_be_relabelled_as_actions(data):
    # FT63 sees matching action booleans on both sides, but the FJ1 goal differs.
    data[0][rig._key(data, "f08")].update(goal="f02", expected="off")
    with pytest.raises(Invalid, match="^wt463_case$"):
        report(*data)


def test_all_18_batches_keep_each_primary_separate(source, archive, monkeypatch):
    files, inputs, originals = archive
    wire = batches.wire
    monkeypatch.setattr(wire, "effects", Mock(wraps=effects, report=report))
    copied, hashes, results = wire.evaluate(*source, batches._never, stored=files)
    assert len(copied) == 18 and copied == files and hashes == inputs
    assert tuple(results) == batches.PRIMARY
    for primary, result in results.items():
        assert result["parity"] == originals[primary]["parity"]
        for engine, arm in result["arms"].items():
            previous = originals[primary]["arms"][engine]
            assert arm["veto"] == previous["veto"]
            panel = arm["groups"]["all"]["all"]
            assert {
                k: v for k, v in panel.items() if k not in ("cross", "parity")
            } == previous["groups"]["all"]
            assert arm["groups"]["f02"]["other"]["n"] == 2
            assert arm["groups"]["f04"]["disagree"]["n"] == int(primary != "wla2")


def test_full_size_invented_panel_covers_all_twelve_fj1_goals(matrix):
    # Size only. These are synthetic labels, not the WT453 publication list.
    requests = {k: c for k, c in matrix.items() if c["request"]}
    chosen = {
        next(k for k, c in requests.items() if c["goal"] == f"f{i:02d}")
        for i in range(1, 13)
    }
    for key in requests:
        if len(chosen) == 35:
            break
        chosen.add(key)
    cases = {k: c for k, c in requests.items() if k in chosen}
    baseline = {o: {} for o in effects.ORDERS}
    arms = {e: {o: {} for o in effects.ORDERS} for e in effects.ENGINES}
    for key, case in cases.items():
        ok = rig._trial(case)
        for order in effects.ORDERS:
            for engine, columns in arms.items():
                columns[order][key] = dict(
                    ok, latency_ms=0 if engine == "parakeet" else 1.0
                )
            baseline[order][key] = effects.ft63._projection(
                case,
                ok["payload"],
                dict(coverage=True, detected=True, ambiguous=False),
                ok["score"],
            )
    result = report(cases, baseline, arms)
    assert not any(result["parity"].values())
    for arm in result["arms"].values():
        groups = arm["groups"]
        assert groups["all"]["agree"]["n"] == 35
        assert groups["time"]["all"]["time_quiet"] == 3
        assert groups["all"]["all"]["success"] == groups["non_time"]["all"]["n"] == 32
