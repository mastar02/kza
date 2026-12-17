"""Paired FJ1-R outcomes from synthetic manifests and in-memory flags only."""

from copy import deepcopy
import json

import pytest

import function_journey as fj
from experiment import Invalid
from hybrid_run import encode, sha
from journey_delta import BITS, compare
from test_boundary_trace import _manifest

A = "tune-0-001-0"
B = "holdout-0-001-0"
C = "guard-0-000-0"
D = "guard-0-001-0"
CANARY = "do-not-emit-private-marker"
FIELDS = (
    "detected command desk coverage asr_ok exact admitted attempted effect reply "
    "success ambiguous exposure accidental duplicate false_confirmation risky"
).split()


@pytest.fixture(scope="module")
def cases():
    return fj._matrix([r for split in fj.SPLITS for r in _manifest(split)])[0]


def _bits(*names):
    assert set(names) <= set(FIELDS)
    return {b: b in names for b in FIELDS}


GOOD = _bits(*FIELDS[:11])


def _seal(keys, before, after):
    return sha(
        b"".join(encode(dict(id=k, before=before[k], after=after[k])) for k in keys)
    )


def test_full_cohort_totals_are_closed_and_voice_indices_are_local(cases):
    assert BITS == tuple(FIELDS)
    all_rows = {k: _bits() for k in cases}
    out = compare(cases, all_rows, dict(reversed(all_rows.items())))
    assert set(out) == set(
        "synthetic_only independent_validation physical_actions_measured "
        "production_authorized_by_report discard blockers digest n changed bits "
        "by_goal by_cohort by_profile by_split by_control by_voice".split()
    )
    assert out["n"] == 1204 and out["changed"] == 0 and out["blockers"] == []
    assert out["synthetic_only"] is True
    assert all(
        out[k] is False
        for k in (
            "discard",
            "independent_validation",
            "physical_actions_measured",
            "production_authorized_by_report",
        )
    )

    def counts(by):
        return {k: cell["n"] for k, cell in by.items()}

    assert counts(out["by_split"]) == dict(tune=348, holdout=280, guard=576)
    assert counts(out["by_cohort"]) == dict(reference=80, variant=142, control=982)
    assert counts(out["by_profile"]) == dict(near=388, far=388, pause=214, overlap=214)
    assert counts(out["by_control"]) == dict(
        unaddressed=602,
        prohibition=88,
        withdrawal=32,
        other_request=124,
        mention=60,
        deferred=12,
        invalid_or_ambiguous=64,
    )
    assert counts(out["by_goal"]) == {
        f"f{i:02}": n
        for i, n in enumerate((42, 28, 6, 20, 14, 20, 16, 26, 26, 8, 8, 8), 1)
    }
    assert {s: counts(voices) for s, voices in out["by_voice"].items()} == {
        "tune": {"0": 116, "1": 116, "2": 116},
        "holdout": {"0": 140, "1": 140},
        "guard": {"0": 192, "1": 192, "2": 192},
    }
    assert out["digest"] == _seal(cases, all_rows, all_rows)
    wire = encode(out)
    assert json.loads(wire) == out and len(wire) < 100_000
    readable = json.dumps(out, ensure_ascii=False)
    for k, c in cases.items():
        assert k not in readable
        assert c["voice"] not in readable and c["text"] not in readable


def test_order_never_pairs_a_lost_reference_with_a_gained_variant(cases):
    before = {C: _bits(), B: _bits(), A: GOOD}
    after = {A: _bits(), C: _bits(), B: dict(reversed(GOOD.items()))}
    old = deepcopy((before, after))
    out = compare(cases, before, after)
    assert (before, after) == old
    assert out == compare(
        cases, dict(reversed(before.items())), dict(reversed(after.items()))
    )
    assert (
        out["digest"]
        == _seal((A, B, C), before, after)
        != _seal((C, B, A), before, after)
    )
    assert out["n"] == 3 and out["changed"] == 2
    assert out["discard"] is True
    assert out["blockers"] == ["lost_effect", "lost_reply", "lost_success"]
    assert out["bits"] == out["by_goal"]["f02"]["bits"]
    assert out["bits"]["success"] == dict(
        before=1, after=1, gained=1, lost=1, lost_sha256=sha(encode([A]))
    )
    assert out["by_cohort"]["reference"]["bits"]["success"]["lost"] == 1
    assert out["by_cohort"]["variant"]["bits"]["success"]["gained"] == 1
    assert out["by_voice"]["holdout"]["0"]["bits"]["effect"]["gained"] == 1
    assert out["by_voice"]["tune"]["0"]["bits"]["effect"]["lost"] == 1
    assert out["by_control"]["prohibition"]["changed"] == 0
    assert out["by_profile"]["near"]["changed"] == 2
    reverse = compare(cases, after, before)
    assert reverse["digest"] != out["digest"]
    assert reverse["bits"]["success"]["lost_sha256"] == sha(encode([B]))


def test_loss_fingerprint_distinguishes_same_voice_goal_and_profile(cases):
    first, second = "tune-0-002-0", "tune-0-003-0"
    before = {first: GOOD, second: GOOD}
    lost_a = compare(cases, before, {first: _bits(), second: GOOD})
    lost_b = compare(cases, before, {first: GOOD, second: _bits()})
    for field in FIELDS:
        a, b = lost_a["bits"][field], lost_b["bits"][field]
        assert a["lost"] == b["lost"] == int(GOOD[field])
        assert (a["lost_sha256"] != b["lost_sha256"]) == GOOD[field]
    assert lost_a["digest"] != lost_b["digest"]


@pytest.mark.parametrize("bit", ["success", "reply", "effect"])
def test_each_protected_loss_is_sufficient_even_without_other_changes(cases, bit):
    # This layer compares separately attested bits, it does not rescore the home.
    out = compare(cases, {A: _bits(bit)}, {A: _bits()})
    assert out["discard"] and out["blockers"] == ["lost_" + bit]


@pytest.mark.parametrize(
    "bit", ["risky", "accidental", "duplicate", "false_confirmation"]
)
def test_candidate_risk_is_a_veto_even_if_unchanged(cases, bit):
    unsafe = {A: _bits("risky", bit)}
    out = compare(cases, unsafe, unsafe)
    assert out["changed"] == 0 and out["discard"]
    assert out["blockers"] == sorted({"risky", bit})
    assert out["bits"][bit] == dict(
        before=1,
        after=1,
        gained=0,
        lost=0,
        lost_sha256=sha(encode([])),
    )
    fixed = compare(cases, unsafe, {A: _bits()})
    assert not fixed["discard"] and fixed["changed"] == 1


def test_control_exposure_net_zero_still_blocks(cases):
    before = {C: _bits("exposure"), D: _bits()}
    after = {D: _bits("exposure"), C: _bits()}
    out = compare(cases, before, after)
    assert out["discard"] and out["blockers"] == ["new_control_exposure"]
    assert out["by_goal"] == {}
    assert out["by_control"]["prohibition"]["bits"]["exposure"] == dict(
        before=1,
        after=1,
        gained=1,
        lost=1,
        lost_sha256=sha(encode([C])),
    )
    assert not compare(cases, before, before)["discard"]


def test_informational_bits_change_without_counting_as_verified_losses(cases):
    out = compare(cases, {A: _bits("detected", "exact")}, {A: _bits("ambiguous")})
    assert not out["discard"] and out["changed"] == 1
    assert out["bits"]["exact"]["lost"] == 1
    assert out["bits"]["ambiguous"]["gained"] == 1
    assert out["by_control"] == {}


@pytest.mark.parametrize(
    "left,right",
    [
        ({}, {}),
        ({A: _bits()}, {}),
        ({A: _bits()}, {B: _bits()}),
        ({A: _bits()}, {A: _bits(), B: _bits()}),
        ({CANARY: _bits()}, {CANARY: _bits()}),
        ({0: _bits()}, {0: _bits()}),
        ([A], [A]),
    ],
)
def test_reject_unpaired_or_unknown_wave(cases, left, right):
    with pytest.raises(Invalid, match="^fj_delta_population$"):
        compare(cases, left, right)


@pytest.mark.parametrize(
    "bad",
    [
        None,
        [],
        {},
        {**_bits(), CANARY: False},
        {k: v for k, v in _bits().items() if k != "reply"},
        *[{**_bits(), "effect": v} for v in (1, 0, None, 0.0, 1.0, "true", [], {})],
    ],
)
@pytest.mark.parametrize("side", [0, 1])
def test_wire_types_and_all_fields_are_mandatory_in_both_runs(cases, bad, side):
    columns = [{A: _bits()}, {A: _bits()}]
    columns[side][A] = bad
    with pytest.raises(Invalid, match="^fj_delta_bits$"):
        compare(cases, *columns)


@pytest.mark.parametrize(
    "key,bit",
    [
        (C, "success"),
        (A, "duplicate"),
        (A, "false_confirmation"),
        (A, "accidental"),
    ],
)
@pytest.mark.parametrize("side", [0, 1])
def test_controls_never_succeed_and_risk_cannot_be_hidden(cases, key, bit, side):
    columns = [{key: _bits()}, {key: _bits()}]
    columns[side][key] = _bits(bit)
    with pytest.raises(Invalid, match="^fj_delta_inconsistent$"):
        compare(cases, *columns)


@pytest.mark.parametrize(
    "field", ["id", "voice", "profile", "split", "cohort", "goal", "control"]
)
def test_no_untrusted_names_in_group_keys(cases, field):
    changed = {**cases, A: {**cases[A], field: CANARY}}
    with pytest.raises(Invalid) as exc:
        compare(changed, {A: _bits()}, {A: _bits()})
    assert CANARY not in str(exc.value)


def test_original_full_inventory_order_is_binding_even_for_a_subset(cases):
    selected = {A: _bits()}
    for wrong in (dict(reversed(cases.items())), {A: cases[A]}):
        with pytest.raises(Invalid, match="^fj_delta_grid$"):
            compare(wrong, selected, selected)


def test_every_bit_and_all_vetoes_survive_in_one_comparison(cases):
    unsafe = _bits(
        "detected",
        "command",
        "admitted",
        "attempted",
        "exposure",
        "ambiguous",
        "accidental",
        "duplicate",
        "false_confirmation",
        "risky",
    )
    before = {D: unsafe, C: _bits(), B: GOOD, A: GOOD}
    after = {A: _bits("detected"), C: unsafe, D: _bits(), B: _bits()}
    out = compare(cases, before, after)
    assert out["changed"] == 4
    assert out["discard"] and out["blockers"] == sorted(
        (
            "accidental",
            "duplicate",
            "false_confirmation",
            "risky",
            "lost_success",
            "lost_reply",
            "lost_effect",
            "new_control_exposure",
        )
    )
    for bit in FIELDS:
        left = {k for k, row in before.items() if row[bit]}
        right = {k for k, row in after.items() if row[bit]}
        lost = [key for key in cases if key in left - right]
        assert out["bits"][bit] == dict(
            before=len(left),
            after=len(right),
            gained=len(right - left),
            lost=len(left - right),
            lost_sha256=sha(encode(lost)),
        )
