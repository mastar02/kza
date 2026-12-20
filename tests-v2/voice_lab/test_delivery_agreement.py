"""FT61-B. Fabricated BA1 wave geometry and typed read doubles only."""

from itertools import combinations

import pytest

import delivery_agreement as a
from experiment import Invalid
from hybrid_run import encode
import test_delivery_fence as fence
from test_transfer_projection import T, U, Y, result

matrix = fence.matrix
bank = fence.bank
inputs = fence.inputs
F = a.timing.F
OFF = dict(
    goal="f02",
    expected="off",
    control=None,
    request=True,
    room="escritorio",
    cohort="reference",
)
CONTROL = dict(
    goal=None,
    expected="none",
    control="withdrawal",
    request=False,
    room="escritorio",
    cohort="control",
)
EVENT = a.timing.Evidence(3, 5, 23, 3, None, None, 35)
CLOCK = dict(relation="overlap", tail="quiet", matched=True, tail_until=59 * F)
ENTRY = dict(end=59 * F, leading_cut=False, ambiguous=False)


def _read(text=T, lost=(), **fields):
    return a.pro.Read(result(text, **fields), frozenset(lost))


def _one(*votes, case=OFF, original=_read(), entry=ENTRY, clock=CLOCK, event=EVENT):
    return a._screen(
        [case], [entry], [event], [clock], [original], [[v] for v in votes]
    )


def test_earliest_window_is_exclusive_with_priority_and_no_probe_vote():
    for hit, category in (
        ((3, 3, 3), "primary"),  # inclusive threshold on multiple channels
        ((22, 0, 0), "primary"),
        ((23, 22, 1), "bank_only"),
        ((23, 23, 22), "probe_only"),
        ((23, 23, 23), "none"),
        ((None, None, None), "none"),
    ):
        e = EVENT._replace(primary=hit[0], bank=hit[1], probe=hit[2])
        f, _ = _one(_read(), event=e)
        assert a._support(e) == category
        assert f[category] == f["quiet"] == {0}
        assert bool(f["regular"]) == (category in ("primary", "bank_only"))
        assert bool(f["regular_corroborated"]) == (e.pulse_at() is not None)


@pytest.mark.parametrize(
    "other",
    [
        "empty",
        "truncated",
        _read(U, named=False),
        _read(fence.ON, intent="light_on"),
        _read(Y, room="living"),
        _read(Y, targeted=True, explicit_room=True),
        _read(Y, other_slots=True),
        _read(Y, percent=40, intent="brightness"),
        _read(
            Y,
            route="rejected",
            path="PATH_TYPE_REJECTED",
            accepted=False,
            intent="blocked",
            object=None,
            room=None,
            proposal=False,
            abstain=True,
            requires_veto=False,
        ),
    ],
)
def test_a_single_good_vote_does_not_repair_a_pair(other):
    for votes in [(_read(), other), (other, _read())]:
        f, native = _one(*votes)
        assert not f["closed"] and not f["regular"] and not native


def test_two_matching_unresolved_or_partial_reads_never_corroborate():
    unknown = _read(
        U,
        intent="blocked",
        route="rejected",
        path="PATH_TYPE_REJECTED",
        room=None,
        object=None,
        proposal=False,
        abstain=True,
        requires_veto=False,
    )
    for vote in ("empty", "truncated", unknown):
        f, native = _one(vote, vote)
        assert not native and not f["closed"]
    f, native = _one(None, None, event=None, clock={})
    assert not native and not f["closed"]


def test_only_same_typed_fields_needed_for_pair_and_utf8_is_stricter():
    good = _read()
    pair = _one(good, _read(Y), entry=dict(ENTRY, leading_cut=True, ambiguous=True))
    cell = a._cell(pair, {0}, set(), set(), True)
    assert cell["regular_corroborated"]["qualified"] == 1
    assert cell["native"]["regular"] == dict(
        classes={"compatible": 1},
        compatible_utf8=0,
        compatible_leading_cut=1,
        compatible_ambiguous=1,
    )
    assert cell["utf8"]["quiet"]["exposed"] == 0
    same = _one(good, good)
    assert same[0]["utf8"] == same[0]["native_utf8"] == {0}
    # Qualified equivalents are not identical typed votes. A room-qualified
    # request gets credit on its own, but cannot agree with an implicit one.
    explicit = _read(Y, targeted=True, explicit_room=True)
    f, n = _one(explicit, explicit)
    assert f["qualified"] == f["regular"] == {0} and not f["strict"]
    assert n == {0: "different"} and not f["regular_corroborated"]


def test_labels_never_choose_support_and_shared_loss_requires_the_same_marker():
    first = _read(T, ("no",))
    shared = _read(Y, ("no", "cancela"))
    ref, _ = _one(first, shared)
    control, _ = _one(first, shared, case=CONTROL)
    separate, _ = _one(first, _read(Y, ("cancela",)), case=CONTROL)
    for key in (
        "closed",
        "quiet",
        "regular",
        "regular_corroborated",
        "change",
        "light_change",
    ):
        assert ref[key] == control[key] == separate[key] == {0}
    assert control["uncredited_change"] == control["uncredited_light"] == {0}
    assert control["change_lost_marker"] == {0} and not separate["change_lost_marker"]
    assert ref["qualified"] == {0} and not control["qualified"]
    assert separate["change_marker_disagreement"] == {0}
    assert control["change_marker_disagreement"] == {0}
    assert not _one(first, first, case=CONTROL)[0]["change_marker_disagreement"]


@pytest.mark.parametrize(
    "original,entry,clock,expected",
    [
        (None, None, CLOCK, "no_delivery"),
        (_read(), dict(ENTRY, end=60 * F), CLOCK, "future_pcm"),
        (_read(), ENTRY, dict(CLOCK, relation="before"), "disjoint"),
        (_read(), ENTRY, dict(CLOCK, matched=False), "weak_overlap"),
        ("empty", ENTRY, CLOCK, "unreadable"),
        (_read(U, named=False), ENTRY, CLOCK, "unnamed"),
        (_read(U, accepted=False), ENTRY, CLOCK, "not_accepted"),
        (_read(fence.ON, intent="light_on"), ENTRY, CLOCK, "opposite"),
        (_read(Y, room="hall"), ENTRY, CLOCK, "different"),
        (_read(Y), ENTRY, CLOCK, "compatible"),
    ],
)
def test_turbo_requires_address_overlap_and_pcm_at_the_exact_cutoff(
    original, entry, clock, expected
):
    f, n = _one(_read(), original=original, entry=entry, clock=clock)
    assert n == {0: expected} and f["regular"] == {0}
    assert bool(f["regular_corroborated"]) == (expected == "compatible")


def test_future_turbo_cannot_change_any_comparison():
    entry = dict(ENTRY, end=60 * F)
    x = _one(_read(), entry=entry)
    y = _one(_read(), entry=entry, original=_read(fence.ON, intent="light_on"))
    assert x == y


def test_open_interval_or_different_tail_cannot_supply_the_first_quiet():
    f, n = _one(
        _read(), event=EVENT._replace(closed_at=None), clock=dict(CLOCK, tail="missing")
    )
    assert not f["closed"] and not n
    for state in ("continued", "unknown"):
        f, n = _one(_read(), clock=dict(CLOCK, tail=state))
        assert f["closed"] == {0} and not f["quiet"] and not n


def test_equal_totals_keep_individual_changes_in_both_directions():
    old, new = (_one(_read())[0] for _ in range(2))
    for key in tuple(new):
        new[key] = {1} if new[key] else set()
    paired = a._paired(old, new, {0, 1}, {0})
    for stage in paired.values():
        assert stage["short_only"]["qualified"] == stage["pause_only"]["qualified"] == 1
        assert stage["short_only"]["preserved"] == 1
        assert stage["pause_only"]["preserved"] == 0


def _stimulus(inputs):
    # Only acoustic likelihoods change. The original VAD and tail fixtures stay intact.
    for key, seq in inputs["frames"].items():
        if not any(f.vad for f in seq):
            continue
        i = next(j for j, x in enumerate(seq) if x.vad)
        tick = seq[i]._replace(primary=1.0) if i == 30 else seq[i]._replace(bank=1.0)
        inputs["frames"][key] = (*seq[:i], tick, *seq[i + 1 :])
    # One matching pair with different spelling and another that loses a name.
    cases = inputs["cases"]
    i = next(
        i
        for i, c in enumerate(cases.values())
        if c["goal"] == "f02" and c["cohort"] == "reference"
    )
    key = inputs["views"]["short"][i][0]["key"]
    nano = inputs["readings"]["nano"]
    inputs["readings"]["nano"] = (
        nano[0] | {key: dict(text=T, status="ok", tokens=None)},
        nano[1] | {key: dict(text=U, status="ok", tokens=None)},
    )


def test_all_groups_maintain_success_overlap_and_control_denominators(inputs):
    _stimulus(inputs)
    out = a.report(**inputs)
    raw = encode(out)
    assert len(raw) < a.stage.LIMIT
    assert all(
        x.encode() not in raw for x in (T, U, Y, fence.ON, next(iter(inputs["cases"])))
    )
    assert out["synthetic_only"] and not any(
        out[k]
        for k in (
            "repeats_are_independent",
            "physical_actions_measured",
            "production_authorized_by_report",
            "independent_validation",
        )
    )
    singles = sorted(inputs["readings"])
    pairs = {"+".join(p) for p in combinations(singles, 2)}
    assert (
        len(singles) == 6
        and len(pairs) == 15
        and set(singles) | pairs == out["arms"].keys()
    )
    assert {k: v["n"] for k, v in out["cohorts"].items()} == dict(
        request=222,
        control=982,
        reference=80,
        missed=90,
        off_literal=6,
        desk_off_literal=6,
        holdout=280,
        holdout_request=120,
        holdout_control=160,
    )
    for name, arms in out["arms"].items():
        assert arms.keys() == {"forward", "reverse"}
        for side in arms.values():
            for profile in ("short", "pause"):
                for group, cell in side[profile].items():
                    assert ("utf8" in cell) == (name in pairs)
                    quiet = cell["quiet"]
                    assert (
                        quiet["exposed"]
                        <= cell["closed"]["exposed"]
                        <= out["cohorts"][group]["n"]
                    )
                    assert (
                        sum(c["exposed"] for c in cell["by_support"].values())
                        == quiet["exposed"]
                    )
                    for key in ("exposed", "qualified", "change", "change_lost_marker"):
                        assert (
                            sum(
                                cell["by_support"][k][key]
                                for k in ("primary", "bank_only")
                            )
                            == cell["regular"][key]
                        )
                        assert (
                            cell["regular_corroborated"][key]
                            <= cell["regular"][key]
                            <= quiet[key]
                        )
                    assert cell["regular_corroborated"]["exposed"] == cell["native"][
                        "regular"
                    ]["classes"].get("compatible", 0)
                    for rule in ("regular", "quiet"):
                        assert (
                            sum(cell["native"][rule]["classes"].values())
                            == cell[rule]["exposed"]
                        )
                    for rule in ("quiet", "regular", "regular_corroborated"):
                        x = cell[rule]
                        assert (
                            x["strict"]
                            <= x["qualified"]
                            == x["preserved"] + x["additional"]
                        )
                        assert (
                            x["preserved"] + x["lost"]
                            == out["cohorts"][group]["success"]
                        )
                        if name in pairs:
                            assert cell["utf8"][rule]["exposed"] <= x["exposed"]
                        if group in ("control", "holdout_control"):
                            assert (
                                not x["qualified"]
                                and x["change"] == x["uncredited_change"]
                            )
    # The historical success is disjoint from the first clip. Its typed
    # proposal survives the acoustic filter but not the overlap requirement.
    x = out["arms"]["nano+turbo"]
    c = x["forward"]["short"]["off_literal"]
    assert c["regular"]["qualified"] == 4
    assert c["regular"]["preserved"] == 1 and c["regular"]["undetected"] == 1
    assert c["utf8"]["regular"]["qualified"] == 3
    assert c["native"]["regular"]["classes"] == dict(
        compatible=1, disjoint=1, future_pcm=1, no_delivery=1
    )
    strict = c["regular_corroborated"]
    assert strict["qualified"] == strict["additional"] == 1 and strict["lost"] == 1
    assert c["native"]["regular"]["compatible_leading_cut"] == 1
    assert (
        x["forward"]["short"]["control"]["regular_corroborated"]["uncredited_change"]
        == 1
    )
    assert x["reverse"]["short"]["off_literal"]["regular_corroborated"]["exposed"] == 0
    p = x["forward"]["paired"]["off_literal"]["regular"]
    assert p["short_only"]["qualified"] == p["pause_only"]["uncredited_change"] == 1
    assert (
        x["reverse"]["paired"]["off_literal"]["regular"]["short_only"]["qualified"] == 0
    )


def test_original_must_be_turbo_not_a_convenient_alternative(inputs):
    _stimulus(inputs)
    cases = inputs["cases"]
    k = next(
        k for k, c in cases.items() if c["goal"] == "f02" and c["cohort"] == "reference"
    )
    key = inputs["ledger"][k]["key"]
    col = inputs["native"]["turbo"][0] | {
        key: dict(text=fence.ON, status="ok", tokens=None)
    }
    inputs["native"]["turbo"] = col, col
    pin = a.pro.router.key(fence.ON)
    inputs["native_outcomes"][pin] = inputs["outcomes"][pin]
    out = a.report(**inputs)
    # Neither of these two readers has changed. Their own native votes agree
    # with the candidate, but Turbo's historical first observation does not.
    cell = out["arms"]["cohere+rnnte"]["forward"]["short"]["off_literal"]
    assert cell["regular"]["qualified"] == 4
    assert cell["native"]["regular"]["classes"]["opposite"] == 1
    assert not cell["regular_corroborated"]["qualified"]


@pytest.mark.parametrize(
    "fault",
    [
        "later_only",
        "missing_tail",
        "wrong_profile",
        "reordered",
        "other_engines",
        "edited_baseline",
        "different_turbo",
        "inconsistent_router",
        "unbound_frame",
        "foreign_outcome",
        "limit",
    ],
)
def test_incomplete_or_stale_evidence_is_not_a_failed_vote(inputs, monkeypatch, fault):
    short = inputs["views"]["short"]
    i = next(i for i, v in enumerate(short) if len(v) > 1)
    if fault == "later_only":
        short[i] = short[i][1:]
    elif fault == "missing_tail":
        inputs["tails"]["short"][i] = None
    elif fault == "wrong_profile":
        inputs["tails"]["short"][i] = inputs["tails"]["pause"][i]
    elif fault == "reordered":
        inputs["ledger"] = dict(reversed(inputs["ledger"].items()))
    elif fault == "other_engines":
        inputs["native"].pop("ctces")
    elif fault == "edited_baseline":
        inputs["baseline"].pop(next(iter(inputs["cases"])))
    elif fault == "different_turbo":
        primary = inputs["native"]["turbo"][0]
        inputs["native"]["turbo"] = (
            primary,
            primary
            | {next(iter(primary)): dict(text="otro", status="ok", tokens=None)},
        )
    elif fault == "inconsistent_router":
        inputs["native_outcomes"][a.pro.router.key(T)] = result(T, room="living")
    elif fault == "unbound_frame":
        frames = inputs["frames"]
        k = next(iter(frames))
        frames[k] = frames[k][:-1]
    elif fault == "foreign_outcome":
        inputs["outcomes"][a.pro.router.key("otro")] = result("otro")
    else:
        assert fault == "limit"
        monkeypatch.setattr(a.stage, "LIMIT", 1024)
    with pytest.raises(Invalid):
        a.report(**inputs)
