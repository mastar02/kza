"""WN14-S. Synthetic full-size WN12-S fixtures, no trained models or audio files."""

from copy import deepcopy
from dataclasses import replace
import json
import math

import pytest

from experiment import Invalid
from hybrid_run import encode, sha
import test_wake_events_score as fixture
import wake_fusion_score as s

ledger = fixture.ledger


def _vote(on, off):
    return (on, off, max(0.0, 1.0 - (on + off)))


ON = _vote(0.99, 0.0)
OFF = _vote(0.0, 0.99)
NONE = _vote(0.0, 0.0)
BELOW = _vote(0.0, math.nextafter(0.99, 0.0))


def _candidate(bank, *, ba15=(), fj1=(), wn4v=()):
    # The historical synthetic fixture uses rounded complements (0.01).
    # Keep its two original decisions with exact WN14 event complements.
    assert bank.before["wn4v"][31]["probs"][0] == 0.99
    return fixture._science(
        bank,
        ba15=[(0, OFF), *ba15],
        wn4v=[(31, ON), *wn4v],
        fj1=fj1,
    )


def _all(candidate):
    return dict.fromkeys(("direction", "events", "both"), candidate)


def test_full_grid_exact_minima_threshold_replication_and_privacy(ledger):
    bank, base = ledger
    candidates = dict(
        direction=_candidate(bank, ba15=[(1, (0.004, 0.994, 0.002)), (2, BELOW)]),
        events=_candidate(bank, ba15=[(1, _vote(0.006, 0.99)), (2, OFF), (48, ON)]),
        both=_candidate(bank, ba15=[(1, _vote(0.004, 0.99)), (2, BELOW)]),
    )
    inputs = [bank.before, bank.journey_rows, base, candidates]
    frozen = sha(encode(inputs))
    out = s.summarize(bank, base, base, candidates)
    assert frozen == sha(encode(inputs))
    assert all(clip.flags.writeable for *_, clip in bank.slots)
    assert out["synthetic_only"] is True
    assert out["independent_validation"] is out["production_authorized"] is False
    assert out["physical_actions_measured"] is False
    assert out["primary"] == "both" and out["threshold"] == 0.99
    assert out["blockers"] == [] and not out["discard"]
    assert (out["n"], out["closed"], out["missing"]) == (2740, 2567, 173)
    assert out["ready"] == base["ready"]
    rules = out["rules"]
    assert rules["events"]["blockers"] == ["ba15_exposed"]
    assert rules["events"]["totals"]["correct_complete"] == 4
    assert rules["both"]["totals"]["correct_complete"] == 3
    assert rules["both"]["net_gain"] == {"wn5": 1, "wn8": 1, "wn12": 1}
    assert rules["both"]["vs_wn5"] == rules["both"]["vs_wn12"]
    assert rules["both"]["vs_wn8"]["ba15"]["off_gained"] == [1]
    for name, n, eligible, controls, other, literal in (
        ("ba15", 1152, 128, 960, 64, 16),
        ("wn4v", 384, 32, 320, 32, 0),
        ("fj1", 1204, 110, 982, 112, 6),
    ):
        table = rules["both"]["vs_wn5"][name]
        assert table["total"]["n"] == n == eligible + controls + other
        assert table["on"]["n"] + table["off"]["n"] == eligible
        assert table["controls"]["n"] == controls
        assert table["other_requests"]["n"] == other
        assert table["literal"]["n"] == literal
        assert table["total"]["after"]["without_window"] == n - base["ready"][name]
        assert sum(r["n"] for r in table["by_control"].values()) == controls
    assert rules["direction"]["decisions_sha256"] == rules["both"]["decisions_sha256"]
    assert rules["events"]["decisions_sha256"] != rules["both"]["decisions_sha256"]
    expected = []
    historical = {("ba15", 0): "off", ("wn4v", 31): "on"}
    for part, rows in (*bank.before.items(), ("fj1", bank.journey_rows)):
        for i, row in enumerate(rows):
            old = historical.get((part, i))
            new = "off" if (part, i) == ("ba15", 1) else old
            closed = row["trace"]["result"] == "closed"
            expected.append([part, i, closed, old, old, old, new])
    assert len(expected) == 2740
    assert rules["both"]["decisions_sha256"] == sha(encode(expected))
    assert out["decisions_sha256"] == sha(
        encode({k: r["decisions_sha256"] for k, r in rules.items()})
    )
    blob = encode(out)
    for field in ("id", "text", "pcm_sha256", "voice"):
        assert encode(field).strip() + b":" not in blob
    for value in (bank.journey_rows[0]["id"], next(iter(bank.cases.values()))["text"]):
        assert encode(value).strip() not in blob
    # JSON arrays vs native tuples and a different insertion order cannot select the winner.
    reversed_keys = dict(reversed(list(candidates.items())))
    assert blob == encode(
        s.summarize(bank, base, base, json.loads(encode(reversed_keys)))
    )


def test_each_literal_loss_blocks_even_with_more_hits_and_other_losses(ledger):
    bank, _ = ledger
    wn8 = _candidate(bank, ba15=[(0, NONE), (1, OFF), (4, OFF)])
    wn12 = _candidate(bank, ba15=[(0, NONE)], fj1=[(2, OFF)])
    new = _candidate(bank, ba15=[(0, NONE), (2, OFF), (3, OFF), (5, OFF), (6, OFF)])
    report = s.summarize(bank, wn8, wn12, _all(new))
    both = report["rules"]["both"]
    assert both["net_gain"] == {"wn5": 3, "wn8": 2, "wn12": 3}
    assert both["vs_wn8"]["ba15"]["off_lost"] == [1, 4]
    assert both["vs_wn8"]["ba15"]["variants"]["lost"] == 1
    assert both["vs_wn12"]["fj1"]["off_lost"] == [2]
    assert report["discard"] and report["blockers"] == [
        "ba15_literal_loss_vs_wn5",
        "ba15_literal_loss_vs_wn8",
        "fj1_literal_loss_vs_wn12",
    ]


def test_other_loss_is_counted_but_does_not_create_an_extra_veto(ledger):
    bank, base = ledger
    ref = _candidate(bank, ba15=[(4, OFF)])
    new = _candidate(bank, ba15=[(1, OFF), (2, OFF)])
    report = s.summarize(bank, base, ref, _all(new))
    assert report["rules"]["both"]["vs_wn12"]["ba15"]["off_lost"] == [4]
    assert not report["discard"]


def test_separate_exposures_cuts_and_opposite_even_if_control_total_unchanged(ledger):
    bank, base = ledger
    ref = _candidate(bank, ba15=[(48, ON), (49, OFF)])
    new = _candidate(
        bank,
        ba15=[(1, OFF), (15, OFF), (16, OFF), (48, OFF), (50, ON)],
        fj1=[(18, OFF), (408, ON)],
    )
    report = s.summarize(bank, ref, base, _all(new))
    assert report["blockers"] == [
        "ba15_exposed",
        "ba15_incomplete_positive",
        "ba15_wrong_direction",
        "fj1_exposed",
    ]
    by = report["rules"]["both"]["vs_wn8"]
    assert by["ba15"]["by_control"]["negated"] == dict(
        n=192, before=2, after=2, introduced=1, resolved=1, retained=1
    )
    assert by["ba15"]["off"]["after"]["incomplete_positive"] == 1
    assert by["ba15"]["on"]["after"]["wrong_direction"] == 1
    assert by["fj1"]["by_control"]["other_request"]["introduced"] == 1
    assert by["fj1"]["other_requests"]["after"]["exposed"] == 1


def test_tying_just_one_reference_blocks_even_with_strict_gains_elsewhere(ledger):
    bank, base = ledger
    candidate = _candidate(bank, ba15=[(1, OFF)])
    report = s.summarize(bank, base, candidate, _all(candidate))
    assert report["rules"]["both"]["net_gain"] == {"wn5": 1, "wn8": 1, "wn12": 0}
    assert report["blockers"] == ["no_net_gain_vs_wn12"]


def test_two_successful_diagnostics_cannot_rescue_both(ledger):
    bank, base = ledger
    out = s.summarize(
        bank,
        base,
        base,
        dict(
            direction=_candidate(bank, ba15=[(1, OFF)]),
            events=_candidate(bank, ba15=[(2, OFF)]),
            both=_candidate(bank),
        ),
    )
    for name in ("direction", "events"):
        assert not out["rules"][name]["discard"]
        assert out["rules"][name]["net_gain"]["wn5"] == 1
    assert out["discard"] and set(out["blockers"]) == {
        "no_net_gain_vs_wn5",
        "no_net_gain_vs_wn8",
        "no_net_gain_vs_wn12",
    }


@pytest.mark.parametrize(
    ("arm", "part", "value", "reason"),
    [
        ("both", "ba15", _vote(0.01, 0.0), "wn14s_both"),
        ("both", "wn4v", _vote(0.0, 0.001), "wn14s_both"),
        ("both", "fj1", (0.0, 0.0, math.nextafter(1.0, 0.0)), "wn14s_both"),
        ("events", "ba15", (0.0, 0.99, 0.01), "wn14s_events"),
        ("direction", "fj1", (0.0, 0.0, 1 - 1e-8), "wn14s_sum"),
    ],
)
def test_individually_valid_science_cannot_substitute_masses(
    ledger, arm, part, value, reason
):
    bank, base = ledger
    candidates = _all(_candidate(bank))
    candidates[arm] = _candidate(bank, **{part: [(1, value)]})
    with pytest.raises(Invalid, match=reason):
        s.summarize(bank, base, base, candidates)


@pytest.mark.parametrize(
    ("fault", "reason"),
    [
        ("missing", "wn14s_rules"),
        ("extra", "wn14s_rules"),
        ("semantic", "wn14s_matrices"),
        ("wn5", "wn14s_baseline"),
        ("order", "wn7m_row"),
        ("slot", "wn8v_order"),
        ("absent", "wn5s_probs"),
        ("type", "wn7m_probs"),
        ("corrupt", "wn12s_rebuild"),
        ("nan", "wn5s_probs"),
    ],
)
def test_reject_unpaired_or_corrupt_inputs(ledger, fault, reason):
    bank, base = ledger
    ref = deepcopy(base)
    candidates = _all(base)
    if fault == "missing":
        del candidates["events"]
    elif fault == "extra":
        candidates["winner"] = ref
    elif fault == "semantic":
        ref["semantic_sha256"] = "0" * 64
    elif fault == "wn5":
        ref["journey_rows"][1]["wn5"] = (0.005, 0.0, 0.995)
        ref["journey"] = s.prior.journey.score.summarize(
            bank.cases, ref["journey_rows"]
        )
    elif fault == "order":
        ref["journey_rows"][:2] = reversed(ref["journey_rows"][:2])
    elif fault == "slot":
        bank = replace(bank, slots=[bank.slots[1], *bank.slots[1:]])
    elif fault == "absent":
        ref["observations"]["ba15"][-1]["probs"] = ON
    elif fault == "type":
        ref["journey_rows"][1]["wn6"] = [False, 0.0, 1.0]
    elif fault == "corrupt":
        ref["pairs"]["arms"]["alone"]["ba15"]["total"]["lost"] = False
    else:
        ref["observations"]["wn4v"][0]["probs"] = [math.nan, 0.0, 1.0]
    with pytest.raises(Invalid, match=reason):
        s.summarize(bank, base, ref, candidates)
