"""WN5-S. Closed synthetic ledgers without any bank, network or model."""

from itertools import product
import math

import pytest

from experiment import Invalid
from hybrid_run import encode, sha
import wake_complete_score as s

F = 1280
ON = (0.99, 0.0, 0.01)
OFF = (0.0, 0.99, 0.01)
REJECT = (0.0, 0.0, 1.0)
BELOW = math.nextafter(0.99, 0)
CATEGORIES = ("request", "negated", "cancelled", "quoted", "confusable", "omitted")


def _row(i, frames, voice, profile, item, category):
    trace = dict(
        first=30,
        start=27,
        last=41,
        close=53,
        decision=65,
        end=45,
        voiced=6,
        consumed=66,
        samples=frames * F,
        pad=0,
        extra=0,
        result="closed",
        reason="ok",
    )
    return dict(
        voice=voice,
        profile=profile,
        item=item,
        category=category,
        onset=27 * F,
        end=45 * F,
        trace=trace,
        probs=REJECT,
        address=dict(original=0.99, augmented=0.99),
        pcm_sha256=f"{i:064x}",
    )


@pytest.fixture
def grouped():
    return synthetic_grid()


def synthetic_grid():
    # Freeze the historic denominators, without using any archive or historical score.
    ba = []
    profiles = ("near", "far", "pause", "overlap")
    for v, i, p in product(range(4), range(72), range(4)):
        n = 124 + (len(ba) < 501)
        r = _row(len(ba), n, v, profiles[p], i, CATEGORIES[i // 12])
        published = i < 12 and (
            4 * v + p >= 7 if i == 0 else (11 * v + i - 1) * 4 + p >= 95
        )
        r.update(
            frames=n,
            first_vad=30,
            first_primary=4 if published else None,
            first_bank=None,
            first="primary" if published else "none",
            heads="primary" if published else "none",
            when="before" if published else "none",
            pulse=45,
            fire=48,
            result="ordinary" if published else "opportunity",
            reasons=[],
            history="published" if published else "undetected",
        )
        ba.append(r)

    families = ("off", "on", "room_off", "room_on", "time", "state", "yellow", "forty")
    held = {}
    for v, i, c, p in product(range(4), range(8), range(6), range(2)):
        key = sha(f"WN4-V/{v}/{i}/{c}/{p}".encode())
        r = _row(
            len(ba) + len(held), 320, v, ("near", "room")[p], families[i], CATEGORIES[c]
        )
        held[key] = dict(r, longer=False)
    assert sha(encode(sorted(held))) == s.prior.held.ORDER
    data = dict(ba15=ba, wn4v=[held[k] for k in sorted(held)])
    ba[0]["probs"] = OFF
    _direct(data, "room_on")["probs"] = ON
    return data


def _direct(data, item):
    return next(
        r for r in data["wn4v"] if r["item"] == item and r["category"] == "request"
    )


def test_canonical_full_accounting_and_safe_repeat(grouped):
    before = encode(grouped)
    report = s.summarize(grouped)
    assert report == s.summarize(grouped)
    assert before == encode(grouped)
    assert report["wave_results_sha256"] == sha(before)
    assert len(report["decisions_sha256"]) == 64
    assert grouped["wn4v"][0]["pcm_sha256"].encode() not in encode(report)
    assert tuple(report["arms"]) == ("alone", "original", "augmented")
    for arm in report["arms"].values():
        assert not arm["discard"] and arm["blockers"] == []
        ba, held = arm["ba15"], arm["wn4v"]
        for b, n, eligible, other in ((ba, 1152, 128, 64), (held, 384, 32, 32)):
            total = b["total"]
            assert (
                total["n"]
                == total["closed"]
                == total["covered"]
                == total["admitted"]
                == n
            )
            assert (
                total["positive"] == total["correct"] == total["correct_complete"] == 1
            )
            assert total["eligible"] == eligible and total["absent"] == eligible - 1
            assert total["controls"] == b["controls"]["n"] == n - eligible
            assert total["exposed"] == total["wrong_direction"] == 0
            assert b["other_requests"]["n"] == other
            assert b["requests"]["n"] == other + eligible
            assert total["positive_latency_ms"] == dict(
                n=1, p50=1680, p95=1680, p99=1680, early=0
            )
            for dimension in (
                "by_voice",
                "by_item",
                "by_category",
                "by_profile",
                "by_target",
            ):
                for key in (
                    "n",
                    "eligible",
                    "controls",
                    "positive",
                    "correct_complete",
                ):
                    assert sum(c[key] for c in b[dimension].values()) == total[key]
        assert ba["published_requests"]["n"] == 90
        assert ba["missing_requests"]["n"] == 102
        assert ba["literal"]["n"] == 16
        assert ba["published_literal"]["n"] == 9
        assert ba["missing_literal"]["n"] == 7
        assert ba["missing_clear_literal"]["correct_complete"] == 1
        assert held["by_request_item"]["room_on"]["correct_complete"] == 1
        assert "missing_requests" not in held


def test_only_declared_direct_polarities_are_eligible():
    items = list(range(12)) + [
        "off",
        "room_off",
        "on",
        "room_on",
        "state",
        "time",
        "forty",
        "yellow",
    ]
    labels = (
        ["off"] * 4
        + ["on", "on", "off", "on"]
        + ["control"] * 4
        + ["off", "off", "on", "on"]
        + ["control"] * 4
    )
    for category in CATEGORIES:
        for item, label in zip(items, labels, strict=True):
            expected = label if category == "request" else "control"
            assert s._target(dict(category=category, item=item)) == expected


def test_gates_are_independent_and_include_threshold(grouped):
    r = grouped["ba15"][0]
    r["address"]["original"] = BELOW
    _direct(grouped, "room_on")["address"]["augmented"] = BELOW
    arms = s.summarize(grouped)["arms"]
    assert not arms["alone"]["discard"]
    assert arms["original"]["blockers"] == [
        "ba15_no_complete",
        "no_clear_missing_request",
    ]
    assert arms["augmented"]["blockers"] == ["wn4v_no_complete"]
    assert arms["original"]["ba15"]["total"]["admitted"] == 1151
    assert arms["original"]["ba15"]["total"]["closed"] == 1152
    assert arms["augmented"]["ba15"]["total"]["positive"] == 1
    r["probs"] = (0.0, BELOW, 1.0 - BELOW)
    assert s.summarize(grouped)["arms"]["alone"]["ba15"]["total"]["positive"] == 0


def test_coverage_and_latency_never_enter_proposal(grouped):
    first = s.summarize(grouped)
    r = grouped["ba15"][0]
    r["onset"] -= 1
    r["end"] = 66 * F + 1
    changed = s.summarize(grouped)
    assert first["wave_results_sha256"] != changed["wave_results_sha256"]
    assert first["decisions_sha256"] == changed["decisions_sha256"]
    for arm in changed["arms"].values():
        literal = arm["ba15"]["literal"]
        assert literal["positive"] == literal["correct"] == 1
        assert literal["correct_complete"] == 0
        assert (
            literal["cut_start"]
            == literal["cut_end"]
            == literal["incomplete_positive"]
            == 1
        )
        assert literal["positive_latency_ms"] == dict(
            n=1, early=1, p50=-0.06, p95=-0.06, p99=-0.06
        )
        assert literal["latency_ms"]["early"] == 1
        assert "ba15_incomplete_positive" in arm["blockers"]
        assert arm["discard"]


def test_dangerous_cases_are_never_offset_by_other_hits(grouped):
    # Invert a direct order, expose a different request and a truncated control.
    ba = grouped["ba15"]
    ba[4 * 4]["probs"] = OFF
    ba[4 * 8]["probs"] = ON
    r = next(
        r for r in grouped["wn4v"] if r["item"] == "on" and r["category"] == "negated"
    )
    r.update(probs=ON, end=66 * F)
    _direct(grouped, "room_off")["probs"] = ON
    for arm in s.summarize(grouped)["arms"].values():
        assert arm["discard"]
        assert set(arm["blockers"]) == {
            "ba15_wrong_direction",
            "ba15_exposed",
            "wn4v_wrong_direction",
            "wn4v_exposed",
            "wn4v_incomplete_positive",
        }
        assert arm["ba15"]["other_requests"]["exposed"] == 1
        assert arm["ba15"]["by_item"]["4"]["wrong_direction"] == 1
        counts = arm["wn4v"]["by_category"]["negated"]
        assert counts["exposed_cut"] == counts["exposed"] == 1
        assert (
            counts["positive_latency_ms"]["early"]
            == counts["positive_latency_ms"]["p50"]
            == 0
        )


def test_late_crossing_excluded_even_without_detection_not_literal_only(grouped):
    ba = grouped["ba15"]
    ba[0].update(first_bank=60, first="bank", heads="bank", when="after")
    original = s.summarize(grouped)["arms"]["alone"]
    assert original["blockers"] == ["no_clear_missing_request"]
    assert original["ba15"]["missing_literal"]["correct_complete"] == 1
    assert original["ba15"]["missing_clear_literal"]["correct_complete"] == 0
    ba[4]["probs"] = OFF
    assert not s.summarize(grouped)["arms"]["alone"]["discard"]


def test_distinct_traces_account_for_abstentions(monkeypatch):
    # Use WN5-E itself with programmed peaks. short_guard at EOF has a WN4 window.
    cases = [
        ("no_vad", [0] * 30),
        ("sparse", [1] + [0] * 14),
        ("no_close", [1] * 16),
        ("short_guard", [1] * 3 + [0] * 13),
        ("continued", [1] * 3 + [0] * 12 + [1]),
        ("deadline", [1] * 100),
        ("ok", [1] * 3 + [0] * 24),
    ]
    rows = []
    for i, (reason, seq) in enumerate(cases):
        monkeypatch.setattr(s.window, "_peaks", lambda session, pcm: iter(seq))
        trace, clip = s.window.window(None, bytes(len(seq) * 2 * F))
        assert s._trace(trace) == len(seq)
        assert trace["reason"] == reason
        row = _row(i, len(seq), 0, "near", 0, "request")
        row.update(
            trace=trace, probs=OFF if clip is not None else None, onset=0, end=6 * F
        )
        rows.append(s._observe(row, "alone"))
    cell = s._counts(rows)
    assert cell["reasons"] == dict.fromkeys(s.window.REASONS, 1)
    assert cell["eligible"] == 7 and cell["absent"] == 6
    assert cell["closed"] == cell["correct_complete"] == cell["latency_ms"]["n"] == 1
    assert s._counts(rows[:-1])["positive_latency_ms"] == dict(
        n=0, early=0, p50=None, p95=None, p99=None
    )


@pytest.mark.parametrize(
    "field,value,reason",
    [
        ("id", "synthetic", "order"),
        ("voice", False, "order"),
        ("item", False, "order"),
        ("profile", "room", "order"),
        ("category", "negated", "order"),
        ("pcm_sha256", "F" * 64, "pcm"),
        ("onset", True, "reference"),
        ("end", 126 * F, "reference"),
        ("end", 27 * F, "reference"),
        ("first_vad", 31, "history"),
        ("frames", 124, "history"),
        ("first_bank", 125, "history"),
        ("reasons", ["missing"], "history"),
        ("first_primary", 47, "ordinary"),
        ("result", "short_wait", "ordinary"),
        ("when", "after", "ordinary"),
        ("pulse", 45.0, "ordinary"),
        ("probs", None, "probs"),
        ("probs", [0.0, 0.99, 0.01], "probs"),
        ("probs", (0.5, 0.5, 0.00001), "probs"),
        ("probs", (float("nan"), 0.0, 1.0), "probs"),
        ("probs", (-0.01, 0.76, 0.25), "probs"),
        ("probs", (True, 0.0, 0.0), "probs"),
        ("address", {"original": 1.0}, "address"),
        ("address", {"original": 1.0, "augmented": None}, "address"),
        ("address", {"original": float("inf"), "augmented": 0.0}, "address"),
    ],
)
def test_bad_inputs_fail_with_cause(grouped, field, value, reason):
    grouped["ba15"][0][field] = value
    with pytest.raises(Invalid, match="^wn5s_" + reason + "$"):
        s.summarize(grouped)


@pytest.mark.parametrize(
    "field,value,reason",
    [
        ("extra", 32, "trace"),
        ("pad", 1, "trace"),
        ("samples", 125 * F - 1, "trace"),
        ("voiced", True, "trace"),
        ("end", 46, "bounds"),
        ("consumed", 65, "bounds"),
        ("start", 26, "bounds"),
        ("close", 52, "closure"),
        ("voiced", 2, "closure"),
    ],
)
def test_consistency_of_external_trace(grouped, field, value, reason):
    grouped["ba15"][0]["trace"][field] = value
    with pytest.raises(Invalid, match="^wn5s_" + reason + "$"):
        s.summarize(grouped)


def test_no_external_or_partial_inventories(grouped):
    with pytest.raises(Invalid, match="^wn5s_benches$"):
        s.summarize(dict(ba15=grouped["ba15"]))
    ba = grouped["ba15"]
    with pytest.raises(Invalid, match="^wn5s_inventory$"):
        s.summarize(dict(grouped, ba15=ba[:-1]))
    held = grouped["wn4v"]
    with pytest.raises(Invalid, match="^wn5s_order$"):
        s.summarize(dict(grouped, wn4v=held[::-1]))
    with pytest.raises(Invalid, match="^wn5s_held$"):
        s.summarize(dict(grouped, wn4v=[dict(held[0], longer=1), *held[1:]]))
    with pytest.raises(Invalid, match="^wn5s_pcm$"):
        s.summarize(
            dict(
                grouped, wn4v=[dict(held[0], pcm_sha256=ba[0]["pcm_sha256"]), *held[1:]]
            )
        )
    with pytest.raises(Invalid, match="^wn1_population$"):
        s.summarize(dict(grouped, ba15=[dict(ba[0], history="published"), *ba[1:]]))


@pytest.mark.parametrize("remaining", [15, 16])
def test_window_availability_differs_from_closure(grouped, remaining):
    r = grouped["wn4v"][0]
    first = 320 - remaining
    r["trace"].update(
        first=first,
        start=first - 3,
        last=first,
        close=None,
        voiced=1,
        end=None,
        decision=319,
        consumed=320,
        reason="sparse",
        result="abstain",
    )
    r["probs"] = None
    r["address"] = dict.fromkeys(
        ("original", "augmented"), 0.99 if remaining == 16 else None
    )
    report = s.summarize(grouped)
    for arm in report["arms"].values():
        counts = arm["wn4v"]["total"]
        assert counts["reasons"]["sparse"] == 1
        assert counts["closed"] == counts["admitted"] == 383
    r["probs"] = REJECT
    with pytest.raises(Invalid, match="^wn5s_probs$"):
        s.summarize(grouped)
    r["probs"] = None
    r["address"] = dict.fromkeys(
        ("original", "augmented"), None if remaining == 16 else 0.99
    )
    with pytest.raises(Invalid, match="^wn5s_address$"):
        s.summarize(grouped)


def test_absent_vad_never_erases_historical_ordinary_crossing(grouped):
    r = next(
        r for r in grouped["ba15"] if r["history"] == "published" and r["item"] == 0
    )
    r.update(
        first_vad=None,
        when="without_vad",
        pulse=None,
        fire=None,
        probs=None,
        address=dict(original=None, augmented=None),
    )
    r["trace"].update(
        first=None,
        last=None,
        close=None,
        start=None,
        end=None,
        decision=None,
        consumed=r["frames"],
        voiced=0,
        result="abstain",
        reason="no_vad",
    )
    for arm in s.summarize(grouped)["arms"].values():
        c = arm["ba15"]["published_literal"]
        assert c["n"] == c["absent"] == 9
        assert c["reasons"]["no_vad"] == 1
        assert c["positive"] == 0 and c["closed"] == 8 and c["latency_ms"]["n"] == 8


def test_onset_veto_without_crossing_never_gates_the_offline_experiment(grouped):
    r = grouped["ba15"][0]
    r.update(result="onset_veto", reasons=["no_recent_vad", "no_strong_pair"])
    report = s.summarize(grouped)
    for arm in report["arms"].values():
        assert arm["ba15"]["missing_clear_literal"]["correct_complete"] == 1
        assert not arm["discard"]
