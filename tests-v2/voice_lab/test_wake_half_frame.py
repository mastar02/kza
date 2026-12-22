"""WK562. In-memory handcrafted positions, no classifier or audio."""

from collections import Counter
import json

import pytest

from experiment import Invalid
import function_journey as fj
from test_boundary_trace import _manifest
import wake_half_frame as w


def _native(id="a"):
    return dict(
        id=id,
        sha256="1" * 64,
        samples=5120,
        primary40=[],
        shifted40=[0, 1, 2],
        shifted60=[0, 1],
        trace_sha256="2" * 64,
    )


def _case(id="a", cohort="reference", goal="f02"):
    return dict(id=id, sha256="1" * 64, samples=5120, cohort=cohort, goal=goal)


def _line(row):
    return json.dumps(row, separators=(",", ":")).encode("ascii")


def _public(c):
    zero = [0] * 13
    sessions = {}
    for arm in ("base", "wla1", "wla2"):
        for order in ("forward", "reverse")[: 1 if c["cohort"] == "control" else 2]:
            sessions[f"{arm}-{order}"] = dict(
                desk=zero.copy(), rest=zero.copy(), complete=True
            )
    return {k: c[k] for k in ("cohort", "goal", "sha256", "samples")} | dict(
        sessions=sessions
    )


def _set(row, **counts):
    for s in row["sessions"].values():
        for k, n in counts.items():
            s["desk"][w._METERS.index(k)] = n


def _example(*, publish_all=False):
    cases = {}
    rows = []
    q = dict(fields=list(w._METERS), rows={})
    neg = dict(fields=list(w._METERS), rows={})
    seen = Counter()
    for split in fj.SPLITS:
        for case in _manifest(split):
            name = case["id"]
            c = cases[name] = case | fj._annotation(case)
            cohort = c["cohort"]
            table = neg if cohort == "control" else q
            p = table["rows"][name] = _public(c)
            native = _native(name) | dict(samples=c["samples"], sha256=c["sha256"])
            # Exercise the same six boundary rows in both F02 buckets and controls.
            i = seen[cohort] if c["goal"] in (None, "f02") else -1
            if i >= 0:
                seen[cohort] += 1
            if i == 0 or publish_all:
                native["primary40"] = [c["onset"] // 1280]
                _set(p, primary_high=1, detected=1, selected=1, published=1)
            elif i == 1:
                _set(p, extra_high=1)
            elif i == 2:
                native["shifted60"] = [0, 2]
            elif i == 3:
                native["primary40"] = [c["onset"] // 1280 + 1]
                _set(p, primary_high=1, detected=1, no_speech=1)
            elif i == 4:
                _set(p, extra_high=1, detected=1, selected=1, dropped=1)
            elif i == 5:
                native.update(shifted40=[], shifted60=[])
            rows.append(_line(native) + b"\n")
    return cases, b"".join(rows), b"".join(reversed(rows)), q, neg


def test_phase_is_not_a_publication_and_unknown_controls_are_not_negative_evidence():
    case, left, right, q, neg = _example()
    base = w.report(case, left, right, q)
    complete = w.report(case, left, right, q, neg)
    assert base["control"] == {
        k: complete["control"][k]
        for k in (
            "waves",
            "primary",
            "shifted40",
            "shifted60",
            "pair",
            "pair_without_primary",
        )
    }
    for key, n in (
        ("reference", 80),
        ("variant", 142),
        ("reference_f02", 6),
        ("variant_f02", 22),
        ("control", 982),
    ):
        stats = complete[key]
        assert stats == {
            "waves": n,
            "observed": n,
            "published": 1,
            "absent": n - 1,
            "primary": 2,
            "shifted40": n - 1,
            "shifted60": n - 1,
            "pair": n - 2,
            "pair_without_primary": n - 4,
            "pair_without_crossing": n - 6,
            "without_crossing": n - 4,
            "crossing_without_detection": 1,
            "detected_without_selection": 1,
            "selected_without_publication": 1,
            "absent_shifted40": n - 2,
            "absent_shifted60": n - 2,
            "absent_pair": n - 3,
        }
        if key != "control":
            assert base[key] == stats


def test_all_published_keeps_the_observed_schema_and_zero_absences():
    full = w.report(*_example(publish_all=True))
    names = {
        "pair_without_crossing",
        "pair_without_primary",
        "absent",
        "without_crossing",
        "crossing_without_detection",
        "detected_without_selection",
        "selected_without_publication",
        "absent_shifted40",
        "absent_shifted60",
        "absent_pair",
    }
    for bucket in full.values():
        n = bucket["waves"]
        assert bucket == dict.fromkeys(names, 0) | dict(
            waves=n,
            observed=n,
            published=n,
            primary=n,
            shifted40=n,
            shifted60=n,
            pair=n,
        )
        assert all(type(x) is int and x >= 0 for x in bucket.values())


@pytest.mark.parametrize(
    "changes,reason",
    [
        (dict(id="different"), "identity"),
        (dict(trace_sha256="A" * 64), "identity"),
        (dict(trace_sha256=1), "identity"),
        (dict(sha256="0" * 64), "identity"),
        (dict(samples=5120.0), "identity"),
        (dict(samples=6400), "identity"),
        (dict(primary40=[-1]), "clock"),
        (dict(shifted40=[1, 0]), "clock"),
        (dict(shifted60=[1, 1]), "clock"),
        (dict(shifted60=[True]), "clock"),
        (dict(shifted60=[3]), "nested"),
        (dict(shifted60=[4]), "clock"),
        (dict(shifted40=[0, 1, 2, 3, 4]), "clock"),
        (dict(shifted40=[]), "nested"),
        (dict(other=0), "fields"),
    ],
)
def test_invalid_clock_identity_and_subset(changes, reason):
    with pytest.raises(Invalid, match=f"^wk562_{reason}$"):
        w._pair(_line(_native() | changes), _case())


@pytest.mark.parametrize("samples", [0, 1279, 1281, 400000, 400640])
def test_invalid_matched_length(samples):
    with pytest.raises(Invalid, match="wk562_identity"):
        w._pair(
            _line(_native() | dict(samples=samples)), _case() | dict(samples=samples)
        )


@pytest.mark.parametrize("n", [1, 4, 312])
def test_both_clocks_have_n_scores_and_no_flush(n):
    case = _case() | dict(samples=1280 * n)
    hits = list(range(max(0, n - 2), n))
    row = _native() | dict(
        samples=1280 * n, primary40=hits, shifted40=hits, shifted60=hits
    )
    assert w._pair(_line(row), case) == (len(hits), True, True, n >= 2)
    for k in ("primary40", "shifted40", "shifted60"):
        with pytest.raises(Invalid, match="wk562_clock"):
            w._pair(_line(row | {k: [n]}), case)


def test_duplicate_key_and_bad_encoding_rejected_before_scoring():
    raw = _line(_native())
    for broken in (
        b'{"id":"a",' + raw[1:],
        b"\xff",
        b"",
        b" " * 8193,
        b"[1,2]",
        b"NaN",
    ):
        with pytest.raises(Invalid, match="wk562_line"):
            w._pair(broken, _case())


@pytest.mark.parametrize(
    "hits, paired",
    [([], False), ([0], False), ([0, 2], False), ([1, 2], True), ([0, 1, 2], True)],
)
def test_consecutive_only(hits, paired):
    assert w._pair(_line(_native() | dict(shifted60=hits)), _case()) == (
        0,
        True,
        bool(hits),
        paired,
    )


@pytest.mark.parametrize(
    "reason,change",
    [
        ("projection", lambda p: p["sessions"].pop("wla1-reverse")),
        ("capture", lambda p: p["sessions"]["base-forward"].update(complete=False)),
        ("drift", lambda p: p["sessions"]["wla2-forward"]["desk"].__setitem__(1, 1)),
        (
            "counts",
            lambda p: p["sessions"]["wla1-reverse"]["desk"].__setitem__(0, False),
        ),
        ("projection", lambda p: p.update(goal="f05")),
        ("projection", lambda p: p.update(samples=True)),
        ("counts", lambda p: p["sessions"]["wla1-forward"]["desk"].append(0)),
        ("capture", lambda p: p["sessions"]["wla1-forward"].update(other=1)),
        ("counts", lambda p: p["sessions"]["base-forward"]["rest"].__setitem__(0, -1)),
        (
            "drift",
            lambda p: [v["rest"].__setitem__(0, 1) for v in p["sessions"].values()],
        ),
    ],
)
def test_incomplete_or_disagreeing_native_meters(reason, change):
    c = _case()
    p = _public(c)
    change(p)
    with pytest.raises(Invalid, match=f"^wk562_{reason}$"):
        w._meters(p, c, 0)


def test_overlapping_primary_and_extra_hits_cannot_spend_one_frame_twice():
    c = _case()
    p = _public(c)
    # Four frames, five high scores. Every individual counter is in range.
    _set(p, primary_high=4, extra_high=1, guard_blocked_frames=4)
    assert w._meters(p, c, 4)["guard_blocked_frames"] == 4
    _set(p, detected=1, unresolved_min=1)
    with pytest.raises(Invalid, match="^wk562_funnel$"):
        w._meters(p, c, 4)
    _set(p, detected=0, unresolved_min=0, extra_high=5)
    with pytest.raises(Invalid, match="^wk562_counts$"):
        w._meters(p, c, 4)


def test_control_has_one_order_and_primary_count_must_match():
    c = _case(cohort="control", goal=None)
    p = _public(c)
    assert w._meters(p, c, 0)["detected"] == 0
    with pytest.raises(Invalid, match="wk562_phase"):
        w._meters(p, c, 1)
    p["sessions"]["wla1-reverse"] = p["sessions"]["base-forward"]
    with pytest.raises(Invalid, match="wk562_projection"):
        w._meters(p, c, 0)


@pytest.mark.parametrize(
    "counts",
    [
        dict(detected=1, unresolved_min=1),
        dict(primary_high=1, selected=1),
        dict(published=1),
        dict(extra_high=1, detected=1, published=1),
        dict(primary_high=1, detected=2, unresolved_min=2),
        dict(primary_high=1, detected=1, selected=1, incomplete=1),
        dict(extra_high=1, detected=1, no_speech=1, dropped=1),
        dict(primary_high=1, detected=1, unresolved_min=0),
        dict(primary_high=1, detected=1, incomplete=1, unresolved_min=1),
        dict(primary_high=1, detected=1, yielded=1),
        dict(primary_high=1, detected=1, selected=1, recovered=1, published=1),
        dict(primary_high=1, guard_blocked_frames=1, playback_blocked_frames=1),
        dict(primary_high=1, detected=1, guard_blocked_frames=1, no_speech=1),
        dict(extra_high=1, playback_blocked_frames=1),
    ],
)
def test_consensus_cannot_validate_an_impossible_funnel(counts):
    c = _case()
    p = _public(c)
    _set(p, **counts)
    with pytest.raises(Invalid, match="wk562_funnel"):
        w._meters(p, c, counts.get("primary_high", 0))


@pytest.mark.parametrize(
    "counts",
    [
        dict(extra_high=1, detected=1, dropped=1),
        dict(primary_high=1, detected=1, incomplete=1),
        dict(primary_high=1, detected=1, unresolved_min=1),
        dict(primary_high=1, detected=1, selected=1, unresolved_min=1),
        dict(primary_high=2, guard_blocked_frames=1, playback_blocked_frames=1),
        dict(
            primary_high=2,
            extra_high=1,
            detected=2,
            selected=1,
            published=1,
            no_speech=1,
        ),
    ],
)
def test_complete_frames_do_not_guarantee_an_endpoint_or_a_publication(counts):
    c = _case()
    p = _public(c)
    _set(p, **counts)
    assert (
        w._meters(p, c, counts.get("primary_high", 0))
        == dict.fromkeys(w._METERS, 0) | counts
    )


def test_bad_order_lost_position_descriptor_drift_and_traversal():
    cases, left, right, q, neg = _example()
    for a, b, reason in (
        (left, left, "repeat"),
        (right, left, "identity"),
        (left, right[:-1], "series"),
        (left + b"\n", right, "series"),
        (left, right.replace(b"2" * 64, b"0" * 64, 1), "repeat"),
        (left, right.replace(b"\n", b"\r\n", 1), "series"),
        (bytearray(left), right, "series"),
        (left.ljust((10 << 20) + 1, b" "), right, "series"),
    ):
        with pytest.raises(Invalid, match=f"^wk562_{reason}$"):
            w.report(cases, a, b, q)
    for requests, controls in (
        (None, None),
        (q, neg | dict(fields=tuple(w._METERS))),
        (q, neg | dict(fields=w._METERS[::-1])),
        (q | dict(fields=q["fields"][::-1]), None),
    ):
        with pytest.raises(Invalid, match="wk562_table"):
            w.report(cases, left, right, requests, controls)
    neg["rows"].popitem()
    with pytest.raises(Invalid, match="wk562_table"):
        w.report(cases, left, right, q, neg)
    q["rows"].popitem()
    with pytest.raises(Invalid, match="wk562_table"):
        w.report(cases, left, right, q)


def test_bank_requires_exact_case_identity_and_order_even_without_control_meters():
    cases, left, right, q, _ = _example()
    key = next(reversed(cases))
    c = cases[key]

    def reject(bank, code):
        with pytest.raises(Invalid, match=f"^wk562_{code}$"):
            w.report(bank, left, right, q)

    reject(dict(list(cases.items())[:-1]), "bank")
    reject(dict(reversed(cases.items())), "bank")
    reject(cases | {key: None}, "bank")
    reject(cases | {key: c | dict(cohort=[])}, "bank")
    reject(cases | {key: c | dict(split="unknown")}, "bank")
    reject(cases | {key: c | {0: 1}}, "bank")
    for field in (
        "cohort",
        "id",
        "goal",
        "samples",
        "sha256",
        "split",
        "expected",
        "named",
    ):
        reject(cases | {key: {k: v for k, v in c.items() if k != field}}, "bank")
    for field, value in (
        ("id", "different"),
        ("id", 1),
        ("samples", float(c["samples"])),
        ("samples", True),
        ("sha256", 0),
    ):
        reject(cases | {key: c | {field: value}}, "identity")
    reject(cases | {key: c | dict(goal="f02")}, "goals")


@pytest.mark.parametrize("goal", [None, "f99", "f02", "f12"])
def test_in_sync_mislabelled_first_request_is_not_an_f02_or_another_valid_goal(goal):
    cases, left, right, q, _ = _example()
    key = next(iter(cases))
    assert cases[key]["goal"] == "f01"
    q["rows"][key]["goal"] = cases[key]["goal"] = goal
    with pytest.raises(Invalid, match="wk562_goals"):
        w.report(cases, left, right, q)


def test_mapping_subclasses_and_aliased_string_keys_cannot_pass_as_native_dicts():
    class Table(dict):
        pass

    class Key(str):
        pass

    cases, left, right, q, _ = _example()
    with pytest.raises(Invalid, match="^wk562_bank$"):
        w.report(Table(cases), left, right, q)
    with pytest.raises(Invalid, match="^wk562_table$"):
        w.report(cases, left, right, {Key(k): v for k, v in q.items()})
    row = next(iter(q["rows"].values()))
    row["sessions"] = Table(row["sessions"])
    with pytest.raises(Invalid, match="^wk562_projection$"):
        w.report(cases, left, right, q)


@pytest.mark.parametrize("key", ["tune-0-001-0", "holdout-0-001-0"])
@pytest.mark.parametrize(
    "changes",
    [
        dict(named=False),
        dict(expected="on", goal="f01"),
        dict(expected="on", goal="f01", named=False),
    ],
)
def test_request_address_and_synchronized_f02_removal_disagree_with_the_grid(
    key, changes
):
    cases, left, right, q, _ = _example()
    c = cases[key]
    assert (c["goal"], c["expected"], c["named"]) == ("f02", "off", True)
    c.update(changes)
    q["rows"][key]["goal"] = c["goal"]
    with pytest.raises(Invalid, match="^wk562_goals$"):
        w.report(cases, left, right, q)


def test_swapping_reference_and_variant_splits_keeps_totals_but_not_identity():
    cases, left, right, q, _ = _example()
    a, b = "tune-0-001-0", "holdout-0-001-0"
    for field in ("split", "cohort", "goal", "expected", "named"):
        cases[a][field], cases[b][field] = cases[b][field], cases[a][field]
    for k in (a, b):
        q["rows"][k].update(cohort=cases[k]["cohort"], goal=cases[k]["goal"])
    with pytest.raises(Invalid, match="^wk562_bank$"):
        w.report(cases, left, right, q)


def test_reused_wave_with_matching_ids_and_both_replicas_still_breaks_the_ba1_grid():
    cases, left, right, q, _ = _example()
    key, other = "guard-0-000-0", "guard-0-000-1"
    old, new = (cases[k]["sha256"].encode("ascii") for k in (key, other))
    cases[key]["sha256"] = new.decode("ascii")
    left, right = left.replace(old, new), right.replace(old, new)
    with pytest.raises(Invalid, match="^wk562_identity$"):
        w.report(cases, left, right, q)
    cases[key]["split"] = "holdout"
    with pytest.raises(Invalid, match="^wk562_bank$"):
        w.report(cases, left, right, q)
