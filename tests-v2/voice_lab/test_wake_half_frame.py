"""WK562. In-memory handcrafted positions, no classifier or audio."""

from copy import deepcopy
import json

import pytest

from experiment import Invalid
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
    return {k: v for k, v in c.items() if k != "id"} | dict(sessions=sessions)


def _example():
    cases = {}
    rows = []
    q = dict(fields=list(w._METERS), rows={})
    neg = deepcopy(q)
    for cohort, size, n in (
        ("reference", 80, 6),
        ("variant", 142, 22),
        ("control", 982, 0),
    ):
        for i in range(size):
            id = f"{cohort}-{i}"
            c = cases[id] = _case(id, cohort, "f02" if i < n else "f01")
            table = q if cohort != "control" else neg
            p = table["rows"][id] = _public(c)
            native = _native(id)
            if i == 0:
                native["primary40"] = [3]
                for s in p["sessions"].values():
                    for k in (0, 2, 3, 4):
                        s["desk"][k] = 1
            elif i == 1:
                for s in p["sessions"].values():
                    s["desk"][1] = 1
            elif i == 2:
                native["shifted60"] = [0, 2]
            rows.append(_line(native) + b"\n")
    return cases, b"".join(rows), b"".join(reversed(rows)), q, neg


def test_phase_is_not_a_publication_and_unknown_controls_are_not_negative_evidence():
    case, left, right, q, neg = _example()
    base = w.report(case, left, right, q)
    complete = w.report(case, left, right, q, neg)
    assert "observed" not in base["control"]
    assert "pair_without_crossing" not in base["control"]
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
            "primary": 1,
            "shifted40": n,
            "shifted60": n,
            "pair": n - 1,
            "pair_without_primary": n - 2,
            "pair_without_crossing": n - 3,
            "without_crossing": n - 2,
            "crossing_without_detection": 1,
            "detected_without_selection": 0,
            "selected_without_publication": 0,
            "absent_shifted40": n - 1,
            "absent_shifted60": n - 1,
            "absent_pair": n - 2,
        }
        if key != "control":
            assert base[key] == stats


@pytest.mark.parametrize(
    "changes",
    [
        dict(id="different"),
        dict(trace_sha256="A" * 64),
        dict(sha256="0" * 64),
        dict(samples=5120.0),
        dict(samples=6400),
        dict(primary40=[-1]),
        dict(shifted40=[1, 0]),
        dict(shifted60=[1, 1]),
        dict(shifted60=[True]),
        dict(shifted60=[3]),
        dict(shifted60=[4]),
        dict(shifted40=[0, 1, 2, 3, 4]),
        dict(shifted40=[]),
        dict(other=0),
    ],
)
def test_invalid_clock_identity_and_subset(changes):
    with pytest.raises(Invalid):
        w._pair(_line(_native() | changes), _case())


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
        with pytest.raises(Invalid):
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
    "change",
    [
        lambda p: p["sessions"].pop("wla1-reverse"),
        lambda p: p["sessions"]["base-forward"].update(complete=False),
        lambda p: p["sessions"]["wla2-forward"]["desk"].__setitem__(1, 1),
        lambda p: p["sessions"]["wla1-reverse"]["desk"].__setitem__(0, False),
        lambda p: p.update(goal="f05"),
        lambda p: p.update(samples=True),
        lambda p: p["sessions"]["wla1-forward"]["desk"].append(0),
        lambda p: p["sessions"]["wla1-forward"].update(other=1),
        lambda p: p["sessions"]["base-forward"]["rest"].__setitem__(0, -1),
        lambda p: [v["rest"].__setitem__(0, 1) for v in p["sessions"].values()],
    ],
)
def test_incomplete_or_disagreeing_native_meters(change):
    c = _case()
    p = _public(c)
    change(p)
    with pytest.raises(Invalid):
        w._meters(p, c, 0)


def test_control_has_one_order_and_primary_count_must_match():
    c = _case(cohort="control")
    p = _public(c)
    assert w._meters(p, c, 0)["detected"] == 0
    with pytest.raises(Invalid, match="wk562_phase"):
        w._meters(p, c, 1)
    p["sessions"]["wla1-reverse"] = p["sessions"]["base-forward"]
    with pytest.raises(Invalid):
        w._meters(p, c, 0)


def test_bad_order_lost_position_descriptor_drift_and_traversal():
    cases, left, right, q, neg = _example()
    for a, b in (
        (left, left),
        (right, left),
        (left, right[:-1]),
        (left + b"\n", right),
        (left, right.replace(b"2" * 64, b"0" * 64, 1)),
    ):
        with pytest.raises(Invalid):
            w.report(cases, a, b, q)
    q["fields"].reverse()
    with pytest.raises(Invalid):
        w.report(cases, left, right, q)
    q["fields"].reverse()
    neg["rows"].pop("control-0")
    with pytest.raises(Invalid):
        w.report(cases, left, right, q, neg)
    q["rows"].pop("reference-1")
    with pytest.raises(Invalid):
        w.report(cases, left, right, q)
