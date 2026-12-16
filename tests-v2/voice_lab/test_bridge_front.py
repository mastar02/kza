"""Check decisions and exposure accounting using short fabricated prefixes only."""

import copy
import math

import pytest

import bridge_front as bf

z = 0.0
half = bf.bp.native(0.2)
probe = bf.binder.PROBE_MIN
speech = bf.stream.VAD
loud = bf.stream.MIN_RMS


def samples():
    return (
        [(z, z, z, z, z)] * 11
        + [(z, z, z, speech, loud)] * 2
        + [
            (half, z, probe, z, z),
            (z, z, probe, z, z),
            (z, z, probe, z, z),
            (z, z, z, z, z),
        ]
    )


def test_prefix_has_only_acoustic_information():
    assert bf.measure(samples()) == dict(
        first=13, through=16, speech=2, probes=3, keep=list(bf.RECIPES)
    )


@pytest.mark.parametrize(
    "pos,value",
    [
        (0, True),
        (2, math.nan),
        (3, math.inf),
        (4, -0.1),
        (4, 1.2),
        (1, 0.1),
        (0, bf.binder.THRESHOLD),
        (1, bf.bp.native(0.55)),
    ],
)
def test_invalid_or_rival(pos, value):
    p = samples()
    p[1] = (*p[1][:pos], value, *p[1][pos + 1 :])
    with pytest.raises(bf.exp.Invalid):
        bf.measure(p)


@pytest.mark.parametrize(
    "p",
    [
        [],
        samples()[:-1],
        samples() + [(z,) * 5] * 8,
        [(z,) * 5] * 17,
        samples() + [(z,) * 6],
    ],
)
def test_absent_or_misaligned(p):
    with pytest.raises(bf.exp.Invalid):
        bf.measure(p)


@pytest.mark.parametrize(
    ("i", "frame", "last"),
    [
        (12, (z, z, z, speech, z), "all"),
        (12, (z, z, z, z, loud), "all"),
        (14, (z, z, z, z, z), "voice"),
        (13, (z, z, probe, z, z), "sustained"),
        (13, (bf.bp.native(0.1), z, probe, z, z), "support"),
        (13, (z, bf.bp.native(0.1375), probe, z, z), "support"),
        (13, (z, bf.bp.native(0.275), probe, z, z), "strong"),
        (15, (z, z, z, z, z), "support"),
    ],
)
def test_thresholds_and_consecutive_windows(i, frame, last):
    p = samples()
    p[i] = frame
    assert bf.measure(p)["keep"] == list(bf.RECIPES[: bf.RECIPES.index(last) + 1])


def test_voice_outside_neighborhood_and_noncoincident_support():
    p = samples()
    p[1:3] = p[11:13]
    p[11:13] = [(z,) * 5] * 2
    p[15:17] = [(z, z, z, speech, loud)] * 2
    assert bf.measure(p)["keep"] == ["all"]
    p = samples()
    p[12] = (half, z, z, speech, loud)
    p[13] = (z, z, probe, z, z)
    assert bf.measure(p)["keep"][-1] == "sustained"


def result(i, category, flags, correct, keep, origin="new"):
    r = dict(
        id=i,
        origin=origin,
        cohort=category,
        profiles=dict(
            silent=dict(
                current=dict(
                    correct=origin == "ordinary",
                    flags=[],
                    phase="control" if category == "control" else "wake",
                ),
                subordinate=dict(correct=correct, flags=flags),
            )
        ),
    )
    return r, dict(named=i != "a", measurement=dict(keep=keep))


def test_already_correct_publication_cannot_be_added_twice():
    r, e = result("a", "action", ["effect"], True, ["all"])
    r["profiles"]["silent"]["current"]["correct"] = True
    with pytest.raises(bf.exp.Invalid, match="unexpected_ordinary_result"):
        bf.score([r], {"a": e}, "all", "silent")


def test_atomic_creation(tmp_path):
    p = tmp_path / "result"
    bf._publish(p, b"canonical")
    with pytest.raises(FileExistsError):
        bf._publish(p, b"new")
    assert list(tmp_path.iterdir()) == [p]
    assert p.read_bytes() == b"canonical"


def test_rejected_controls_count_even_when_no_effect():
    pop = [
        result("a", "control", ["read"], False, ["all"]),
        result("b", "action", ["unsafe", "wrong_destination"], False, bf.RECIPES),
        result("c", "query", ["reply"], True, bf.RECIPES),
        result("d", "action", ["effect"], True, ["all"]),
        result("e", "query", ["reply"], True, None, "ordinary"),
    ]
    rows = [r for r, _ in pop]
    details = {r["id"]: e for r, e in pop if r["origin"] == "new"}
    all_ = bf.score(rows, details, "all", "silent")
    assert all_["correct"] == 3 and all_["new_actions"] == all_["new_answers"] == 1
    assert all_["baseline"] == 1 and all_["new_controls"] == all_["without_name"] == 1
    assert all_["control_flags"]["read"] == 1 and not all_["control_flags"]["admitted"]
    assert all_["kept"] == 4 and all_["lost_vs_all"] == []
    strong = bf.score(rows, details, "strong", "silent")
    assert strong["gained"] == ["c"] and strong["lost_vs_all"] == ["d"]
    assert strong["risk"] == {"b": ["unsafe", "wrong_destination"]}
    assert strong["correct"] == 2 and strong["new_controls"] == 0


@pytest.mark.parametrize(
    ("key", "value", "block"),
    [
        ("new_controls", 1, "extra_controls"),
        ("risk", {"id": ["duplicate"]}, "risk"),
        ("gained", [], "no_gain"),
        ("lost_vs_all", ["id"], "lost"),
    ],
)
def test_no_pooled_credit(key, value, block):
    ok = dict(new_controls=0, risk={}, gained=["id"], lost_vs_all=[])
    matrix = {s: {p: copy.deepcopy(ok) for p in bf.ba.PROFILES} for s in bf.ba.GRID}
    for group in matrix["guard"].values():
        group["gained"] = []
    assert bf.assess(matrix) == []
    matrix["holdout"]["turn_off"][key] = value
    assert bf.assess(matrix) == [block]


@pytest.mark.parametrize(
    "label", ["../x", "file", "ba2-report-A", "ba2-report-", "ba2-report-q/x"]
)
def test_bad_label(tmp_path, label):
    with pytest.raises(bf.exp.Invalid, match="label"):
        bf.run(tmp_path, label, None)


def test_no_overwrite_and_no_side_load(tmp_path):
    out = tmp_path / "ba2-report-r1.json"
    out.write_bytes(b"keep")
    assert bf.main([str(tmp_path), "ba2-report-r1"]) == 2
    assert out.read_bytes() == b"keep"
    (tmp_path / "ba2-report-r2.json").symlink_to(out)
    assert (
        bf.main([str(tmp_path), "ba2-report-r2", "--verify", bf.exp.digest(out)]) == 2
    )
    assert bf.main([str(tmp_path), "ba2-report-r3"]) == 2
