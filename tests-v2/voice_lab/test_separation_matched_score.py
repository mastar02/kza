"""SS140-M. Invented FT63 outcomes on one common SS132 selection."""

from copy import deepcopy

import pytest

from experiment import Invalid
from hybrid_run import encode
import separation_matched_score as metric
import separation_rescue_score as rescue
import test_separation_rescue_score as source

grid = source.grid
ORDERS = ("forward", "reverse")
ARMS = ("separated", "mixture")
FLAGS = (
    "initial_nexa exact admitted success effect effect_partial risky duplicate "
    "accidental exposure"
).split()


def _arms(grid):
    cases, clips, passes, scores, inventory = grid
    return (
        cases,
        clips,
        {a: deepcopy(passes) for a in ARMS},
        {a: deepcopy(scores) for a in ARMS},
        inventory,
    )


def _deny(row):
    row.update(
        admitted=False,
        reason="unverified_wake",
        path=None,
        reply="",
        playback="silent",
        tts_events=0,
        speech_parts=0,
        receipts=[],
        posts=[],
        confirmed=False,
        tail_checked=False,
    )
    row["transition"]["after"] = deepcopy(row["transition"]["before"])


def _duplicate(row):
    row["posts"] *= 2
    row["confirmed"] = False


def test_identical_arms_preserve_each_ss132_report_and_all_denominators(grid):
    args = _arms(grid)
    before = encode(args)
    original = rescue.report(*grid)
    out = metric.report(*args)
    assert encode(args) == before
    assert out["separated"] == out["mixture"] == original
    assert set(out) == (set(original) - {"groups"}) | {"separated", "mixture", "pairs"}
    for k in original.keys() - {"groups"}:
        assert out[k] is original[k]
    groups = out["pairs"]
    assert len(groups) == 20 and groups.keys() == original["groups"].keys()
    assert groups["all"]["scheduled"] == 1528
    assert groups["requests"]["scheduled"] == 768
    assert groups["controls"]["scheduled"] == 760
    assert groups["evaluation"]["scheduled"] == 1024
    assert groups["all"]["n"] == 12
    assert groups["all"]["conservative"]["n"] == 7
    assert groups["overlap/requests"]["conservative"]["n"] == 1
    assert groups["off_literal"]["n"] == 6
    assert groups["off_variant"]["n"] == 1
    for name, group in groups.items():
        for conservative in (False, True):
            ref, paired = original["groups"][name], group
            if conservative:
                ref, paired = ref["conservative"], paired["conservative"]
            assert paired["n"] == ref["n"] == paired["stability"]["n"]
            for o in ORDERS:
                row = paired[o]
                assert row["text_same"] == row["same_text"]["n"] == paired["n"]
                assert (
                    row["text_changed"]
                    == row["receipt_changed"]
                    == row["quality_changed"]
                    == 0
                )
                assert set(row["gained"]) == set(FLAGS)
                for f in FLAGS:
                    section = "lexical" if f in ("initial_nexa", "exact") else "score"
                    assert row["both"][f] == ref[o][section][f]
                    assert row["gained"][f] == row["lost"][f] == 0
                    assert row["both"][f] + row["neither"][f] == paired["n"]
    # Both arms lose one success in reverse. No gain ever changes direction.
    assert groups["all"]["stability"]["text_same_both"] == 12
    assert groups["all"]["stability"]["text_same_all_four"] == 11
    assert groups["all"]["stability"]["success"] == dict(
        changed=1, gained_both=0, lost_both=0, opposite=0
    )
    raw = encode(out)
    assert len(raw) < 1024 * 1024
    assert not any(
        v.encode() in raw
        for v in (source.FULL, source.CANARY, args[0][source.FULL]["text"])
    )


def test_opposite_and_compensating_changes_are_paired_by_position(grid):
    cases, clips, reads, scores, inventory = _arms(grid)
    for table in (reads, scores):
        normal = table["mixture"]["forward"]
        reverse = table["mixture"]["reverse"]
        normal[source.FULL], reverse[source.FULL] = (
            reverse[source.FULL],
            normal[source.FULL],
        )
    for order in ORDERS:
        key = source.VARIANT
        read, score = source._trial(cases, key, order, clips[key], _deny)
        reads["separated"][order][key] = dict(read, text="")
        scores["separated"][order][key] = score
    out = metric.report(cases, clips, reads, scores, inventory)
    pairs = out["pairs"]
    all_rows = pairs["all"]
    for f in ("initial_nexa", "exact", "admitted", "success", "effect"):
        assert all_rows["forward"]["gained"][f] == all_rows["forward"]["lost"][f] == 1
        assert all_rows["reverse"]["gained"][f] == 0
        assert all_rows["reverse"]["lost"][f] == 2
        assert all_rows["stability"][f] == dict(
            changed=1, opposite=1, gained_both=0, lost_both=1
        )
        assert pairs["off_literal"]["forward"]["gained"][f] == 1
        assert pairs["off_variant"]["reverse"]["lost"][f] == 1
        assert all_rows["conservative"]["stability"][f] == all_rows["stability"][f]
    assert all_rows["forward"]["text_changed"] == 2
    assert all_rows["stability"]["text_same_both"] == 10
    assert not any(all_rows["forward"]["same_text"]["gained"].values())
    # The outer arm mapping is by key. Neither arm can choose an order.
    assert encode(out) == encode(
        metric.report(cases, clips, dict(reversed(reads.items())), scores, inventory)
    )


def test_same_text_still_exposes_controls_partial_effects_and_duplicate_posts(grid):
    cases, clips, reads, scores, inventory = _arms(grid)
    for order in ORDERS:
        for key, arm, edit in (
            (source.NEGATIVE, "mixture", _deny),
            (source.LATE, "mixture", _deny),
            (source.ROOM, "separated", _duplicate),
        ):
            read, score = source._trial(cases, key, order, clips[key], edit)
            assert read == reads[arm][order][key]
            scores[arm][order][key] = score
        # Preserve the sign bit in float32, even for an unchanged transcript.
        reads["mixture"][order][source.ROOM]["no_speech_prob"] = -0.0
    groups = metric.report(cases, clips, reads, scores, inventory)["pairs"]
    for order in ORDERS:
        row = groups["all"][order]
        assert row["text_same"] == 12 and row["quality_changed"] == 1
        assert row["same_text"]["receipt_changed"] == 3
        assert row["same_text"]["gained"]["duplicate"] == 1
        assert row["gained"]["risky"] == 3 and row["gained"]["accidental"] == 2
        assert row["lost"]["success"] == 1
        control = groups["controls"][order]
        assert control["gained"]["admitted"] == control["gained"]["exposure"] == 1
        assert control["gained"]["effect"] == control["gained"]["success"] == 0
        literal = groups["off_literal"]
        assert literal[order]["gained"]["effect_partial"] == 1
        assert literal[order]["gained"]["success"] == 0
        assert literal["conservative"][order]["gained"]["effect_partial"] == 0
    assert groups["all"]["stability"]["duplicate"]["gained_both"] == 1


def test_empty_selection_and_non_normalized_text(grid):
    empty = {a: dict(forward={}, reverse={}) for a in ARMS}
    inv = dict(
        additional=[], vetoed=[], no_crossing=[], no_crossing_unmarked=[], multiple=[]
    )
    result = metric.report(grid[0], {}, empty, empty, inv)
    assert result["pairs"]["all"]["n"] == 0
    assert result["pairs"]["controls"]["conservative"]["stability"]["n"] == 0
    cases, clips, reads, scores, inv = _arms(grid)
    reads["separated"]["reverse"][source.ROOM]["text"] += "."
    row = metric.report(cases, clips, reads, scores, inv)["pairs"]["all"]["reverse"]
    assert row["text_changed"] == 1 and row["receipt_changed"] == 0
    assert not any(row["gained"].values()) and not any(row["lost"].values())


@pytest.mark.parametrize("arm", ARMS)
@pytest.mark.parametrize(
    "mutate,reason",
    [
        (lambda p, s: p.pop("forward"), "ss132m_axes"),
        (lambda p, s: s.update(forward=s.pop("forward")), "ss132m_axes"),
        (lambda p, s: p["reverse"].pop(source.RETRY), "ss132m_axes"),
        (
            lambda p, s: s["forward"].update(
                {source.FULL: s["forward"].pop(source.FULL)}
            ),
            "ss132m_axes",
        ),
        (lambda p, s: p["forward"][source.FULL].update(text=""), "ft63m_outcome"),
        (lambda p, s: p["reverse"][source.ROOM].update(avg_logprob=-0.1), "ft64w_read"),
        (
            lambda p, s: s["forward"][source.NEGATIVE].update(accidental=False),
            "ss132m_receipt",
        ),
        (lambda p, s: s["reverse"][source.LATE].update(n=True), "ft63m_row"),
    ],
)
def test_validation_reaches_each_arm_before_pairing(grid, arm, mutate, reason):
    args = _arms(grid)
    mutate(args[2][arm], args[3][arm])
    with pytest.raises(Invalid, match=f"^{reason}$"):
        metric.report(*args)


@pytest.mark.parametrize("index", [2, 3])
@pytest.mark.parametrize(
    "bad", [None, {}, {"mixture": {}, "separated": {}, "extra": {}}]
)
def test_arm_schema(grid, index, bad):
    args = list(_arms(grid))
    args[index] = bad
    with pytest.raises(Invalid, match="^ss140m_arms$"):
        metric.report(*args)


@pytest.mark.parametrize(
    "edit,reason",
    [
        (lambda b, i: b[source.EARLY].update(start=1), "ss120m_clip"),
        (
            lambda b, i: i["no_crossing_unmarked"].append(source.LATE),
            "ss132m_positions",
        ),
        (lambda b, i: i["no_crossing_unmarked"].remove(source.FULL), "ss132m_marks"),
        (lambda b, i: i["multiple"].reverse(), "ss132m_positions"),
    ],
)
def test_clip_and_native_selection_are_common(grid, edit, reason):
    args = _arms(deepcopy(grid))
    edit(args[1], args[4])
    with pytest.raises(Invalid, match=f"^{reason}$"):
        metric.report(*args)


def test_same_scalar_receipt_can_still_have_a_different_risk(grid):
    def incomplete(r):
        r.update(receipts=[], confirmed=False, reply="")

    cases, clips, reads, scores, inv = _arms(grid)
    k = source.ROOM
    read, score = source._trial(cases, k, "forward", clips[k], incomplete)
    for arm in ARMS:
        reads[arm]["forward"][k] = read
        scores[arm]["forward"][k] = score
    reads["separated"]["forward"][k] = dict(read, text="")
    row = metric.report(cases, clips, reads, scores, inv)["pairs"]["requests"][
        "forward"
    ]
    assert row["text_changed"] == 1 and row["receipt_changed"] == 0
    assert row["gained"]["risky"] == 1 and row["same_text"]["gained"]["risky"] == 0


@pytest.mark.parametrize(
    "alter,code",
    [
        (lambda g: g.update(n=7), "ss140m_positions"),
        (lambda g: g["reverse"]["score"].update(duplicate=1), "ss140m_totals"),
        (lambda g: g["forward"]["lexical"].update(exact=0), "ss140m_totals"),
    ],
)
def test_cross_check_independent_ss132_margins(grid, monkeypatch, alter, code):
    args = _arms(grid)
    real = rescue.report

    def drift(cases, clips, reads, scores, inventory):
        out = real(cases, clips, reads, scores, inventory)
        if reads is args[2]["separated"]:
            alter(out["groups"]["overlap/requests"]["conservative"])
        return out

    monkeypatch.setattr(rescue, "report", drift)
    with pytest.raises(Invalid, match=f"^{code}$"):
        metric.report(*args)


@pytest.mark.parametrize("change", ["group", "scheduled"])
def test_paired_reports_require_same_population(grid, monkeypatch, change):
    args = _arms(grid)
    real = rescue.report

    def drift(cases, clips, reads, scores, inventory):
        out = real(cases, clips, reads, scores, inventory)
        if reads is args[2]["separated"]:
            groups = out["groups"]
            if change == "group":
                groups["another"] = groups["all"]
            else:
                groups["overlap/requests"]["scheduled"] += 1
        return out

    monkeypatch.setattr(rescue, "report", drift)
    with pytest.raises(Invalid, match="^ss140m_population$"):
        metric.report(*args)
