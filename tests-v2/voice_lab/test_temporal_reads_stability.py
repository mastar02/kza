"""HX947. Synthetic HX940 runs through the real ordinal and verdict readers."""

from collections import deque
from copy import deepcopy
import json

import pytest

from experiment import Invalid
from hybrid_run import encode
import temporal_reads_house as house
import temporal_reads_score as score
from temporal_reads_stability import report
from test_temporal_reads_house import _executor
import test_temporal_reads_score as rig

sample = rig.sample
trial = rig.trial


def _paired(trial):
    return trial[0], {order: deepcopy(trial[1:]) for order in house._ORDERS}


def _run(bank, edit, change=None):
    """Change replies before FT63 validation, even for identical scripts."""
    wla, nano = {}, {}
    for item in bank.deliveries.values():
        pin = item["digest"]
        wla[pin] = dict(rig._row(item["clip"], rig.CALL), key=pin)
        if wla[pin]["samples"] % rig.F == 0:
            nano[pin] = rig.CALL
    columns = dict(forward=(wla, nano), reverse=deepcopy((wla, nano)))
    if change:
        change(*columns["reverse"])
    queue = deque()
    for order, pair in columns.items():
        plans = house.build(bank, *pair)[0]
        for name, plan in plans.items():
            for ref, (_, script) in plan.items():
                queue.append((order, name, bank.deliveries[ref], encode(script)[:-1]))
    fake = _executor(bank, columns)

    def execute(body):
        replies = []
        for line in body.splitlines():
            order, name, item, expected = queue.popleft()
            assert line == expected
            row = json.loads(fake(line))
            edit(order, name, item, row)
            replies.append(encode(row))
        return b"".join(replies)

    files, proof, results = house.run(bank, columns, execute)
    assert not queue
    assert house.run(bank, columns, pytest.fail, stored=files) == (
        files,
        proof,
        results,
    )
    return results


def test_every_stable_wave_matches_one_pass_including_empty_groups(trial):
    bank, runs = _paired(trial)
    before = deepcopy((bank, runs))
    one = score.report(*trial)["reports"]
    out = report(bank, runs)
    assert (bank, runs) == before
    assert out["synthetic_only"] and not out["production_authorized_by_report"]
    raw = encode(out)
    assert len(raw) < 4 * 1024**2
    assert not any(s.encode() in raw for s in (*bank.cases, *bank.deliveries, rig.CALL))
    rig._integers(out["reports"])
    for mode, arms in one.items():
        for arm, splits in arms.items():
            for split, groups in splits.items():
                paired = out["reports"][mode][arm][split]
                assert paired.keys() == groups.keys()
                for key, control in groups.items():
                    row = paired[key]
                    assert row["veto"] == {} and row["disagreement"] == 0
                    for field in (
                        "n",
                        "published",
                        "publications",
                        "short_clock",
                        "nano_length",
                    ):
                        assert row[field] == control[field]
                    matrix = row["parakeet_to_nano"]
                    assert matrix["unavailable"] + matrix["comparable"] == row["n"]
                    assert matrix["unavailable"] == sum(
                        matrix[k]
                        for k in (
                            "unpublished",
                            "short_clock_only",
                            "nano_length_only",
                            "both_exclusions",
                        )
                    )
                    for field in ("hit", "success", "full_success"):
                        assert (
                            sum(matrix[field][x][x] for x in ("gained", "lost", "same"))
                            == matrix["comparable"]
                        )
                        for name in ("parakeet", "nano"):
                            assert row[name][field]["both"] == control[name][field]
                            assert sum(row[name][field].values()) == row["n"]
                            assert (
                                row[name][field]["neither"]
                                == row["n"] - control[name][field]
                            )
                    for name in ("parakeet", "nano"):
                        for field in (
                            "eligible",
                            "represented",
                            "missing",
                            "risk",
                            "duplicate",
                            "exposure",
                        ):
                            assert row[name][field] == control[name][field]
    groups = out["reports"]["normal"]["budget"]["total"]
    assert groups["f02"]["parakeet_to_nano"]["success"]["gained"]["gained"] == 2
    assert groups["controls"]["any_reader"]["exposure"] == 1


def test_compensating_gains_across_waves_do_not_hide_order_drift(trial):
    bank = trial[0]

    def edit(order, name, item, row):
        left = (name == "nano") == (order == "reverse")
        if (
            item["id"] == rig.OFF[2 if left else 3]
            and item["mode"] == "normal"
            and item["arm"] == "budget"
        ):
            row.update(reads_requested=2, missing_read=True)

    results = _run(bank, edit)
    # Same one-pass totals in each cell, but opposite changes for two waves.
    a, b = (score.report(bank, *data) for data in results.values())
    assert a == b
    row = report(bank, results)["reports"]["normal"]["budget"]["tune"]["f02"]
    assert row["n"] == 6 and row["disagreement"] == 2
    for name in ("parakeet", "nano"):
        assert row[name]["success"] == dict(
            both=3, forward_only=1, reverse_only=1, neither=1
        )
        assert row["veto"][name + "_score_drift"] == row[name]["risk"] == 2
        assert row[name]["effect_drift"] == row[name]["input_drift"] == 0
    assert row["any_reader"]["risk"] == 2
    x = row["parakeet_to_nano"]["success"]
    assert x["gained"]["lost"] == x["lost"]["gained"] == 1
    assert x["same"]["same"] == 3


def test_one_sided_playback_change_orients_each_axis_without_losing_the_hit(trial):
    bank = trial[0]

    def edit(order, name, item, row):
        if order == "forward" and name == "nano" and item["id"] == rig.OFF[0]:
            row["playback"] = "unconfirmed"

    results = _run(bank, edit)
    row = report(bank, results)["reports"]["normal"]["budget"]["tune"]["f02"]
    assert row["nano"]["success"] == dict(
        both=4, forward_only=0, reverse_only=1, neither=1
    )
    assert row["nano"]["hit"]["both"] == row["parakeet"]["success"]["both"] == 5
    assert row["veto"] == {"nano_score_drift": 1, "nano_response_drift": 1}
    transitions = row["parakeet_to_nano"]
    assert transitions["hit"]["same"]["same"] == 5
    assert transitions["success"]["lost"]["same"] == 1
    assert transitions["success"]["same"]["lost"] == 0


def test_ordinal_changes_with_repeated_scripts_and_distinct_witnesses(trial):
    bank = trial[0]

    def edit(order, name, item, row):
        if (
            item["mode"] != "strict"
            or item["arm"] != "geometry"
            or item["id"] != rig.OFF[0]
        ):
            return
        if item["ordinal"] == (1 if order == "forward" else 2) and (
            name == "parakeet" or order == "forward"
        ):
            row.update(rig._denied(bank.cases[item["id"]]))

    results = _run(bank, edit)
    row = report(bank, results)["reports"]["strict"]["geometry"]["tune"]["f02"]
    assert row["publications"] == 2 and row["disagreement"] == 1
    assert row["parakeet"]["duplicate"] == 0
    assert row["nano"]["duplicate"] == row["any_reader"]["duplicate"] == 1
    for name in ("parakeet", "nano"):
        assert row[name]["success"]["neither"] == 6
        assert row["veto"][name + "_effect_drift"] == row[name]["score_drift"] == 1


def test_equal_score_totals_cannot_mask_changed_post_or_control_exposure(trial):
    bank = trial[0]

    def edit(order, name, item, row):
        if item["id"] == rig.NO and name == "nano":
            row["posts"] = [
                dict(path="light/turn_off", body=dict(entity_id="light." + order))
            ]
        if item["id"] == rig.UNNAMED and name == "parakeet" and order == "reverse":
            row["llm_calls"] = 1

    results = _run(bank, edit)
    guard = report(bank, results)["reports"]["normal"]["budget"]["guard"]
    deny = guard["prohibition"]
    assert deny["veto"] == {"nano_effect_drift": 1}
    assert deny["nano"]["score_drift"] == 0
    assert deny["nano"]["risk"] == deny["nano"]["accidental"] == 1
    assert guard["unnamed"]["parakeet"]["exposure"] == 1
    assert guard["controls"]["any_reader"]["exposure"] == 2


def test_noncomparable_exclusions_do_not_count_as_reader_losses(trial, monkeypatch):
    original = rig._clips

    def clips(mode, arm, key):
        if key == rig.VARIANT and mode == "normal":
            half = rig._cut(16, 48 * rig.F + 640)
            return [half] if arm != "geometry" else [half, rig._cut(5, 24 * rig.F)]
        return original(mode, arm, key)

    monkeypatch.setattr(rig, "_clips", clips)
    bank = rig._bank(trial[0].cases)

    def edit(order, name, item, row):
        if item["id"] == rig.VARIANT and item["arm"] == "silent" and order == "reverse":
            row["playback"] = "unconfirmed"

    results = _run(bank, edit)
    panels = report(bank, results)["reports"]
    one = panels["normal"]["silent"]["holdout"]["all"]["parakeet_to_nano"]
    assert one["parakeet_success_nano_unavailable"] == 1
    assert one["parakeet_both_success_nano_unavailable"] == 0
    x = panels["normal"]["budget"]["holdout"]["requests"]["parakeet_to_nano"]
    assert (
        x["parakeet_success_nano_unavailable"]
        == x["parakeet_both_success_nano_unavailable"]
        == 1
    )
    assert x["nano_length_only"] == 1 and x["comparable"] == 0
    assert not any(sum(v.values()) for v in x["success"].values())
    y = panels["normal"]["geometry"]["holdout"]["all"]["parakeet_to_nano"]
    assert y["both_exclusions"] == 1 and y["parakeet_success_nano_unavailable"] == 0
    assert (
        panels["strict"]["geometry"]["holdout"]["all"]["parakeet_to_nano"][
            "short_clock_only"
        ]
        == 1
    )


def test_script_drift_and_unused_literal_drift_remain_distinct(trial):
    bank = trial[0]

    def change(wla, nano):
        for k in nano:
            if wla[k]["samples"] in (24 * rig.F, 25 * rig.F):
                nano[k] = rig.EXTRA

    results = _run(bank, lambda *args: None, change)
    panels = report(bank, results)["reports"]
    # The short clip has no FT63 response, yet has a Nano observation.
    row = panels["strict"]["geometry"]["holdout"]["all"]
    assert row["literal_drift"]["nano"] == 1
    assert row["veto"] == {"nano_literal_drift": 1}
    regular = panels["strict"]["budget"]["holdout"]["all"]
    assert regular["parakeet"]["input_drift"] == 0
    assert (
        regular["nano"]["score_drift"] == 0 and regular["veto"]["nano_input_drift"] == 1
    )


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ("traversal", "hx947_orders"),
        ("missing", "hx947_orders"),
        ("columns", "hx947_columns"),
        ("plan", "hx947_exclusions"),
        ("order", "hx939_order"),
        ("last", "hx939_order"),
        ("ordinal", "hx936_delivery"),
        ("score", "hx935_fields"),
        ("position", "hx936_position"),
    ],
)
def test_wrong_pass_ordinal_or_incomplete_evidence_fails_closed(trial, change, reason):
    bank, runs = _paired(trial)
    reasons, literals, outcomes = runs["reverse"]
    scores, rows = outcomes["nano"]
    if change == "traversal":
        runs = dict(reversed(runs.items()))
    elif change == "missing":
        del runs["forward"]
    elif change == "columns":
        runs["reverse"] = reasons, literals, dict(reversed(outcomes.items()))
    elif change == "plan":
        reasons[next(reversed(reasons))] = "short_clock"
    elif change == "order":
        outcomes["nano"] = scores, dict(reversed(rows.items()))
    elif change == "last":
        scores.popitem()
        rows.popitem()
    elif change == "ordinal":
        next(p for p in bank.positions if len(p["clips"]) > 1)["clips"].reverse()
    elif change == "score":
        scores[next(reversed(scores))]["hit"] = 1
    elif change == "position":
        bank.positions[-1], bank.positions[-2] = bank.positions[-2], bank.positions[-1]
    with pytest.raises(Invalid, match="^" + reason + "$"):
        report(bank, runs)


@pytest.mark.parametrize("order", ["forward", "reverse"])
def test_asymmetric_receipt_fields_fail_in_either_direction(trial, order):
    bank, runs = _paired(trial)
    rows = runs[order][2]["nano"][1]
    next(iter(rows.values()))["unexpected"] = True
    # Public reporting authenticates both rows in HX935 before comparison.
    with pytest.raises(Invalid, match="^hx935_fields$"):
        report(bank, runs)

    from temporal_reads_stability import _drift

    ref = next(iter(rows))
    with pytest.raises(Invalid, match="^hx947_fields$"):
        _drift([ref], *(run[2]["nano"] for run in runs.values()))
