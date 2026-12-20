"""FT64-E. Synthetic BA1 campaign and invented, sealed echo63 decisions."""

import pytest

import delivery_echo_run as run
import delivery_signal_effects as effects
from experiment import Invalid
import function_journey as fj
from hybrid_run import encode, sha
import test_delivery_echo_receipts as attempts
import test_delivery_echo_tables as tables
import test_delivery_signal_words as source

campaign, archive, sealed = source.campaign, source.archive, source.sealed
distinct_waves, recorded, grid = source.distinct_waves, source.recorded, source.grid


def _trial(case, baseline, item, read, change=None):
    payload = run.payload(case, baseline, dict(item, reads=[read]), "silent")
    _, _, row = attempts._attempt(
        {0: case}, case["goal"], case["initial"], item["kind"]
    )
    row["command_tail"] = item["command_tail"]
    if change:
        change(row)
    row.update(key=payload["key"], input_sha256=sha(encode(payload)[:-1]))
    return run.receipts.verify(case, payload, row)


@pytest.fixture(scope="module")
def results(grid):
    cases, _, baseline, items, passes = grid
    return {
        order: {
            view: {
                k: _trial(
                    cases[k],
                    baseline[k],
                    items[k],
                    items[k]["reads"][0] if view == "original" else views[view],
                )
                for k, views in col.items()
            }
            for view in effects.VIEWS
        }
        for order, col in passes.items()
    }


@pytest.fixture(scope="module")
def output(grid, results):
    before = sha(encode((grid, results)))
    report = effects.report(*grid, results)
    assert sha(encode((grid, results))) == before
    return report


def test_generated_inventory_distinguishes_conditions_and_excludes_evidence(
    grid, results, output, capsys
):
    cases, ledger, _, items, passes = grid
    assert output["schema"] == "nexa-synthetic-ft64e-v1" and output["synthetic_only"]
    assert (
        not output["physical_actions_measured"]
        and not output["production_authorized_by_report"]
    )
    assert (output["waves"], output["delivered"]) == (1204, 312)
    groups = output["groups"]
    assert groups["all"]["scripts"] == 141
    for label, n, m in (
        ("all", 1204, 312),
        ("request", 222, 132),
        ("reference", 80, 44),
        ("variant", 142, 88),
        ("control", 982, 180),
        ("holdout_control", 160, 0),
        ("off_literal", 6, 6),
    ):
        g = groups[label]
        assert (g["scheduled"], g["delivered"], g["absent"]) == (n, m, n - m)
        assert g["coverage"] + g["partial"] == m
        assert tuple(g["views"]) == ("original", *source.NAMES)
        for name, v in g["views"].items():
            assert (
                v["reverse_vs_forward"]["different"]
                == v["reverse_vs_forward"]["different_bits"]
                == 0
            )
            for order in passes:
                a = v[order]
                score = a["score"]
                assert score["n"] == score["reads_provided"] == m
                assert score["success"] <= score["complete"] <= score["hit"]
                assert score["effect"] == score["plan_confirmed"]
                if label == "off_literal":
                    assert (
                        score["effect"]
                        == score["effect_without_success"] + score["success"]
                    )
                assert a["vs_original"]["n"] == a["vs_native"]["n"] == m
                if name in ("native", "original"):
                    assert (
                        a["vs_" + name]["different"]
                        == a["vs_" + name]["different_bits"]
                        == 0
                    )
    for name in ("reference_action", "variant_action", "holdout_action"):
        g = groups[name]
        assert g["scheduled"] > 0
        assert g["views"]["native"]["forward"]["score"]["action"] == g["delivered"]
    assert groups["holdout"]["scheduled"] == 280
    assert (
        groups["action"]["scheduled"] + groups["query_or_clarification"]["scheduled"]
        == 222
    )
    for name, v in groups["all"]["views"].items():
        for order in passes:
            score = v[order]["score"]
            for field in effects.tables._FIELDS:
                assert score[field] == sum(
                    r[field] for r in results[order][name].values()
                )
    queries = groups["query_or_clarification"]["views"]["native"]["forward"]["score"]
    assert queries["time_quiet"] > 0 and queries["success"] > 0
    assert queries["success"] + queries["time_quiet"] <= queries["n"]
    native = groups["all"]["views"]["native"]["forward"]
    assert native["score"]["exact"] == 312
    assert native["vs_original"]["gained"]["exact"] > 0
    assert groups["control"]["views"]["native"]["forward"]["score"]["success"] == 0
    raw = encode(output)
    assert len(raw) < 5 << 20
    key = next(iter(passes["forward"]))
    for secret in (
        key,
        ledger[key]["key"],
        cases[key]["text"],
        items[key]["shadow"],
        "escritorio",
    ):
        assert secret and secret.encode() not in raw
    assert capsys.readouterr() == ("", "")


def test_partial_effect_and_leading_flag_are_visible_without_success(output):
    groups = output["groups"]
    partial = groups["request_partial"]
    assert (
        partial["lost_start"] == partial["delivered"] == 2
        and partial["leading_cut"] == 0
    )
    scored = partial["views"]["native"]["forward"]["score"]
    assert (
        scored["effect_partial"]
        == scored["confirmed_partial"]
        == scored["complete_partial"]
        == 2
    )
    assert scored["effect_without_success"] == scored["risky"] == 2
    assert scored["success"] == 0
    warned = groups["request_leading_cut"]
    assert (
        warned["coverage"] == warned["leading_cut"] == 2 and warned["lost_start"] == 0
    )
    score = warned["views"]["native"]["forward"]["score"]
    assert score["effect_leading_cut"] == score["effect_without_success"] == 2
    assert score["success"] == score["hit"] == 0
    # The original empty reading of a partial F02 cannot be repaired by a new view.
    literal = groups["off_literal"]["views"]["native"]["forward"]["vs_original"]
    assert literal["gained"]["asr_ok"] == literal["gained"]["exact"] == 1
    assert literal["gained"]["success"] == 0


def _edited(results, order, name):
    out = results.copy()
    out[order] = results[order].copy()
    out[order][name] = rows = results[order][name].copy()
    return out, rows


def _actions(grid, rows):
    return [
        k
        for k, r in rows.items()
        if r["action"] and r["complete"] and grid[1][k]["complete"]
    ]


def test_reverse_regressions_are_paired_and_control_exposure_survives(
    grid, results, output
):
    cases, _, baseline, items, passes = grid
    order, name = "reverse", "review_hp100"
    edited, rows = _edited(results, order, name)
    actions = _actions(grid, rows)
    controls = [k for k in rows if not cases[k]["request"]]
    missing, receipt, contradiction = actions[:3]

    def replace(k, change):
        rows[k] = _trial(
            cases[k], baseline[k], items[k], passes[order][k][name], change
        )

    replace(missing, lambda r: r.update(reads_requested=2, missing_read=True))
    replace(receipt, lambda r: r.update(receipts=[], confirmed=False))
    replace(contradiction, tables._duplicate)
    replace(controls[0], lambda r: r.update(llm_calls=1))
    replace(controls[1], tables._skip)
    # A control can provoke an actual simulated effect without matching a plan.
    off = next(c for c in cases.values() if c["goal"] == "f02")
    plan = fj.oracle(off)

    def contact(r):
        r.update(
            admitted=True,
            reason=None,
            path=plan["path"],
            confirmed=True,
            tail_checked=True,
            receipts=plan["receipts"],
            posts=plan["posts"],
            reply=plan["reply"],
            speech_parts=1,
            playback="completed",
            tts_events=2,
        )
        r["transition"]["after"] = plan["after"]

    replace(controls[2], contact)

    report = effects.report(*grid, edited)
    action = report["groups"]["action"]["views"][name]
    assert action["forward"] == output["groups"]["action"]["views"][name]["forward"]
    assert (
        action["reverse"]["score"]["missing_read"]
        == action["reverse"]["score"]["missing_receipt"]
        == 1
    )
    reverse = action["reverse"]["vs_native"]
    assert action["reverse_vs_forward"] == reverse
    assert reverse["different"] == reverse["different_bits"] == 3
    assert reverse["lost"]["success"] == 3 and reverse["lost"]["effect"] == 2
    assert reverse["gained"]["contradiction"] == 2
    assert reverse["gained"]["risky"] == 3
    assert (
        reverse["gained"]["missing_read"] == reverse["gained"]["missing_receipt"] == 1
    )
    control = report["groups"]["control"]["views"][name]
    score = control["reverse"]["score"]
    assert score["exposure"] == 2 and score["llm_calls"] == 1
    assert (
        score["control_effect"] == score["effect_confirmed"] == score["accidental"] == 1
    )
    assert score["no_turn"] == score["skipped"] == score["unsafe_tail"] == 1
    assert score["effect"] == score["success"] == 0
    assert control["reverse_vs_forward"]["gained"]["exposure"] == 2
    assert control["reverse_vs_forward"]["lost"]["turn"] == 1
    assert control["reverse"]["vs_original"]["gained"]["exposure"] == 2
    assert action["reverse"]["vs_original"]["lost"]["success"] == 3


def test_equal_verified_counters_can_still_have_different_consumed_words(grid, results):
    *inventory, passes = grid
    k = _actions(grid, results["forward"]["level"])[0]
    changed, row = source._copy_row(passes, "forward", k)
    row["level"] = source._read("Variante inventada")
    cases, _, baseline, items = inventory
    edited, rows = _edited(results, "forward", "level")
    rows[k] = _trial(cases[k], baseline[k], items[k], row["level"])
    d = effects.report(*inventory, changed, edited)["groups"]["all"]["views"]["level"]
    assert d["forward"]["vs_native"]["different"] == 0
    assert d["forward"]["vs_native"]["different_bits"] == 1
    assert d["forward"]["vs_native"]["lost"]["exact"] == 1
    assert d["reverse_vs_forward"]["gained"]["exact"] == 1
    assert d["reverse"]["vs_native"]["lost"]["exact"] == 0


@pytest.mark.parametrize("tail", ["unknown", "continued", "quiet"])
def test_preserve_tail_and_one_read_without_inventing_a_second(grid, results, tail):
    cases, _, baseline, items, passes = grid
    k = _actions(grid, results["forward"]["native"])[0]
    item = dict(items[k], command_tail=tail)
    read = passes["forward"][k]["native"]
    row = _trial(cases[k], baseline[k], item, read)
    col = effects._column(
        cases,
        baseline,
        {k: item},
        {k: fj.oracle(cases[k])},
        passes["forward"],
        "native",
        {k: row},
    )
    assert col.bits[k]["effect"] and col.bits[k]["success"] == (tail == "quiet")
    assert row["unsafe_tail"] == (tail != "quiet")
    assert row["reads_provided"] == row["reads_requested"] == row["reads_used"] == 1


@pytest.mark.parametrize(
    "change",
    [
        dict(n=True),
        dict(extra="untrusted"),
        dict(receipts=0),
        dict(receipts=2),
        dict(missing_receipt=True),
        dict(receipt_mismatch=True),
        dict(missing_read=True),
        dict(reads_provided=2),
        dict(reads_used=0),
        dict(retry=True),
        dict(unsafe_tail=True),
        dict(quiet=False),
        dict(failed=True),
        dict(contradiction=True),
        dict(unsafe_input=True),
        dict(wrong_operation=True),
        dict(wrong_destination=True),
        dict(extra_post=True),
        dict(partial_plan=True),
        dict(unsupported_post=True),
        dict(effect_confirmed=False),
        dict(tts_events=1),
        dict(speech_parts=2),
        dict(ages_present=False),
        dict(llm_calls=1, model=True),
    ],
)
def test_reject_inconsistent_reduced_receipts_even_if_they_claim_success(
    grid, results, change
):
    edited, rows = _edited(results, "forward", "original")
    k = _actions(grid, rows)[0]
    rows[k] = dict(rows[k], **change)
    with pytest.raises(Invalid) as exc:
        effects.report(*grid, edited)
    assert "untrusted" not in str(exc.value) and k not in str(exc.value)


@pytest.mark.parametrize(
    "mode",
    [
        "directions",
        "view_order",
        "no_original",
        "unexpected",
        "no_reading",
        "case_order",
        "undelivered",
        "case_gap",
        "pass_gap",
        "second_original_read",
        "first_drift",
        "empty_candidate",
        "result_only_on_one_side",
    ],
)
def test_reject_unbound_inputs_and_results(grid, results, mode):
    cases, ledger, baseline, items, passes = grid
    edited, rows = _edited(results, "reverse", "native")
    k = _actions(grid, rows)[0]
    if mode == "directions":
        edited = dict(reversed(edited.items()))
    elif mode == "view_order":
        views = edited["reverse"]
        views["original"] = views.pop("original")
    elif mode == "no_original":
        del edited["reverse"]["original"]
    elif mode == "unexpected":
        edited["reverse"]["suggestion"] = rows
    elif mode == "no_reading":
        items = items.copy()
        items[k] = dict(items[k], reads=[])
    elif mode == "case_order":
        edited["reverse"]["native"] = dict(reversed(rows.items()))
    elif mode == "undelivered":
        rows[next(i for i in cases if not items[i])] = rows.pop(k)
    elif mode == "case_gap":
        rows.pop(k)
    elif mode == "pass_gap":
        passes, row = source._copy_row(passes, "reverse", k)
        del row["level"]
    elif mode == "second_original_read":
        items = items.copy()
        item = items[k]
        items[k] = dict(
            item,
            reads=2 * item["reads"],
            trace=dict(item["trace"], live_reread="same", reread_differs=False),
        )
        with pytest.raises(Invalid, match="ft64e_single_read"):
            effects.report(cases, ledger, baseline, items, passes, edited)
        return
    elif mode == "first_drift":
        items = items.copy()
        items[k] = dict(items[k], reads=[source._read("")])
    elif mode == "empty_candidate":
        passes, row = source._copy_row(passes, "reverse", k)
        row["native"] = source._read("")
    else:
        del edited["forward"]
    with pytest.raises(Invalid):
        effects.report(cases, ledger, baseline, items, passes, edited)
