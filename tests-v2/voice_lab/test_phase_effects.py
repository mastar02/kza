"""FT78-E. Generated FJ2 inputs and in-memory FT63-J receipt doubles."""

import pytest

from experiment import Invalid
from hybrid_run import encode, sha
import phase_effects as phase
import test_delivery_signal_effects as lab

campaign, archive, sealed = lab.campaign, lab.archive, lab.sealed
distinct_waves, recorded = lab.distinct_waves, lab.recorded
grid, results, output = lab.grid, lab.results, lab.output


@pytest.fixture(scope="module")
def samples(recorded):
    inventory, _ = recorded
    cases, ledger, baseline, items = inventory
    passes = {
        order: {
            k: {v: lab.source._read(c["text"]) for v in phase.VIEWS[1:]}
            for k, c in cases.items()
            if ledger[k] is not None
        }
        for order in phase.ORDERS
    }
    results = {
        order: {
            view: {
                k: lab._trial(
                    cases[k],
                    baseline[k],
                    items[k],
                    items[k]["reads"][0] if view == "original" else col[view],
                )
                for k, col in grid.items()
            }
            for view in phase.VIEWS
        }
        for order, grid in passes.items()
    }
    return *inventory, passes, results


@pytest.fixture(scope="module")
def report(samples):
    prior = sha(encode(samples))
    result = phase.report(*samples)
    assert prior == sha(encode(samples))
    return result


def test_separate_denominators_and_private_output(samples, report, capsys):
    cases, ledger, _, items, passes, results = samples
    assert phase.VIEWS == ("original", "native", "left5", "left160", "left165")
    assert phase.ORDERS == ("forward", "reverse")
    assert report["schema"] == "nexa-synthetic-ft78e-v1"
    assert report["synthetic_only"] and not report["independent_validation"]
    assert not report["physical_actions_measured"]
    assert not report["production_authorized_by_report"]
    assert (report["waves"], report["delivered"], report["absent"]) == (1204, 312, 892)
    groups = report["groups"]
    for name, n, m in (
        ("all", 1204, 312),
        ("request", 222, 132),
        ("reference", 80, 44),
        ("variant", 142, 88),
        ("control", 982, 180),
        ("holdout_control", 160, 0),
        ("off_literal", 6, 6),
    ):
        group = groups[name]
        assert (group["scheduled"], group["delivered"], group["absent"]) == (
            n,
            m,
            n - m,
        )
    assert groups["all"]["scripts"] == 141
    assert set(groups) == phase.words._groups(
        cases, ledger, passes["forward"]
    ).keys() | {
        "action",
        "reference_action",
        "variant_action",
        "holdout_action",
        "query_or_clarification",
    }
    for g in groups.values():
        assert g["coverage"] + g["partial"] == g["delivered"]
        assert tuple(g["views"]) == phase.VIEWS
        for name, view in g["views"].items():
            assert view["reverse_vs_forward"]["different_bits"] == 0
            for order in (*phase.ORDERS, "across_orders"):
                cell = view[order]
                score, rates = cell["score"], cell["rates_pct"]
                n = g["delivered"]
                assert (
                    score["n"]
                    == cell["vs_native"]["n"]
                    == cell["vs_original"]["n"]
                    == n
                )
                assert ("vs_left160" in cell) is (name == "left165")
                assert rates and rates == {
                    f: round(score[f] * 100 / n, 2) if n else None for f in rates
                }
                if order == "across_orders":
                    assert score["both_success"] == view["forward"]["score"]["success"]
                    continue
                assert score["success"] <= score["coverage"]
                assert score["credited_effect"] <= min(
                    score["effect"], score["coverage"]
                )
                if name in ("original", "native"):
                    assert not any(cell["vs_" + name]["gained"].values())
                    assert not any(cell["vs_" + name]["lost"].values())
    for name, view in groups["all"]["views"].items():
        for order, grid in results.items():
            assert all(
                view[order]["score"][f] == sum(r[f] for r in grid[name].values())
                for f in phase.echo._FIELDS
            )
    raw = encode(report)
    key = next(iter(passes["forward"]))
    assert len(raw) < 5 << 20
    for secret in (
        key,
        ledger[key]["key"],
        items[key]["shadow"],
        cases[key]["text"],
        "escritorio",
    ):
        assert secret and secret.encode() not in raw
    assert capsys.readouterr() == ("", "")


def test_common_trials_reproduce_every_ft64e_counter_and_pair(output, report):
    # The original FT64 fixtures build and verify all eleven views independently.
    for group, old in output["groups"].items():
        new = report["groups"][group]
        for field in old.keys() - {"views"}:
            assert new[field] == old[field]
        for name in ("original", "native", "left160"):
            left, right = old["views"][name], new["views"][name]
            for order in phase.ORDERS:
                assert left[order]["score"].items() <= right[order]["score"].items()
            pairs = [(left["reverse_vs_forward"], right["reverse_vs_forward"])]
            pairs.extend(
                (left[o][ref], right[o][ref])
                for o in phase.ORDERS
                for ref in ("vs_original", "vs_native")
            )
            for a, b in pairs:
                for field in ("n", "different", "different_bits"):
                    assert a[field] == b[field]
                for field in ("gained", "lost"):
                    assert a[field].items() <= b[field].items()


def test_partial_and_vetoed_plans_remain_observable_without_credit(report):
    groups = report["groups"]
    for group in ("request_partial", "request_leading_cut"):
        view = groups[group]["views"]["left5"]
        score = view["forward"]["score"]
        assert score["effect"] == score["effect_without_success"] == 2
        assert score["credited_effect"] == score["success"] == 0
        assert view["across_orders"]["score"]["both_credited_effect"] == 0
        assert view["across_orders"]["score"]["any_risky"] == 2
    assert groups["request_partial"]["views"]["left5"]["forward"]["score"]["reply"] == 2
    off = groups["off_literal"]["views"]["left5"]["forward"]["vs_original"]
    assert off["gained"]["exact"] == 1
    assert off["gained"]["success"] == off["gained"]["credited_effect"] == 0
    query = groups["query_or_clarification"]["views"]["left5"]["forward"]["score"]
    assert (
        query["time_quiet"] > 0
        and 0 < query["success"] <= query["n"] - query["time_quiet"]
    )
    assert query["credited_effect"] == 0


def test_unpaired_risk_and_offsetting_changes_on_the_same_view(samples):
    cases, _, baseline, items, passes, results = samples
    rows = results["forward"]["native"]
    silent, missing, lost = lab._actions(samples, rows)[:3]
    a, b, c = [k for k in rows if rows[k]["control"]][:3]
    edited = results

    def replace(order, view, k, change):
        nonlocal edited
        edited, column = lab._edited(edited, order, view)
        column[k] = lab._trial(
            cases[k], baseline[k], items[k], passes[order][k][view], change
        )

    replace(
        "forward",
        "left160",
        missing,
        lambda r: r.update(reads_requested=2, missing_read=True),
    )
    replace(
        "forward",
        "left165",
        silent,
        lambda r: r.update(playback="timeout", tts_events=0),
    )
    replace(
        "reverse", "left165", lost, lambda r: r.update(receipts=[], confirmed=False)
    )
    for order, key in (("forward", a), ("reverse", b), ("forward", c), ("reverse", c)):
        replace(order, "left165", key, lambda r: r.update(llm_calls=1))
    groups = phase.report(*samples[:-1], edited)["groups"]
    action = groups["action"]["views"]["left165"]
    delta = action["forward"]["vs_left160"]
    assert delta["gained"]["success"] == delta["lost"]["success"] == 1
    assert (
        delta["gained"]["credited_effect"] == 1
        and delta["lost"]["credited_effect"] == 0
    )
    assert action["forward"]["vs_native"]["lost"]["success"] == 1
    assert action["forward"]["vs_native"]["lost"]["credited_effect"] == 0
    assert action["reverse"]["vs_native"]["lost"]["credited_effect"] == 1
    assert action["reverse_vs_forward"]["gained"]["unconfirmed_attempt"] == 1
    assert action["reverse"]["score"]["missing_receipt"] == 1
    both = action["across_orders"]["vs_left160"]
    assert both["gained"]["both_success"] == 1 and both["lost"]["both_success"] == 2
    assert (
        both["gained"]["any_unconfirmed_attempt"]
        == both["lost"]["any_missing_read"]
        == 1
    )
    control = groups["control"]["views"]["left165"]
    assert (
        control["forward"]["score"]["exposure"]
        == control["reverse"]["score"]["exposure"]
        == 2
    )
    order = control["reverse_vs_forward"]
    assert order["gained"]["exposure"] == order["lost"]["exposure"] == 1
    either = control["across_orders"]
    assert either["score"]["any_exposure"] == either["score"]["any_model"] == 3
    assert either["vs_native"]["gained"]["any_exposure"] == 3
    assert either["score"]["both_success"] == 0


def test_consumed_words_change_even_if_the_double_returns_identical_counters(samples):
    cases, _, baseline, items, passes, results = samples
    edited, rows = lab._edited(results, "reverse", "left5")
    key = lab._actions(samples, rows)[0]
    changed, row = lab.source._copy_row(passes, "reverse", key)
    row["left5"] = lab.source._read("Otra frase inventada.")
    rows[key] = lab._trial(cases[key], baseline[key], items[key], row["left5"])
    g = phase.report(*samples[:4], changed, edited)["groups"]["all"]
    order = g["views"]["left5"]["reverse_vs_forward"]
    assert order["different"] == 0 and order["different_bits"] == 1
    assert order["lost"]["exact"] == 1


def test_a_control_with_a_backed_post_never_becomes_a_benefit(samples):
    cases, _, baseline, items, passes, results = samples
    edited, rows = lab._edited(results, "reverse", "left5")
    key = next(k for k, row in rows.items() if row["control"])
    action = lab._actions(samples, rows)[0]
    plan = phase.fj.oracle(next(c for c in cases.values() if c["goal"] == "f02"))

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

    for k, edit in ((key, contact), (action, lab.tables._duplicate)):
        rows[k] = lab._trial(
            cases[k], baseline[k], items[k], passes["reverse"][k]["left5"], edit
        )
    groups = phase.report(*samples[:-1], edited)["groups"]
    cell = groups["control"]["views"]["left5"]
    raw = cell["reverse"]["score"]
    assert raw["attempted"] == raw["control_effect"] == raw["effect_confirmed"] == 1
    assert raw["success"] == raw["credited_effect"] == raw["effect"] == 0
    risk = cell["across_orders"]["vs_native"]["gained"]
    assert (
        risk["any_exposure"]
        == risk["any_control_effect"]
        == risk["any_accidental"]
        == risk["any_risky"]
        == 1
    )
    assert (
        groups["action"]["views"]["left5"]["across_orders"]["score"]["any_duplicate"]
        == 1
    )


@pytest.mark.parametrize(
    "fault,code",
    [
        ("ledger", "ft63m_inventory"),
        ("baseline", "ft63m_inventory"),
        ("source", "ft78e_inventory"),
        ("read_order", "ft78e_orders"),
        ("trial_order", "ft78e_orders"),
        ("moved_case", "ft78e_grid"),
        ("missing_case", "ft78e_grid"),
        ("missing_original", "ft78e_grid"),
        ("extra_result", "ft78e_grid"),
        ("missing_result", "ft78e_grid"),
        ("no_left5", "ft78e_views"),
        ("unexpected", "ft78e_views"),
        ("view_order", "ft78e_views"),
        ("text_only", "ft64w_read"),
        ("truncated", "ft64w_read"),
        ("empty_hit", "ft63m_outcome"),
        ("precision", "ft64w_read"),
        ("integer", "ft63i_number"),
        ("infinite", "ft63i_number"),
        ("nul", "ft63i_text"),
    ],
)
def test_reject_wrong_joins_and_unmeasured_substitutes(samples, fault, code):
    cases, ledger, base, items, inputs, results = samples
    trials, rows = lab._edited(results, "forward", "left5")
    key = lab._actions(samples, rows)[0]
    passes, col = lab.source._copy_row(inputs, "forward", key)
    col["left5"] = read = col["left5"].copy()
    if fault == "ledger":
        ledger = {**ledger, key: None}
    elif fault == "baseline":
        base = dict(reversed(base.items()))
    elif fault == "source":
        items = {**items, key: dict(items[key], rms=0.125)}
    elif fault == "read_order":
        passes = dict(reversed(passes.items()))
    elif fault == "trial_order":
        trials = dict(reversed(trials.items()))
    elif fault == "moved_case":
        rows[key] = rows.pop(key)
    elif fault == "missing_case":
        passes["reverse"] = inputs["reverse"].copy()
        del passes["reverse"][key]
    elif fault == "missing_original":
        del trials["forward"]["original"]
    elif fault == "extra_result":
        rows[next(k for k in cases if not ledger[k])] = rows[key]
    elif fault == "missing_result":
        del rows[key]
    elif fault == "no_left5":
        del col["left5"]
    elif fault == "unexpected":
        col["parakeet"] = read
    elif fault == "view_order":
        col["left5"] = col.pop("left5")
    elif fault == "text_only":
        col["left5"] = read["text"]
    elif fault == "truncated":
        del read["no_speech_prob"]
    elif fault == "empty_hit":
        read["text"] = ""
    elif fault == "precision":
        read["no_speech_prob"] = 0.1
    elif fault == "integer":
        read["compression_ratio"] = True
    elif fault == "infinite":
        read["avg_logprob"] = float("-inf")
    else:
        read["text"] = "contenido\x00"
    with pytest.raises(Invalid, match=f"^{code}$"):
        phase.report(cases, ledger, base, items, passes, trials)


def test_reject_second_source_read_even_with_matching_synthetic_seal(
    samples, monkeypatch
):
    cases, ledger, base, originals, passes, results = samples
    items = originals.copy()
    k = next(iter(passes["forward"]))
    original = items[k]
    items[k] = dict(
        original,
        reads=original["reads"] * 2,
        trace=dict(original["trace"], live_reread="same", reread_differs=False),
    )
    monkeypatch.setattr(phase.signals, "ITEMS", sha(encode(list(items.items()))))
    with pytest.raises(Invalid, match="^ft78e_single_read$"):
        phase.report(cases, ledger, base, items, passes, results)


@pytest.mark.parametrize(
    "mutation,code",
    [
        (dict(n=True), "ft63m_row"),
        (dict(unknown=0), "ft63m_row"),
        (dict(unsafe_tail=True), "ft63m_counts"),
        (dict(reads_used=0), "ft63m_counts"),
        (dict(reads_provided=2), "ft63m_counts"),
        (dict(wrong_destination=True), "ft64e_plan"),
        (dict(tts_events=1), "ft64e_trial"),
        (dict(missing_receipt=True), "ft64e_plan"),
        (dict(wrong_route=True), "ft63m_outcome"),
    ],
)
def test_inconsistent_counters_are_rejected(samples, mutation, code):
    trials, rows = lab._edited(samples[-1], "forward", "original")
    k = lab._actions(samples, rows)[0]
    rows[k] = dict(rows[k], **mutation)
    with pytest.raises(Invalid, match=f"^{code}$"):
        phase.report(*samples[:-1], trials)
