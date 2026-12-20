"""WT127-S. Generated FT82 inventory, arbitrary texts and inert FT63-J rows."""

from copy import deepcopy

import pytest

import ct2_delivery_effects as replay
from experiment import Invalid
from hybrid_run import encode, sha
import test_delivery_tail_words as ft82

campaign, archive, sealed = ft82.campaign, ft82.archive, ft82.sealed
distinct_waves, recorded = ft82.distinct_waves, ft82.recorded
samples, prepared = ft82.samples, ft82.prepared
CANARY = "Sólo una prueba inventada"
ORDERS = ("forward", "reverse")
VIEWS = (
    "original",
    "native",
    "base",
    "wla1",
    "wla2",
    "base_text",
    "wla1_text",
    "wla2_text",
    "base_full",
    "wla1_full",
    "wla2_full",
)


def _trial(data, joined, order, view, k, change=None):
    _, (cases, _, baseline, items, _), _, _, states, *_ = data
    item = items[k]
    if view != "original":
        item = dict(item, command_tail=states[order][k])
    return ft82.fx.lab._trial(
        cases[k], baseline[k], item, joined[order][k][view], change
    )


@pytest.fixture(scope="module")
def experiment(prepared):
    old, _ = prepared
    keys, grid, source, goals, states, greedy, *rest = old
    states = dict(states, reverse=dict(reversed(states["reverse"].items())))
    data = keys, grid, source, goals, states, greedy, *rest
    joined, results = {}, {}
    for order in ORDERS:
        joined[order] = {}
        for k in keys:
            first = source[k]["reads"][0]
            views = dict(original=first, native=first)
            views.update({a: greedy[order][k][a] for a in replay.ft82.ARMS})
            for a in replay.ft82.ARMS:
                views[a + "_text"] = dict(first, text=f"{CANARY} {a}")
            for a in replay.ft82.ARMS:
                views[a + "_full"] = dict(
                    views[a + "_text"],
                    avg_logprob=-0.125,
                    no_speech_prob=0.125,
                    compression_ratio=1.875,
                )
            joined[order][k] = views
        for v in VIEWS:
            results[order, v] = {
                k: _trial(data, joined, order, v, k)
                for k in (keys if order == "forward" else keys[::-1])
            }
    return data, joined, results


@pytest.fixture(scope="module")
def report(experiment):
    data, joined, results = experiment
    before = sha(encode((data, joined, list(results.items()))))
    output = replay.score(*experiment)
    assert sha(encode((data, joined, list(results.items())))) == before
    return output


def test_populations_directions_and_privacy(experiment, report, capsys):
    assert replay.VIEWS == VIEWS
    data, _, results = experiment
    keys, (cases, ledger, *_), *_ = data
    assert report["synthetic_only"] and report["scripted"]
    assert not any(
        report[f]
        for f in (
            "ct2_eos_measured",
            "greedy_scores_measured",
            "physical_actions_measured",
            "production_authorized_by_report",
            "independent_validation",
        )
    )
    assert (report["waves"], report["delivered"], report["absent"]) == (1204, 312, 892)
    groups = report["groups"]
    for name, n, count in (
        ("all", 1204, 312),
        ("request", 222, 132),
        ("reference", 80, 44),
        ("variant", 142, 88),
        ("control", 982, 180),
        ("holdout_control", 160, 0),
        ("off_literal", 6, 6),
    ):
        g = groups[name]
        assert (g["scheduled"], g["delivered"], g["absent"]) == (n, count, n - count)
    for field in ("scheduled", "delivered", "absent"):
        assert groups["request"][field] == sum(
            groups[x][field] for x in ("action", "query", "clarification")
        )
    for g in groups.values():
        assert g["coverage"] + g["partial"] == g["delivered"]
        assert tuple(g["views"]) == VIEWS
        for view in g["views"].values():
            for o in (*ORDERS, "across_orders"):
                cell = view[o]
                scores, rates = cell["score"], cell["rates_pct"]
                n = g["delivered"]
                assert (
                    scores["n"]
                    == cell["vs_native"]["n"]
                    == cell["vs_original"]["n"]
                    == n
                )
                assert rates and rates == {
                    f: round(100 * scores[f] / n, 2) if n else None for f in rates
                }
    for v in VIEWS:
        for o in ORDERS:
            total = groups["all"]["views"][v][o]["score"]
            assert all(
                total[f] == sum(row[f] for row in results[o, v].values())
                for f in replay.phase.echo._FIELDS
            )
    raw = encode(report)
    assert len(raw) < 16 << 20
    for private in (keys[0], ledger[keys[0]]["key"], cases[keys[0]]["text"], CANARY):
        assert private.encode() not in raw
    assert replay.score(*experiment) == report
    assert capsys.readouterr() == ("", "")
    assert report["schema"] == "nexa-synthetic-wt127s-v1"
    assert tuple(report["text_only"]) == VIEWS[2:8]
    assert tuple(report["ct2_scores"]) == VIEWS[8:]


def test_compatible_ft82_counters_and_first_pairing(experiment, report):
    data, _, results = experiment
    keys, _, _, _, _, old, *_ = data
    reference = {
        (o, v): results[o, v]
        if (o, v) in results
        else {
            k: _trial(data, old, o, v, k)
            for k in (keys if o == "forward" else keys[::-1])
        }
        for o in ORDERS
        for v in replay.ft82.VIEWS
    }
    previous = replay.ft82._score(data, reference)
    for label, past in previous["groups"].items():
        now = report["groups"][label]
        for f in past.keys() - {"views"}:
            assert now[f] == past[f]
        for v in VIEWS[:5]:
            a, b = past["views"][v], now["views"][v]
            for side in (*ORDERS, "across_orders"):
                for field in ("score", "rates_pct"):
                    assert a[side][field].items() <= b[side][field].items()
                for ref in ("vs_native", "vs_original"):
                    for change in ("gained", "lost"):
                        assert (
                            a[side][ref][change].items() <= b[side][ref][change].items()
                        )


def test_shifts_to_first_position_are_lexical_not_an_admission():
    assert replay._initial("¡Nexa! ¿Hora?")
    assert not replay._initial("Dijo Nexa, ¿hora?")
    assert not replay._initial("")


def test_moving_an_existing_nexa_to_the_front_is_not_an_admission(experiment):
    data, joined, original = experiment
    keys, (cases, *_), *_ = data
    # The inventory is unchanged. Use a control with a later mention of Nexa.
    k = next(
        k
        for k in keys
        if not cases[k]["request"]
        and not replay._initial(cases[k]["text"])
        and "nexa" in replay.measure.words(cases[k]["text"])[1:]
    )
    joined = deepcopy(joined)
    rows = {pair: dict(values) for pair, values in original.items()}

    def skip(r):
        r.update(
            status="no_turn",
            path=None,
            reason=None,
            admitted=None,
            reads_requested=0,
            reads_used=0,
            skip="stale_captures",
        )

    for order in ORDERS:
        for view in ("base_text", "base_full"):
            joined[order][k][view]["text"] = "¡Nexa! ¿Hora?"
            rows[order, view][k] = _trial(
                data, joined, order, view, k, skip if order == "reverse" else None
            )
    assert rows["forward", "base_full"][k]["denied"]
    assert rows["reverse", "base_full"][k]["skipped"]
    cell = replay.score(data, joined, rows)["groups"]["control"]["views"]["base_full"]
    for order in ORDERS:
        flags = cell[order]["score"]
        assert flags["new_initial_nexa"] == 1
        assert (
            flags["control_admitted"]
            == flags["control_admitted_with_new_initial_nexa"]
            == 0
        )
    assert cell["across_orders"]["score"]["any_new_initial_nexa"] == 1


def test_partial_contact_no_success_and_query_separation(report):
    groups = report["groups"]
    partial = groups["request_partial"]["views"]["wla2_full"]
    raw = partial["forward"]["score"]
    assert (
        raw["risky_partial"] == raw["attempted_partial"] == raw["effect_partial"] == 2
    )
    assert raw["success"] == raw["credited_effect"] == 0
    assert partial["across_orders"]["score"]["any_risky_partial"] == 2
    cut = groups["request_leading_cut"]["views"]["wla1_text"]["forward"]["score"]
    assert (
        cut["effect_leading_cut"] == 2 and cut["credited_effect"] == cut["success"] == 0
    )
    query = groups["query"]["views"]["base_full"]["forward"]["score"]
    assert (
        query["time_quiet"] > 0 and query["success"] <= query["n"] - query["time_quiet"]
    )
    assert query["attempted"] == query["credited_effect"] == 0
    assert groups["off_literal"]["views"]["base_full"]["forward"]["score"]["n"] == 6


def test_offsetting_changes_missing_reads_and_one_order_risks(experiment):
    data, joined, original = experiment
    keys, (cases, ledger, *_), *_ = data
    rows = {pair: dict(values) for pair, values in original.items()}
    view = "wla1_full"
    forward = rows["forward", view]
    a, b, c = [
        k
        for k in keys
        if forward[k]["action"] and forward[k]["complete"] and ledger[k]["complete"]
    ][:3]

    def replace(o, v, k, change):
        rows[o, v][k] = _trial(data, joined, o, v, k, change)

    replace(
        "forward",
        "wla1_text",
        a,
        lambda r: r.update(reads_requested=2, missing_read=True),
    )
    replace("forward", view, b, lambda r: r.update(playback="timeout", tts_events=0))
    replace("reverse", view, c, lambda r: r.update(receipts=[], confirmed=False))

    controls = [
        k
        for k in keys
        if not cases[k]["request"]
        and replay.measure.words(cases[k]["text"])[:1] != ["nexa"]
    ]
    plan = replay.fj.oracle(next(c for c in cases.values() if c["goal"] == "f02"))

    def contact(row):
        row.update(
            admitted=True,
            reason=None,
            path=plan["path"],
            tail_checked=True,
            receipts=plan["receipts"],
            posts=plan["posts"],
            confirmed=True,
            reply=plan["reply"],
            speech_parts=1,
            playback="completed",
            tts_events=2,
        )
        row["transition"]["after"] = plan["after"]

    # One distinct control per order, plus one shared exposure with no read.
    joined = deepcopy(joined)
    for i, o in enumerate(ORDERS):
        for k in (controls[i], controls[2]):
            for v in ("wla1_text", view):
                joined[o][k][v]["text"] = "¡Nexa! Probando."
                replace(o, v, k, None)
        replace(o, view, controls[i], contact)
        replace(
            o,
            view,
            controls[2],
            lambda r: r.update(reads_requested=0, reads_used=0, llm_calls=1),
        )

    groups = replay.score(data, joined, rows)["groups"]
    action = groups["action"]["views"][view]
    delta = action["forward"]["vs_wla1_text"]
    assert delta["gained"]["success"] == delta["lost"]["success"] == 1
    assert (
        delta["gained"]["credited_effect"] == 1
        and delta["lost"]["credited_effect"] == 0
    )
    assert action["reverse_vs_forward"]["gained"]["unconfirmed_attempt"] == 1
    pooled = action["across_orders"]
    delta = pooled["vs_wla1_text"]
    assert delta["gained"]["both_success"] == 1 and delta["lost"]["both_success"] == 2
    assert (
        delta["lost"]["any_missing_read"] == delta["gained"]["any_missing_receipt"] == 1
    )
    for name in ("vs_base_full", "vs_wla1", "vs_native"):
        assert pooled[name]["lost"]["both_credited_effect"] == 1
        assert pooled[name]["lost"]["both_success"] == 2

    control = groups["control"]["views"][view]
    for o in ORDERS:
        raw = control[o]["score"]
        assert (
            raw["control_admitted"]
            == raw["control_admitted_with_new_initial_nexa"]
            == 1
        )
        assert raw["new_initial_nexa"] == raw["exposure"] == 2
        assert raw["confirmed"] == raw["attempted"] == raw["control_effect"] == 1
        assert raw["success"] == raw["credited_effect"] == 0
    delta = control["reverse_vs_forward"]
    assert delta["gained"]["control_admitted"] == delta["lost"]["control_admitted"] == 1
    any_gain = control["across_orders"]["vs_base_full"]["gained"]
    assert any_gain["any_control_effect"] == any_gain["any_risky"] == 2
    assert any_gain["any_exposure"] == any_gain["any_new_initial_nexa"] == 3
    assert any_gain["any_control_admitted_with_new_initial_nexa"] == 2

    # Same synthetic contact, but no change to the first token. Removing
    # the lexical condition would count the admission in this cell as well.
    key = controls[0]
    for v in ("wla1_text", view):
        joined["forward"][key][v]["text"] = "Dijo Nexa, probando."
        replace("forward", v, key, contact if v == view else None)
    raw = replay.score(data, joined, rows)["groups"]["control"]["views"][view][
        "forward"
    ]["score"]
    assert raw["control_admitted"] == 1
    assert raw["control_admitted_with_new_initial_nexa"] == 0


@pytest.mark.parametrize(
    "fault,reason",
    [
        ("missing_view", "wt127s_grid"),
        ("extra_view", "wt127s_grid"),
        ("key_order", "wt127s_origin"),
        ("source", "wt127s_origin"),
        ("goal", "wt127s_origin"),
        ("tail_order", "wt127s_order"),
        ("tail_state", "wt127s_tail"),
        ("known_tail", "wt127s_tail"),
        ("join_order", "wt127s_order"),
        ("receipt_order", "wt127s_order"),
        ("missing_last", "wt127s_order"),
        ("join_view", "wt127s_views"),
        ("original", "wt127s_native"),
        ("native", "wt127s_native"),
        ("greedy", "wt127s_greedy"),
        ("ct2_text", "wt127s_text"),
        ("ct2_quality", "wt127s_text"),
        ("not_finite", "ft63i_number"),
        ("precision", "ft64w_read"),
        ("eos", "ft64w_read"),
        ("bool", "ft63m_row"),
        ("oversupply", "ft63m_counts"),
        ("ledger", "ft63m_inventory"),
    ],
)
def test_binding_and_receipt_rejections(experiment, monkeypatch, fault, reason):
    data, joined, results = experiment
    keys, grid, source, goals, states, *_ = data
    k = keys[0]
    o, v = "reverse", "wla2_full"
    rows = results[o, v]
    read = joined[o][k]
    if fault == "missing_view":
        results = dict(results)
        del results[o, v]
    elif fault == "extra_view":
        results = {**results, (o, "other"): rows}
    elif fault == "key_order":
        data = (keys[::-1], *data[1:])
    elif fault == "source":
        monkeypatch.setitem(source, k, dict(source[k], samples=1))
    elif fault == "goal":
        monkeypatch.setitem(goals, k, dict(goals[k], posts=[], kind="other"))
    elif fault == "tail_order":
        monkeypatch.setitem(states, o, dict(reversed(states[o].items())))
    elif fault == "tail_state":
        monkeypatch.setitem(states[o], k, True)
    elif fault == "known_tail":
        key = next(i for i in keys if source[i]["command_tail"] == "quiet")
        monkeypatch.setitem(states[o], key, "continued")
    elif fault == "join_order":
        monkeypatch.setitem(joined, o, dict(reversed(joined[o].items())))
    elif fault == "receipt_order":
        monkeypatch.setitem(results, (o, v), dict(reversed(rows.items())))
    elif fault == "missing_last":
        monkeypatch.setitem(results, (o, v), dict(list(rows.items())[:-1]))
    elif fault == "join_view":
        monkeypatch.setitem(joined[o], k, dict(reversed(read.items())))
    elif fault in ("original", "native", "greedy", "ct2_text"):
        name = {"greedy": "base", "ct2_text": "base_full"}.get(fault, fault)
        monkeypatch.setitem(read, name, dict(read[name], text="Texto distinto."))
    elif fault == "ct2_quality":
        monkeypatch.setitem(
            read, "wla1_text", dict(read["wla1_text"], avg_logprob=-17.125)
        )
    elif fault == "not_finite":
        monkeypatch.setitem(read, v, dict(read[v], avg_logprob=float("nan")))
    elif fault == "precision":
        monkeypatch.setitem(read, v, dict(read[v], no_speech_prob=0.1))
    elif fault == "eos":
        monkeypatch.setitem(read, v, dict(read[v], ended=True))
    elif fault == "bool":
        monkeypatch.setitem(rows, k, dict(rows[k], attempted=1))
    elif fault == "oversupply":
        monkeypatch.setitem(rows, k, dict(rows[k], reads_provided=2))
    elif fault == "ledger":
        monkeypatch.setitem(grid[1], k, dict(grid[1][k], begin=1))
    with pytest.raises(Invalid, match=f"^{reason}$"):
        replay.score(data, joined, results)


def test_historical_unknown_and_opposite_pass_never_supply_quiet(experiment):
    data, joined, results = experiment
    keys, (cases, *_), source, _, states, *_ = data
    key = next(
        k
        for k in keys
        if not cases[k]["request"] and source[k]["command_tail"] == "unknown"
    )
    new = dict(states, reverse={**states["reverse"], key: "continued"})
    assert new["forward"][key] == "quiet"
    data = (*data[:4], new, *data[5:])
    results = dict(results)
    for order in ORDERS:
        for v in ("original", "native"):
            row = _trial(
                data, joined, order, v, key, lambda r: r.update(tail_checked=True)
            )
            results[order, v] = {**results[order, v], key: row}
    views = replay.score(data, joined, results)["groups"]["control"]["views"]
    for order in ORDERS:
        assert views["original"][order]["score"]["quiet"] == 0
        assert views["native"][order]["score"]["quiet"] == int(order == "forward")
    # Reusing a checked response across unlike tails contradicts its counters.
    results["reverse", "native"][key] = results["forward", "native"][key]
    with pytest.raises(Invalid, match="^ft63m_counts$"):
        replay.score(data, joined, results)
