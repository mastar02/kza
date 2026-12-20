"""FT63-M. In-memory synthetic BA1/FJ2 campaign and fabricated echo63 outputs."""

from copy import deepcopy

import pytest

import delivery_echo_tables as tables
from experiment import Invalid
from hybrid_run import encode
import test_delivery_echo as inputs
import test_delivery_echo_receipts as attempts

campaign, archive, sealed = inputs.campaign, inputs.archive, inputs.sealed


def _verified(case, item, model="silent", change=None, *, initial=None):
    _, p, r = attempts._attempt(
        {0: case}, case["goal"], initial or case["initial"], item["kind"], model
    )
    p.update({k: v for k, v in item.items() if k != "trace"})
    r["command_tail"] = p["command_tail"]
    if change:
        change(r)
    attempts._seal(case, p, r)
    return attempts.echo.verify(case, p, r)


@pytest.fixture(scope="module")
def sample(sealed):
    cases, ledger, baseline, items = inputs.echo.load(inputs.ROOT)
    runs = {}
    for model in tables.MODELS:
        forward = {k: _verified(cases[k], v, model) for k, v in items.items() if v}
        runs[model] = dict(forward=forward, reverse=deepcopy(forward))
    return cases, ledger, baseline, items, runs


@pytest.fixture(scope="module")
def panel(sample):
    return tables.report(*sample)


def test_preserve_the_whole_campaign_without_pooling_or_exporting_evidence(
    sample, panel
):
    cases, ledger, baseline, items, runs = sample
    raw = encode(panel)
    assert len(raw) < 8 << 20 and raw == encode(tables.report(*sample))
    for secret in (
        next(iter(cases)),
        next(iter(ledger.values()))["key"],
        "Nexa",
        inputs.PRIVATE,
        "escritorio",
    ):
        assert secret.encode() not in raw
    assert list(panel["models"]) == ["silent", "turn_on", "turn_off"]
    assert len({e["key"] for e in ledger.values() if e}) == 311
    for model, modes in panel["models"].items():
        assert modes["discordance"]["all"]["different"] == 0
        for order in ("forward", "reverse"):
            cells = modes[order]
            rows = runs[model][order]
            all_rows = cells["all"]
            assert (all_rows["n"], all_rows["absent"], all_rows["delivered"]) == (
                1204,
                892,
                312,
            )
            assert all_rows["coverage"] + all_rows["partial"] == 312
            assert all_rows["leading_cut"] == all_rows["lost_start"] == 3
            assert all_rows["turn"] == 312 and all_rows["no_turn"] == 0
            assert all_rows["request"] == 132 and all_rows["control"] == 180
            assert all_rows["multi_rate"] == 156
            for metric in tables._FIELDS:
                if metric != "n":
                    assert all_rows[metric] == sum(r[metric] for r in rows.values())
            assert cells["request"]["n"] == 222 and cells["control"]["n"] == 982
            assert cells["request"]["delivered"] == 132
            assert cells["control"]["delivered"] == 180
            assert [
                cells["by_cohort"][g]["delivered"]
                for g in ("reference", "variant", "control")
            ] == [44, 88, 180]
            assert cells["by_kind"]["absent"]["n"] == 892
            assert cells["by_kind"]["absent"]["delivered"] == 0
            assert (
                cells["by_kind"]["primary"]["n"]
                == cells["by_kind"]["multi_rate"]["n"]
                == 156
            )
            assert (
                cells["holdout"]["n"]
                == cells["holdout_request"]["n"] + cells["holdout_control"]["n"]
            )
            assert cells["holdout"]["n"] == sum(
                c["split"] == "holdout" for c in cases.values()
            )
            assert set(cells["by_goal"]) == {f"f{i:02d}" for i in range(1, 13)}
            assert cells["by_expected"]["off"] == cells["by_goal"]["f02"]
            assert cells["off_literal"]["n"] == 6 and cells["off_variant"]["n"] == 22
            assert cells["by_control"]["withdrawal"]["n"] == 32
            assert set(all_rows["bits"]) == set(tables.delta.BITS)
            for bit, counts in all_rows["bits"].items():
                assert all_rows["fj2_all"][bit] == sum(
                    v["bits"][bit] for v in baseline.values()
                )
                assert counts["fj2"] == sum(baseline[k]["bits"][bit] for k in rows)
                for side in ("fj2", "echo"):
                    assert counts[side] == counts["both"] + counts[side + "_only"]
            changes = [
                x["fj2_only"] + x["echo_only"] for x in all_rows["bits"].values()
            ]
            assert max(changes) <= all_rows["different_bits"] <= min(312, sum(changes))
            assert all_rows["bits"]["command"]["both"] == 312
            assert all_rows["bits"]["coverage"]["both"] == all_rows["coverage"]
            assert all_rows["bits"]["effect"]["echo"] == all_rows["plan_confirmed"]
            assert all_rows["bits"]["reply"]["echo"] == all_rows["correct_reply"]
            assert all_rows["bits"]["success"]["echo"] <= all_rows["covered_complete"]
            clock = cells["by_goal"]["f09"]
            assert clock["time_form"] == clock["delivered"] > 0
            assert (
                clock["hit"]
                == clock["complete"]
                == clock["bits"]["success"]["echo"]
                == 0
            )


def _skip(r):
    r.update(
        status="no_turn",
        admitted=None,
        reason=None,
        path=None,
        wake_gate=None,
        multi_rate_gate=None,
        skip="stale_captures",
        reads_requested=0,
        reads_used=0,
    )


def _untouched(r):
    r.update(
        posts=[], receipts=[], confirmed=False, reply="No hice cambios en la casa."
    )
    r["transition"]["after"] = r["transition"]["before"].copy()


def _duplicate(r):
    r["posts"] *= 2
    r["receipts"] *= 2


def test_disagreements_count_positions_and_preserve_causality(sample, panel):
    cases, ledger, baseline, items, runs = sample
    model = "turn_on"
    pair = deepcopy(runs[model])
    a, b = pair.values()
    controls = [
        k for k, r in a.items() if r["control"] and baseline[k]["bits"]["exact"]
    ]
    actions = [
        k
        for k, r in a.items()
        if r["action"] and r["complete"] and ledger[k]["complete"]
    ]
    for k, change in (
        (controls[0], _skip),
        (controls[1], lambda r: r.update(llm_calls=3)),
        (actions[0], _untouched),
        (actions[1], _duplicate),
        (actions[2], lambda r: r.update(playback="timeout", tts_events=0)),
    ):
        b[k] = _verified(cases[k], items[k], model, change)
    # A different call count can leave all 17 bits unchanged.
    k = controls[2]
    for rows, calls in ((a, 2), (b, 4)):
        rows[k] = _verified(
            cases[k], items[k], model, lambda r: r.update(llm_calls=calls)
        )
    results = tables.report(*sample[:-1], dict(runs, turn_on=pair))["models"]
    assert results["silent"] == panel["models"]["silent"]
    assert results["turn_off"] == panel["models"]["turn_off"]
    result = results[model]
    diff = result["discordance"]["all"]
    assert diff["n"] == 1204 and diff["delivered"] == 312
    assert diff["different"] == 6 and diff["different_bits"] == 5
    assert diff["fields"]["llm_calls"] == 2
    forward, reverse = (result[d]["all"] for d in tables.ORDERS)
    assert (forward["model"], forward["llm_calls"]) == (1, 2)
    assert (reverse["model"], reverse["llm_calls"]) == (2, 7)
    assert reverse["absent"] == forward["absent"] == 892
    assert reverse["skipped"] == reverse["no_turn"] == 1
    assert reverse["denied"] == forward["denied"] - 1
    assert reverse["admitted"] == forward["admitted"]
    assert reverse["confirmed"] == forward["confirmed"] - 1
    assert reverse["hit"] == forward["hit"] - 2
    assert reverse["complete"] == forward["complete"] - 3
    assert reverse["duplicate"] == 1
    for field, loss in (
        ("asr_ok", 1),
        ("exact", 1),
        ("attempted", 1),
        ("effect", 2),
        ("reply", 3),
        ("success", 3),
    ):
        assert diff["bits"][field]["forward_only"] == loss
        assert diff["bits"][field]["reverse_only"] == 0
    for field in ("asr_ok", "exact"):
        assert reverse["bits"][field]["fj2_only"] == 1
    assert diff["bits"]["exposure"]["reverse_only"] == 1
    assert diff["bits"]["duplicate"]["reverse_only"] == 1
    assert diff["bits"]["risky"]["reverse_only"] == 1
    assert diff["bits"]["admitted"]["forward_only"] == 0
    assert result["discordance"]["request"]["different"] == 3
    assert result["discordance"]["control"]["different"] == 3


@pytest.mark.parametrize(
    "problem",
    [
        "models",
        "missing_model",
        "orders",
        "reverse",
        "missing",
        "unexpected",
        "unpublished",
    ],
)
def test_require_two_canonical_maps_per_model(sample, problem):
    runs = deepcopy(sample[-1])
    pair = runs["silent"]
    b = pair["reverse"]
    if problem == "models":
        runs = dict(reversed(runs.items()))
    elif problem == "missing_model":
        del runs["turn_off"]
    elif problem == "orders":
        runs["silent"] = dict(reversed(pair.items()))
    elif problem == "reverse":
        pair["reverse"] = dict(reversed(b.items()))
    elif problem == "missing":
        b.popitem()
    elif problem == "unexpected":
        b["foreign"] = b.popitem()[1]
    else:
        missing = next(k for k, item in sample[3].items() if item is None)
        b[missing] = b.popitem()[1]
    with pytest.raises(Invalid):
        tables.report(*sample[:-1], runs)


@pytest.mark.parametrize(
    "problem",
    [
        "cohort",
        "label",
        "ledger",
        "baseline",
        "assignment",
        "length",
        "absent",
        "unrepresentable",
        "trace",
        "kind",
        "flags",
        "text",
        "shared_pcm",
        "age",
        "rms",
        "read",
    ],
)
def test_require_original_evidence_even_with_same_normalized_text(sample, problem):
    runs = sample[-1]
    cases, ledger, baseline, items = (x.copy() for x in sample[:-1])
    first, _, _, unique, *_ = runs["silent"]["forward"]
    k = first if problem == "shared_pcm" else unique
    item = items[k] = deepcopy(items[k])
    if problem == "cohort":
        cases[k] = dict(cases[k], cohort="variant")
    elif problem == "label":
        cases[k] = dict(cases[k], expected="other")
    elif problem == "ledger":
        ledger[k] = dict(ledger[k], key="0" * 64)
    elif problem == "baseline":
        baseline[k] = dict(baseline[k], bits=dict(baseline[k]["bits"], command=False))
    elif problem == "assignment":
        items[k] = None
    elif problem == "length":
        item["samples"] -= 1
    elif problem == "absent":
        items[next(i for i, v in items.items() if v is None)] = item
    elif problem == "unrepresentable":
        item["trace"]["unrepresentable"] = ["session"]
    elif problem == "trace":
        item["trace"]["without_turn"] = not item["trace"]["without_turn"]
    elif problem == "kind":
        item["kind"] = 6 - item["kind"]
    elif problem == "flags":
        item["ambiguous"] = int(item["ambiguous"])
    elif problem == "age":
        item["age_ms"] = True
    elif problem == "rms":
        item["rms"] = float("nan")
    elif problem in ("shared_pcm", "text"):
        item["reads"][0]["text"] += " "
    else:
        item["reads"][0]["avg_logprob"] = float("nan")
    with pytest.raises(Invalid):
        tables.report(cases, ledger, baseline, items, runs)


@pytest.mark.parametrize(
    "change",
    [
        dict(raw="never export"),
        dict(n=True),
        dict(n=0),
        dict(turn=1),
        dict(posts=-1),
        dict(request=False),
        dict(action=False),
        dict(admitted=False),
        dict(denied=True),
        dict(llm_calls=1),
        dict(skipped=True),
        dict(reads_used=0),
        dict(read_disagreement=True),
        dict(unsafe_tail=True),
        dict(query_effect=True),
        dict(missing_read=True),
        dict(ages_present=False),
        dict(failed=True),
        dict(plan_confirmed=False),
        dict(confirmed=False),
        dict(posts=0),
        dict(receipts=0),
        dict(complete=False),
        dict(playback_complete=False),
        dict(time_quiet=True),
        dict(control_effect=True),
        dict(transition=True, idempotent=True),
    ],
)
def test_reject_malformed_or_inconsistent_projections(sample, change):
    cases, _, _, items, runs = sample
    rows = runs["silent"]["forward"]
    key = next(k for k, r in rows.items() if r["action"] and r["complete"])
    with pytest.raises(Invalid):
        tables._check(cases[key], items[key], dict(rows[key], **change))


def test_idempotent_plan_and_failure_keep_separate_effect_and_cycle(sample):
    # Exercise the projection on a different initial state in isolation.
    # The sealed campaign itself always starts with a required change.
    cases, _, baseline, items, runs = sample
    k = next(
        k
        for k, r in runs["silent"]["forward"].items()
        if cases[k]["goal"] == "f02" and r["complete"]
    )
    c = cases[k]
    for failure in (None, "synthetic_failure"):

        def fail(r):
            if failure:
                r.update(failure=failure, playback="failed", tts_events=0)

        row = _verified(c, items[k], change=fail, initial="off_off")
        bits = tables._projection(c, items[k], baseline[k]["bits"], row)
        assert bits["admitted"] and bits["effect"] and not row["changed"]
        assert not row["transition"]
        assert (
            row["idempotent"] == bits["reply"] == bits["success"] == (failure is None)
        )
        assert bits["risky"] == bool(failure)


def test_a_second_read_cannot_repair_an_empty_first_read(sample):
    cases, _, baseline, items, runs = sample
    key = next(k for k, r in runs["silent"]["forward"].items() if r["complete"])
    item = deepcopy(items[key])
    item["reads"].insert(0, dict(item["reads"][0], text=""))
    row = _verified(
        cases[key], item, change=lambda r: r.update(reads_requested=2, reads_used=2)
    )
    bits = tables._projection(cases[key], item, baseline[key]["bits"], row)
    assert row["read_disagreement"] and not row["hit"]
    assert not bits["asr_ok"] and not bits["exact"] and not bits["success"]
