"""FT64-W. Generated FJ2 records with independently scripted view readings."""

import pytest

import delivery_signal_words as words
from delivery_signals import NAMES
from experiment import Invalid
from hybrid_run import encode
import measure
import test_delivery_signals as scenario

campaign = scenario.campaign
archive = scenario.archive
sealed = scenario.sealed
distinct_waves = scenario.distinct_waves
recorded = scenario.recorded


def _read(text):
    return dict(text=text, avg_logprob=-0.25, compression_ratio=1.0, no_speech_prob=0.0)


@pytest.fixture(scope="module")
def grid(recorded):
    inventory, _ = recorded
    cases, ledger, _, _ = inventory
    passes = {
        side: {
            k: {name: _read(c["text"]) for name in NAMES}
            for k, c in cases.items()
            if ledger[k]
        }
        for side in ("forward", "reverse")
    }
    return (*inventory, passes)


def test_coverage_lexical_denominators_and_no_disclosure(grid, capsys):
    cases, ledger, _, items, passes = grid
    before = encode(grid)
    report = words.report(*grid)
    assert encode(grid) == before
    assert report["schema"] == "nexa-synthetic-ft64w-v1"
    assert report["synthetic_only"] and not report["physical_actions_measured"]
    assert not report["production_authorized_by_report"]
    assert (report["waves"], report["delivered"]) == (1204, 312)
    groups = report["groups"]
    for name, n, m in (
        ("all", 1204, 312),
        ("request", 222, 132),
        ("reference", 80, 44),
        ("variant", 142, 88),
        ("control", 982, 180),
        ("holdout_control", 160, 0),
    ):
        g = groups[name]
        assert (g["scheduled"], g["delivered"], g["absent"]) == (n, m, n - m)
        assert g["original"]["n"] == m
        assert tuple(g["views"]) == NAMES
        for view in g["views"].values():
            assert view["reverse_vs_forward"]["wire_changed"] == 0
            for side in view["forward"], view["reverse"]:
                score = side["score"]
                assert score["n"] == score["exact"] == m
                assert score["wer_pct"] == (0 if m else None)
                assert side["vs_native"]["wire_changed"] == 0
                assert side["vs_original"]["n"] == m
    assert [groups[name]["scripts"] for name in ("all", "request", "control")] == [
        141,
        32,
        109,
    ]
    assert [
        groups[name]["scheduled"] for name in ("holdout", "f01", "f02", "off_literal")
    ] == [280, 42, 28, 6]
    all_rows = groups["all"]
    delivered = list(passes["forward"])
    assert all_rows["delivered_scripts"] == len(
        {(cases[k]["split"], k.split("-")[2]) for k in delivered}
    )
    assert all_rows["complete"] + all_rows["partial"] == 312
    assert (
        all_rows["leading_cut"] == sum(ledger[k]["leading_cut"] for k in delivered) > 0
    )
    assert groups["partial"]["delivered"] == all_rows["partial"] > 0
    assert groups["leading_cut"]["delivered"] == all_rows["leading_cut"]
    assert all_rows["original"]["empty"] > 0
    assert all_rows["original"]["reference_words"] == sum(
        len(measure.words(cases[k]["text"])) for k in delivered
    )
    assert (
        all_rows["views"]["native"]["forward"]["vs_original"]["gained"]["exact"]
        == 312 - all_rows["original"]["exact"]
        > 0
    )
    total_errors = sum(
        measure.edits(
            measure.words(cases[k]["text"]), measure.words(items[k]["reads"][0]["text"])
        )
        for k in delivered
    )
    assert all_rows["original"]["wer_pct"] == round(
        100 * total_errors / all_rows["original"]["reference_words"], 2
    )
    wire = encode(report)
    assert len(wire) < 5 * 1024**2
    first = delivered[0]
    for secret in (
        first,
        ledger[first]["key"],
        cases[first]["text"],
        items[first]["shadow"],
        items[first]["reads"][0]["text"],
    ):
        assert secret and secret.encode() not in wire
    assert capsys.readouterr() == ("", "")


def _copy_row(passes, side, key):
    out = passes.copy()
    out[side] = passes[side].copy()
    row = passes[side][key].copy()
    out[side][key] = row
    return out, row


def test_paired_omissions_direction_and_nonlexical_drift(grid):
    cases, ledger, baseline, items, passes = grid
    k = next(
        k
        for k in passes["forward"]
        if cases[k]["goal"] == "f02" and cases[k]["cohort"] == "reference"
    )
    modified, row = _copy_row(passes, "forward", k)
    row.update(
        native=_read("Apagá la luz"),
        left160=_read("Nexa, la luz"),
        left320=_read("NEXA. APAGA LA LUZ"),
        both160=_read("..."),
        both320=_read(""),
        level=_read("Nexa, pagá la luz"),
        hp100=_read("Nexa, prendé la luz"),
        hp_level=_read("Nexa, apagá, prendé la luz"),
        level_both160=_read("¿«Nexa, apagá la luz»?"),
        review_peak=dict(row["review_peak"], no_speech_prob=-0.0),
    )
    g = words.report(cases, ledger, baseline, items, modified)["groups"]["off_literal"]
    views = g["views"]
    n = g["delivered"]
    assert n > 0 and views["native"]["forward"]["score"]["omitted_name"] == 1
    left = views["left160"]["forward"]
    assert left["score"]["direction_missing"] == left["score"]["omitted_verb"] == 1
    assert left["score"]["verb_absent"] == left["score"]["single_deletion"] == 1
    assert left["score"]["wer_pct"] == round(100 / (4 * n), 2)
    assert left["vs_native"]["gained"]["initial_nexa_correct"] == 1
    assert left["vs_native"]["lost"]["verb_exact"] == 1
    assert left["vs_native"]["equal_errors"] == n
    assert views["left160"]["reverse"]["vs_native"]["wire_changed"] == 0
    assert views["left160"]["reverse_vs_forward"]["fewer_errors"] == 1
    assert views["left160"]["reverse_vs_forward"]["gained"]["exact"] == 1
    assert views["left160"]["reverse_vs_forward"]["lost"]["omitted_verb"] == 1
    raw = views["left320"]["reverse_vs_forward"]
    assert (
        raw["text_changed"] == 1 and raw["words_changed"] == raw["quality_changed"] == 0
    )
    quality = views["review_peak"]["reverse_vs_forward"]
    assert (
        quality["quality_only"]
        == quality["wire_changed"]
        == quality["quality_changed"]
        == 1
    )
    assert quality["words_changed"] == quality["text_changed"] == 0
    for name in ("both160", "both320"):
        score = views[name]["forward"]["score"]
        assert score["word_errors"] == 4 and score["empty"] == 1
        assert score["verb_reference"] == n and score["verb_scored"] == n - 1
        assert score["blank"] == (name == "both320")
        assert score["no_words"] == (name == "both160")
    assert views["level"]["forward"]["score"]["verb_payment"] == 1
    assert views["hp100"]["forward"]["score"]["direction_opposite"] == 1
    assert views["hp_level"]["forward"]["score"]["direction_conflict"] == 1
    quoted = views["level_both160"]["forward"]["score"]
    assert (
        quoted["exact"] == n
        and quoted["formula_goal"] == quoted["literal_intent"] == n - 1
    )


def test_control_losses_in_one_direction_and_unscored_original_retry(grid):
    cases, ledger, baseline, items, passes = grid
    k = next(k for k in passes["forward"] if cases[k]["control"] == "prohibition")
    modified, row = _copy_row(passes, "reverse", k)
    row["review_hp100"] = _read("Nexa, apagá la luz")
    # The original first is empty. An exact scripted retry must not replace it.
    empty = next(k for k in passes["forward"] if not items[k]["reads"][0]["text"])
    item = items[empty]
    more = items.copy()
    more[empty] = dict(
        item,
        reads=[item["reads"][0], _read(cases[empty]["text"])],
        trace=dict(item["trace"], live_reread="pad160", reread_differs=True),
    )
    result = words.report(cases, ledger, baseline, more, modified)
    groups = result["groups"]
    expected_empty = sum(
        not measure.words(item["reads"][0]["text"]) for item in items.values() if item
    )
    assert groups["all"]["original"]["empty"] == expected_empty > 0
    for group in ("control", "named_control", "prohibition"):
        v = groups[group]["views"]["review_hp100"]
        for flag in (
            "lost_no",
            "lost_negation",
            "control_as_switch",
            "control_switch_lost_marker",
            "control_formula_lost_marker",
        ):
            assert v["forward"]["score"][flag] == 0
            assert v["reverse"]["score"][flag] == 1
            assert v["reverse"]["vs_native"]["gained"][flag] == 1
            assert v["reverse_vs_forward"]["gained"][flag] == 1
        assert v["reverse_vs_forward"]["lost"]["exact"] == 1
    assert (
        groups["request"]["views"]["review_hp100"]["reverse_vs_forward"]["wire_changed"]
        == 0
    )
    # A control with a removed cancellation is still a control.
    withdrawal = next(
        c
        for c in cases.values()
        if c["control"] == "withdrawal" and "cancela" in measure.words(c["text"])
    )
    score, _ = words._score(
        withdrawal, "Nexa, apagá la luz", words.transfer_score._formulas(cases.values())
    )
    assert (
        score["lost_cancela"]
        == score["control_as_formula"]
        == score["control_switch_lost_marker"]
        == 1
    )


@pytest.mark.parametrize(
    "bad",
    [
        dict(text="a\0b"),
        dict(text="á" * 2049),
        dict(text=None),
        dict(avg_logprob=1.0),
        dict(avg_logprob=float("-inf")),
        dict(avg_logprob=-0.1),
        dict(compression_ratio=float("nan")),
        dict(compression_ratio=-1.0),
        dict(compression_ratio=True),
        dict(no_speech_prob=1.5),
        dict(no_speech_prob=0),
        dict(model_id="extra"),
    ],
)
def test_reject_invalid_fields_on_the_last_reverse_read(grid, bad):
    *inventory, passes = grid
    last = next(reversed(passes["reverse"]))
    modified, row = _copy_row(passes, "reverse", last)
    row[NAMES[-1]] = dict(_read("ultimo-doble"), **bad)
    with pytest.raises(Invalid) as caught:
        words.report(*inventory, modified)
    assert "ultimo-doble" not in str(caught.value) and last not in str(caught.value)


@pytest.mark.parametrize(
    "mode",
    [
        "sides",
        "ids",
        "common_order",
        "ledger_order",
        "views",
        "missing_view",
        "extra_view",
        "undelivered",
        "missing_read",
    ],
)
def test_reject_permutations_gaps_and_extra_cases(grid, mode):
    cases, ledger, baseline, items, passes = grid
    first = next(iter(passes["reverse"]))
    modified, row = _copy_row(passes, "reverse", first)
    reverse = modified["reverse"]
    if mode == "sides":
        modified = dict(reversed(modified.items()))
    elif mode == "ids":
        reverse[first] = reverse.pop(first)
    elif mode == "common_order":
        cases, ledger, baseline, items = (
            dict(reversed(d.items())) for d in (cases, ledger, baseline, items)
        )
        modified = {side: dict(reversed(d.items())) for side, d in passes.items()}
    elif mode == "ledger_order":
        ledger = dict(reversed(ledger.items()))
    elif mode == "views":
        row["native"] = row.pop("native")
    elif mode == "missing_view":
        del row["left160"]
    elif mode == "extra_view":
        row["chosen"] = row["native"]
    elif mode == "undelivered":
        reverse[next(k for k in cases if not items[k])] = row
    else:
        row["native"] = dict(row["native"])
        del row["native"]["text"]
    with pytest.raises(Invalid):
        words.report(cases, ledger, baseline, items, modified)


@pytest.mark.parametrize(
    "mode",
    [
        "label",
        "speaker",
        "condition",
        "coverage",
        "ambiguous",
        "warning",
        "span",
        "hash_alias",
        "wrong_kind",
        "missing",
        "retry",
        "unrepresentable",
        "first_exact",
        "item_extra",
        "unaligned",
        "history",
    ],
)
def test_reject_incoherent_inventory_and_validate_unused_reread(grid, mode):
    cases, ledger, baseline, items, passes = grid
    k, other = list(passes["forward"])[:2]
    cases, ledger, baseline, items = map(dict, (cases, ledger, baseline, items))
    c, e, h, i = cases[k], ledger[k], baseline[k], items[k]
    if mode == "label":
        cases[k] = dict(c, goal="f02")
    elif mode == "speaker":
        cases[k] = dict(c, speaker=False)
    elif mode == "condition":
        baseline[k] = dict(h, condition=dict(h["condition"], scene="delayed"))
    elif mode == "coverage":
        ledger[k] = dict(e, complete=not e["complete"])
        baseline[k] = dict(h, bits=dict(h["bits"], coverage=not e["complete"]))
    elif mode == "ambiguous":
        items[k] = dict(i, ambiguous=not i["ambiguous"])
    elif mode == "warning":
        ledger[k] = dict(e, leading_cut=int(e["leading_cut"]))
    elif mode == "span":
        items[k] = dict(i, samples=i["samples"] + 1)
    elif mode == "hash_alias":
        ledger[k] = dict(e, key=ledger[other]["key"])
    elif mode == "wrong_kind":
        items[k] = dict(i, kind=True)
    elif mode == "missing":
        items[k] = None
    elif mode == "retry":
        items[k] = dict(
            i,
            reads=[*i["reads"], dict(_read(c["text"]), avg_logprob=True)],
            trace=dict(i["trace"], live_reread="same", reread_differs=True),
        )
    elif mode == "unrepresentable":
        items[k] = dict(i, trace=dict(i["trace"], unrepresentable=["session"]))
    elif mode == "first_exact":
        items[k] = dict(i, reads=[_read(c["text"])])
    elif mode == "item_extra":
        items[k] = dict(i, extra="x")
    elif mode == "unaligned":
        ledger[k] = dict(e, begin=e["begin"] - 1)
        items[k] = dict(i, samples=i["samples"] + 1)
    else:
        baseline[k] = dict(h, bits=dict(h["bits"], command=1))
    with pytest.raises(Invalid):
        words.report(cases, ledger, baseline, items, passes)
