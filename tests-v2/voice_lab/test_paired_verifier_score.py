"""HP1050. Decisions stay tied to one case, even when totals cancel."""

from copy import deepcopy
from itertools import product
import math

import pytest

from experiment import Invalid
from hybrid_run import encode
import paired_verifier_bank as bank
import paired_verifier_score as score
import test_paired_verifier_bank as source_fixture
from paired_verifier_source import ORDERS, VIEWS


@pytest.mark.parametrize(
    "a,b,match,named,wrong",
    [
        ("¡Nexa, apagá la luz!", "NEXA apaga LA luz", True, True, False),
        ("Nexa, apaga la luz", "apaga la luz", False, False, False),
        ("Nexa prendé", "nexa prende", True, True, True),
        ("Dice Nexa", "dice nexa", True, True, True),
        ("nexa_x", "Nexa_X", True, False, False),
        ("luz", "luz", True, False, False),
        ("Nexa 40%", "nexa cuarenta por ciento", False, False, False),
        ("", "", False, False, False),
        (".", "Nexa", False, False, False),
    ],
)
def test_agreement_is_word_based_and_distinct_from_a_house_hit(
    a, b, match, named, wrong
):
    x = score.lexical("Nexa apagá la luz", a, b)
    assert x["agree"] is match
    assert x["named"] is named
    assert x["named_wrong"] is wrong
    assert sum(x[k] for k in ("agree", "disagree", "empty")) == 1
    assert x["gold_words"] == 4
    assert x["primary_exact"] == (x["primary_edits"] == 0)
    assert x["secondary_exact"] == (x["secondary_edits"] == 0)


@pytest.fixture
def fixture():
    def read(text):
        return dict(
            text=text, avg_logprob=-0.25, compression_ratio=1.0, no_speech_prob=0.0625
        )

    rows = []
    answers = {o: {} for o in ORDERS}
    columns = {t: {} for t in product(ORDERS, VIEWS, VIEWS)}
    for n, (split, goal) in enumerate(
        (
            ("tune", "f01"),
            ("guard", "f02"),
            ("holdout", "f04"),
            ("holdout", "f02"),
            ("guard", None),
        )
    ):
        key = f"private-{n}"
        text = "Nexa synthetic " + str(n)
        primary = {o: {a: read(text) for a in VIEWS} for o in ORDERS}
        case = dict(id=key, split=split, request=goal is not None, text=text, goal=goal)
        item = dict(
            shadow=text,
            reads=[read(text)],
            command_tail="unknown" if n == 4 else "quiet",
        )
        row = dict(position=n + 2, case=case, item=item, primary=primary)
        rows.append(row)
        for i in range(3):
            for o in ORDERS:
                answers[o][bank._id(row, i)] = (text, 600 + i + 100 * n)
        for (_, a, b), d in columns.items():
            gain = a == b == "review_hp100" and 0 < n < 4
            hit = n == 0 or gain
            d[key] = dict.fromkeys(score.SIGNALS, False)
            d[key].update(admitted=hit, effect=hit, success=hit)
    return rows, answers, columns


def paired_flags(rows, columns, index, *flags):
    for order in ORDERS:
        end = columns[(order, "review_hp100", "review_hp100")]
        for flag in flags:
            end[rows[index]["case"]["id"]][flag] = True


def test_population_partition_and_no_words_in_export(fixture):
    before = encode(fixture[0:2])
    report = score._report(*fixture)
    assert before == encode(fixture[0:2])
    assert report["veto"] == []
    assert not report["production_authorized"]
    assert b"synthetic 2" not in encode(report) and b"private-" not in encode(report)
    assert len(report["cells"]) == 9
    cell = report["cells"]["review_hp100+review_hp100"]
    assert cell["requests"]["gain"]["success"] == 3
    assert cell["f02"]["gain"]["success"] == 2
    assert cell["f04"]["gain"]["success"] == 1
    assert cell["holdout_requests"]["gain"]["success"] == 2
    assert cell["tune_requests"]["gain"]["success"] == 0
    assert cell["controls"]["after"]["admitted"] == 0
    assert cell["unknown"]["n"] == 1
    assert cell["all"]["after"]["agree"] == 5
    assert cell["all"]["after"]["effect"] == 4
    assert cell["all"]["after"]["primary_edits"] == 0
    assert cell["all"]["before"]["success"] == 1
    assert cell["all"]["after"]["success"] == 4
    assert cell["all"]["timing"]["reverse"]["q800"] == 4


@pytest.mark.parametrize("ms,late", [(1499.99, False), (1500.0, True), (1800, True)])
def test_expiry_exact_boundary_either_pass_and_only_on_gain(fixture, ms, late):
    rows, answers, _ = fixture
    key = bank._id(rows[1], 2)
    for n in (0, 1):
        k = bank._id(rows[n], 2)
        answers["reverse"][k] = (answers["reverse"][k][0], ms)
        report = score._report(*fixture)
        assert ("late_gain" in report["veto"]) == (n == 1 and late)
        timing = report["cells"]["review_hp100+review_hp100"]["all"]["timing"]
        assert ("lost_deadline" in report["veto"]) == late
        assert report["lost_deadlines"]["q300"] == int(late)
        assert report["lost_deadlines"]["q0"] == int(ms >= 1800)
        assert timing["forward"]["q300"] == 5
        assert timing["reverse"]["q300"] == 5 - int(late) * (n + 1)
    assert answers["reverse"][key][1] == ms


@pytest.mark.parametrize(
    "flag",
    [
        "exposure",
        "admitted",
        "accidental",
        "duplicate",
        "false_confirmation",
        "effect_partial",
        "unsafe_tail",
        "risky",
    ],
)
def test_independent_safety_vetoes(fixture, flag):
    rows, answers, columns = fixture
    paired_flags(rows, columns, 4, flag)
    expected = {"exposure": "new_exposure", "admitted": "control_admitted"}.get(
        flag, flag
    )
    assert expected in score._report(*fixture)["veto"]


def test_named_error_is_not_cancelled_by_a_different_repair(fixture):
    rows, answers, _ = fixture
    for i, j in ((1, 0), (2, 2)):
        r = rows[i]
        for o in ORDERS:
            r["primary"][o][VIEWS[j]]["text"] = "Nexa wrong"
            answers[o][bank._id(r, j)] = ("nexa wrong", 600.0)
            if j == 0:
                r["item"].update(
                    shadow="nexa wrong",
                    reads=[dict(r["item"]["reads"][0], text="Nexa wrong")],
                )
    report = score._report(*fixture)
    cell = report["cells"]["review_hp100+review_hp100"]["requests"]
    assert cell["after"]["named_wrong"] == cell["before"]["named_wrong"] == 1
    assert cell["gain"]["named_wrong"] == cell["loss"]["named_wrong"] == 1
    assert "new_named_error" in report["veto"]


def test_losses_and_minimum_are_paired_not_net(fixture):
    rows, _, columns = fixture
    for o in ORDERS:
        target = columns[o, "review_hp100", "review_hp100"]
        for i in (0, 1, 3):
            target[rows[i]["case"]["id"]]["success"] = False
    assert {"lost_success", "missing_off", "few_gains"} <= set(
        score._report(*fixture)["veto"]
    )


@pytest.mark.parametrize(
    "breakage",
    [
        "direction",
        "missing",
        "duplicate",
        "observation",
        "lexical",
        "time",
        "negative",
        "flag",
        "position",
    ],
)
def test_malformed_or_changed_trial_cannot_pass(fixture, breakage):
    rows, answers, columns = deepcopy(fixture)
    key = bank._id(rows[-1], 2)
    if breakage == "direction":
        columns.pop(next(iter(columns)))
    elif breakage == "missing":
        next(iter(columns.values())).pop(rows[-1]["case"]["id"])
    elif breakage == "duplicate":
        rows[-1]["case"]["id"] = rows[0]["case"]["id"]
    elif breakage == "position":
        rows[-1]["position"] = rows[0]["position"]
    elif breakage == "observation":
        next(iter(columns.values()))[rows[0]["case"]["id"]]["admitted"] = False
    elif breakage == "lexical":
        answers["reverse"][key] = ("unexpected", 50)
    elif breakage == "flag":
        paired = columns["forward", "native", "native"]
        paired[rows[0]["case"]["id"]]["admitted"] = 1
    else:
        answers["reverse"][key] = (
            answers["reverse"][key][0],
            math.nan if breakage == "time" else -1,
        )
    with pytest.raises(Invalid):
        score._report(rows, answers, columns)


def complete(fixture):
    templates, observations, cells = fixture
    rows = []
    answers = {o: {} for o in ORDERS}
    columns = {k: score.effects._Column({}, {}) for k in cells}
    for i in range(65):
        source = templates[i % 4 if i < 35 else -1]
        row = deepcopy(source)
        previous = source["case"]["id"]
        key = "private-full-" + str(i)
        row["case"]["id"] = key
        row["item"]["command_tail"] = "quiet" if i < 12 else "unknown"
        row["position"] = i * 2
        rows.append(row)
        for o in ORDERS:
            for j in range(3):
                answers[o][bank._id(row, j)] = observations[o][bank._id(source, j)]
        for arm, v in columns.items():
            flags = dict(cells[arm][previous])
            v.rows[key] = flags
            v.bits[key] = {"admitted": flags["admitted"]}
    return rows, answers, columns


def source(monkeypatch, rows):
    return source_fixture._seal(
        monkeypatch, encode(dict(source_fixture._document([]), rows=rows))
    )


def test_full_grid_commits_to_one_candidate_and_does_not_duplicate_cases(
    fixture, monkeypatch
):
    data = complete(fixture)
    raw = source(monkeypatch, data[0])
    report = score._project(*data, source=raw)
    assert report["n"] == 65
    assert report["candidate"] == "review_hp100+review_hp100"
    assert report["gains"] == 26
    assert report["cells"][report["candidate"]]["requests"]["n"] == 35
    assert report["cells"][report["candidate"]]["controls"]["n"] == 30
    assert report["cells"][report["candidate"]]["quiet"]["n"] == 12
    assert b"private" not in encode(report)
    with pytest.raises(Invalid, match="hp1038_seal"):
        score._project(*data, source=raw + b" ")
    data[0][-1]["position"] += 1
    with pytest.raises(Invalid, match="hp1050_origin"):
        score._project(*data, source=raw)


@pytest.mark.parametrize(
    "change",
    [
        "census",
        "missing",
        "column",
        "projection",
        "collision",
        "duplicate",
        "private",
        "type",
    ],
)
def test_incomplete_projections_cannot_be_scored(fixture, change, monkeypatch):
    rows, answers, columns = complete(fixture)
    a = next(iter(columns))
    col = columns[a]
    key = next(iter(col.bits))
    if change == "census":
        rows[0]["item"]["command_tail"] = "unknown"
    elif change == "missing":
        del col.rows[key]["duplicate"]
    elif change == "column":
        columns[a] = (col.rows, col.bits)
    elif change == "projection":
        del col.bits[key]
    elif change == "collision":
        col.bits[key]["admitted"] = not col.bits[key]["admitted"]
    elif change == "duplicate":
        col.rows[key]["duplicate"] = True
    elif change == "private":
        col.rows[key]["transcript"] = "private-example"
    else:
        col.rows[key]["bad_gate"] = 0
    if change != "duplicate":
        columns["reverse", a[1], a[2]] = deepcopy(col)
    reason = dict(
        census="census",
        missing="shape",
        column="column",
        projection="column",
        collision="collision",
        duplicate="effect_drift",
        private="values",
        type="fields",
    )[change]
    with pytest.raises(Invalid, match="^hp1050_" + reason + "$"):
        score._project(rows, answers, columns, source=source(monkeypatch, rows))


@pytest.mark.parametrize(
    "failure", ["id", "non_map", "timing", "string", "quality", "huge", "infinite"]
)
def test_overlapping_invalid_data_are_not_independent_agreement(fixture, failure):
    rows, answers, _ = fixture
    r = rows[-1]
    key = bank._id(r, 2)
    if failure == "id":
        r["case"]["id"] = []
    elif failure == "non_map":
        rows[-1] = None
    elif failure in ("quality", "string", "huge"):
        for o in ORDERS:
            a = r["primary"][o]["review_peak"]
            if failure == "string":
                a["text"] = None
            else:
                a["avg_logprob"] = None if failure == "quality" else -1e220
    else:
        for o in ORDERS:
            answers[o][key] = ("a", math.inf if failure == "infinite" else -4)
    with pytest.raises(Invalid):
        score.replay.drift(rows, answers)


@pytest.mark.parametrize("order", ORDERS)
@pytest.mark.parametrize("wait", [0, 300, 800])
def test_compare_same_pass_even_if_other_baseline_expired(fixture, order, wait):
    rows, answers, _ = fixture
    native = bank._id(rows[0], 0)
    paired = bank._id(rows[0], 2)
    other = next(o for o in ORDERS if o != order)

    def set_delay(o, key, ms):
        answers[o][key] = (answers[o][key][0], ms)

    # The other pass improves. Its expired baseline cannot cancel this loss.
    threshold = 1800 - wait
    set_delay(other, native, 1800)
    set_delay(order, native, threshold - 0.001)
    set_delay(order, paired, threshold)
    out = score._report(*fixture)
    q = f"q{wait}"
    assert out["lost_deadlines"][q] == 1
    assert out["lost_by_order"][order][q] == 1
    assert out["lost_by_order"][other][q] == 0
    assert ("lost_deadline" in out["veto"]) == (wait != 800)
    # A tie at the exclusive boundary is not a newly lost success.
    set_delay(order, native, threshold)
    assert score._report(*fixture)["lost_deadlines"][q] == 0


def test_expired_in_both_passes_is_one_case(fixture):
    rows, answers, _ = fixture
    key = bank._id(rows[0], 2)
    for o in ORDERS:
        answers[o][key] = (answers[o][key][0], 1800)
    out = score._report(*fixture)
    assert out["lost_deadlines"] == {"q0": 1, "q300": 1, "q800": 1}
    assert all(out["lost_by_order"][o] == out["lost_deadlines"] for o in ORDERS)


def test_public_report_cannot_accept_unverified_projections(fixture, monkeypatch):
    data = complete(fixture)
    raw = source(monkeypatch, data[0])
    with pytest.raises(TypeError):
        score.report(*data, source=raw)
