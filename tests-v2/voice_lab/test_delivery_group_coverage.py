"""IN601. Fabricated 16-batch input and real FT63-J/FT109-C verification."""

from copy import deepcopy
from typing import get_args

import pytest

import delivery_group_coverage as lab
from experiment import Invalid
from hybrid_run import encode, sha
import test_delivery_repeat_score as source

campaign, archive, sealed = source.campaign, source.archive, source.sealed
bundle = source.bundle
echo, stage, compare = lab.echo, lab.stage, lab.compare
PATHS = (
    "slow_llm",
    "rejected",
    "compound",
    "no_path",
    *(f"fast_{k}" for k in lab._PATHS),
)


def _install(tmp, data, files):
    tmp.chmod(0o700)
    stage.store_new(tmp, tmp / "ft63-echo1", data.anchor)
    stage.store_new(tmp, compare.repeat.folder(tmp, data.left[0]), data.a)
    stage.store_new(tmp, compare.repeat.folder(tmp, data.right[0]), files)


@pytest.fixture(scope="module")
def history(tmp_path_factory, bundle):
    root = tmp_path_factory.mktemp("ft109").resolve()
    _install(root, bundle, bundle.b)
    pin = compare.run(root, compare.FT63, bundle.left, bundle.right)
    out = root / f"ft109-score-{bundle.left[0]}-{bundle.right[0]}"
    return root, pin, out


def _numeric(data):
    if type(data) is int:
        assert data >= 0
        return
    assert type(data) is dict and data
    for value in data.values():
        _numeric(value)


def test_full_ba1_keeps_absences_and_opposite_changes_without_text(
    history, bundle, capsys
):
    root, pin, out = history
    initial = compare._summary(out, pin)
    result = lab.report(root, bundle.left, bundle.right, pin)
    assert compare._summary(out, pin) == initial
    assert capsys.readouterr() == ("", "")
    _numeric(result)
    raw = encode(result)
    assert len(raw) < stage.LIMIT
    for marker in (
        "Nexa",
        "escritorio",
        "holdout-",
        source.inputs.PRIVATE,
        bundle.right[1],
    ):
        assert marker.encode() not in raw
    groups = result["groups"]
    full = groups["all"]
    assert (full["n"], full["delivered"], full["absent"]) == (1204, 312, 892)
    assert (groups["request"]["n"], groups["control"]["n"]) == (222, 982)
    assert full["primary"] == full["multi_rate"] == 156
    assert groups["control_multi_rate"]["n"] == groups["control_primary"]["n"] == 90
    assert sum(groups["control_multi_rate_" + tag]["n"] for tag in lab._CONTROLS) == 90
    focus = groups["off_plural"]
    assert focus["n"] == full["in578_off_reference"] == 8
    assert (focus["delivered"], focus["absent"]) == (4, 4)
    assert (focus["primary"], focus["multi_rate"]) == (2, 2)
    assert full["in577_1_reference"] == full["in577_2_reference"] == 0
    cells = [groups[f"off_plural_v{v}_p{p}"] for v in range(2) for p in range(4)]
    assert all(c["n"] == 1 for c in cells)
    assert [c["delivered"] for c in cells] == [1] * 4 + [0] * 4
    for model in echo.MODELS:
        for order in echo.ORDERS:
            pair = focus["models"][model][order]
            for side in ("left", "right", "gained", "lost"):
                for field, count in pair[side].items():
                    assert (
                        sum(c["models"][model][order][side][field] for c in cells)
                        == count
                    )
            assert pair["left"]["matched"] == 2
            assert pair["left"]["turn"] == 4
            metrics = full["models"][model][order]
            for side in ("left", "right"):
                events = metrics[side]
                assert events["matched"] == sum(
                    events[f"matched_{label}"]
                    for label in ("agree", "disagree", "not_comparable")
                )
                assert sum(events[k] for k in (*lab._GATES, "gate_absent")) == 156
                assert sum(events[k] for k in PATHS) == full["delivered"]
            assert cells[-1]["models"][model][order]["right"]["denied"] == 0

    changes = groups["request"]["models"]["turn_on"]
    assert changes["forward"]["gained"]["success"] == 1
    assert changes["forward"]["lost"]["success"] == 1
    assert changes["reverse"]["gained"]["duplicate"] == 1
    assert full["across"]["success_gained_any"] == 1
    assert full["across"]["success_gained_all"] == 0
    assert full["across"]["risky_gained_any"] == 1
    assert full["across"]["right_score_order_drift"] == 3
    # The fourth wire change is a different reason with identical counters.
    assert full["across"]["right_wire_order_drift"] == 4
    ctl = groups["control"]["models"]["turn_on"]["forward"]
    assert ctl["changes"]["wire"] == 2
    assert ctl["changes"]["score"] == 1
    assert ctl["changes"]["reason"] == 1
    assert ctl["changes"]["control_expanded"] == ctl["gained"]["exposure"] == 1
    assert ctl["right"]["success"] == ctl["left"]["success"] == 0
    assert groups["control"]["across"]["control_expanded_any"] == 1
    assert groups["control"]["across"]["exposure_gained_any"] == 1


@pytest.mark.parametrize(
    "kind,shadow,raw,agree,disagree,empty",
    [
        (5, "Nexa, apagá las luces del escritorio", 1, 1, 0, 0),
        (5, "¡NEXA! Apaga las luces del escritorio.", 0, 1, 0, 0),
        (5, "Nexa, prendé las luces del escritorio", 0, 0, 1, 0),
        (5, "Nexa, apagá las luces de la cocina", 0, 0, 1, 0),
        (5, "   ", 0, 0, 0, 1),
        (1, "Nexa, apagá las luces del escritorio", 0, 0, 0, 0),
    ],
)
def test_only_the_first_and_the_actual_shadow_can_agree(
    bundle, kind, shadow, raw, agree, disagree, empty
):
    k = "holdout-0-003-1"
    case, _, original, item = (part[k] for part in bundle.data)
    p = deepcopy(item)
    p["kind"], p["shadow"] = kind, shadow
    p["reads"] = [dict(p["reads"][0], text=x) for x in (case["text"], shadow)]
    facts = lab._inputs(case, p, original["bits"])
    assert facts["reread"] and facts["primary_exact"]
    assert facts["raw_agree"] == raw
    assert facts["agree"] == facts["both_exact"] == facts["in578_off_both"] == agree
    assert facts["disagree"] == disagree
    assert facts["shadow_empty"] == empty
    assert facts["comparable"] == agree + disagree


@pytest.mark.parametrize("reason", lab.measure.TAIL_VETOES)
def test_matched_words_and_gate_do_not_override_tail_or_earn_success(bundle, reason):
    k = "holdout-0-003-1"
    case = bundle.data[0][k]
    _, p, wire = source.wire._attempt({0: case}, kind=5)
    source.fixtures._untouched(wire)
    p["command_tail"] = "continued" if reason == "speech_continued" else "unknown"
    wire.update(
        command_tail=p["command_tail"],
        reason=reason,
        admitted=False,
        playback="silent",
        reply="",
        tts_events=0,
        speech_parts=0,
    )
    source.wire._seal(case, p, wire)
    score = echo.receipts.verify(case, p, wire)
    original = bundle.data[2][k]["bits"]
    bits = compare.tables._projection(case, p, original, score)
    facts = lab._inputs(case, dict(p, trace={"tail": p["command_tail"]}), original)
    flags = lab._events(score, bits, wire, facts)
    assert facts["agree"] and flags["matched"] and flags["denied"]
    assert flags["matched_tail_veto"] and flags[reason]
    assert flags["unknown_tail_checked"] == (p["command_tail"] == "unknown")
    assert not any(flags[k] for k in ("quiet", "matched_admitted", "effect", "success"))


@pytest.mark.parametrize(
    "mutation,reason",
    [
        ("source", "ft109_identity"),
        ("table", "ft109c_table"),
        ("path", "ft63j_turn"),
        ("multi_rate_gate", "ft63j_turn"),
        ("wake_gate", "ft63j_turn"),
        ("swapped", "ft63_row"),
        ("last", "ft63_count"),
        ("summary", "in601_summary"),
    ],
)
def test_resealed_misalignment_is_rejected(tmp_path, history, bundle, mutation, reason):
    _, pin, out = history
    summary = compare._summary(out, pin)[0]
    files = bundle.b.copy()
    manifest = stage.record(files[echo.INDEX], "fixture")
    name = echo.series(False)[-1][-1]
    if mutation == "summary":
        data = stage.record(summary, "fixture")
        data["source"]["reader"] = "a" * 64
        summary = encode(data)
    elif mutation == "source":
        manifest["source"]["binary"] = bundle.left[1]
    elif mutation == "table":
        files[echo.TABLE] = bundle.a[echo.TABLE]
    else:
        lines = files[name].splitlines(keepends=True)
        if mutation == "swapped":
            lines[-2:] = lines[-2:][::-1]
        elif mutation == "last":
            lines.pop()
        else:
            # Reach the turn validator on a type-5 payload in the final batch.
            i = next(
                i
                for i, p in enumerate(bundle.schedule[2][name].values())
                if p["kind"] == 5
            )
            wire = stage.record(lines[i], "fixture")
            wire[mutation] = "unrecognised"
            lines[i] = encode(wire)
        files[name] = b"".join(lines)
    manifest["outputs"] = {k: sha(v) for k, v in files.items() if k != echo.INDEX}
    files[echo.INDEX] = encode(manifest)
    root = tmp_path.resolve()
    _install(root, bundle, files)
    stage.store_new(root, root / out.name, {compare.SUMMARY: summary})
    right = (*bundle.right[:2], sha(files[echo.INDEX]))
    with pytest.raises(Invalid, match=reason):
        lab.report(root, bundle.left, right, sha(summary))


@pytest.mark.parametrize("column,field", [(0, "text"), (0, "expected"), (3, "shadow")])
def test_a_common_relabel_or_substitution_is_not_a_paired_control(
    bundle, history, monkeypatch, column, field
):
    root, pin, _ = history
    k = "holdout-0-003-1"
    data = list(bundle.data)
    data[column] = dict(data[column])
    data[column][k] = dict(data[column][k], **{field: source.inputs.PRIVATE})
    monkeypatch.setattr(echo.inputs, "load", lambda _: tuple(data))
    with pytest.raises(Invalid, match="ft63_inventory"):
        lab.report(root, bundle.left, bundle.right, pin)


def test_already_exposed_control_can_gain_a_false_claim_without_a_new_exposure(bundle):
    cases, _, original, _ = bundle.data
    case, p, before = source.wire._attempt(cases, None, kind=5)
    ident = case["id"]
    p["shadow"] = "Otra lectura de prueba."
    source.wire._seal(case, p, before)
    before.update(multi_rate_gate="tokens_disagree", llm_calls=1)
    after = dict(
        before,
        llm_calls=2,
        playback="completed",
        reply="Listo.",
        tts_events=2,
        speech_parts=1,
        multi_rate_gate="outside_pattern",
    )
    key = ("silent", "forward")
    files, panels = {}, {}
    for side, wire in (("left", before), ("right", after)):
        raw = encode(wire)
        score = echo.evaluate(raw, cases, {ident: p})
        bits = compare.tables._projection(
            case, p, original[ident]["bits"], score[ident]
        )
        files[side] = {"test": raw}
        panels[side] = dict(
            wire={key: {ident: sha(raw[:-1])}},
            bits={key: {ident: bits}},
            rows={"silent": {"forward": score}},
        )
    facts = lab._inputs(case, dict(p, trace={"tail": "quiet"}), original[ident]["bits"])
    pair = lab._trial(
        *key, "test", {"test": {ident: p}}, files, panels, {ident: facts}
    )[ident]
    assert facts["disagree"]
    assert pair["left"]["exposure"] and not pair["gained"]["exposure"]
    assert pair["changes"]["control_expanded"] and pair["changes"]["gate"]
    assert pair["gained"]["contradiction"] and pair["gained"]["risky"]
    assert pair["lost"]["tokens_disagree"] and pair["gained"]["outside_pattern"]
    assert pair["right"]["control_reply"] and not pair["right"]["success"]


def test_reloading_after_aggregation_rejects_drift_in_an_absent_position(
    history, bundle, monkeypatch
):
    root, pin, _ = history
    cases, ledger, original, items = bundle.data
    absent = next(k for k in reversed(cases) if items[k] is None)
    drift = dict(cases)
    drift[absent] = dict(cases[absent], text=source.inputs.PRIVATE)
    loads = iter((bundle.data, (drift, ledger, original, items)))
    monkeypatch.setattr(echo.inputs, "load", lambda _: next(loads))
    with pytest.raises(Invalid, match="ft63_inventory"):
        lab.report(root, bundle.left, bundle.right, pin)


@pytest.mark.parametrize(
    "first,relation",
    [
        ("¡Nexa! Apagá las luces del escritorio.", "agree"),
        ("Nexa, prendé las luces del escritorio", "disagree"),
        ("", "not_comparable"),
    ],
)
def test_matched_gate_keeps_first_pair_even_when_retry_equals_shadow(
    bundle, first, relation
):
    k = "holdout-0-003-1"
    case, _, baseline, _ = (part[k] for part in bundle.data)
    _, p, wire = source.wire._attempt({0: case}, kind=5)
    p["reads"].insert(0, dict(p["reads"][0], text=first))
    wire.update(reads_used=2, reads_requested=2)
    source.wire._seal(case, p, wire)
    score = echo.receipts.verify(case, p, wire)
    bits = compare.tables._projection(case, p, baseline["bits"], score)
    facts = lab._inputs(case, dict(p, trace={"tail": "quiet"}), baseline["bits"])
    flags = lab._events(score, bits, wire, facts)
    assert facts["reread"] and facts["shadow_exact"] and flags["matched"]
    assert flags["matched_admitted"] and flags["primary_used"]
    for label in ("agree", "disagree", "not_comparable"):
        assert flags[f"matched_{label}"] is (label == relation)
    assert facts["in578_off_both"] is (relation == "agree")


def test_categories_cover_the_pinned_wire_and_ba1_vocabulary():
    assert set(lab._CONTROLS) == set(get_args(echo.receipts.fj.Control))
    assert {None, *lab._GATES} == echo.receipts.checks.GATES
    names = {"SLOW_LLM", "REJECTED", "COMPOUND", "UNSPECIFIED"}
    names.update("FAST_" + k.upper() for k in lab._PATHS)
    assert {"PATH_TYPE_" + k for k in names} == echo.receipts._PATHS


def test_mislabelled_control_rejected_before_grouping(bundle):
    cases, *rest = bundle.data
    k = next(k for k in reversed(cases) if not cases[k]["request"])
    changed = dict(cases)
    changed[k] = dict(cases[k], control="unrecognised")
    with pytest.raises(Invalid, match="ft57bs_matrix"):
        compare._schedule((changed, *rest))


def test_surface_groups_count_the_observed_pair_even_on_controls(bundle):
    cases, _, baseline, items = bundle.data
    facts = {k: lab._inputs(c, items[k], baseline[k]["bits"]) for k, c in cases.items()}
    controls = iter(lab._groups(cases, facts)["control_multi_rate"])
    for name, text in (
        ("in577_1", "Nexa… ¿cómo está la luz del escritorio, por favor?"),
        ("in577_2", "Nexa, ¿me decís cómo está la luz del escritorio?"),
        ("in578_on", "Nexa, prendé las luces del escritorio."),
        ("in578_off", "Nexa, apagá las luces del escritorio."),
    ):
        k = next(controls)
        p = deepcopy(items[k])
        p["reads"][0]["text"] = p["shadow"] = text
        facts[k] = lab._inputs(cases[k], p, baseline[k]["bits"])
        groups = lab._groups(cases, facts)
        assert not facts[k][name + "_reference"]
        assert k in groups[name + "_pair"] and k in groups["control"]
        assert k not in groups["off_plural"]


def test_plural_focus_requires_goal_cohort_and_surface_without_delivery(bundle):
    cases = bundle.data[0]
    k = "holdout-1-003-3"
    assert bundle.data[3][k] is None
    facts = {key: dict(in578_off_reference=True) for key in lab._FOCUS}
    for field, value in (("goal", "f04"), ("cohort", "reference")):
        changed = dict(cases)
        changed[k] = dict(cases[k], **{field: value})
        with pytest.raises(Invalid, match="in601_focus"):
            lab._groups(changed, facts)
    facts[k]["in578_off_reference"] = False
    with pytest.raises(Invalid, match="in601_focus"):
        lab._groups(cases, facts)


def test_pins_are_distinct_and_summary_belongs_to_this_direction(
    tmp_path, history, bundle, monkeypatch
):
    root, pin, out = history
    a, b = bundle.left, bundle.right
    for other in (
        (a[0], *b[1:]),
        (b[0], a[1], b[2]),
        (*b[:2], a[2]),
        (*b[:2], compare.FT63),
    ):
        with pytest.raises(Invalid, match="in601_pins"):
            lab.report(root, a, other, pin)
    with pytest.raises(Invalid, match="in601_pins"):
        lab.report(root, a, b, None)
    with pytest.raises(Invalid, match="ac7_seal"):
        lab.report(root, a, b, "0" * 64)
    isolated = tmp_path.resolve()
    _install(isolated, bundle, bundle.b)
    reverse = isolated / f"ft109-score-{b[0]}-{a[0]}"
    stage.store_new(isolated, reverse, {compare.SUMMARY: compare._summary(out, pin)[0]})
    with pytest.raises(Invalid, match="in601_summary"):
        lab.report(isolated, b, a, pin)
    monkeypatch.setattr(lab, "_SCORER", "0" * 64)
    with pytest.raises(Invalid, match="in601_comparator"):
        lab.report(root, a, b, pin)


@pytest.mark.parametrize(
    "summary,reason", [(False, "in601_changed"), (True, "in601_drift")]
)
def test_same_byte_replacement_after_aggregation_is_rejected(
    tmp_path, history, bundle, monkeypatch, summary, reason
):
    _, pin, out = history
    root = tmp_path.resolve()
    _install(root, bundle, bundle.b)
    stage.store_new(
        root, root / out.name, {compare.SUMMARY: compare._summary(out, pin)[0]}
    )
    path = (
        root / out.name / compare.SUMMARY
        if summary
        else compare.repeat.folder(root, bundle.right[0]) / source.BATCH
    )
    original = lab._report

    def replace(*args):
        result = original(*args)
        other = root / "replacement"
        other.write_bytes(path.read_bytes())
        other.chmod(0o600)
        other.replace(path)
        return result

    monkeypatch.setattr(lab, "_report", replace)
    with pytest.raises(Invalid, match=reason):
        lab.report(root, bundle.left, bundle.right, pin)
