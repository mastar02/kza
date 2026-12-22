"""WK414 receipts must reconcile against the original, including all waits."""

from copy import deepcopy
import json

import pytest
from experiment import Invalid
import secondary_budget_run as r
import test_secondary_outcomes as rig

matrix = rig.matrix
campaign = rig.campaign
data = rig.data


@pytest.fixture(scope="module")
def reports(campaign):
    return r.old.census.report(*campaign), r.budget.report(*campaign)


def test_complete_budget_is_consistent(reports):
    before = r.encode(reports[1])
    r._checks(*reports)
    assert len(before) < r.store.LIMIT
    r._checks(json.loads(r.encode(reports[0])), reports[1])
    assert r.encode(reports[1]) == before


@pytest.mark.parametrize("field", ("exact_plan_played", "exact_timely_complete"))
def test_reconciled_gain_cannot_exceed_its_stage(reports, field):
    old, report = reports
    values = deepcopy(report)
    g = values["arms"]["wla1-nano"]["groups"]["all"]
    assert 0 < g["stages"][field] < g["measured"]
    g["stages"][field] += 1
    g["vs_parakeet"][field]["gained"] += 1
    with pytest.raises(Invalid, match="^wk414_counts$"):
        r._checks(old, values)


@pytest.mark.parametrize(
    "bad,reason",
    (
        ("bool", "fields"),
        ("veto", "preserve"),
        ("n", "counts"),
        ("denominator", "counts"),
        ("wait", "counts"),
        ("gains", "reconcile"),
        ("negative", "fields"),
        ("extra", "fields"),
        ("last", "clock"),
        ("balance", "clock"),
        ("both", "clock"),
        ("decreasing", "monotone"),
    ),
)
def test_invalid_receipt_cannot_be_accepted(reports, bad, reason):
    old, report = reports
    values = deepcopy(report)
    arm = values["arms"]["wla1-nano"]
    all_rows = arm["groups"]["all"]
    zero = all_rows["wait_ms"]["0"]
    if bad == "bool":
        all_rows["stages"]["exact_gate"] = False
    elif bad == "veto":
        arm["veto"]["extra"] = 1
    elif bad == "n":
        all_rows["n"] += 1
    elif bad == "denominator":
        arm["groups"]["controls"]["cancelled"] += 1
    elif bad == "wait":
        all_rows["wait_ms"].pop("1500")
    elif bad == "gains":
        all_rows["vs_parakeet"]["admitted"]["lost"] += 1
    elif bad == "negative":
        all_rows["stages"]["exact_gate"] = -1
    elif bad == "extra":
        all_rows["stages"]["new"] = 0
    elif bad == "last":
        all_rows["wait_ms"]["1800"] = zero
    elif bad == "balance":
        zero["timeout"] += 1
    elif bad == "both":
        assert zero["common_hit"] < zero["common_available"] == zero["available"]
        zero["common_available"] += 1
    else:
        # Both operands must have the same reference at each wait. Copy
        # the last clock to wait zero on the self-comparison, with no deltas.
        row = values["arms"]["wla1-parakeet"]["groups"]["all"]["wait_ms"]
        assert row["0"]["available"] > row["1800"]["available"] == 0
        row["0"] = row["1800"]
    with pytest.raises(Invalid, match=f"^wk414_{reason}$"):
        r._checks(old, values)


@pytest.mark.parametrize(
    "path,key,value",
    (
        ((), "extra", 0),
        (("groups",), "all", 0),
        (("groups", "all"), "extra", 0),
        (("groups", "all"), "n", True),
        (("groups", "all"), "stages", 0),
        (("groups", "all"), "wait_ms", None),
        (("groups", "all", "stages"), "exact_read", {}),
        (("groups", "all", "vs_parakeet", "exact_read"), "extra", 0),
        (("groups", "all", "vs_parakeet", "exact_read"), "gained", False),
        (("groups", "all", "wait_ms", "100"), "extra", 0),
        (("groups", "all", "wait_ms", "100"), "available", 1.0),
        (("groups", "all", "wait_ms", "100", "vs_parakeet"), "common_hit", {}),
        (("groups", "all", "wait_ms", "100", "vs_parakeet", "complete"), "lost", -1),
    ),
)
def test_malformed_nested_maps_raise_invalid(reports, path, key, value):
    old, report = reports
    values = deepcopy(report)
    node = values["arms"]["wla2-nano"]
    for part in path:
        node = node[part]
    node[key] = value
    with pytest.raises(Invalid, match="^wk414_fields$"):
        r._checks(old, values)


@pytest.mark.parametrize("bad", ("stages", "wait_ms"))
def test_self_comparison_cannot_gain_and_lose_one(reports, bad):
    old, report = reports
    values = deepcopy(report)
    row = values["arms"]["wla1-parakeet"]["groups"]["all"]
    if bad == "stages":
        panel = row
        assert 0 < row["stages"]["admitted"] < row["measured"]
    else:
        panel = row["wait_ms"]["0"]
        assert 0 < panel["admitted"] < panel["available"]
    panel["vs_parakeet"]["admitted"].update(gained=1, lost=1)
    with pytest.raises(Invalid, match="^wk414_reconcile$"):
        r._checks(old, values)


@pytest.mark.parametrize(
    "key", (*r.budget._BOTH, "available_contact", "available_exposure")
)
def test_timeout_cannot_retain_available_subsets(data, key):
    # Make exposure nonzero too, so the stage bound alone cannot catch it.
    if key == "available_exposure":
        r_entry = rig._controls(data)[0]
        rig._set(data, r_entry, "wla1-nano", effect="f02")
    old, values = r.old.census.report(*data), r.budget.report(*data)
    r._checks(old, values)
    waits = values["arms"]["wla1-nano"]["groups"]["all"]["wait_ms"]
    assert waits["1500"][key] > 0 and waits["1800"]["available"] == 0
    row = waits["1800"]
    row[key] = 1
    row["vs_parakeet"][key]["gained"] = 1
    with pytest.raises(Invalid, match="^wk414_clock$"):
        r._checks(old, values)


@pytest.mark.parametrize("field", ("common_complete", "complete"))
def test_completion_requires_actual_playback_and_common_support(data, field):
    e = rig._group(data, "f02")[0]
    rig._set(data, e, "wla1-nano", silent=True)
    old, values = r.old.census.report(*data), r.budget.report(*data)
    r._checks(old, values)
    d = values["arms"]["wla1-nano"]["groups"]["f02"]["wait_ms"]["0"]
    assert d["common_complete"] == d["complete"] == 1 < d["hit"]
    d[field] = 2
    d["vs_parakeet"][field]["lost"] = 0
    with pytest.raises(Invalid, match="^wk414_clock$"):
        r._checks(old, values)


def test_common_counts_are_paired_not_the_entire_parakeet_column(data):
    a, b = rig._group(data, "f02")
    data[3][a["key"]]["witnesses"]["nano"]["latency_ms"] = 1700
    data[3][b["key"]]["witnesses"]["parakeet"]["latency_ms"] = 1500
    old, values = r.old.census.report(*data), r.budget.report(*data)
    waits = values["arms"]["wla1-nano"]["groups"]["f02"]["wait_ms"]
    assert waits["100"]["common_available"] == 1
    assert waits["300"]["common_hit"] == waits["300"]["common_available"] == 0
    assert waits["300"]["vs_parakeet"]["available"] == dict(gained=1, lost=1)
    assert waits["300"]["complete"] == waits["300"]["hit"] == 1
    assert waits["300"]["vs_parakeet"]["complete"] == dict(gained=1, lost=1)
    r._checks(old, values)
    waits["300"]["common_available"] = 1
    with pytest.raises(Invalid, match="^wk414_common$"):
        r._checks(old, values)


@pytest.mark.parametrize(
    "exclusive,other", [("nano", "parakeet"), ("parakeet", "nano")]
)
def test_completion_cannot_move_outside_the_only_hit(data, exclusive, other):
    common, single = rig._group(data, "f02")
    # The shared hit has playback only on the side with an extra available
    # position. That extra position is denied, so it cannot own the playback.
    rig._set(data, common, "wla1-" + other, silent=True)
    rig._set(data, single, "wla1-" + exclusive, deny=True)
    data[3][single["key"]]["witnesses"][other]["latency_ms"] = 300
    old, values = r.old.census.report(*data), r.budget.report(*data)
    r._checks(old, values)
    pair = {
        name: values["arms"]["wla1-" + name]["groups"]["f02"]["wait_ms"]["1500"]
        for name in (exclusive, other)
    }
    assert pair[exclusive]["available"] == 2 and pair[other]["available"] == 1
    assert pair[exclusive]["hit"] == pair[other]["hit"] == 1
    assert pair[exclusive]["complete"] == 1 and pair[other]["complete"] == 0
    d = pair["nano"]
    assert d["common_available"] == d["common_hit"] == 1
    field = "gained" if exclusive == "nano" else "lost"
    assert d["vs_parakeet"]["common_complete"][field] == 1
    d["common_complete"] = d["vs_parakeet"]["common_complete"][field] = 0
    with pytest.raises(Invalid, match="^wk414_common$"):
        r._checks(old, values)


def test_rebuild_keeps_the_original_schema_and_checks_the_count(
    monkeypatch, campaign, reports
):
    cases, entries, reads, evidence, scores = campaign
    history, expected = reports
    cache = {name: b"receipt" for name in r.old.FILES}
    cache[r.old.INDEX] = b"index"
    cache[r.old.REPORT] = r.encode(dict(history, cancelled_without_witness=14))
    grid = (cases, entries, {}, reads)
    context = {"evidence": r.sha(r.encode(list(evidence.items())))}
    monkeypatch.setattr(r, "_origin", lambda _: {})
    monkeypatch.setattr(r.old, "_load", lambda *_: (grid, evidence, context))
    monkeypatch.setattr(r.old, "_build", lambda *_: cache)
    monkeypatch.setattr(
        r.old.wire, "evaluate", lambda *args, **kwargs: (None, None, scores, None)
    )
    monkeypatch.setattr(r.budget, "report", lambda *_: expected)
    assert r._rebuild(None, {}, cache) == r.encode(
        dict(
            schema="nexa-wk414-budget-v1",
            source={},
            **r.old.STATUS,
            strict_limit=True,
            wait_ms=list(r.WAITS),
            conditional_on_no_preemption=True,
            cancelled_without_witness=14,
            prior_baseline=r.old.BASELINE,
            prior_primary=r.old.PRIMARY,
            **expected,
        )
    )
    cache[r.old.REPORT] = r.encode(dict(history, cancelled_without_witness=13))
    with pytest.raises(Invalid, match="^wk414_cancelled$"):
        r._rebuild(None, {}, cache)


@pytest.mark.parametrize(
    "bad",
    (
        "thirteen",
        "no_clip",
        "duplicate",
        "reuse",
        "reuse_and_remove",
        "request",
        "origin",
        "witness",
        "swapped",
        "missing",
        "prior_bool",
        "false_zero",
        "float_count",
        "group",
    ),
)
def test_cancelled_requires_fourteen_distinct_unwitnessed_control_closures(
    campaign, reports, bad
):
    entries = deepcopy(campaign[1])
    evidence = campaign[3].copy()
    original = dict(deepcopy(reports[0]), cancelled_without_witness=14)
    a, b, *_ = [e for e in entries if e["outcome"] == "cancelled"]
    if bad == "thirteen":
        a.update(outcome="no_close", clip=None)
    elif bad == "no_clip":
        a["clip"] = None
    elif bad == "duplicate":
        a["key"] = b["key"]
    elif bad in ("reuse", "reuse_and_remove"):
        measured = next(e for e in entries if e["key"] in evidence)
        if bad == "reuse_and_remove":
            # The distinct keys still reconcile. Only the multiplicity differs.
            evidence.pop(measured["key"])
        measured["key"] = a["key"]
    elif bad == "request":
        a["cohort"] = "action"
    elif bad == "origin":
        a["origin"] = "ordinary"
    elif bad == "witness":
        evidence[a["key"]] = {}
    elif bad == "swapped":
        evidence[a["key"]] = evidence.pop(next(iter(evidence)))
    elif bad == "missing":
        evidence.pop(next(iter(evidence)))
    elif bad == "prior_bool":
        original["cancelled_without_witness"] = True
    elif bad == "false_zero":
        original["arms"]["wla2-nano"]["groups"]["cancelled"]["measured"] = False
    elif bad == "float_count":
        original["arms"]["wla2-nano"]["groups"]["controls"]["cancelled"] = 14.0
    else:
        original["arms"]["wla2-nano"]["groups"]["cancelled"]["measured"] = 1
    with pytest.raises(Invalid, match="^wk414_cancelled$"):
        r._cancelled(entries, evidence, original)


def test_cancelled_may_share_clip_but_not_position_with_measured(campaign, reports):
    entries = deepcopy(campaign[1])
    cancelled = next(e for e in entries if e["outcome"] == "cancelled")
    cancelled["clip"] = next(e["clip"] for e in entries if e["key"] in campaign[3])
    old = dict(reports[0], cancelled_without_witness=14)
    assert r._cancelled(entries, campaign[3], old) == 14


@pytest.mark.parametrize("bad", ("common_hit", "common_complete", "common_available"))
def test_common_gain_cannot_forge_a_paired_change(reports, bad):
    old, report = reports
    values = deepcopy(report)
    d = values["arms"]["wla1-nano"]["groups"]["all"]["wait_ms"]["0"]
    d["vs_parakeet"][bad]["gained"] = 1
    with pytest.raises(Invalid, match="^wk414_common$"):
        r._checks(old, values)


def _mock(monkeypatch, tmp_path):
    root = tmp_path.resolve()
    root.chmod(0o700)
    parent = root / r.old.FOLDER
    parent.mkdir(mode=0o700)
    r.store.publish(parent / "record", b"test")

    def load(folder, pin):
        assert folder == parent and pin == r.PIN
        return {"test": r.store.locked(folder / "record")}

    monkeypatch.setattr(r.old, "_stored", load)
    monkeypatch.setattr(r.old, "_snapshot", lambda root: {})
    monkeypatch.setattr(r, "_source", lambda: {"memory": 1})
    monkeypatch.setattr(r, "_rebuild", lambda *args: b"trial")
    return root


def test_write_once_and_rebuild(monkeypatch, tmp_path):
    root = _mock(monkeypatch, tmp_path)
    pin = r.run(root)
    assert pin == r.sha(b"trial")
    assert r.run(root, verify=pin) == pin
    with pytest.raises(Invalid, match="new"):
        r.run(root)
    with pytest.raises(Invalid, match="seal"):
        r.run(root, verify="0" * 64)
    monkeypatch.setattr(r, "_rebuild", lambda *args: b"drift")
    with pytest.raises(Invalid, match="replay"):
        r.run(root, verify=pin)
    r.store.publish(root / r.FOLDER / "extra", b"other")
    with pytest.raises(Invalid, match="files"):
        r.run(root, verify=pin)


def test_no_publication_after_original_receipt_replacement(monkeypatch, tmp_path):
    root = _mock(monkeypatch, tmp_path)

    def replace(*args):
        r.store.publish(root / r.old.FOLDER / "second", b"extra")
        return b"trial"

    monkeypatch.setattr(r, "_rebuild", replace)
    with pytest.raises(Invalid, match="changed"):
        r.run(root)
    assert not (root / r.FOLDER).exists()


def test_cli_no_model_mode_or_private_details(capsys):
    for args in [
        ["/cannot", "--verify", "x"],
        ["/cannot", "--wt", "/else"],
        ["/cannot", "--verify", "1" * 64, "--verify", "2" * 64],
    ]:
        assert r.main(args) == 2
        out = capsys.readouterr()
        assert not out.out and out.err == "WK414 measurement failed\n"
