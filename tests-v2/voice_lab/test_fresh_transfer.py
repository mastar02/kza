"""VN99. Test the final paired report with fictional decoder output."""

from copy import deepcopy
import json
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest

from experiment import Invalid
import fresh_transfer as lab
from hybrid_run import encode, sha
import test_fresh_proposals as dummy

cases, observations, bank = dummy.cases, dummy.observations, dummy.bank
A, B, C = "1" * 64, "2" * 64, "3" * 64


def _metrics(n):
    return dict(
        ledger=C,
        signals=n,
        rows=n * 6,
        between_orders={a: dict(tokens=0, ended=0, text=0) for a in lab.decoder.ARMS},
    )


@pytest.fixture(scope="module")
def tables(bank):
    # Score once. Mutations below use monkeypatch so no case can taint another.
    return lab.words.report(*bank[:-1]), lab.typed.report(*bank), _metrics(len(bank[3]))


@pytest.fixture()
def scoring(tmp_path, monkeypatch, bank):
    root = tmp_path.resolve()
    root.chmod(0o700)
    binary = root.parent / "dummy-router-outside-lab"
    # deepcopy of an immutable NumPy array makes it writeable.
    slots = bank[0]
    layout, overlap, keys, passes, outcomes = deepcopy(bank[1:])
    binding = lab.intervals._Scope((slots, None, None, None))
    binding.anchor = (root, A)
    binding.binding = b"fixed"
    source = {"git": "9" * 40}
    n = len(keys)
    evidence = dict(
        baseline=A,
        encoder=B,
        source=source.copy(),
        order=lab._digest(keys),
        layout=lab._digest(layout),
        overlap=lab._digest(overlap),
        ledger=C,
        metrics=_metrics(n),
    )
    args = [root, binary, A, B, lab._digest(evidence)]
    calls = []

    def read(r, a, b, c):
        assert (r, a, b, c) == (root, A, B, args[4])
        calls.append("reads")
        return keys, passes, evidence

    def inspect(r, x, pin, k, p):
        assert (r, x, pin) == (root, binary, lab.BINARY)
        assert (k, p) == (keys, passes)
        calls.append("routes")
        return outcomes

    monkeypatch.setattr(lab.project, "_source", lambda: source.copy())
    monkeypatch.setattr(lab.reader, "verified", read)
    monkeypatch.setattr(lab.router, "inspect", inspect)
    monkeypatch.setattr(lab.intervals, "scope", lambda r, a: binding)
    monkeypatch.setattr(lab.intervals, "inputs", lambda r, s: (None, layout, overlap))
    monkeypatch.setattr(lab.intervals, "_anchor", lambda r, a: (r, a))
    monkeypatch.setattr(lab.intervals, "_binding", lambda s: b"fixed")
    monkeypatch.setattr(lab.enc, "_catalog", lambda *args: keys)
    return args, calls, binding, evidence


def test_combined_evidence_keeps_every_unread_position_and_rebuilds(scoring, capsys):
    args, calls, _, _ = scoring
    cmd = list(map(str, args))
    first = lab.run(*args)
    file = args[0] / lab.OUT / lab.onset.SUMMARY
    blob = file.read_bytes()
    pin = sha(blob)
    assert first == pin
    d = json.loads(blob)
    assert d["results_are_proposals"] is True and d["room_labels"] is False
    assert d["binary"] == lab.BINARY == lab.project.BINARY
    for section in (d, d["lexical"], d["proposals"]):
        assert section["synthetic_only"] is True
        assert section["production_authorized_by_report"] is False
        assert section["physical_actions_measured"] is False
        assert (
            section["independent_validation"]
            is section["repeats_are_independent"]
            is False
        )
    assert file.stat().st_mode & 0o777 == 0o600
    assert file.parent.stat().st_mode & 0o777 == 0o700
    assert d["lexical"]["cohorts"] == d["proposals"]["cohorts"]
    assert len(d["lexical"]["cohorts"]) == 63
    assert (
        d["lexical"]["cohorts"]["request"] == d["lexical"]["cohorts"]["control"] == 768
    )
    assert d["proposals"]["slots"] == 1536
    for marker in (
        str(args[0]),
        str(args[1]),
        args[1].name,
        "Nexa",
        "unfinished",
        "vd86-v",
        "Prendé la luz",
    ):
        assert marker.encode() not in blob
    assert lab.main(cmd + ["--verify", pin]) == 0
    assert capsys.readouterr() == (pin + "\n", "")
    assert calls == ["reads", "routes"] * 2
    for extra in ([], ["--verify", pin, "--verify", pin], ["--verify", C]):
        assert lab.main(cmd + extra) == 1
        assert capsys.readouterr() == ("", "vn99_invalid\n")
    data = encode(dict(d, production_authorized_by_report=True))
    file.write_bytes(data)
    with pytest.raises(Invalid, match="^vn99_recheck$"):
        lab.run(*args, verify=sha(data))
    assert file.read_bytes() == data


@pytest.mark.parametrize(
    "field",
    ["slots", "signals", "cohorts", "failed", "repeats_match", "between_orders"],
)
def test_only_one_report_changed(tables, monkeypatch, field):
    _, r, _ = tables
    if field == "cohorts":
        monkeypatch.setitem(r[field], "control", 767)
    elif field == "between_orders":
        monkeypatch.setitem(r[field]["base"], "ended", 1)
    else:
        monkeypatch.setitem(
            r, field, False if field == "repeats_match" else r[field] - 1
        )
    with pytest.raises(Invalid, match="^vn99_scope$"):
        lab._validate(*tables)


@pytest.mark.parametrize("side", [0, 1])
@pytest.mark.parametrize("flag", [*lab.project.POLICY, "repeats_are_independent"])
@pytest.mark.parametrize(
    "alter", [int, lambda enabled: not enabled], ids=["same_int", "opposite_bool"]
)
def test_required_boolean_in_each_table(tables, monkeypatch, flag, side, alter):
    row = tables[side]
    monkeypatch.setitem(row, flag, alter(row[flag]))
    with pytest.raises(Invalid, match="^vn99_claim$"):
        lab._validate(*tables)


@pytest.mark.parametrize(
    "field", ["slots", "request", "control", "both", "signals", "rows"]
)
def test_agreeing_reports_cannot_shrink_inventory(tables, monkeypatch, field):
    words, routes, metrics = tables
    if field == "rows":
        monkeypatch.setitem(metrics, "rows", metrics["rows"] - 1)
    else:
        for panel in (words, routes):
            for k in ("request", "control") if field == "both" else (field,):
                row = panel["cohorts"] if k in ("request", "control") else panel
                monkeypatch.setitem(row, k, row[k] - 1)
    with pytest.raises(Invalid, match="^vn99_volumes$"):
        lab._validate(*tables)


@pytest.mark.parametrize("flag", ["text", "ended"])
def test_two_agreeing_reports_still_need_decoder_parity(tables, monkeypatch, flag):
    words, routes, _ = tables
    for panel in (words, routes):
        monkeypatch.setitem(panel["between_orders"]["wla2"], flag, 1)
        monkeypatch.setitem(panel["between_orders"]["wla2"], "changed", 1)
    with pytest.raises(Invalid, match="^vn99_drift$"):
        lab._validate(*tables)


@pytest.mark.parametrize("side", [0, 1])
def test_drift_zero_is_not_a_flag(tables, monkeypatch, side):
    monkeypatch.setitem(tables[side]["between_orders"]["wla2"], "ended", False)
    with pytest.raises(Invalid, match="^vn99_scope$"):
        lab._validate(*tables)


def test_unknown_group_replacing_an_existing_one(tables, monkeypatch):
    for table in tables[:2]:
        groups = table["cohorts"]
        monkeypatch.setitem(groups, "new", groups["reference"])
        monkeypatch.delitem(groups, "reference")
    with pytest.raises(Invalid, match="^vn99_volumes$"):
        lab._validate(*tables)


@pytest.mark.parametrize("value", [True, 0.0, -1, 4280])
def test_token_drift_is_a_count(tables, monkeypatch, value):
    monkeypatch.setitem(tables[2]["between_orders"]["base"], "tokens", value)
    with pytest.raises(Invalid, match="^vn99_drift$"):
        lab._validate(*tables)


def _lane(table):
    return table["reverse"]["by_view"]["pause"]["wla2"]


@pytest.mark.parametrize("sides", [(0,), (1,), (0, 1)])
def test_both_lanes_need_every_overlapping_cohort(tables, monkeypatch, sides):
    for side in sides:
        monkeypatch.delitem(_lane(tables[side]), "evaluation/overlap/off_literal")
    with pytest.raises(Invalid, match="^vn99_cohorts$"):
        lab._validate(*tables)


@pytest.mark.parametrize(
    "field",
    [
        "n",
        "both_n",
        "missing",
        "failed",
        "unpublished",
        "both_missing",
        "truncated",
        "delivered",
        "read",
        "empty",
        "same_delivered",
        "full",
        "partial",
    ],
)
def test_counts_for_one_late_cell(tables, monkeypatch, field):
    w, r = (_lane(t)["request"] for t in tables[:2])
    x, y = w["all"], r["all"]

    def adjust(row, k, by=1):
        monkeypatch.setitem(row, k, row[k] + by)

    if field == "both_n":
        for row in (x, y):
            adjust(row, "n")
    elif field == "both_missing":
        # Missing agrees between reports but no longer equals n - present.
        assert x["failed"] == y["failed"] > 0
        adjust(x, "failed", -1)
        adjust(y, "failed", -1)
        adjust(y, "missing", -1)
    elif field == "same_delivered":
        # Preserve read + empty. Only the per-report empty counts diverge.
        adjust(y, "empty")
        adjust(y, "read", -1)
    elif field in ("full", "partial"):
        adjust(r[field], "n")
    elif field == "delivered":
        adjust(w[field], "n")
    elif field in ("missing", "read", "truncated"):
        adjust(y, field)
    else:
        adjust(x, field)
    with pytest.raises(Invalid, match="^vn99_count$"):
        lab._validate(*tables)


@pytest.mark.parametrize(
    ("field", "code"),
    [
        ("stale_seal", "ledger"),
        ("source", "ledger"),
        ("baseline", "ledger"),
        ("encoder", "ledger"),
        ("metrics", "ledger"),
        ("catalog", "binding"),
        ("float_signals", "binding"),
        ("order", "binding"),
        ("layout", "binding"),
        ("overlap", "binding"),
    ],
)
def test_parent_claims_checked_after_resealing(scoring, monkeypatch, field, code):
    args, calls, _, evidence = scoring
    if field == "catalog":
        catalog = lab.enc._catalog
        monkeypatch.setattr(lab.enc, "_catalog", lambda *a: catalog(*a)[::-1])
    elif field == "float_signals":
        evidence["metrics"]["signals"] = float(evidence["metrics"]["signals"])
    elif field == "metrics":
        evidence["metrics"]["ledger"] = A
    elif field == "source":
        evidence["source"]["git"] = "0" * 40
    elif field == "stale_seal":
        evidence["extra"] = True
    else:
        evidence[field] = C
    if field != "stale_seal":
        args[4] = lab._digest(evidence)
    with pytest.raises(Invalid, match=f"^vn99_{code}$"):
        lab.run(*args)
    assert calls == ["reads"]
    assert not (args[0] / lab.OUT).exists()


@pytest.mark.parametrize("field", ["anchor", "binding"])
def test_invalid_initial_anchor_never_published(scoring, monkeypatch, tables, field):
    args, calls, sample, _ = scoring
    setattr(sample, field, None)
    monkeypatch.setattr(lab.words, "report", lambda *_: tables[0])
    monkeypatch.setattr(lab.typed, "report", lambda *_: tables[1])
    with pytest.raises(Invalid, match="^vn99_changed$"):
        lab.run(*args)
    assert calls == ["reads"]
    assert not (args[0] / lab.OUT).exists()


@pytest.mark.parametrize(
    "field",
    [
        "layout",
        "overlap",
        "keys",
        "passes",
        "responses",
        "evidence",
        "binding",
        "anchor",
        "source",
    ],
)
def test_drift_after_inspection_stops_publication(scoring, monkeypatch, tables, field):
    args, calls, sample, evidence = scoring

    def tamper(slots, layout, overlap, keys, passes, responses):
        assert slots is sample[0] and calls == ["reads", "routes"]
        if field == "passes":
            passes["forward"]["base"][0] = ("changed", True)
        elif field == "responses":
            responses.clear()
        elif field == "layout":
            layout.reverse()
        elif field == "overlap":
            overlap.clear()
        elif field == "keys":
            keys.reverse()
        elif field == "evidence":
            evidence["encoder"] = A
        elif field == "source":
            monkeypatch.setattr(lab.project, "_source", lambda: {"git": "0" * 40})
            assert args[4] == lab._digest(evidence)
        else:
            setattr(sample, field, None)
        return tables[1]

    monkeypatch.setattr(lab.words, "report", lambda *_: tables[0])
    monkeypatch.setattr(lab.typed, "report", tamper)
    with pytest.raises(Invalid, match="^vn99_changed$"):
        lab.run(*args)
    assert calls == ["reads", "routes"] and not (args[0] / lab.OUT).exists()


def test_run_cannot_skip_the_panel_check(scoring, tables, monkeypatch):
    args, calls, _, _ = scoring
    monkeypatch.setattr(lab.words, "report", lambda *_: tables[0])
    monkeypatch.setattr(lab.typed, "report", lambda *_: tables[1])
    cell = _lane(tables[1])["control"]["partial"]
    monkeypatch.setitem(cell, "n", cell["n"] + 1)
    with pytest.raises(Invalid, match="^vn99_count$"):
        lab.run(*args)
    assert calls == ["reads", "routes"] and not (args[0] / lab.OUT).exists()


@pytest.mark.parametrize(
    ("bad", "code"),
    [
        ("baseline", "vn99_pin"),
        ("encoder", "vn99_pin"),
        ("ledger", "vn99_pin"),
        ("exists", "vn99_exists"),
        ("verify", "vd54d_pin"),
        ("absent", "ac7_private"),
    ],
)
def test_rejected_before_loading_or_routing(scoring, bad, code):
    args, calls, _, _ = scoring
    check = None
    if bad == "exists":
        (args[0] / lab.OUT).mkdir(mode=0o700)
    elif bad == "absent":
        check = C
    elif bad == "verify":
        check = "bad"
    else:
        args[{"baseline": 2, "encoder": 3, "ledger": 4}[bad]] = False
    with pytest.raises(Invalid, match=f"^{code}$"):
        lab.run(*args, verify=check)
    assert not calls and not (args[0] / lab.OUT / lab.onset.SUMMARY).exists()


def test_limit_is_exclusive_on_encoded_bytes(scoring, monkeypatch):
    args, _, _, _ = scoring
    data = dict(synthetic_only=True)
    raw = encode(data)
    monkeypatch.setattr(lab, "_materials", lambda *_: data)
    monkeypatch.setattr(lab.store, "LIMIT", len(raw))
    with pytest.raises(Invalid, match="^vn99_size$"):
        lab.run(*args)
    assert not (args[0] / lab.OUT).exists()
    monkeypatch.setattr(lab.store, "LIMIT", len(raw) + 1)
    assert lab.run(*args) == sha(raw)


@pytest.mark.parametrize(
    ("verify", "code"), [(True, "vn99_recheck"), (False, "vn99_saved")]
)
def test_recheck_snapshot_and_last_read_are_separate(
    scoring, monkeypatch, verify, code
):
    args, _, _, _ = scoring
    monkeypatch.setattr(lab, "_materials", lambda *_: {"synthetic_only": True})
    pin = lab.run(*args) if verify else None
    original = lab.onset._sealed
    calls = []

    def sealed(folder, digest):
        stamp, raw = original(folder, digest)
        calls.append(digest)
        if verify and len(calls) == 2:
            return None, raw
        if not verify:
            return stamp, raw + b" "
        return stamp, raw

    monkeypatch.setattr(lab.onset, "_sealed", sealed)
    with pytest.raises(Invalid, match=f"^{code}$"):
        lab.run(*args, verify=pin)
    assert len(calls) == (2 if verify else 1)


@pytest.mark.parametrize(
    "error", [ValueError, KeyError, TypeError, IndexError, ArithmeticError, OSError]
)
def test_programmatic_errors_never_echo_inputs(scoring, monkeypatch, error):
    args, _, _, _ = scoring

    def fail(*_):
        raise error("private path")

    monkeypatch.setattr(lab, "_materials", fail)
    with pytest.raises(Invalid, match="^vn99_invalid$") as exc:
        lab.run(*args)
    assert exc.value.__suppress_context__ and not (args[0] / lab.OUT).exists()


@pytest.mark.parametrize(
    ("error", "status", "stderr"),
    [(KeyboardInterrupt, 130, ""), (RuntimeError, 1, "vn99_invalid\n")],
)
def test_cli_is_opaque_and_restores_umask(
    scoring, monkeypatch, capsys, error, status, stderr
):
    args, _, _, _ = scoring

    def fail(*_):
        raise error("private path")

    monkeypatch.setattr(lab, "run", fail)
    mask = Mock(return_value=0o027)
    monkeypatch.setattr(lab, "os", SimpleNamespace(umask=mask))
    assert lab.main(list(map(str, args))) == status
    assert capsys.readouterr() == ("", stderr)
    assert mask.call_args_list == [call(0o077), call(0o027)]
