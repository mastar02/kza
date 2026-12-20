"""WLA6. Accounting and recomputation, distinct from the synthetic decoder run."""

from copy import deepcopy
from unittest.mock import Mock

import pytest

from experiment import Invalid
from hybrid_run import encode, sha
import test_transfer_router as wire
import test_whisper_edges_words as fixture
import whisper_edges_score as w

inventory = fixture.inventory
matrix = fixture.matrix
PIN = "1" * 64
READ = "c" * 64


@pytest.fixture(scope="module")
def tables(inventory):
    cases, layout, overlap, keys, passes = inventory
    with pytest.MonkeyPatch.context() as m:
        m.setattr(w.words.journey_inputs, "MATRIX", fixture.fixture.ba1.FAKE)
        groups = w.words.cohorts(cases, layout, overlap)
        lexical = w.words.report(*inventory)
        receipts = {k: wire._row(k) for k in w.route._texts(keys, passes)}
        projected = w.route.report(cases, layout, groups, keys, passes, receipts)
    volumes = {
        b: (
            len(ids["request"]),
            len(ids["control"]),
            len(ids["failed"]),
            tuple(
                sum(row[v] is not None for row in layout[b]) for v in w.enc.inputs.VIEWS
            ),
        )
        for b, ids in groups.items()
    }
    metrics = dict(
        signals=len(keys),
        rows=len(keys) * 6,
        blocked_by=["decoder_order", "token_limit"],
        ledger=sha(b"rows"),
    )
    return volumes, lexical, projected, metrics, receipts


@pytest.fixture
def bench(tables, monkeypatch):
    volumes, lexical, projected, metrics, receipts = tables
    monkeypatch.setattr(w, "VOLUMES", volumes)
    monkeypatch.setattr(w.enc, "N", metrics["signals"])
    return deepcopy(lexical), deepcopy(projected), deepcopy(metrics)


def test_real_cross_tables_include_open_truncated_and_absent_reads(bench):
    w._tables(*bench)


@pytest.mark.parametrize(
    "issue",
    [
        "order",
        "read",
        "cells",
        "scope",
        "drift",
        "delivery",
        "closure",
        "failed",
        "lexical",
        "marker",
    ],
)
def test_drift_in_denominators_is_never_a_new_score(bench, issue):
    lexical, projection, metrics = bench
    col = lexical["banks"]["ba1"]["forward"]["by_view"]["short"]["base"]
    counts = projection["ba1"]["forward"]["views"]["short"]["base"]
    if issue == "order":
        metrics["blocked_by"] = []
    elif issue == "read":
        counts["request"]["all"]["read"] += 1
    elif issue == "cells":
        del counts["holdout_request"]
    elif issue == "scope":
        col["off_literal"]["all"]["n"] -= 1
    elif issue == "drift":
        metrics["rows"] -= 1
    elif issue == "delivery":
        col["request"]["delivered"]["n"] += 1
    elif issue == "closure":
        col["request"]["open"]["n"] += 1
    elif issue == "failed":
        counts["failed"]["all"]["missing"] += 1
    elif issue == "lexical":
        col["request"]["all"]["exact"] = 9999
    else:
        col["control"]["all"]["missed_initial_nexa"] += 1
    with pytest.raises(Invalid):
        w._tables(*bench)


@pytest.fixture
def parents(inventory, tables, bench, monkeypatch, tmp_path):
    root = tmp_path.resolve()
    root.chmod(0o700)
    cases, layout, overlap, keys, passes = inventory
    source = {"git": "9" * 40}
    evidence = dict(
        metrics=tables[3],
        ledger=tables[3]["ledger"],
        source=source,
        overlap=w._digest(overlap),
    )
    receipt = w._digest(evidence)
    monkeypatch.setattr(
        w.read, "_flight", Mock(return_value=(receipt, keys, passes, evidence))
    )
    monkeypatch.setattr(
        w.enc.inputs, "load", Mock(return_value=(None, layout, overlap))
    )
    monkeypatch.setattr(w.enc, "_catalog", Mock(return_value=keys))
    monkeypatch.setattr(w.enc, "OVERLAP", w._digest(overlap))
    monkeypatch.setattr(w.enc, "_source", Mock(return_value=source))
    monkeypatch.setattr(w, "SCRIPTS", w._digest(cases))
    monkeypatch.setattr(w.words, "cases", Mock(return_value=cases))
    monkeypatch.setattr(w.words, "check_order", Mock())
    monkeypatch.setattr(w.words.journey_inputs, "MATRIX", fixture.fixture.ba1.FAKE)
    monkeypatch.setattr(w.route, "inspect", Mock(return_value=deepcopy(tables[4])))
    return root, root / "router", PIN, receipt


def test_recomputed_from_two_sealed_parents_without_text_export(parents):
    pin = w.run(*parents)
    assert w.run(*parents, pin) == pin
    root, binary, encoder, ledger = parents
    w.read._flight.assert_called_with(root, encoder, ledger)
    assert w.route.inspect.call_count == 2
    assert w.route.inspect.call_args.args[:3] == (root, binary, w.BINARY)
    saved = root / w.REPORT
    for path in saved.iterdir():
        assert b"alias-sentinel" not in path.read_bytes()
    header = w._verify(root, pin)
    assert not header["production_authorized_by_report"]
    assert header["outcomes"] == w._digest(w.route.inspect.return_value)
    assert header["reads"] == ledger
    assert header["evaluator"] == w.exp.digest(w.Path(w.__file__).resolve())
    assert header["overlap"] == w._digest(w.enc.inputs.load.return_value[-1])
    with pytest.raises(Invalid, match="wla6_new"):
        w.run(*parents)


@pytest.mark.parametrize("alter", ["raw", "other_seal", "changed_input", "wrong_plan"])
def test_verified_decoder_never_substitutes_overlap_evidence(parents, alter):
    root, binary, encoder, _ = parents
    _, keys, reads, evidence = w.read._flight.return_value
    _, grid, overlap = w.enc.inputs.load.return_value
    receipt = deepcopy(evidence)
    if alter in {"changed_input", "wrong_plan"}:
        w.enc.inputs.load.return_value = (None, grid, dict(overlap, extra=0))
        if alter == "wrong_plan":
            receipt["overlap"] = w._digest(w.enc.inputs.load.return_value[-1])
    else:
        receipt["overlap"] = overlap if alter == "raw" else "0" * 64
    pin = w._digest(receipt)
    w.read._flight.return_value = pin, keys, reads, receipt
    with pytest.raises(Invalid, match="wla6_rebind"):
        w.run(root, binary, encoder, pin)
    w.route.inspect.assert_not_called()
    assert not (root / w.REPORT).exists()


def test_changed_router_result_is_not_hidden_by_equal_totals(parents, monkeypatch):
    pin = w.run(*parents)
    prior = w.route.report

    def swap(*args):
        result = prior(*args)
        args[-1].clear()
        return result

    monkeypatch.setattr(w.route, "report", swap)
    with pytest.raises(Invalid, match="wla6_projection_drift"):
        w.run(*parents, pin)


@pytest.fixture
def snapshot(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    root.chmod(0o700)

    def create(n):
        raw = encode(dict(test=n))
        files = {"words.json": raw, "routes.json": raw}
        info = dict(
            reads=READ, encoder=PIN, files={k: sha(v) for k, v in files.items()}
        )
        return {w.INDEX: encode(info), **files}

    monkeypatch.setattr(w, "_materials", Mock(return_value=create(1)))
    args = (root, root / "bin", PIN, READ)
    pin = w.run(*args)
    w._materials.return_value = create(2)
    return args, pin


@pytest.mark.parametrize(
    "fault", ["verify", "encoder", "words", "routes", "swap", "removed", "extra", "new"]
)
def test_corrupt_result_or_wrong_parent_stops_before_reconstruction(snapshot, fault):
    args, pin = snapshot
    folder = args[0] / w.REPORT
    if fault == "verify":
        pin = "d" * 64
    elif fault == "encoder":
        args = (*args[:2], "d" * 64, READ)
    elif fault in {"words", "routes"}:
        (folder / f"{fault}.json").write_bytes(b"changed")
    elif fault == "swap":
        path = folder / "words.json"
        path.unlink()
        path.symlink_to(folder / "routes.json")
    elif fault == "removed":
        (folder / "words.json").unlink()
    elif fault == "extra":
        w.enc.publish(folder / "extra", b"x")
    with pytest.raises(Invalid):
        w.run(*args, pin)
    assert w._materials.call_count == (2 if fault == "new" else 1)


@pytest.mark.parametrize("value", [None, False, "", "a", "z" * 64, PIN.upper() + "f"])
def test_never_redecode_or_publish_without_the_external_pin(
    value, monkeypatch, tmp_path
):
    monkeypatch.setattr(w, "_materials", Mock(side_effect=AssertionError))
    with pytest.raises(Invalid, match="wla6_seals"):
        w.run(tmp_path, None, PIN, value)
    assert not list(tmp_path.iterdir())


def test_cli_has_no_leaky_traceback(capsys, monkeypatch):
    monkeypatch.setattr(w, "run", Mock(side_effect=ValueError("test detail")))
    assert w.main(["root", "bin", PIN, READ]) == 1
    assert capsys.readouterr() == ("", "")
