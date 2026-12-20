"""FT58-R doubles with real crop, receipt, scoring and source checks."""

from copy import deepcopy
import json
from unittest.mock import patch

import pytest

from experiment import Invalid
from hybrid_run import encode, sha
from test_boundary_trace import _manifest
from test_causal_reads import measure
from test_causal_transfer import _scores, _wave
from test_voice_design_cross import _context
import transfer_pass as producer
import transfer_reads as reads


def _offline(*args, **kwargs):
    pytest.fail("unexpected VAD or ASR")


@pytest.fixture(scope="module")
def sealed():
    bank = producer.bank
    scores = [_scores(i) for i in range(1204)]
    rows = [row for split in bank.fj.SPLITS for row in _manifest(split)]
    for case, values in zip(rows, scores, strict=True):
        case.update(samples=len(values) * bank.voice.FRAME, onset=1, end=2)
    cases, proof = bank.fj._matrix(rows)
    order = {k: i for i, k in enumerate(cases)}
    with pytest.MonkeyPatch.context() as bind:
        # Use the actual source files. Only the checkout identifier is artificial.
        bind.setattr(producer.exp, "source", lambda: dict(git=reads.READER))
        source = producer._source()
        assert sha(encode(source)) == reads.SOURCE
        bind.setattr(producer.exp, "source", lambda: dict(git="b" * 40))
        bind.setattr(bank.journey, "MATRIX", proof["matrix_sha256"])
        bind.setattr(bank.journey, "bank", lambda root: cases)
        bind.setattr(bank, "_wave", lambda root, c: _wave(order[c["id"]]))
        bind.setattr(bank.voice, "Reader", _offline)
        for key in ("_runtime", "_open", "_infer"):
            bind.setattr(producer.vd, key, _offline)
        _, pcm, views = bank._views(None, cases, scores)
        inputs = cases, pcm, views
        inventory = bank._files(
            cases, scores, pcm, views, source["inventory"], bank._ledger(cases)
        )
        bind.setattr(producer, "INVENTORY", sha(inventory["index.json"]))
        reports = {}
        for name in reads.NAMES:
            run = measure(pcm)
            first, reverse = run["passes"]
            first[0]["read"].update(text="Nexa, apagá la luz", status="ok")
            if name in ("q17", "turbo"):
                engine = dict(synthetic=name)
                bind.setitem(producer.CONTEXT, name, sha(encode(engine)))
                run["diagnostics"] = None
            else:
                engine = _context(name)
                assert sha(encode(engine)) == producer.CONTEXT[name]
            if name == "q17":
                for row in first + reverse:
                    row["read"]["tokens"] = 1
                reverse[-1]["read"].update(status="truncated", tokens=64)
            if name == "ctces":
                reverse[-1]["read"] = first[0]["read"].copy()
            reports[name] = producer._outputs(source, name, engine, inputs, run)
        yield inputs, inventory, reports


@pytest.fixture
def lab(tmp_path, sealed):
    root = tmp_path.resolve()
    root.chmod(0o700)
    inputs, inventory, reports = sealed
    producer.stage.store_new(root, root / producer.bank.FOLDER, inventory)
    pins = {}
    for name, files in reports.items():
        producer.stage.store_new(root, root / ("ft57br-" + name), files)
        pins[name] = sha(files["index.json"])
    return root, pins, inputs


def test_all_six_share_one_rebuild_and_a_final_check(lab, capsys):
    root, pins, (cases, pcm, views) = lab
    with patch.object(producer, "_rebuild", wraps=producer._rebuild) as rebuild:
        found, columns, observed = reads.load(root, pins)
    assert rebuild.call_count == 2
    assert list(found.items()) == list(cases.items()) and columns == views
    assert len(found) == 1204 and len(views["short"][0]) == 2
    assert tuple(observed) == ("rnnte", "ctces", "turbo", "q17", "nano", "cohere")
    for name, pair in observed.items():
        path = root / ("ft57br-" + name) / "passes.json"
        raw = json.loads(path.read_bytes())
        for values, rows in zip(pair, raw["passes"], strict=True):
            assert list(values) == list(pcm)
            assert values == {row["key"]: row["read"] for row in rows}
    first = next(iter(pcm))
    assert observed["rnnte"][0][first]["status"] == "ok"
    assert observed["rnnte"][1][first]["status"] == "empty"
    assert observed["ctces"][0] == observed["ctces"][1]
    assert observed["q17"][1][first] == dict(text="", status="truncated", tokens=64)
    assert capsys.readouterr() == ("", "")


def test_single_selected_reader_does_not_open_unrequested_receipts(lab):
    root, pins, _ = lab
    (root / "ft57br-ctces/passes.json").unlink()
    assert list(reads.load(root, {"rnnte": pins["rnnte"]})[2]) == ["rnnte"]
    with pytest.raises(Invalid):
        reads.load(root, {"ctces": pins["ctces"]})
    with pytest.raises(Invalid):
        reads.load(root, {"rnnte": pins["ctces"]})


@pytest.mark.parametrize(
    "pins",
    [
        None,
        [],
        {},
        {"moon": "a" * 64},
        {"../rnnte": "b" * 64},
        {False: "b" * 64},
        {"ctces": None},
        {"rnnte": "A" * 64},
        {"rnnte": "a" * 63},
        {"rnnte": "a" * 64, "ctces": "a" * 64},
        {str(i): sha(bytes([i])) for i in range(7)},
    ],
)
def test_reject_invalid_selection_before_opening_bank(tmp_path, pins):
    with patch.object(producer, "_source", _offline), pytest.raises(Invalid):
        reads.load(tmp_path, pins)


@pytest.mark.parametrize(
    "fault",
    [
        "reader",
        "engine",
        "inventory",
        "source",
        "score",
        "summary",
        "order",
        "drop",
        "tokens",
    ],
)
def test_a_resealed_substitution_does_not_make_a_valid_run(lab, fault):
    root, _, _ = lab
    out = root / "ft57br-rnnte"
    index = out / "index.json"
    doc = json.loads(index.read_bytes())
    if fault == "reader":
        doc["name"] = "ctces"
    if fault == "engine":
        doc["engine"] = _context("ctces")
    if fault == "inventory":
        doc["inventory"] = "0" * 64
    if fault == "source":
        doc["source"]["reader"]["git"] = "b" * 40
    if fault == "summary":
        doc["summary"]["divergent"] = 0
    if fault == "score":
        alt = (out / "forward-short.json").read_bytes()
        (out / "reverse-short.json").write_bytes(alt)
        doc["files"]["reverse-short.json"] = sha(alt)
    if fault in ("order", "drop", "tokens"):
        path = out / "passes.json"
        run = json.loads(path.read_bytes())
        reverse = run["passes"][1]
        if fault == "order":
            reverse.reverse()
        if fault == "drop":
            reverse.pop()
        if fault == "tokens":
            reverse[0]["read"]["tokens"] = 3
        path.write_bytes(encode(run))
        doc["files"]["passes.json"] = sha(path.read_bytes())
    index.write_bytes(encode(doc))
    with pytest.raises(Invalid):
        reads.load(root, {"rnnte": sha(index.read_bytes())})


def test_changed_local_code_cannot_be_relabelled_as_the_acquisition(lab):
    root, pins, _ = lab
    changed = producer._source()
    changed["reports"]["transfer_score"] = "e" * 64
    with (
        patch.object(producer, "_source", return_value=changed),
        pytest.raises(Invalid, match="ft58r_source"),
    ):
        reads.load(root, {"rnnte": pins["rnnte"]})


@pytest.mark.parametrize("fault", ["label", "receipt", "checkout", "worker"])
def test_drift_during_load_cannot_escape_the_last_check(lab, fault, monkeypatch):
    root, pins, (cases, _, _) = lab
    original = producer._rebuild
    calls = []

    def changed(*args):
        calls.append(1)
        if len(calls) == 2:
            if fault == "label":
                other = deepcopy(cases)
                other[next(iter(other))]["goal"] = "other"
                monkeypatch.setattr(producer.bank.journey, "bank", lambda root: other)
            if fault == "receipt":
                (root / "ft57br-rnnte/reverse-pause.json").write_bytes(b"{}")
            if fault in ("checkout", "worker"):
                altered = producer._source()
                altered["reader"]["git" if fault == "checkout" else "worker"] = "c" * 40
                monkeypatch.setattr(producer, "_source", lambda: altered)
        return original(*args)

    with patch.object(producer, "_rebuild", changed), pytest.raises(Invalid):
        reads.load(root, {"rnnte": pins["rnnte"]})
    assert len(calls) == 2
