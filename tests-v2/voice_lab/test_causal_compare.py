"""Historical, synthetic FT57-E receipt verification. No reader is loaded."""

from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import patch

import pytest

import causal_compare as c
from experiment import Invalid
from hybrid_run import encode, sha
from test_causal_inputs import scores
from test_causal_reads import measure
from test_initial_coverage import _inventory


@pytest.fixture(scope="module")
def inputs():
    inv = _inventory([40])
    vad = scores(inv)
    pcm, cols = c.basis.views(inv, vad)
    source = {"basis": {"base": {"git": c.PRODUCER, "files": {"engine": "a"}}}}
    files = c.basis._files(inv, vad, cols, pcm, source["basis"])
    return SimpleNamespace(inv=inv, pcm=pcm, cols=cols, source=source, files=files)


@pytest.fixture
def bound(tmp_path, monkeypatch, inputs):
    stored = deepcopy(inputs.source)
    stored["basis"]["base"]["git"] = "3" * 40
    contexts = {name: {"model": name} for name in ("rnnte", "ctces")}
    monkeypatch.setattr(c, "CONTEXT", {k: sha(encode(v)) for k, v in contexts.items()})
    monkeypatch.setattr(c.reads, "_source", lambda: deepcopy(stored))
    monkeypatch.setattr(c, "SOURCE", sha(encode(inputs.source)))
    monkeypatch.setattr(c.basis, "_load", lambda root: inputs.inv)
    monkeypatch.setattr(c, "INVENTORY", sha(inputs.files["index.json"]))
    c.stage.store_new(tmp_path, tmp_path / c.basis.FOLDER, inputs.files)

    def reader(name, *, change=False, context=None):
        run = measure(inputs.pcm)
        if change:
            key = inputs.cols["native"][0][0]["key"]
            read = next(row["read"] for row in run["passes"][1] if row["key"] == key)
            read.update(status="ok", text=inputs.inv.slots[0][0]["text"])
        files = c.reads._outputs(
            c.INVENTORY,
            name,
            inputs.source,
            contexts[name] if context is None else context,
            inputs.inv,
            inputs.pcm,
            inputs.cols,
            run,
        )
        c.stage.store_new(tmp_path, tmp_path / ("ft56c-" + name), files)
        return name + "=" + sha(files["index.json"])

    return SimpleNamespace(root=tmp_path, reader=reader, stored=stored)


def test_all_presets_without_reopening_models(bound):
    args = bound.root, bound.reader("rnnte"), bound.reader("ctces")
    with (
        patch.object(c.vd, "_open") as load,
        patch.object(c.basis, "_measure") as vad,
        patch.object(c.vd, "_runtime") as live,
    ):
        report = c.run(*args)
        assert report == c.run(*args)
        for function in (load, vad, live):
            function.assert_not_called()
    assert report["evaluator"]["git"] == "3" * 40
    assert report["source_sha256"] == c.SOURCE
    assert report["synthetic_only"]
    for field in (
        "physical_actions_measured",
        "production_authorized_by_report",
        "independent_validation",
    ):
        assert report[field] is False
    assert report["forward"] == report["reverse"]
    assert [
        (x["view"], x["left"]["lead_ms"], x["right"]["lead_ms"])
        for x in report["forward"]
    ] == [(v, a, b) for v in ("native", "pause") for a in (0, 160) for b in (0, 160)]
    assert all(r["all"]["scheduled"] == 240 for r in report["forward"])


def test_loss_report_binds_both_metrics_and_preserves_both_orders(bound):
    left, right = bound.reader("rnnte"), bound.reader("ctces")
    result = c.run(bound.root, left, right, loss=True)
    assert result["schema"] == "nexa-synthetic-ft57n-pair-v1"
    assert result["forward"] == result["reverse"]
    assert len(result["forward"]) == 8
    assert result["evaluator"]["safety"] == c.exp.digest(c.Path(c.safety.__file__))
    assert result["evaluator"]["metric"] == c.exp.digest(c.Path(c.pair.__file__))
    for row in result["forward"]:
        assert row["all"]["scheduled"] == 240
        assert row["by_marker"]["either"]["scheduled"] == 32
        assert row["production_authorized_by_report"] is False


def test_a_safety_metric_change_cannot_be_silently_accepted(bound, monkeypatch):
    a, b = bound.reader("rnnte"), bound.reader("ctces")
    prior, calls = c.exp.digest, []

    def changed(path):
        if path == c.Path(c.safety.__file__):
            calls.append(1)
            return str(len(calls)) * 64
        return prior(path)

    monkeypatch.setattr(c.exp, "digest", changed)
    with pytest.raises(Invalid):
        c.run(bound.root, a, b, loss=True)
    assert len(calls) == 2


def test_first_pass_not_replaced_with_better_repeat(bound, inputs):
    data = c.run(bound.root, bound.reader("rnnte", change=True), bound.reader("ctces"))
    assert data["divergent"] == {"rnnte": 1, "ctces": 0}
    assert data["forward"] != data["reverse"]
    assert inputs.inv.slots[0][0]["text"].encode() not in encode(data)
    left = [
        d[0]["request"]["all"]["left_empty"] for d in (data["forward"], data["reverse"])
    ]
    assert left[0] == left[1] + 1


@pytest.mark.parametrize("name", ["", "../../", "other", "rnnte/..", "ctces\n"])
def test_only_fixed_model_directories(tmp_path, name):
    with patch.object(c.stage, "private") as check, pytest.raises(Invalid):
        c.run(tmp_path, name + "=" + sha(b"first"), "ctces=" + sha(b"last"))
    check.assert_not_called()


@pytest.mark.parametrize("left,right", [("ctces", "ctces"), ("ctces", "rnnte")])
def test_neither_repeat_nor_same_receipt_is_independent(tmp_path, left, right):
    with patch.object(c.stage, "private") as check, pytest.raises(Invalid):
        c.run(
            tmp_path,
            left + "=" + sha(b"a"),
            right + "=" + sha(b"b" if left == right else b"a"),
        )
    check.assert_not_called()


@pytest.mark.parametrize(
    "file",
    [
        "ft56-intervals/scores.json",
        "ft56-intervals/geometry.json",
        "ft56-intervals/columns.json",
        "ft56c-rnnte/forward-pause.json",
        "ft56c-ctces/reverse-short_160.json",
        "ft56c-rnnte/passes.json",
        "ft56c-ctces/index.json",
        "ft56c-rnnte/extra.json",
    ],
)
def test_every_input_including_unreported_directions_is_checked(bound, file):
    args = bound.root, bound.reader("rnnte"), bound.reader("ctces")
    (bound.root / file).write_bytes(b"{}")
    with pytest.raises(Invalid):
        c.run(*args)


def test_valid_receipt_for_a_different_runtime_is_rejected(bound):
    with pytest.raises(Invalid):
        c.run(
            bound.root,
            bound.reader("rnnte", context={"model": "ctces"}),
            bound.reader("ctces"),
        )


def test_no_output_on_input_drift(bound, capsysbinary):
    left = bound.reader("rnnte")
    right = bound.reader("ctces")
    bound.stored["basis"]["base"]["files"]["engine"] = "b"
    assert c.main([str(bound.root), "--left", left, "--right", right]) == 2
    out = capsysbinary.readouterr()
    assert not out.out and out.err == b'{"error":"ft57e_invalid"}\n'


def test_no_result_if_consumer_changes_during_evaluation(bound):
    args = bound.root, bound.reader("rnnte"), bound.reader("ctces")
    source, consumer = c._source()
    with (
        patch.object(
            c,
            "_source",
            side_effect=[(source, consumer), (source, dict(consumer, git="4" * 40))],
        ),
        pytest.raises(Invalid),
    ):
        c.run(*args)
