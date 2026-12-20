from unittest.mock import patch

import pytest

import causal_inputs as basis
import causal_reads as r
from experiment import Invalid
from hybrid_run import sha
from test_causal_inputs import scores
from test_initial_coverage import _inventory

PIN = sha(b"basis")


@pytest.fixture(scope="module")
def bound():
    inv = _inventory([])
    values = scores(inv)
    for i in (40, 280):
        values[i] = [float(j in {7, 8, 16, 17}) for j in range(68)]
    pcm, cols = basis.views(inv, values)
    return PIN, inv, pcm, cols


def measure(pcm):
    def run(keys):
        return [
            dict(
                key=k,
                samples=pcm[k].size,
                wall_ns=123,
                cpu_ns=61,
                read=dict(status="empty", text="", tokens=None),
            )
            for k in keys
        ]

    return dict(
        passes=[run(pcm), run(reversed(pcm))],
        load_ns=1,
        rss_kib=1,
        diagnostics=dict(errors=0, non_eos_fallbacks=0),
    )


def test_report_every_column_and_identify_the_changed_direction(bound):
    _, inv, pcm, cols = bound
    stream = measure(pcm)
    target = cols["native"][0][0]["key"]
    a = next(item for item in stream["passes"][1] if item["key"] == target)
    a["read"].update(text=inv.slots[0][0]["text"], status="ok")
    files = r._outputs(PIN, "rnnte", {}, {}, inv, pcm, cols, stream)
    index = r.stage.record(files["index.json"], "index")
    assert len(files) == 14
    assert index["inventory"] == PIN and index["summary"]["divergent"] == 1
    assert set(index["files"]) == set(files) - {"index.json"}
    for k, p in index["files"].items():
        assert sha(files[k]) == p

    def exact(order):
        return r.stage.record(files[f"{order}-native.json"], "report")["request"][
            "first"
        ]["delivered"]["exact"]

    assert exact("forward") == 0 and exact("reverse") == 1


@pytest.mark.parametrize(
    "flaw", ["order", "time", "missing", "duplicate", "wrong_column"]
)
def test_faults_do_not_become_accuracy_observations(bound, flaw):
    _, inv, pcm, cols = bound
    x = measure(pcm)
    a, b = x["passes"]
    if flaw == "order":
        b.reverse()
    if flaw == "time":
        a[0]["wall_ns"] = 0
    if flaw == "missing":
        a.pop()
    if flaw == "duplicate":
        a[1] = a[0]
    if flaw == "wrong_column":
        cols = {k: [] for k in cols}
    with pytest.raises(Invalid):
        r._outputs(PIN, "rnnte", {}, {}, inv, pcm, cols, x)


def test_verified_rebuild_neither_decodes_nor_accepts_a_replaced_summary(
    tmp_path, bound
):
    with (
        patch.object(r, "_source", return_value={"synthetic": True}),
        patch.object(r.inputs, "load", return_value=bound),
        patch.object(r.vd, "_runtime", return_value={"local": True}),
        patch.object(r.vd, "_infer", return_value=measure(bound[2])) as open_model,
    ):
        pin = r.run(tmp_path, PIN, "rnnte")
        assert r.run(tmp_path, PIN, "rnnte", pin) == pin
        p = tmp_path / "ft56c-rnnte" / "reverse-short_160.json"
        p.write_bytes(b"{}")
        with pytest.raises(Invalid):
            r.run(tmp_path, PIN, "rnnte", pin)
        with pytest.raises(Invalid):
            r.run(tmp_path, PIN, "rnnte")
        with pytest.raises(Invalid):
            r.run(tmp_path, PIN, "rnnte", sha(b"old"))
        assert open_model.call_count == 1


def test_invalid_reader_does_not_open_a_directory(tmp_path):
    with patch.object(r.stage, "private") as private:
        with pytest.raises(Invalid):
            r.run(tmp_path, PIN, "../../../")
        private.assert_not_called()
