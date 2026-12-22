"""HF402 receipt, direction, process and filesystem boundaries on synthetic doubles."""

from copy import deepcopy
from pathlib import Path
import os

import pytest

import continuity_run as r
from experiment import Invalid
from test_continuity_twins import _voices, _workers


def test_plan_binds_the_experiment(monkeypatch):
    monkeypatch.setattr(r.q, "source", lambda: {"runners": {}})
    footprint = r.source()["runners"]
    assert all("tests-v2/voice_lab/" + f in footprint for f in r.CODE)
    assert footprint["tests-v2/voice_lab/CONTINUITY_TWINS.md"] == r.PLAN
    assert any(k.endswith("watchdog/twins.rs") for k in footprint)
    monkeypatch.setattr(r, "PLAN", "c" * 64)
    with pytest.raises(Invalid, match="plan"):
        r.source()


def test_complete_delivery_and_reverse_replay(monkeypatch, tmp_path):
    root = tmp_path.resolve()
    root.chmod(0o700)
    folder = root / "hf402-fake"
    folder.mkdir(mode=0o700)
    cases = r.twins.validate(list(_voices()))
    _, workers = _workers(monkeypatch)
    check = []
    monkeypatch.setattr(r, "_inputs", lambda _: (cases, {"test": 1}, (None,)))
    monkeypatch.setattr(r, "_unchanged", lambda *_: check.append(True))
    monkeypatch.setattr(r.q.t.q.qf, "load_models", lambda root: (None, *workers[1:]))
    monkeypatch.setattr(r.q.t.q.qf.contrast, "session", lambda _: workers[0])
    pins = []
    for order in r.ORDERS:
        seal = r.run(root, "fake", order, [])
        pins.append(seal)
        output = folder / (order + ".json")
        data = r.store.locked(output, seal)
        doc = r.store.record(data, "test")
        assert doc["synthetic_only"] and not any(
            doc[k]
            for k in (
                "physical_actions_measured",
                "independent_validation",
                "production_authorized_by_report",
            )
        )
        assert len(doc["rows"]) == 104 and doc["reports"]["pairs"] == 52
        assert doc["reports"]["veto"] == []
        with pytest.raises(Invalid, match="occupied"):
            r.run(root, "fake", order, [])
        assert r.run(root, "fake", order, [seal]) == seal
    assert len(check) == 6 and pins[0] != pins[1]
    assert r.run(root, "fake", None, pins) == doc["normalized_sha256"]
    with pytest.raises(Invalid, match="seal"):
        r.run(root, "fake", None, pins[::-1])
    # Even when an alternate pin matches the bytes of the file, rebuild
    # counters. A changed probability with *recomputed* counters must also
    # fail agreement across actual traversals.
    stale = deepcopy(doc)
    stale["reports"]["n"] = 103
    output.write_bytes(r.encode(stale))
    with pytest.raises(Invalid, match="verify"):
        r.run(root, "fake", "reverse", [r.sha(output.read_bytes())])
    revised = doc["rows"]
    item = revised[0]["keep"][0]
    item["vad"] = "0000003f" + item["vad"][8:]
    other = r.document(cases, {"test": 1}, "reverse", saved=revised)
    output.write_bytes(r.encode(other))
    alt = r.sha(output.read_bytes())
    assert r.run(root, "fake", "reverse", [alt]) == alt
    with pytest.raises(Invalid, match="repeat"):
        r.run(root, "fake", None, [pins[0], alt])


@pytest.mark.parametrize(
    "series,order,pins",
    [
        ("../other", "forward", []),
        ("name.", "reverse", []),
        ("a", None, []),
        ("a", "neither", []),
        ("a", "reverse", ["Q" * 64]),
        ("a", "forward", ["1" * 64] * 2),
    ],
)
def test_reject_invalid_combinations_before_io(tmp_path, series, order, pins):
    with pytest.raises(Invalid, match="args"):
        r.run(tmp_path, series, order, pins)


def test_private_paths_checked_before_models(tmp_path):
    root = tmp_path.resolve()
    root.chmod(0o700)
    folder = root / "hf402-private"
    folder.mkdir(mode=0o700)
    folder.chmod(0o755)
    with pytest.raises(Invalid, match="private"):
        r.run(root, "private", "forward", [])


def test_cannot_swap_parent_while_loading(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    root.chmod(0o700)
    folder = root / "hf402-sample"
    folder.mkdir(mode=0o700)

    def swap(*_):
        folder.rename(root / "other")
        folder.mkdir(mode=0o700)
        return None, {}, None

    monkeypatch.setattr(r, "_inputs", swap)
    with pytest.raises(Invalid, match="directory"):
        r.run(root, "sample", "forward", [])


def test_cli_environment_and_errors(monkeypatch, capsys):
    args = ["/no-models", "--series", "demo", "--order", "forward"]

    def check(root, series, order, pins):
        assert isinstance(root, Path)
        assert (series, order, pins) == ("demo", "forward", [])
        return "f" * 64

    monkeypatch.setattr(r, "run", check)
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        monkeypatch.setenv(k, "1")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    old = os.umask(0o077)
    os.umask(old)
    assert r.main(args) == 0
    assert capsys.readouterr().out == "f" * 64 + "\n"
    for k in (
        "CUDA_VISIBLE_DEVICES",
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
    ):
        with monkeypatch.context() as m:
            m.setenv(k, "2")
            assert r.main(args) == 2
            out = capsys.readouterr()
            assert out.err == "HF402 run failed\n" and out.out == ""
    assert os.umask(old) == old
