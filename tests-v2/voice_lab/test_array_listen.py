"""Synthetic integration doubles for the six CT2 passes after AR226."""

import copy
import json

import pytest

import array_listen as lab
from experiment import Invalid
from hybrid_run import encode, sha
import test_array_alternate_score as examples


@pytest.fixture
def batch(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    root.chmod(0o700)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    sample = examples._Fixture()
    sample.add(0, [examples._ON, examples._OFF, "", "hola"])
    sample.add(1, ["", examples._ON, examples._DESK, "hola"])
    cases, slots, pcm, tapes = sample.inputs()
    tape = sha(encode(list(pcm)))
    monkeypatch.setattr(lab, "TAPE", tape)
    info = dict(
        weights=dict(binaries={a: sha(a.encode()) for a in lab.reader.ARMS}), tape=tape
    )
    source = ((0, b"", {}, cases), {}, info)
    monkeypatch.setattr(lab, "_source", lambda path: source)
    monkeypatch.setattr(lab, "_inventory", lambda path: (*source, (cases, slots, pcm)))
    calls = []

    def acquire(path, p, order, arm):
        assert path == root and p is pcm
        calls.append((order, arm))
        return copy.deepcopy(tapes[arm, order]), dict(
            before=[5000, 40, 0],
            load_ns=202,
            process_maxrss_kib=2121,
            samples=[[2200, 40, 0], [2100, 43, 25]],
        )

    monkeypatch.setattr(lab.reader, "_acquire", acquire)
    return root, calls, source, pcm


def test_preflight_and_comparison_reopen_with_no_reader(batch, capsys):
    root, calls, source, pcm = batch
    assert lab.main([str(root)]) == 0
    p = capsys.readouterr().out.strip()
    assert lab.run(root, [], p) == p and calls == []
    pins = []
    for args in lab.reader.SCHEDULE:
        pin = lab.run(root, list(args))
        assert lab.run(root, list(args), pin) == pin
        pins.append(pin)
    result = lab.run(root, pins)
    assert lab.run(root, pins, result) == result
    assert calls == list(lab.reader.SCHEDULE)
    data = json.loads((root / (lab.PREFIX + "-results") / "summary.json").read_bytes())
    assert data["source"] == source[2] and data["results"]["unique_signals"] == len(pcm)
    assert data["results"]["veto"] and not data["authorization_measured"]
    assert data["results"]["mixtures"] == 696
    assert all(
        a["vetoes"]["wrong_request_formula"] for a in data["results"]["arms"].values()
    )
    with pytest.raises(Invalid, match="ar228_exists"):
        lab.run(root, [])
    with pytest.raises(Invalid, match="ar228_exists"):
        lab.run(root, pins)
    with pytest.raises(Invalid, match="ar228_exists"):
        lab.run(root, ["forward", "base"])
    with pytest.raises(Invalid):
        lab.run(root, pins, "0" * 64)
    assert lab.main([str(root), "--verify", p, "--verify", p]) == 1
    s = capsys.readouterr()
    assert not s.out and s.err == "ar228_invalid\n"


@pytest.mark.parametrize(
    ("k", "why"),
    [
        ("standin", "ar228_tape"),
        ("order", "ar228_tape"),
        ("origin", "ar228_tape"),
        ("clock", "wt102r_telemetry"),
        ("rows", "wt102_row"),
        ("extra", "ar228_tape"),
        ("header", "ar228_missing"),
        ("mix", "wt102u_duplicate"),
        ("layout", "ar228_changed"),
    ],
)
def test_resealed_cell_cannot_change_reader_or_parent(batch, k, why):
    root, calls, source, pcm = batch
    pins = [lab.run(root, list(args)) for args in lab.reader.SCHEDULE]
    path = lab._path(root, lab.reader.SCHEDULE[0]) / "summary.json"
    d = json.loads(path.read_bytes())
    if k == "standin":
        d["arm"] = "wla1"
    elif k == "order":
        d["order"] = "reverse"
    elif k == "origin":
        d["source"]["tape"] = "d" * 64
    elif k == "clock":
        d["telemetry"]["load_ns"] = True
    elif k == "rows":
        d["rows"].reverse()
    elif k == "extra":
        d["privacy"] = {}
    elif k == "header":
        del d["telemetry"]
    elif k == "layout":
        # Preserve valid, independently checked PCM but change traversal
        # between the fresh layout and the final integrity check.
        key = next(iter(pcm))
        pcm[key] = pcm.pop(key)
    elif k == "mix":
        pins[3] = pins[0]
    if k == "layout":
        with pytest.raises(Invalid, match=why):
            lab.run(root, [])
    else:
        raw = encode(d)
        path.write_bytes(raw)
        pins[0] = sha(raw)
        with pytest.raises(Invalid, match=why):
            lab.run(root, pins)
    assert len(calls) == 6 and not (root / (lab.PREFIX + "-results")).exists()


@pytest.mark.parametrize(
    "args",
    [["base", "forward"], ["forward", "other"], ["reverse"], ["base"] * 5, ["a"] * 7],
)
def test_bad_plan_fails_closed(batch, args):
    root, calls, *_ = batch
    with pytest.raises(Invalid, match="ar228_cell|ar228_args"):
        lab.run(root, args)
    assert not calls


def test_bank_identity_is_mandatory(batch, monkeypatch, inventory=lab._inventory):
    root, calls, source, pcm = batch
    monkeypatch.setattr(lab, "_source", lambda path: source)
    monkeypatch.setattr(lab.capture, "_inspect", lambda *args: (b"", [{}] * 1392, pcm))
    with pytest.raises(Invalid, match="ar228_bank"):
        inventory(root)


@pytest.mark.parametrize("field", ["parent", "existing", "cwd"])
def test_reject_different_producer_or_changed_files_before_loading(
    tmp_path, monkeypatch, field
):
    root = tmp_path.resolve()
    root.chmod(0o700)

    def git(argv):
        if argv[1] == "merge-base":
            return "0" * 40 if field == "parent" else lab.PRODUCER
        if argv[1] == "diff":
            assert "--diff-filter=a" in argv and "--no-renames" in argv
            return "changed.py" if field == "existing" else ""
        assert argv[1] == "rev-parse"
        return "/wrong"

    monkeypatch.setattr(lab.exp, "version", git)
    with pytest.raises(Invalid, match="ar228_parent"):
        lab._source(root)
