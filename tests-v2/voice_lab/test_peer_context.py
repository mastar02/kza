"""HF19 report controls with in-memory data. No external model or audio."""

import numpy as np
import pytest

import peer_context as pc
from experiment import Invalid


def _matrix(n=184):
    return np.zeros((n, 25), "<f4")


def _meta():
    return [dict(group=g) for g in pc.GROUPS[:3] * 48 + ("control",) * 40]


def _grid():
    return {arm: _matrix() for arm in pc.ARMS}


def test_three_consecutive_hits_inclusive_and_local():
    a = _matrix(5)
    a[:2, :3] = 0.5
    a[1, 1] = np.nextafter(np.float32(0.5), np.float32(0.0))
    a[2, -2:] = 1
    a[3, 0] = a[3, 2] = a[3, 4] = 1
    a[4, -3:] = 0.5
    assert pc._positive(a).tolist() == [True, False, False, False, True]


def test_peer_only_differs_from_live_missed_but_not_quiet():
    a, b = _matrix(6), _matrix(6)
    a[:3, :3] = 0.5
    b[0, :3] = 0.5
    b[1, :2] = 0.5
    b[3, -3:] = 1
    b[4, 1] = -0.0
    assert pc._cell(a, b) == dict(
        n=6,
        cold=3,
        live=2,
        gained_live=1,
        lost_live=2,
        quiet_live=3,
        peer_quiet=1,
        both=1,
        changed_bits=8,
        changed_windows=4,
        changed_crossings=7,
    )


@pytest.mark.parametrize(
    "bad",
    [
        np.empty((0, 25), "<f4"),
        _matrix()[:, :24],
        _matrix().astype("<f8"),
        _matrix().astype(">f4"),
        _matrix().astype("<u4"),
        _matrix().T,
    ],
)
def test_cell_rejects_layout(bad):
    with pytest.raises(Invalid, match="hf19_peaks"):
        pc._cell(bad, bad)


@pytest.mark.parametrize(
    "bits", [0x80000001, 0x3F800001, 0x7FC00000, 0xFF800000, 0x7F800000]
)
@pytest.mark.parametrize("side", [0, 1])
def test_cell_rejects_invalid_probability(bits, side):
    pair = [_matrix(), _matrix()]
    pair[side].view("<u4")[172, 24] = bits
    with pytest.raises(Invalid, match="hf19_peaks"):
        pc._cell(*pair)


@pytest.mark.parametrize("side", [0, 1])
@pytest.mark.parametrize(
    "mode", ["more", "missing", "reorder", "dtype", "moved", "zero", "partial"]
)
def test_score_needs_exact_witness(mode, side):
    pair = [_grid(), _grid()]
    for grid in pair:
        grid["edge25"][22, 1] = 1
    target = pair[side]
    if mode == "more":
        target["alias"] = _matrix()
    elif mode == "missing":
        target.pop("main24")
    elif mode == "reorder":
        target["cold"] = target.pop("cold")
    elif mode == "dtype":
        target["cold"] = target["cold"].astype("<u4")
    elif mode == "moved":
        target["edge25"], target["edge24"] = target["edge24"], target["edge25"]
    elif mode == "zero":
        target["edge25"][183, 24] = -0.0
    elif mode == "partial":
        target["phase"] = _matrix(183)
    with pytest.raises(Invalid, match="hf19_(arms|native)"):
        pc._score(_meta(), *pair)


def test_exact_separate_groups():
    grids = _grid()
    grids["cold"][[0, 1, 144], :3] = 0.5
    grids["main25"][[1, 3, 183], -3:] = 0.5
    report = pc._score(_meta(), grids, grids)
    assert list(report) == list(pc.ARMS)
    assert report["cold"]["peaks_f32le_sha256"] == pc.sha(grids["cold"].tobytes())
    g = report["main25"]["groups"]
    assert [g[k]["n"] for k in pc.GROUPS] == [48, 48, 48, 40]
    assert [g[k]["peer_quiet"] for k in pc.GROUPS] == [1, 0, 0, 1]
    assert [g[k]["both"] for k in pc.GROUPS] == [0, 1, 0, 0]
    assert [g[k]["gained_live"] for k in pc.GROUPS] == [1, 0, 0, 1]
    meta = _meta()
    meta[0], meta[1] = meta[1], meta[0]
    with pytest.raises(Invalid, match="hf19_groups"):
        pc._score(meta, grids, grids)


def test_cli_repeats_exact_digest_and_rejects_tamper(monkeypatch, capsys):
    expected = dict(exact_bits=True, plan=["cold", "phase"])
    raw = pc.encode(expected)
    args = ["lab", "lab/hf19-sample.jsonl", "d" * 64]
    monkeypatch.setattr(pc, "run", lambda *a: expected)
    assert pc.main(args) == 0
    assert capsys.readouterr().out.encode() == raw
    assert pc.main([*args, "--verify", pc.sha(raw)]) == 0
    assert capsys.readouterr().out == pc.sha(raw) + "\n"
    assert pc.main([*args, "--verify", pc.sha(raw[:-1])]) == 2
    err = capsys.readouterr()
    assert err.out == "" and err.err == "HF19 rejected hf19_previous\n"


@pytest.mark.parametrize(
    "args", [[], ["/tmp/fake"] * 4, ["a", "b", "c", "--other", "a" * 64]]
)
def test_bad_arguments_rejected_before_input(args, monkeypatch, capsys):
    monkeypatch.setattr(pc, "run", lambda *a: pytest.fail("called run"))
    assert pc.main(args) == 2
    assert capsys.readouterr().err == "HF19 rejected hf19_args\n"


def test_opaque_cli_error(monkeypatch, capsys):
    def fail(*a):
        raise OSError("sensitive message")

    monkeypatch.setattr(pc, "run", fail)
    assert pc.main(["a", "b", "c"]) == 2
    err = capsys.readouterr()
    assert err.out == "" and err.err == "HF19 rejected invalid\n"


def test_input_boundary_precedes_model_access(tmp_path, monkeypatch):
    monkeypatch.setattr(pc.phase, "_inputs", lambda root: pytest.fail("model opened"))
    root = tmp_path.resolve()
    root.chmod(0o700)
    path = root / "hf19-x.jsonl"
    path.write_bytes(b"{}\n")
    path.chmod(0o600)
    with pytest.raises(Invalid, match="hf19_ledger"):
        pc._inputs(root, path, "0" * 64)
    for alt in (root / "other", root / "dir" / path.name):
        with pytest.raises(Invalid, match="hf19_input"):
            pc._inputs(root, alt, "f" * 64)
    path.chmod(0o644)
    with pytest.raises(Invalid, match="ac7_private"):
        pc._inputs(root, path, "f" * 64)


def test_forbid_gpu(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    monkeypatch.setattr(pc, "_inputs", lambda *a: pytest.fail("read input"))
    with pytest.raises(Invalid, match="hf19_device"):
        pc.run(None, None, None)
