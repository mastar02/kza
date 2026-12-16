import json
from types import SimpleNamespace

import pytest

import encoded_off as we
from experiment import Invalid


def test_crop_uses_only_original_samples_and_temporal_thirds():
    np = pytest.importorskip("numpy")
    states = np.full((1, 1500, 1280), -4000, dtype=np.float16)
    states[0, :8] = np.arange(8)[:, None]
    score = we.pool(states, 8 * 320)
    assert score.shape == (6400,) and score.dtype == np.float32
    np.testing.assert_array_equal(
        score.reshape(5, -1)[:, 0],
        np.array([3.5, np.std(np.arange(8)), 0.5, 3.0, 6.0], dtype=np.float32),
    )
    states[0, 8:] = 900.0
    np.testing.assert_array_equal(score, we.pool(states, 8 * 320))
    states[0, 1, 50] = np.nan
    with pytest.raises(Invalid):
        we.pool(states, 8 * 320)


@pytest.mark.parametrize("n", [0, 1, 960.0, 961, 640, True, 192320, -960])
def test_only_whole_utterances(n):
    np = pytest.importorskip("numpy")
    with pytest.raises(Invalid):
        we.pool(np.zeros((1, 1500, 1280), dtype=np.float16), n)


@pytest.mark.parametrize(
    "shape,dtype",
    [
        ((2, 1500, 1280), "float16"),
        ((1, 10, 1280), "float16"),
        ((1, 1500, 1280), "float32"),
        ((1, 1500, 512), "float16"),
    ],
)
def test_no_different_encoder(shape, dtype):
    np = pytest.importorskip("numpy")
    with pytest.raises(Invalid):
        we.pool(np.zeros(shape, dtype=dtype), 3200)


def test_stable_semantics_separate_from_performance():
    data = dict(
        source={},
        schema="we1",
        packages={},
        weights="w",
        manifest="m",
        turbo="t",
        proof={"samples": 10},
        scores=[0.1],
        synthetic_only=True,
        production_authorized_by_report=False,
    )
    left = dict(data, reverse=False, timing=10)
    right = dict(data, reverse=True, timing=2)
    we.compare(left, right)
    for k in data:
        with pytest.raises(Invalid):
            we.compare(left, {**right, k: None})
    with pytest.raises(Invalid):
        we.compare(left, left)


def test_reads_match_original_grid(monkeypatch, tmp_path):
    target = SimpleNamespace(key="k")
    monkeypatch.setattr(we.bank, "grid", lambda: [target])
    monkeypatch.setattr(we.fa, "inputs", lambda _: {"k": "same"})
    meta = dict(
        synthetic_only=True,
        production_authorized_by_report=False,
        status="complete",
        rows_sha256=we.READS,
        manifest_sha256=we.fa.MANIFEST,
        model={we.fa.MODEL: {"files": 5, "sha256": we.fa.WEIGHTS}},
    )
    row = dict(id="k", wave="same", turbo={"starts_off": True})

    def receipt():
        raw = json.dumps(meta, indent=2).encode()
        (tmp_path / "run.json").write_bytes(raw)
        monkeypatch.setattr(we, "RECEIPT", we.sha(raw))

    receipt()
    monkeypatch.setattr(we, "checked", lambda _, pin: [row] if pin == we.READS else [])
    assert we.inputs(tmp_path, tmp_path)[1] == [dict(id="k", wave="same", turbo=True)]
    for k, v in [("id", "bad"), ("wave", "other"), ("turbo", {"starts_off": 1})]:
        saved = row[k]
        row[k] = v
        with pytest.raises(Invalid):
            we.inputs(tmp_path, tmp_path)
        row[k] = saved
    meta["production_authorized_by_report"] = True
    with pytest.raises(Invalid):
        (tmp_path / "run.json").write_bytes(b"{}")
        we.inputs(tmp_path, tmp_path)
    receipt()
    with pytest.raises(Invalid):
        we.inputs(tmp_path, tmp_path)


def test_every_occurrence_encoded_in_both_orders(monkeypatch, tmp_path):
    np = pytest.importorskip("numpy")
    rows = [{"id": str(i)} for i in range(4)]
    monkeypatch.setattr(
        we.bank, "grid", lambda: [SimpleNamespace(key=r["id"]) for r in rows]
    )
    monkeypatch.setattr(
        we.bank, "read", lambda _, c, __: bytes([int(c.key) // 2]) * 1920
    )
    monkeypatch.setattr(we.recognize, "gpu_mib", lambda: None)
    values = []

    def encode(pcm):
        values.append(pcm[0])
        return np.full(6400, pcm[0], np.float32)

    x, p, t = we.evaluate(tmp_path, {}, rows, encode, False)
    y, q, _ = we.evaluate(tmp_path, {}, rows, encode, True)
    np.testing.assert_array_equal(x, y)
    assert p == q and p["samples"] == 3840
    assert t["gpu_samples"] == 0 and t["peak_process_gpu_mib"] is None
    assert t["audio_seconds"] == 0.24 and t["real_time_factor"] > 0
    assert values == [0, 0, 1, 1, 1, 1, 0, 0]
    with pytest.raises(Invalid):
        we.evaluate(tmp_path, {}, list(reversed(rows)), encode, False)
    with pytest.raises(Invalid):
        we.evaluate(tmp_path, {}, rows, lambda _: np.zeros(1, np.float32), False)


def test_exceptions_do_not_open_a_report(monkeypatch, tmp_path, capsys):
    def fail(*_):
        raise ValueError("private diagnostic")

    monkeypatch.setattr(we, "run", fail)
    args = [
        v
        for k in ("root", "bank", "prior", "output")
        for v in ("--" + k, str(tmp_path))
    ]
    assert we.main(args) == 1
    err = capsys.readouterr()
    assert not err.out and err.err == "we1_failed\n"
    assert not list(tmp_path.iterdir())
