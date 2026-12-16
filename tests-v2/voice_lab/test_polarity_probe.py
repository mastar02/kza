"""Synthetic-only assertions for the VP1 encoder and paired archive."""

import json
from itertools import product
from types import SimpleNamespace

import pytest

import experiment as exp
import polarity_encoder as enc
import polarity_fit as fit
import polarity_inputs as data
import polarity_probe as vp

np = pytest.importorskip("numpy")


@pytest.mark.parametrize("frames", [10, 11, 12, 100, 242, 2999])
def test_encoder_window_preserves_effective_even_and_odd_frames(frames):
    mel = np.full((128, frames + 1), 3, np.float32)
    mel[:, -1] = 9
    x, useful = enc.prepare(mel, frames * 160 + 15)
    assert x.shape == (1, 128, 3000) and x.dtype == np.float32
    assert np.all(x[0, :, :frames] == 3)
    assert not np.any(x[0, :, frames:])
    assert useful == (frames + 1) // 2


@pytest.mark.parametrize("n", [9, 10, 11])
def test_ordered_coarse_pool_ignores_all_padding(n):
    src = np.full((1, 1500, 1280), 99, np.float16)
    src[0, :n] = np.arange(n).reshape(-1, 1)
    v = enc.summarize(src, n)
    assert v.shape == (5120,) and v.dtype == np.float32
    expected = {
        9: (1, 4, 7),
        10: (1.5, 5, 8),
        11: (1.5, 5.5, 9),
    }
    for i, mean in enumerate(expected[n]):
        assert np.all(v[i * 1280 : (i + 1) * 1280] == mean)
    np.testing.assert_allclose(v[-1280:], np.std(np.arange(n)), rtol=1e-6)


@pytest.mark.parametrize(
    "kind",
    ["wrong-width", "too-short", "bad-mel", "nan", "geometry", "overrun", "dtype"],
)
def test_bad_encoder_or_mel_geometry(kind):
    mel = np.zeros((128, 11), np.float32)
    buf = np.zeros((1, 1500, 1280), np.float16)
    if kind == "wrong-width":
        mel = mel[1:]
    if kind == "too-short":
        mel = mel[:, :-1]
    if kind == "bad-mel":
        mel[0, 0] = np.nan
    if kind == "nan":
        buf[0, 13, 1] = np.nan
    if kind == "geometry":
        buf = buf[:, :-1]
    if kind == "dtype":
        buf = buf.astype(np.int16)
    with pytest.raises(exp.Invalid):
        _, n = enc.prepare(mel, 1600)
        enc.summarize(buf, 1501 if kind == "overrun" else n)


def sample(value):
    pcm = np.full(3201, value, np.float32)
    return enc.signal_digest(pcm), pcm


@pytest.mark.parametrize(
    "bad",
    [
        lambda: np.array([0.0], dtype=np.float32),
        lambda: np.zeros(2000, np.float64),
        lambda: np.zeros((2000, 1), np.float32),
        lambda: np.full(2000, np.nan, np.float32),
        lambda: np.full(2000, 1.01, np.float32),
    ],
)
def test_reject_bad_signal(bad):
    with pytest.raises(exp.Invalid):
        enc.signal_digest(bad())


def test_unique_does_not_condition_on_the_label():
    seen = []

    def encode(pcm):
        seen.append(len(pcm))
        return np.full(enc.SIZE, pcm[0], np.float32)

    clips = [sample(0), sample(1), sample(0), sample(1), sample(0.5)]
    rows, indices, times, gpu = enc.unique(clips, encode, len(clips), lambda: 123)
    assert indices == [0, 1, 0, 1, 2] == data.order(clips)
    assert seen == [3201] * 3
    assert list(rows[:, 0]) == [0, 1, 0.5]
    assert gpu == [123] and enc.cost(times, gpu, 3)["n"] == 3


@pytest.mark.parametrize("bad", ["short", "extra", "changed", "edited", "nan"])
def test_drift_at_extraction_is_fatal(bad):
    def encode(pcm):
        if bad == "edited":
            pcm[-1] = 0
        return np.full(enc.SIZE, np.nan if bad == "nan" else 0, np.float32)

    clip = sample(0.25)
    if bad == "changed":
        clip[1][0] = 0
    count = {"short": 2, "extra": 0}.get(bad, 1)
    with pytest.raises(exp.Invalid):
        enc.unique([clip], encode, count, lambda: None)


def training():
    return [
        (y, voice, f"d{d:02}-f{f:02}")
        for y, voice, d, f, _ in product(
            fit.LABELS, range(3), range(12), range(10), range(2)
        )
    ]


@pytest.mark.parametrize("edit", ["voice", "missing", "label", "phrase", "extra"])
def test_grid_rejects_training_bias(edit):
    rows = training()
    if edit == "voice":
        rows[0] = ("off", True, "d00-f00")
    if edit == "phrase":
        rows[0] = ("off", 0, "d12-f00")
    if edit == "missing":
        rows.pop()
    if edit == "extra":
        rows.append(rows[0])
    if edit == "label":
        rows[0] = ("on", 0, "d00-f00")
    with pytest.raises(exp.Invalid):
        fit.design(*zip(*rows, strict=True))


def test_scale_is_learned_without_evaluation_or_zero_division():
    x = np.array([[1, 0], [1, 2]], dtype=np.float32)
    other = np.array([[4, -9999], [1, 5]], dtype=np.float32)
    a, b, mu, std = fit.scale(x, other)
    assert mu.tolist() == [1, 1]
    assert std.tolist() == [1e-6, 1]
    assert a.tolist() == [[0, -1], [0, 1]]
    assert b.tolist() == [[6, -6], [0, 4]]
    assert fit.matrix(["off", "on"], [[0.9, 0.1, 0], [0, 0.8999, 0.1001]]) == {
        "off": {"off": 1, "on": 0, "reject": 0},
        "on": {"off": 0, "on": 0, "reject": 1},
        "reject": dict.fromkeys(fit.LABELS, 0),
    }


def test_probe_excludes_test_rows_and_each_fold(monkeypatch):
    pytest.importorskip("threadpoolctl")
    splits = []

    def fake(train, labels, other):
        assert set(labels) == set(fit.LABELS)
        assert max(train[:, 0]) < fit.TRAIN
        assert not set(train[:, 0]) & set(other[:, 0])
        splits.append((len(train), len(other)))
        return np.tile([1.0, 0.0, 0.0], (len(other), 1)), {}

    monkeypatch.setattr(fit, "apply", fake)
    keys = list(range(fit.TRAIN + 2)) + [fit.TRAIN]
    features = np.arange(fit.TRAIN + 2).reshape((-1, 1))
    rows = [
        dict(id=str(i), clip=0, pcm_f32le_sha256=str(k))
        for i, k in enumerate(keys[-3:])
    ]
    refs = {"tune": (rows, {})}
    result, audit = fit.probe(features, keys, training(), refs)
    assert splits == [(1440, 720)] * 6 + [(2160, 2)]
    assert len(audit["folds"]) == 6
    assert result["tune"][0]["p"] == result["tune"][2]["p"]
    for i, replacement in [(0, 2), (fit.TRAIN, 10), (-1, -1)]:
        broken = keys.copy()
        broken[i] = replacement
        with pytest.raises(exp.Invalid):
            fit.probe(features, broken, training(), refs)


def test_actual_estimator_separates_three_toy_clusters():
    pytest.importorskip("sklearn")
    from importlib.metadata import version

    if version("scikit-learn") != data.PINS["scikit-learn"]:
        pytest.skip("VP1 requires pinned sklearn")
    x = np.repeat(np.eye(3), 12, axis=0)
    p, record = fit.apply(x, np.repeat(fit.LABELS, 12), np.eye(3))
    assert p.argmax(axis=1).tolist() == [0, 1, 2]
    assert len(record["sha256"]) == 64 and record["count"] == 36


def sealed(folder):
    folder.mkdir()
    clips = [sample(0), sample(1), sample(0)]
    matrix = folder / vp.MATRIX
    np.zeros((2, enc.SIZE), dtype="<f4").tofile(matrix)
    times = [[100, 2], [101, 3]]
    record = dict(
        **vp.HEADER,
        command="extract",
        state="complete",
        stage="done",
        protocol={
            "trial": 1,
            "inventory_sha256": vp.fingerprint([sha for sha, _ in clips]),
        },
        indices=[0, 1, 0],
        unique=2,
        shape=[2, enc.SIZE],
        features_sha256=exp.digest(matrix),
        timings_ns=times,
        gpu_mib=[123],
        cost=enc.cost(times, [123], 2),
    )
    return clips, record


@pytest.mark.parametrize(
    "mutation",
    [
        "valid",
        "sha",
        "substitution",
        "feature",
        "order",
        "partial",
        "cost",
        "pin",
        "file",
        "link",
        "scope",
        "protocol",
    ],
)
def test_anchored_feature_archive(tmp_path, mutation):
    dest = tmp_path / "features"
    clips, record = sealed(dest)
    original = record["protocol"].copy()
    if mutation == "substitution":
        clips[1] = sample(0.7)
    matrix = dest / vp.MATRIX
    if mutation == "feature":
        with matrix.open("r+b") as f:
            f.write(b"a")
    if mutation == "partial":
        matrix.write_bytes(matrix.read_bytes()[:-1])
    if mutation == "sha":
        clips.reverse()
        clips[2] = sample(0.1)
    if mutation == "pin":
        record["features_sha256"] = "0" * 64
    if mutation == "order":
        record["indices"] = [0, 1, 1]
    if mutation == "protocol":
        record["protocol"]["trial"] = True
    if mutation == "cost":
        record["cost"]["n"] = 3
    if mutation == "scope":
        record["actions_measured"] = True
    if mutation == "file":
        (dest / "excess").touch()
    if mutation == "link":
        (tmp_path / "another").hardlink_to(matrix)
    path = dest / "run.json"
    path.write_text(json.dumps(record))
    pin = exp.digest(path)

    def read():
        return vp.load_matrix(dest, pin, clips, original)

    if mutation == "valid":
        assert read()[0].shape == (2, enc.SIZE)
    else:
        with pytest.raises(exp.Invalid):
            read()


def test_never_place_trial_in_weights_source_git_or_another_trial(tmp_path):
    bank = tmp_path / "training"
    bank.mkdir()
    data.locations(tmp_path, bank, tmp_path / "A", tmp_path / "B")
    for path in (
        bank,
        tmp_path / "assets" / "B",
        tmp_path / "guard",
        exp.LAB,
        tmp_path / "blind",
        tmp_path / "A" / "B",
    ):
        with pytest.raises(exp.Invalid):
            data.locations(tmp_path, bank, tmp_path / "A", path)


def test_check_does_not_expect_a_report_or_create_output(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(vp, "preflight", lambda *a: ([], [], {}, {"n": 42}))
    args = [
        "check",
        str(tmp_path),
        str(tmp_path / "training"),
        "f" * 64,
        str(tmp_path / "feat"),
    ]
    assert vp.main(args) == 0
    assert capsys.readouterr().out.split() == ["ready", vp.fingerprint({"n": 42})]
    assert not list(tmp_path.iterdir())


def test_failure_leaves_only_bounded_error(monkeypatch, tmp_path):
    args = SimpleNamespace(command="extract", features=tmp_path / "trial")
    monkeypatch.setattr(vp, "preflight", lambda *a: ([], [], {}, {}))

    def fail(a, data, folder, progress):
        progress["stage"] = "features"
        (folder / vp.MATRIX).write_bytes(b"sensitive partial output")
        raise RuntimeError("sensitive text")

    monkeypatch.setattr(vp, "extract", fail)
    with pytest.raises(RuntimeError):
        vp.run(args, {})
    vp.sealed(args.features, {"run.json"})
    payload = (args.features / "run.json").read_text()
    assert "sensitive" not in payload and json.loads(payload)["state"] == "error"
