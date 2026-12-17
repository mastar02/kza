"""WLA1. Exercise publication and CPU reuse with synthetic signals and no ML runtime."""

from dataclasses import replace
from itertools import count
from stat import S_IMODE
import sys
from types import SimpleNamespace

import numpy as np
import pytest

import whisper_cache as wc
from experiment import Invalid
from hybrid_run import encode, sha


GIT = "3" * 40


def immutable(x):
    return np.frombuffer(x.tobytes(), dtype="<f4")


def hidden(marker):
    return (np.arange(6, dtype="<f2") + marker).reshape(1, 2, 3)


class Features:
    hop_length = 160

    def __call__(self, pcm):
        x = np.full((128, 17), pcm[0], dtype="<f4")
        x[:, -1] = -1  # VP1 must discard this column, then pad to 3000.
        return x


class Encoder:
    n_mels = 128

    def __init__(self):
        self.order = []

    def encode(self, x, *, to_cpu):
        assert to_cpu and x.shape == (1, 128, 3000) and x.dtype == np.float32
        marker = float(x[0, 0, 0])
        assert (x[:, :, :16] == marker).all() and not x[:, :, 16:].any()
        self.order.append(marker)
        return hidden(marker)


@pytest.fixture
def lab(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    root.chmod(0o700)
    signals = tuple(immutable(np.full(2560, i / 16, "<f4")) for i in range(1, 12))
    learn, test = signals[:7], signals[7:]
    texts = tuple(f"sintético {i}" for i in range(len(learn)))
    reject = tuple(i % 3 == 0 for i in range(len(learn)))
    meta = wc.data._train_meta(learn, texts, reject, [0] * 7, wc.data._keys(learn))
    test_meta = dict(pcm_sha256=sha(encode(wc.data._keys(test))))
    t = SimpleNamespace(
        root=root,
        out=root / "wla-enc1",
        train=(learn, texts, reject, meta),
        test=wc.data.q.Inputs(test, wc.data._keys(test), (), test_meta),
        model=SimpleNamespace(feature_extractor=Features(), model=Encoder()),
        waits=[],
        free=61 << 30,
        git=GIT,
    )
    for name, value in dict(
        LEARN=7,
        TEST=4,
        SHAPE=(2, 3),
        SIZE=12,
        TRAIN=sha(encode(meta)),
        EVAL=sha(encode(test_meta)),
    ).items():
        monkeypatch.setattr(wc, name, value)
    monkeypatch.setattr(wc.data, "training", lambda _: t.train)
    monkeypatch.setattr(wc.data, "evaluation", lambda _: t.test)
    monkeypatch.setattr(
        wc.data,
        "overlaps",
        lambda a, b: dict(pcm=len(set(wc.data._keys(a[0])) & set(b.keys))),
    )
    monkeypatch.setattr(
        wc.exp, "version", lambda args: "" if args[1] == "status" else t.git
    )
    monkeypatch.setattr(wc, "shutil", SimpleNamespace(disk_usage=lambda _: t))
    monkeypatch.setattr(
        wc,
        "time",
        SimpleNamespace(perf_counter_ns=count(step=17).__next__, sleep=t.waits.append),
    )
    monkeypatch.setattr(wc.fa, "_packages", lambda: dict(engine="double"))
    monkeypatch.setattr(wc.fa.si, "weights", lambda _: ("sealed",))
    monkeypatch.setattr(wc.fa, "_environment", lambda: None)
    samples = iter([[2200, 73, 5], [2100, 74, 9], [2000, 75, 6]])
    monkeypatch.setattr(wc.fa, "_sample", samples.__next__)
    load = dict(before=[4800, 45, 5], ready=[2300, 55, 30], load_ms=3.1)
    monkeypatch.setattr(wc.fa, "_model", lambda _: (t.model, load))
    monkeypatch.setitem(sys.modules, "torch", None)
    storage = SimpleNamespace(from_array=lambda x: x)
    monkeypatch.setitem(
        sys.modules, "ctranslate2", SimpleNamespace(StorageView=storage)
    )
    return t


def forbid(*args, **kwargs):
    pytest.fail("unexpected inference or GPU access")


def test_cli_round_trip_cpu_reuse_and_per_signal_recheck(lab, monkeypatch, capsys):
    root, out = lab.root, lab.out
    args = [str(root), str(out)]
    assert wc.main(args) == 0
    raw = (out / wc.HEADER).read_bytes()
    pin = sha(raw)
    assert capsys.readouterr() == (pin + "\n", "")
    assert S_IMODE(out.stat().st_mode) == 0o700
    assert all(S_IMODE(p.stat().st_mode) == 0o600 for p in out.iterdir())
    signals = lab.train[0] + lab.test.pcm
    assert lab.model.model.order == [float(x[0]) for x in signals]
    assert lab.waits == [0.65]

    for name in ("_environment", "_model", "_sample"):
        monkeypatch.setattr(wc.fa, name, forbid)
    monkeypatch.setitem(sys.modules, "ctranslate2", None)
    assert wc.main([*args, "--seal", pin]) == 0
    assert capsys.readouterr() == (pin + "\n", "")
    # The CPU consumer pins the original producer even at a later Git HEAD.
    with monkeypatch.context() as cpu:
        cpu.setattr(wc.fa.si, "weights", forbid)
        wc.from_cache(root, out, pin, GIT, full=True)
    lab.git = "4" * 40
    training, test, rec = wc.from_cache(root, out, pin, GIT)
    assert training is lab.train and test is lab.test and encode(rec) == raw
    assert rec["source"]["git"] == GIT
    assert rec["pcm"] == sha(encode([sha(x) for x in signals]))
    assert rec["latency_ns"] == [17] * 11
    assert rec["samples"] == [
        [0, [2200, 73, 5]],
        [10, [2100, 74, 9]],
        [11, [2000, 75, 6]],
    ]
    for i, x in enumerate(signals):
        expected = hidden(float(x[0]))[0]
        assert (out / f"f{i:04d}.bin").read_bytes() == expected.tobytes()
        np.testing.assert_array_equal(wc.fetch(out, rec["pins"], i), expected)

    (out / "f0010.bin").write_bytes((out / "f0009.bin").read_bytes())
    lab.git = GIT
    assert wc.main([*args, "--seal", pin]) == 1
    assert capsys.readouterr() == ("", "wla1_cache_failed\n")
    # Default CPU read authenticates only the header. The last row is checked on use.
    wc.from_cache(root, out, pin, GIT)
    with pytest.raises(Invalid, match="^ac7_seal$"):
        wc.fetch(out, rec["pins"], 10)
    with pytest.raises(Invalid, match="^ac7_seal$"):
        wc.from_cache(root, out, pin, GIT, full=True)


def test_identity_is_pinned_even_with_resealed_header(lab, capsys):
    root, out = lab.root, lab.out
    pin = wc.run(root, out)
    for seal, producer, reason in (
        ("f" * 64, GIT, "ac7_seal"),
        (pin, "4" * 40, "wla1_record"),
        (pin[:-1], GIT, "wla1_pin"),
        (pin, GIT + "0", "wla1_pin"),
        (True, GIT, "wla1_pin"),
        (pin, None, "wla1_pin"),
    ):
        with pytest.raises(Invalid, match=f"^{reason}$"):
            wc.from_cache(root, out, seal, producer)
    _, _, rec = wc.from_cache(root, out, pin, GIT)
    for key, wrong in (
        ("shape", [3, 2]),
        ("train", wc.EVAL),
        ("pcm", "a" * 64),
        ("production_authorized_by_report", True),
    ):
        raw = encode({**rec, key: wrong})
        (out / wc.HEADER).write_bytes(raw)
        with pytest.raises(Invalid, match="^wla1_record$"):
            wc.from_cache(root, out, sha(raw), GIT)
    assert wc.main([str(root), str(out), "--seal", pin]) == 1
    assert capsys.readouterr() == ("", "wla1_cache_failed\n")


@pytest.mark.parametrize(
    "bad", ["nested/wla-enc1", "wla-enc0", "wla-enc01", "wla-enc1000", "wla-enc2.bak"]
)
def test_only_numbered_direct_children(lab, bad):
    wc._destination(lab.root, lab.root / "wla-enc999")
    with pytest.raises(Invalid, match="^wla1_path$"):
        wc._destination(lab.root, lab.root / bad)


@pytest.mark.parametrize("fault", ["root", "exists", "dangling", "space"])
def test_destination_refused_before_inference(lab, monkeypatch, fault):
    if fault == "root":
        lab.root.chmod(0o750)
    elif fault == "exists":
        lab.out.mkdir()
    elif fault == "dangling":
        lab.out.symlink_to("missing")
    else:
        lab.free = (60 << 30) + 11 * wc.SIZE
    monkeypatch.setattr(wc.fa, "_model", forbid)
    why = "ac7_private" if fault == "root" else "wla1_capacity"
    with pytest.raises(Invalid, match=f"^{why}$"):
        wc.run(lab.root, lab.out)
    assert lab.out.is_symlink() == (fault == "dangling")
    assert lab.out.exists() == (fault == "exists")


@pytest.mark.parametrize(
    "fault", ["count", "label", "evaluation", "overlap", "duplicate"]
)
def test_input_boundaries_before_model_loading(lab, monkeypatch, fault):
    pcm, texts, reject, meta = lab.train
    if fault == "count":
        lab.test = replace(lab.test, pcm=lab.test.pcm[:-1])
    elif fault == "label":
        meta["reject_sha256"] = sha(encode([not r for r in reject]))
    elif fault == "evaluation":
        lab.test.meta["pcm_sha256"] = "1" * 64
    elif fault == "overlap":
        crossed = (*lab.test.pcm[:-1], pcm[0])
        lab.test = replace(lab.test, pcm=crossed, keys=wc.data._keys(crossed))
    else:
        lab.train = ((*pcm[:-1], pcm[0]), texts, reject, meta)
    monkeypatch.setattr(wc.fa, "_model", forbid)
    why = "wla1_keys" if fault == "duplicate" else "wla1_inputs"
    with pytest.raises(Invalid, match=f"^{why}$"):
        wc.run(lab.root, lab.out)
    assert not list(lab.root.iterdir())


@pytest.mark.parametrize(
    "fault", ["mels", "hop", "axes", "batch", "dtype", "nan", "short"]
)
def test_bad_geometry_or_partial_row_does_not_publish(lab, monkeypatch, fault):
    engine = lab.model.model
    why = "wla1_geometry"
    if fault == "mels":
        engine.n_mels = 80
    elif fault == "hop":
        lab.model.feature_extractor.hop_length = 320
    elif fault == "short":
        monkeypatch.setattr(wc, "SIZE", 13)
        why = "wla1_changed"
    else:
        original = engine.encode

        def encode_bad(*args, **kwargs):
            x = original(*args, **kwargs)
            if len(engine.order) == 1:
                return x
            return {
                "axes": x.transpose(0, 2, 1),
                "batch": x[0],
                "dtype": x.astype("<f4"),
                "nan": x * np.nan,
            }[fault]

        engine.encode = encode_bad
        why = "wla1_encoder"
    with pytest.raises(Invalid, match=f"^{why}$"):
        wc.run(lab.root, lab.out)
    if why == "wla1_encoder":
        assert len(engine.order) == 2
    assert not list(lab.root.iterdir())


def test_rows_detect_in_place_input_mutation(lab, monkeypatch):
    def mutate(model, x):
        x[0] *= -1
        return bytes(wc.SIZE)

    monkeypatch.setattr(wc, "matrix", mutate)
    with pytest.raises(Invalid, match="^wla1_changed$"):
        wc._rows(lab.root, (lab.train[0][0].copy(),), lab.model)
    assert not list(lab.root.iterdir())


@pytest.mark.parametrize("fault", ["source", "weights", "packages", "order"])
def test_drift_at_publication_removes_only_the_stage(lab, monkeypatch, fault):
    original = wc._rows

    def drift(*args):
        values = original(*args)
        if fault == "source":
            lab.git = "4" * 40
        elif fault == "weights":
            monkeypatch.setattr(wc.fa.si, "weights", lambda _: ("changed",))
        elif fault == "packages":
            monkeypatch.setattr(wc.fa, "_packages", lambda: dict(engine="other"))
        else:
            lab.train = (lab.train[0][::-1], *lab.train[1:])
        return values

    monkeypatch.setattr(wc, "_rows", drift)
    sentinel = lab.root / "untouched"
    sentinel.write_bytes(b"ok")
    with pytest.raises(Invalid, match="^wla1_drift$"):
        wc.run(lab.root, lab.out)
    assert list(lab.root.iterdir()) == [sentinel] and sentinel.read_bytes() == b"ok"


@pytest.mark.parametrize("fault", ["overlap", "label"])
def test_inventory_rechecks_original_unpadded_overlap_and_labels(
    tmp_path, monkeypatch, fault
):
    # Keep the real SC2 overlap checker, including 2160 training entries,
    # but represent the evaluation side by just one synthetic ordinal.
    data = wc.data
    root = tmp_path.resolve()
    root.chmod(0o700)
    n = data.vp.LOW
    raw = (np.arange(1, n + wc.LEARN + 1, dtype="<f4") / np.float32(32768)).tobytes()
    pcm = tuple(np.frombuffer(raw, "<f4", n, offset=4 * i) for i in range(wc.LEARN))
    pcm = (immutable(np.pad(pcm[0], (0, data.FRAME))), *pcm[1:])
    texts = ("prueba",) * wc.LEARN
    reject = tuple(i % 3 == 0 for i in range(wc.LEARN))
    pads = [data.FRAME - 1] + [0] * (wc.LEARN - 1)
    meta = data._train_meta(pcm, texts, reject, pads, data._keys(pcm))
    monkeypatch.setattr(data, "training", lambda _: (pcm, texts, reject, meta))
    monkeypatch.setattr(data, "_check_rows", data._ordinals)
    rows = (dict(whole=0, cur=[], h90=[]),)
    original = pcm[0][: -pads[0]]
    if fault == "label":
        reject = (not reject[0], *reject[1:])
        original = -original
    held = (immutable(original),)
    keys = data._keys(held)
    assert keys[0] not in data._keys(pcm)
    test_meta = dict(
        contract_sha256=data.CONTRACT,
        protocol_sha256=data.PROTOCOL,
        grid_sha256=data.GRID,
        rows_sha256=sha(encode(rows)),
        pcm_sha256=sha(encode(keys)),
    )
    test = data.q.Inputs(held, keys, rows, test_meta)
    monkeypatch.setattr(data, "evaluation", lambda _: test)
    why = "sc2_training_seal" if fault == "label" else "sc2_pcm_overlap"
    with pytest.raises(Invalid, match=f"^{why}$"):
        wc.inventory(root)


def test_cli_absent_dependency_keeps_failure_discrete(tmp_path, monkeypatch, capsys):
    root = tmp_path.resolve()
    root.chmod(0o700)
    out = root / "wla-enc1"

    def missing(package):
        raise wc.fa.metadata.PackageNotFoundError("synthetic-diagnostic")

    monkeypatch.setattr(
        wc.exp, "version", lambda args: "" if args[1] == "status" else GIT
    )
    monkeypatch.setattr(wc.fa.si, "weights", lambda _: ("sealed",))
    monkeypatch.setattr(wc.fa.metadata, "version", missing)
    monkeypatch.setattr(wc.fa, "_model", forbid)
    assert wc.main([str(root), str(out)]) == 1
    assert capsys.readouterr() == ("", "wla1_cache_failed\n")
    assert not list(root.iterdir())
