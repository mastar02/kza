"""WLA2-T. Private synthetic transactions with no decoder or feature files."""

from copy import deepcopy
import json
from types import SimpleNamespace as NS
import stat
import sys

import pytest

from experiment import Invalid, require
from hybrid_run import encode, sha
import polarity_corpus_text as vp
import whisper_contrast_text as supplement
import whisper_contrast_training as lab


@pytest.fixture(scope="module")
def reference():
    rows = [
        e
        for source in (vp, supplement)
        for e in sorted(source.grid()[0], key=lambda e: e.key)
    ]
    texts = tuple(e.line.text for e in rows)
    mask = tuple(e.line.label == "reject" for e in rows)
    assert sha(encode((texts, mask))) == lab.opt.TRAINING
    return texts, mask, list(lab.model.permutation(4320))


@pytest.fixture
def trial(tmp_path, monkeypatch, reference):
    root = tmp_path.resolve()
    root.chmod(0o700)
    folder = root / "wla2-enc1"
    folder.mkdir(mode=0o700)
    t = NS(
        root=root,
        folder=folder,
        out=root / "wla2-fit1",
        pin="1" * 64,
        producer="2" * 40,
        code="3" * 40,
        cache_digest="4" * 64,
        validation=[],
        engines=0,
        weights=0,
        fits=0,
        fetches=[],
        raw=bytes(16),
    )
    t.args = (root, folder, t.pin, t.producer, t.out)
    t.cli = list(map(str, t.args))
    texts, mask, orders = reference
    monkeypatch.setattr(lab.opt, "COUNT", 4)
    monkeypatch.setattr(lab.exp, "source", lambda: dict(git=t.code))
    digest = lab.exp.digest

    def source(path):
        if path.name == "whisper_contrast_cache.py":
            return t.cache_digest
        return digest(path)

    monkeypatch.setattr(lab.exp, "digest", source)

    def weights(path):
        assert path == root
        t.weights += 1

    def lookup(i):
        t.fetches.append(i)
        assert type(i) is int and 0 <= i < 4320
        return i + 5

    def training(base, location, pin, producer, *, full=False):
        assert base == root and location == folder
        require((pin, producer) == (t.pin, t.producer), "synthetic_pin")
        t.validation.append(full)
        return texts, mask, lookup

    def runtime():
        t.engines += 1
        return t

    def fit(torch, base, fetch, targets, reject, *, progress):
        assert torch is t and base == root and targets == texts and reject == mask
        t.fits += 1
        epochs = []
        for n, order in enumerate(orders, 1):
            for batch in order:
                for i in batch:
                    assert fetch(i) == i + 5
            epochs.append(
                dict(
                    epoch=n,
                    order=sha(encode(order)),
                    losses=[1.0] * 360,
                    norms=[0.5] * 360,
                    elapsed_ns=100 + t.fits,
                    end=sha(t.raw),
                )
            )
        progress(3, 360, 1.0)
        return t.raw, dict(origin="a" * 64, targets="f" * 64, epochs=epochs)

    t.cache = NS(training=training)
    monkeypatch.setitem(sys.modules, "whisper_contrast_cache", t.cache)
    monkeypatch.setattr(lab.model, "weights", weights)
    monkeypatch.setattr(lab.model, "runtime", runtime)
    monkeypatch.setattr(lab.opt, "fit", fit)
    return t


def test_fits_with_complete_pre_and_post_checks_without_engine_at_verify(
    trial, reference, capsys, monkeypatch
):
    t = trial
    assert lab.main(t.cli) == 0
    captured = capsys.readouterr()
    seal = captured.out.strip()
    assert seal == sha((t.out / lab.INDEX).read_bytes())
    assert captured.err.splitlines() == ["wla2_fit 1 3 360 1.0", "wla2_fit 2 3 360 1.0"]
    assert t.validation == [True, True] and t.engines == 1 and t.fits == t.weights == 2
    assert t.fetches == 2 * [
        i for order in reference[2] for batch in order for i in batch
    ]
    assert stat.S_IMODE(t.out.stat().st_mode) == 0o700
    assert {p.name for p in t.out.iterdir()} == {"fit.json", "adapter.f32"}
    assert all(stat.S_IMODE(p.stat().st_mode) == 0o600 for p in t.out.iterdir())
    monkeypatch.setattr(lab.model, "runtime", lambda: pytest.fail("started engine"))
    assert lab.main(t.cli + ["--verify", seal]) == 0
    assert t.validation == [True] * 3 and len(t.fetches) == 25920
    assert capsys.readouterr().out.strip() == seal
    # Evaluation need only know the original commits and external seals.
    original = t.code
    t.code = "7" * 40
    monkeypatch.setitem(sys.modules, "whisper_contrast_cache", None)
    context = lab._identity(*t.args[:-1], original)
    log, raw = lab.read(t.root, t.out, seal, context)
    assert raw == t.raw and log["sha256"] == sha(raw)
    assert log["passes"][0]["origin"] == "a" * 64
    assert log["context"]["origin"] == original
    deps = log["context"]["dependencies"]
    assert deps["whisper_contrast_cache.py"] == t.cache_digest
    assert deps["WHISPER_CONTRAST_FIT.md"] == lab.PLAN
    assert all(name in deps for name in lab.base.SOURCES)
    assert "Nexa" not in str(log) and str(t.root) not in str(log)


@pytest.mark.parametrize(
    "fault", ["existing", "foreign", "unsafe", "pin", "commit", "assets", "plan"]
)
def test_fail_before_optimizer(trial, monkeypatch, fault):
    t = trial
    args = list(t.args)
    if fault == "existing":
        t.out.mkdir(mode=0o700)
    elif fault == "foreign":
        args[1] = t.root / "wla-enc1"
    elif fault == "unsafe":
        args[4] = t.root / "wla-fit1"
    elif fault == "pin":
        args[2] = "9" * 64
    elif fault == "commit":
        args[3] = "9" * 40
    elif fault == "assets":
        t.folder.chmod(0o755)
    elif fault == "plan":
        monkeypatch.setattr(lab, "PLAN", "0" * 64)
    with pytest.raises(Invalid):
        lab.run(*args)
    assert not t.engines and not t.fits and not t.fetches
    assert not args[4].exists() or not list(args[4].iterdir())


@pytest.mark.parametrize("at", [1, 2])
@pytest.mark.parametrize("fault", ["mask", "label", "cache", "extra"])
def test_early_and_late_training_inventory_changes_block_publication(trial, at, fault):
    t = trial
    training = t.cache.training

    def change(*args, **kwargs):
        data = training(*args, **kwargs)
        if len(t.validation) != at:
            return data
        texts, mask, fetch = data
        if fault == "cache":
            raise Invalid("synthetic_cache")
        if fault == "extra":
            return (*data, object())
        if fault == "mask":
            return texts, mask[::-1], fetch
        return texts[::-1], mask, fetch

    t.cache.training = change
    with pytest.raises(Invalid, match="synthetic_cache|wla2_fit_inputs"):
        lab.run(*t.args)
    assert t.validation == [True] * at and t.fits == 2 * (at - 1)
    assert not t.out.exists()


@pytest.mark.parametrize("i", [-1, True, 4320, "out_of_order", None])
def test_access_schedule_rejects_holes_and_foreign_indices_even_with_receipt(
    trial, monkeypatch, reference, i
):
    t = trial

    def skip(torch, base, fetch, *args, **kw):
        if i is not None:
            fetch(reference[2][0][0][1] if i == "out_of_order" else i)
        return t.raw, {}

    monkeypatch.setattr(lab.opt, "fit", skip)
    with pytest.raises(
        Invalid, match="wla2_fit_short" if i is None else "wla2_fit_order"
    ):
        lab.run(*t.args)
    assert not t.fetches and not t.out.exists()


@pytest.mark.parametrize(
    "fault,cause",
    [
        ("bytes", "drift"),
        ("loss", "repeat"),
        ("targets", "repeat"),
        ("source", "sources"),
        ("git", "sources"),
    ],
)
def test_two_fits_are_independent(trial, monkeypatch, fault, cause):
    t = trial
    fit = lab.opt.fit

    def alter(*a, **kw):
        raw, history = fit(*a, **kw)
        if t.fits == 2:
            if fault == "loss":
                history["epochs"][1]["losses"][67] = 2.0
            elif fault == "targets":
                history["targets"] = "1" * 64
            elif fault == "bytes":
                raw = b"x" * len(raw)
            elif fault == "source":
                t.cache_digest = "7" * 64
            elif fault == "git":
                t.code = "8" * 40
        return raw, history

    monkeypatch.setattr(lab.opt, "fit", alter)
    with pytest.raises(
        Invalid, match="wla2_fit_" + cause if cause != "repeat" else "wla2_repeat"
    ):
        lab.run(*t.args)
    assert t.fits == 2 and not t.out.exists()


@pytest.mark.parametrize("fault", ["partial", "interrupted", "extra"])
def test_incomplete_staging_never_installed(trial, monkeypatch, fault):
    t = trial
    publish = lab.stage.publish

    def corrupt(path, body):
        if path.name == lab.INDEX:
            if fault == "interrupted":
                raise OSError("synthetic")
            if fault == "partial":
                body = body[:-1]
            if fault == "extra":
                (path.parent / "extra").touch()
        publish(path, body)

    monkeypatch.setattr(lab.stage, "publish", corrupt)
    with pytest.raises((Invalid, OSError)):
        lab.run(*t.args)
    assert not t.out.exists() and not list(t.root.glob(".ac7-*"))


@pytest.mark.parametrize(
    "fault",
    [
        "seal",
        "commit",
        "extra",
        "rate",
        "clock",
        "unknown",
        "order",
        "hash",
        "file",
        "encoding",
    ],
)
def test_reader_rejects_wrong_context_and_resealed_tape(trial, fault):
    t = trial
    seal = lab.run(*t.args)
    ctx = lab._identity(*t.args[:-1], t.code)
    report, _ = lab.read(t.root, t.out, seal, ctx)
    if fault == "seal":
        seal = "0" * 64
    elif fault == "commit":
        ctx = deepcopy(ctx)
        ctx["origin"] = "6" * 40
    elif fault == "extra":
        (t.out / "aside").touch()
    elif fault == "file":
        (t.out / lab.TENSOR).write_bytes(b"x" * 16)
    else:
        if fault == "rate":
            report["context"]["config"]["lr"] *= 2
        elif fault == "clock":
            report["cpu_ns"] = True
        elif fault == "unknown":
            report["notes"] = []
        elif fault == "order":
            for history in report["passes"]:
                history["epochs"][1]["order"] = "f" * 64
        elif fault == "hash":
            report["sha256"] = None
        body = json.dumps(report).encode() if fault == "encoding" else encode(report)
        (t.out / lab.INDEX).write_bytes(body)
        seal = sha(body)
    with pytest.raises(Invalid):
        lab.read(t.root, t.out, seal, ctx)


def test_cli_never_echoes_failure_detail_or_unknown_argument(
    trial, monkeypatch, capsys
):
    def abort(*args, **kw):
        raise RuntimeError("synthetic_detail")

    monkeypatch.setattr(lab.opt, "fit", abort)
    assert lab.main(trial.cli) == 1
    assert capsys.readouterr() == ("", "wla2_fit_failed\n")
    with pytest.raises(SystemExit):
        lab.main(trial.cli + ["--synthetic_detail"])
    assert "synthetic_detail" not in capsys.readouterr().err
    assert not trial.out.exists()


def test_refuse_change_during_full_verify(trial):
    t = trial
    seal = lab.run(*t.args)
    training = t.cache.training

    def alter(*args, **kw):
        data = training(*args, **kw)
        (t.out / lab.TENSOR).write_bytes(b"changed")
        return data

    t.cache.training = alter
    with pytest.raises(Invalid, match="wla2_fit_record"):
        lab.run(*t.args, verify=seal)
    assert t.engines == 1 and t.fits == 2


def test_source_context_and_first_metrics_cannot_be_rewritten_in_place(
    trial, monkeypatch
):
    t = trial
    fit = lab.opt.fit
    previous = []

    def alter(*a, **kw):
        raw, record = fit(*a, **kw)
        if previous:
            previous[0]["targets"] = record["targets"] = "1" * 64
        previous.append(record)
        return raw, record

    monkeypatch.setattr(lab.opt, "fit", alter)
    with pytest.raises(Invalid, match="wla2_repeat"):
        lab.run(*t.args)
    assert not t.out.exists()
    snapshot = lab._identity(*t.args[:-1], t.code)
    monkeypatch.setitem(lab.model.CONFIG, "lr", 3.0)
    with pytest.raises(Invalid, match="wla2_fit_sources"):
        lab._revalidate(*t.args[:-1], snapshot)
