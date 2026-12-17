"""WN12-F. Real binding, private package and recheck with synthetic matrix tokens."""

from types import SimpleNamespace as NS

import pytest

from experiment import Invalid
from hybrid_run import encode, sha
import wake_events_fit as fit

GIT, SEAL = "a" * 40, "b" * 64


def test_source_identity(monkeypatch):
    runner = fit.source()
    assert fit.model.SIZE == 371252
    assert runner["network"] == fit.NETWORK
    assert runner["wn8"] == fit.wn8.source()
    assert fit.model.TOKENS == fit.labels.TOKENS
    monkeypatch.setattr(fit.model, "TOKENS", tuple(reversed(fit.model.TOKENS)))
    with pytest.raises(Invalid, match="wn12f_plan"):
        fit.source()


@pytest.fixture(scope="module")
def targets():
    first, extra = fit.labels._sources()
    meta = [
        ("wn2", e.line.role, e.line.label)
        for e in first
        if e.line.group in fit.labels.wn2.HOLD
    ]
    meta.extend(
        ("wn5x", e.role, e.label) for e in extra if e.group in fit.labels.complete.HOLD
    )
    return *fit.labels.build(), meta


@pytest.fixture
def sample(tmp_path, monkeypatch, targets):
    root = tmp_path.resolve()
    root.chmod(0o700)
    train, held, meta = targets
    originals = {(1, 4, 8): "on", (1, 5, 8): "off"}
    split = fit.base.data.Split(
        train=[(None, originals.get(y, "reject")) for y in train],
        held=[(None, originals.get(y, "reject")) for y in held],
        diagnostics=[(*row, "initial") for row in meta],
        inventory={"n": 7884},
        exposures={"original"},
        windows={"clip"},
    )
    slots = [
        (part, i, "unused", None)
        for part in ("train", "held")
        for i in range(len(getattr(split, part)))
    ]
    agenda = {"purpose": "fit", "count": 7884}
    bank = NS(
        before=None,
        cases=None,
        journey_rows=None,
        split=split,
        slots=slots,
        inventory=lambda: agenda,
    )
    e = NS(
        root=root,
        bank=bank,
        calls=[],
        fits=[],
        checked=[],
        seals=[SEAL, SEAL],
        history=[[0.5, 0.75] for _ in range(18)],
        raw=bytes(fit.SIZE),
        paths=[],
        receipts=[],
    )
    for i in (1, 2):
        folder = fit.cache._folder(root, "fit", i)
        folder.mkdir(mode=0o700)
        path = folder / fit.cache.REPORT
        body = encode({"i": i})
        path.write_bytes(body)
        path.chmod(0o600)
        e.paths.append(path)
        e.receipts.append(sha(body))

    def inspect(folder, pin, identity, positions, keep):
        i = identity[-1]
        assert folder == e.paths[i - 1].parent and pin == e.receipts[i - 1]
        assert identity[0] == fit.CACHED_BY and positions is slots
        e.calls.append((i, keep))
        values = [(i, p, j) for p, j, _, _ in positions] if keep else None
        return e.seals[i - 1], values

    def learn(torch, xs, ys, *, progress):
        assert torch == "cpu" and progress is fit.base.base.progress
        retained = next(i for i, keep in e.calls[-2:] if keep)
        e.fits.append(retained)
        for part, values, expected in (("train", xs, train), ("held", ys, held)):
            assert values == [
                ((retained, part, i), target) for i, target in enumerate(expected)
            ]
        return e.raw, e.history

    def classify(torch, net, params, x):
        assert (torch, net, params) == ("cpu", "net", "params")
        i, part, j = x
        assert part == "held"
        e.checked.append((i, j))
        return (0.99, 0.01, 0.0)

    for module in (fit, fit.wn8):
        monkeypatch.setattr(module, "AGENDA", sha(encode(agenda)))
    monkeypatch.setattr(fit.front, "INVENTORY", sha(encode(split.inventory)))
    monkeypatch.setattr(fit.labels, "build", lambda: (train.copy(), held.copy()))
    monkeypatch.setattr(fit.exp, "source", lambda: {"git": GIT})
    monkeypatch.setattr(
        fit.cache.inputs,
        "population",
        lambda root, purpose: bank if purpose == "fit" else None,
    )
    monkeypatch.setattr(fit.cache.inputs, "unchanged", lambda root: None)
    monkeypatch.setattr(fit.cache.fa.si, "weights", lambda root: ())
    monkeypatch.setattr(fit.cache, "runtime", lambda root: {})
    monkeypatch.setattr(fit.cache, "_inspect", inspect)
    monkeypatch.setattr(fit.model, "learn", learn)
    monkeypatch.setattr(fit.model, "restore", lambda *_: ("net", "params"))
    monkeypatch.setattr(fit.model, "dump", lambda *_: e.raw)
    monkeypatch.setattr(fit.model, "classify", classify)
    return e


def _both(e):
    left, right = (fit.run("cpu", e.root, e.receipts, i) for i in (1, 2))
    assert left == right
    return left


def test_both_fits_verify_both_sources_and_diagnose_originals(sample):
    e = sample
    pin = _both(e)
    report = fit.store.record(fit.files(e.root, 1, pin)[fit.REPORT], "test")
    assert report["schema"] == "nexa-synthetic-wn12-fit-v1"
    assert report["tokens"] == list(fit.labels.TOKENS)
    assert report["objective"] == e.history
    assert report["threshold"] == 0.99 and report["weights"] == sha(e.raw)
    assert report["inputs"]["encoder"] == e.receipts
    assert report["inputs"]["sequences_sha256"] == fit.labels.SEQUENCES
    assert report["inputs"]["semantic_sha256"] == SEAL
    assert report["diagnostic"]["total"] == dict(
        n=540, closed=540, eligible=144, correct_direction=72, inverted=72, exposed=396
    )
    assert report["synthetic_only"] and not report["production_authorized"]
    assert not report["independent_validation"]
    assert fit.verified("cpu", e.root, e.receipts, pin, GIT, replica=2) == (
        ("net", "params"),
        {"original"},
        {"clip"},
    )
    assert e.calls == [
        (1, True),
        (2, False),
        (1, False),
        (2, True),
        (1, False),
        (2, True),
    ]
    assert e.fits == [1, 2]
    assert e.checked == [(i, j) for i in (1, 2, 2) for j in range(540)]
    assert {p.name for p in e.root.iterdir()} == {
        "wn12-fit1",
        "wn12-fit2",
        "wn8-fit-enc1",
        "wn8-fit-enc2",
    }
    with pytest.raises(Invalid, match="wn12f_occupied"):
        fit.run("cpu", e.root, e.receipts, 1)


@pytest.mark.parametrize(
    ("fault", "reason"),
    [
        ("transfer", "wn8f_population"),
        ("order", "wn6_offset"),
        ("other", "wn8_drift"),
        ("class", "wn12_label"),
        ("length", "wn12f_count"),
        ("swap", "wn12f_sequences"),
        ("source", "wn12f_roles"),
        ("slot", "wn12f_held"),
    ],
)
def test_misbound_training_blocked_before_optimizer(sample, monkeypatch, fault, reason):
    e = sample
    split = e.bank.split
    if fault == "transfer":
        e.bank.cases = {}
    elif fault == "order":
        e.bank.slots[:2] = reversed(e.bank.slots[:2])
    elif fault == "other":
        e.seals[1] = "1" * 64
    elif fault == "class":
        _, target = split.train[0]
        split.train[0] = (None, "off" if target == "on" else "on")
    elif fault == "source":
        _, role, label, x = split.diagnostics[0]
        split.diagnostics[0] = ("wn5x", role, label, x)
    elif fault == "slot":
        original = fit.front._bind

        def shifted(*args):
            out = original(*args)
            out.diagnostics[0] = (*out.diagnostics[0][:3], out.held[1][0])
            return out

        monkeypatch.setattr(fit.front, "_bind", shifted)
    else:
        train, held = fit.labels.build()
        if fault == "length":
            held.pop()
        else:
            # Different CTC events but identical WN5 class.
            a, b = held.index((1, 10, 8)), held.index((1, 8, 11))
            held[a], held[b] = held[b], held[a]
        monkeypatch.setattr(fit.labels, "build", lambda: (train, held))
    with pytest.raises(Invalid, match=reason):
        fit.run("cpu", e.root, e.receipts, 1)
    assert e.fits == [] and not (e.root / "wn12-fit1").exists()


@pytest.mark.parametrize(
    ("case", "reason"),
    [
        ("short", "wn12f_parameters"),
        ("infinite", "wn12f_parameters"),
        ("bool", "wn12f_parameters"),
        ("late_cache", "ac7_seal"),
        ("late_git", "wn12f_revision"),
        ("reload", "wn12f_reload"),
    ],
)
def test_bad_result_or_late_drift_never_published(sample, monkeypatch, case, reason):
    e = sample
    if case == "short":
        e.history.pop()
    elif case == "infinite":
        e.history[-1][1] = float("inf")
    elif case == "bool":
        e.history[1][0] = True
    elif case == "late_cache":
        original = fit.model.learn

        def learn(*a, **kw):
            result = original(*a, **kw)
            e.paths[1].write_bytes(b"changed")
            return result

        monkeypatch.setattr(fit.model, "learn", learn)
    elif case == "late_git":
        ids = iter([GIT, "c" * 40])
        monkeypatch.setattr(fit.exp, "source", lambda: dict(git=next(ids)))
    else:
        monkeypatch.setattr(fit.model, "dump", lambda *_: b"wrong")
    with pytest.raises(Invalid, match=reason):
        fit.run("cpu", e.root, e.receipts, 1)
    assert e.fits == [1]
    assert not (e.root / "wn12-fit1").exists()


@pytest.mark.parametrize(
    ("case", "reason"),
    [
        ("weights", "ac7_seal"),
        ("report", "ac7_seal"),
        ("extra", "wn12f_files"),
        ("permission", "ac7_private"),
        ("producer", "wn12f_mismatch"),
        ("semantic", "wn12f_mismatch"),
        ("changed_diag", "wn12f_mismatch"),
        ("late_write", "ac7_seal"),
        ("repeat", "wn12f_mismatch"),
    ],
)
def test_both_envelopes_and_rebuilt_record_are_mandatory(
    sample, monkeypatch, case, reason
):
    e = sample
    pin = _both(e)
    other = e.root / "wn12-fit2"
    writer = GIT
    if case == "weights":
        (other / fit.BLOB).write_bytes(b"A" + e.raw[1:])
    elif case == "report":
        (other / fit.REPORT).write_bytes(b"{}")
    elif case == "extra":
        (other / "extra").touch()
    elif case == "permission":
        (other / fit.BLOB).chmod(0o644)
    elif case == "producer":
        writer = "d" * 40
    elif case == "semantic":
        e.seals[:] = ["d" * 64] * 2
    elif case == "changed_diag":
        monkeypatch.setattr(fit.model, "classify", lambda *_: (0.0, 0.0, 1.0))
    elif case == "late_write":
        original = fit.wn8._unchanged

        def late(*args):
            original(*args)
            (other / fit.BLOB).write_bytes(b"changed")

        monkeypatch.setattr(fit.wn8, "_unchanged", late)
    else:
        # Even two matching envelopes with their own digest must reconstruct
        # exactly, including the ordering witness for the CTC labels.
        row = fit.store.record((other / fit.REPORT).read_bytes(), "test")
        row["inputs"]["sequences_sha256"] = "0" * 64
        altered = encode(row)
        pin = sha(altered)
        for i in (1, 2):
            (fit.directory(e.root, i) / fit.REPORT).write_bytes(altered)
    with pytest.raises(Invalid, match=reason):
        fit.verified("cpu", e.root, e.receipts, pin, writer)
    assert e.fits == [1, 2]


def test_cli_private_success_and_redacted_failures(sample, monkeypatch, capsys):
    e = sample
    monkeypatch.setattr(fit.os, "umask", lambda *_: 0o077)
    monkeypatch.setattr(fit.base.base, "runtime", lambda: "cpu")
    common = [str(e.root), "--cache", *e.receipts]
    assert fit.main([*common, "--replica", "1"]) == 0
    pin = capsys.readouterr().out.strip()
    assert fit.main([*common, "--replica", "2"]) == 0
    assert capsys.readouterr().out == pin + "\n"
    assert fit.main([*common, "--verify", pin, "--producer", GIT]) == 0
    assert capsys.readouterr().out == pin + "\n"
    assert fit.main([*common, "--verify", pin]) == 2
    assert capsys.readouterr() == ("", "wn12f_args\n")

    def fail():
        raise RuntimeError(str(e.root))

    monkeypatch.setattr(fit.base.base, "runtime", fail)
    assert fit.main([*common, "--verify", pin, "--producer", GIT]) == 2
    assert capsys.readouterr() == ("", "wn12f_failed\n")
