"""WN8-F. No model assets, private audio, or network needed."""

from types import SimpleNamespace as NS

import pytest

from experiment import Invalid
from hybrid_run import encode, sha
import wake_encoder_fit as fit

PINS = ("1" * 64, "2" * 64)
SEAL = "3" * 64
GIT = "4" * 40


def test_plan_is_frozen():
    assert fit.source()["network"] == fit.NETWORK
    assert fit.model.SIZE == 517588
    assert fit.model.LABELS == ("on", "off", "reject")


@pytest.fixture
def example(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    root.chmod(0o700)
    split = fit.base.data.Split(
        train=[("mel", "on")] * 7344,
        held=[("mel", "off")] * 540,
        diagnostics=[("test", "off", "off", "mel")] * 540,
        inventory={"n": 7884},
        exposures={"original"},
        windows={"slice"},
    )
    agenda = {"purpose": "fit", "count": 7884}
    slots = [
        (k, n, "key", "clip")
        for k in ("train", "held")
        for n in range(len(getattr(split, k)))
    ]
    bank = NS(
        split=split,
        slots=slots,
        before=None,
        cases=None,
        journey_rows=None,
        inventory=lambda: agenda,
    )
    history = [[0.3, 0.4] for _ in range(fit.model.EPOCHS)]
    raw = bytes(fit.model.SIZE)
    calls = []

    def verified(target, purpose, pin, receipts, producer, *, keep):
        assert target == root and purpose == "fit" and pin == sha(encode(agenda))
        assert receipts == PINS and producer == fit.CACHED_BY and keep in (1, 2)
        calls.append(keep)
        return bank, ["encoder"] * 7884, SEAL

    def learn(torch, train, held, *, progress):
        assert torch == "cpu" and progress is fit.base.base.progress
        assert (
            train == [("encoder", "on")] * 7344 and held == [("encoder", "off")] * 540
        )
        return raw, history

    def classify(torch, net, params, value):
        assert (torch, net, params, value) == (
            "cpu",
            "net",
            ("center", "spread"),
            "encoder",
        )
        return (0.01, 0.99, 0.0)

    monkeypatch.setattr(fit, "AGENDA", sha(encode(agenda)))
    monkeypatch.setattr(fit.front, "INVENTORY", sha(encode(split.inventory)))
    monkeypatch.setattr(fit.exp, "source", lambda: {"git": GIT})
    monkeypatch.setattr(fit.cache, "verified", verified)
    monkeypatch.setattr(fit.model, "learn", learn)
    monkeypatch.setattr(fit.model, "restore", lambda *_: ("net", ("center", "spread")))
    monkeypatch.setattr(fit.model, "dump", lambda *_: raw)
    monkeypatch.setattr(fit.model, "classify", classify)
    monkeypatch.setattr(fit, "_unchanged", lambda *_: None)
    return NS(root=root, bank=bank, history=history, calls=calls)


def fit_twice(e):
    a, b = (fit.run("cpu", e.root, PINS, i) for i in (1, 2))
    assert a == b
    return a


def test_exact_replicas_reload_and_keep_exclusions(example):
    e = example
    digest = fit_twice(e)
    files = fit.files(e.root, 1, digest)
    row = fit.store.record(files[fit.REPORT], "data")
    assert (
        row["synthetic_only"]
        and not row["production_authorized"]
        and not row["independent_validation"]
    )
    assert (
        row["threshold"] == 0.99
        and row["diagnostic"]["total"]["correct_direction"] == 540
    )
    assert row["inputs"]["semantic_sha256"] == SEAL
    assert row["inputs"]["encoder"] == list(PINS)
    assert row["inputs"]["agenda"] == fit.AGENDA
    assert fit.verified("cpu", e.root, PINS, digest, GIT, replica=2) == (
        ("net", ("center", "spread")),
        {"original"},
        {"slice"},
    )
    assert e.calls == [1, 2, 2]
    with pytest.raises(Invalid, match="wn8f_occupied"):
        fit.run("cpu", e.root, PINS, 2)
    with pytest.raises(Invalid, match="wn8f_mismatch"):
        fit.verified("cpu", e.root, PINS, digest, "6" * 40)


@pytest.mark.parametrize(
    "case",
    [
        "transfer",
        "cases",
        "journey_rows",
        "slots",
        "diagnostics",
        "agenda",
        "targets",
        "order",
        "history",
        "nan",
        "bool",
        "source",
        "index",
        "pins",
    ],
)
def test_invalid_input_is_never_published(example, case):
    e = example
    replica = 1
    inputs = PINS
    if case == "transfer":
        e.bank.before = {}
    elif case in ("cases", "journey_rows"):
        setattr(e.bank, case, [])
    elif case == "slots":
        e.bank.slots.pop()
    elif case == "diagnostics":
        e.bank.split.diagnostics.pop()
    elif case == "agenda":
        e.bank.inventory = lambda: {"purpose": "transfer"}
    elif case == "targets":
        e.bank.split.held[0] = ("mel", "on")
    elif case == "order":
        e.bank.slots[0], e.bank.slots[1] = e.bank.slots[1], e.bank.slots[0]
    elif case == "history":
        e.history.pop()
    elif case == "nan":
        e.history[2][0] = float("nan")
    elif case == "bool":
        e.history[2][1] = True
    elif case == "source":
        e.bank.split.inventory = {}
    elif case == "index":
        replica = True
    elif case == "pins":
        inputs = (PINS[0], PINS[0])
    code = {
        "index": "wn8f_replica",
        "pins": "wn6f_pins",
        "targets": "wn6_label",
        "order": "wn6_offset",
        "history": "wn8f_parameters",
        "nan": "wn8f_parameters",
        "bool": "wn8f_parameters",
    }.get(case, "wn8f_population")
    with pytest.raises(Invalid, match=f"^{code}$"):
        fit.run("cpu", e.root, inputs, replica)
    assert not list(e.root.iterdir())


@pytest.mark.parametrize(
    "kind", ["bytes", "extra", "receipt", "seal", "drift", "diagnosis", "wrong_scale"]
)
def test_tampered_evidence(example, kind, monkeypatch):
    e = example
    digest = fit_twice(e)
    folder = fit.directory(e.root, 2)
    raw = folder / fit.BLOB
    if kind == "bytes":
        raw.write_bytes(b"!" + raw.read_bytes()[1:])
    elif kind == "extra":
        (folder / "extra").touch()
    elif kind == "receipt":
        (folder / fit.REPORT).write_bytes(b"{}")
    elif kind == "seal":
        monkeypatch.setattr(
            fit.cache,
            "verified",
            lambda *a, **kw: (e.bank, ["encoder"] * 7884, "5" * 64),
        )
    elif kind == "drift":
        monkeypatch.setattr(fit, "_unchanged", lambda *_: raw.write_bytes(b"new"))
    elif kind == "diagnosis":
        monkeypatch.setattr(fit.model, "classify", lambda *_: (0.99, 0.01, 0.0))
    elif kind == "wrong_scale":
        monkeypatch.setattr(fit.model, "dump", lambda *_: b"changed")
    with pytest.raises(Invalid):
        fit.verified("cpu", e.root, PINS, digest, GIT)


@pytest.mark.parametrize("drift", [None, 1, 2, "code"])
def test_real_end_checks_both_encoder_receipts(tmp_path, monkeypatch, drift):
    root = tmp_path.resolve()
    root.chmod(0o700)
    runner = fit.source()
    stamps = []
    monkeypatch.setattr(
        fit.cache.inputs, "unchanged", lambda root: stamps.append("bank")
    )
    monkeypatch.setattr(
        fit.cache.fa.si, "weights", lambda root: stamps.append("assets")
    )
    monkeypatch.setattr(fit.cache, "runtime", lambda root: stamps.append("env"))
    digests = []
    for i in (1, 2):
        folder = fit.cache._folder(root, "fit", i)
        folder.mkdir(mode=0o700)
        p = folder / fit.cache.REPORT
        raw = encode({"replica": i})
        digests.append(sha(raw))
        p.write_bytes(b"replaced" if drift == i else raw)
        p.chmod(0o600)
    if drift == "code":
        runner["network"] = "5" * 64
    if drift is None:
        fit._unchanged(root, digests, runner)
    else:
        with pytest.raises(
            Invalid, match="wn8f_changed" if drift == "code" else "ac7_seal"
        ):
            fit._unchanged(root, digests, runner)
    assert stamps == ["bank", "assets", "env"]


@pytest.mark.parametrize("drift", [False, True])
def test_keep_selects_retained_memory_only(tmp_path, monkeypatch, drift):
    # Even --verify with keep=1 inspects the *other* matrix receipt.
    e = NS(slots=["one"])
    seen = []

    def inspect(folder, pin, identity, slots, keep):
        i = identity[-1]
        assert slots is e.slots
        seen.append((i, keep))
        return ("7" * 64 if drift and i == 2 else SEAL), ([i] if keep else [])

    monkeypatch.setattr(fit.cache, "_start", lambda *_: ((), {}, {}, {}, e))
    monkeypatch.setattr(fit.cache, "_inspect", inspect)
    monkeypatch.setattr(fit.cache, "_end", lambda *_: None)
    monkeypatch.setattr(fit.store, "locked", lambda *_: None)
    args = (tmp_path, "fit", fit.AGENDA, PINS, fit.CACHED_BY)
    if drift:
        with pytest.raises(Invalid, match="wn8_drift"):
            fit.cache.verified(*args, keep=1)
    else:
        assert fit.cache.verified(*args, keep=1) == (e, [1], SEAL)
    assert seen == [(1, True), (2, False)]
