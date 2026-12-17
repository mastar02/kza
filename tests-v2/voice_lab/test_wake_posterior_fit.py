"""WN6. Prove shape, identity, full split and model origin using synthetic fixtures."""

from types import SimpleNamespace as NS
import pytest

from experiment import Invalid
from hybrid_run import encode, sha
import wake_posterior_fit as fit

C = ("c" * 64, "d" * 64)
GIT = "a" * 40
PROOF = "b" * 64


def fixture(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    root.chmod(0o700)
    raw = bytes(fit.model.SIZE)
    demo = {"rows": 7884}
    held = [("on", "on", "on", "features")] * 540
    split = NS(
        train=["input"] * 7344,
        held=["input"] * 540,
        diagnostics=held,
        inventory=demo,
        exposures={"aa"},
        windows={"bb"},
    )

    def store(root, pins, git, *, replica):
        assert pins == C and git == fit.CACHED_BY and replica in (1, 2)
        return split, PROOF

    def reload(torch, body):
        assert torch == "cpu" and body == raw
        return "net", ()

    def classify(torch, net, p, x):
        assert (torch, net, p, x) == ("cpu", "net", (), "features")
        return (0.99, 0.01, 0.0)

    def train(torch, train, held, *, progress):
        assert train is split.train and held is split.held
        return raw, [[0.6, 0.2] for _ in range(fit.model.EPOCHS)]

    monkeypatch.setattr(fit.exp, "source", lambda: {"git": GIT})
    monkeypatch.setattr(fit.cache, "verified", store)
    monkeypatch.setattr(fit.cache, "INVENTORY", sha(encode(demo)))
    monkeypatch.setattr(fit.model, "restore", reload)
    monkeypatch.setattr(fit.model, "classify", classify)
    monkeypatch.setattr(fit.model, "learn", train)
    monkeypatch.setattr(fit.model, "dump", lambda *_: raw)
    monkeypatch.setattr(fit, "_unchanged", lambda *_: None)
    return root, split


def test_network_inputs_pinned():
    assert fit.source()["network"] == fit.NET
    assert fit.model.LABELS == ("on", "off", "reject")
    assert fit.model.SIZE == 237196


@pytest.mark.parametrize(
    "pins",
    [
        None,
        "a" * 64,
        ["test"],
        [C[0], C[0]],
        [C[0], None],
        [C[0], "Z" * 64],
        list(C) + [PROOF],
    ],
)
def test_both_cache_pins_are_required(pins):
    with pytest.raises(Invalid):
        fit.pins(pins)


@pytest.mark.parametrize("index", [True, None, 0, 3, -1, 1.0, "1"])
def test_two_fixed_output_names_only(index):
    with pytest.raises(Invalid, match="wn6f_replica"):
        fit._index(index)


def test_two_exact_replicas_and_threshold(tmp_path, monkeypatch):
    root, split = fixture(tmp_path, monkeypatch)
    pin = fit.run("cpu", root, C, 1)
    assert set(fit.files(root, 1, pin)) == {fit.BLOB, fit.REPORT}
    with pytest.raises(Invalid):
        fit.verified("cpu", root, C, pin, GIT)
    with pytest.raises(Invalid, match="wn6f_occupied"):
        fit.run("cpu", root, C, 1)
    assert fit.run("cpu", root, C, 2) == pin
    for i in (1, 2):
        pair, exposures, windows = fit.verified("cpu", root, C, pin, GIT, replica=i)
        assert (
            pair == ("net", ())
            and exposures == split.exposures
            and windows == split.windows
        )
    with pytest.raises(Invalid, match="wn6f_mismatch"):
        fit.verified("cpu", root, C, pin, "8" * 40)
    record = fit.store.record(fit.files(root, 2, pin)[fit.REPORT], "fixture")
    assert record["diagnostic"]["total"]["correct_direction"] == 540
    assert record["inputs"]["posteriors"] == list(C)
    assert record["inputs"]["semantic_sha256"] == PROOF
    assert record["production_authorized"] is False
    assert record["independent_validation"] is False


@pytest.mark.parametrize(
    "issue", ["coverage", "extra_train", "held", "expansion", "digest"]
)
def test_no_loss_or_selection_of_examples(tmp_path, monkeypatch, issue):
    root, split = fixture(tmp_path, monkeypatch)
    if issue == "coverage":
        split.train.pop()
    if issue == "extra_train":
        split.train.append("extra")
    if issue == "held":
        split.held.pop()
    if issue == "expansion":
        split.diagnostics.append(split.diagnostics[0])
    if issue == "digest":
        split.inventory["rows"] = 7000
    with pytest.raises(Invalid, match="wn6f_coverage"):
        fit.run("cpu", root, C, 1)
    assert not (root / fit.OUTPUTS[0]).exists()


@pytest.mark.parametrize(
    "issue",
    [
        "truncated",
        "substitution",
        "metadata",
        "report",
        "extra_file",
        "judgement",
        "weights",
        "producer",
    ],
)
def test_corrupt_or_incomplete_replica_is_rejected(tmp_path, monkeypatch, issue):
    root, split = fixture(tmp_path, monkeypatch)
    pin = fit.run("cpu", root, C, 1)
    assert fit.run("cpu", root, C, 2) == pin
    d = root / fit.OUTPUTS[1]
    f = d / fit.BLOB
    if issue == "truncated":
        f.write_bytes(f.read_bytes()[:-1])
    if issue == "substitution":
        f.write_bytes(bytes([1]) * fit.model.SIZE)
    if issue == "extra_file":
        (d / "other").touch()
    if issue == "report":
        (d / fit.REPORT).write_bytes(b"")
    if issue == "metadata":
        f.chmod(0o644)
    if issue == "judgement":
        monkeypatch.setattr(fit.model, "classify", lambda *_: (0.98, 0.0, 0.02))
    if issue == "weights":
        monkeypatch.setattr(fit.model, "dump", lambda *_: b"")
    if issue == "producer":
        for name in fit.OUTPUTS:
            p = root / name / fit.REPORT
            r = fit.store.record(p.read_bytes(), "fixture")
            r["producer"] = "e" * 40
            p.write_bytes(encode(r))
            pin = sha(p.read_bytes())
    with pytest.raises(Invalid):
        fit.verified("cpu", root, C, pin, GIT)


@pytest.mark.parametrize("wrong", [1, True, None, -1.0, float("inf"), float("nan")])
def test_invalid_objective_fails_closed(wrong):
    history = [[0.1, 0.2] for _ in range(fit.model.EPOCHS)]
    history[-1][0] = wrong
    with pytest.raises(Invalid, match="wn6f_history"):
        fit._report(GIT, {}, C, PROOF, bytes(fit.model.SIZE), history, {})


def test_ineligible_errors_have_constant_messages(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(
        fit.cache.old.base,
        "runtime",
        lambda: (_ for _ in ()).throw(ValueError("details")),
    )
    assert fit.main([str(tmp_path), "--cache", *C, "--replica", "1"]) == 2
    out = capsys.readouterr()
    assert not out.out and out.err == "wn6f_failed\n"
