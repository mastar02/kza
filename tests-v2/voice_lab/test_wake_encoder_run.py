"""WN8-R. Independent evidence for both agreements, both directions and both orders."""

from copy import deepcopy
from types import SimpleNamespace as NS

import pytest

from experiment import Invalid
from hybrid_run import sha, encode
import wake_encoder_run as run


INPUTS = run._receipts(("a" * 64, "b" * 64), ("c" * 64, "d" * 64), "e" * 64)
SEAL = "f" * 64


def test_pins_and_versions():
    assert run.source()["fit"]["fit"] == run.FIT
    for bad in ("a" * 64, "d" * 64, run.wn6.WEIGHTS):
        with pytest.raises(Invalid, match="wn8r_identity"):
            run._receipts(INPUTS["train"], INPUTS["transfer"], bad)


@pytest.fixture
def scene(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    root.chmod(0o700)
    inventory = {"purpose": "transfer"}
    monkeypatch.setattr(run, "TRANSFER", sha(encode(inventory)))
    e = NS(
        root=root,
        inventory=inventory,
        calls=[],
        cuts={"slice"},
        seen={"pcm"},
        other={"slice"},
        seal=SEAL,
    )
    bank = NS(
        inventory=lambda: inventory, split=NS(windows={"slice"}, exposures={"pcm"})
    )

    def old(torch, path, digest, producer, samples, *, replica):
        assert (path, digest, producer, samples) == (
            root,
            run.wn6.WEIGHTS,
            run.wn6.old.PRODUCER,
            run.fit.front.BANK,
        )
        e.calls.append(("before", replica))
        return ("old", ()), e.seen, e.cuts

    def new(torch, path, pins, weights, producer, *, replica):
        assert (path, pins, weights, producer) == (
            root,
            INPUTS["train"],
            INPUTS["weights"],
            run.TRAINED_BY,
        )
        e.calls.append(("after", replica))
        return ("new", ("mean", "scale")), {"pcm"}, e.other

    def cache(path, purpose, agenda, pins, producer, *, keep):
        assert (path, purpose, agenda, pins, producer) == (
            root,
            "transfer",
            run.TRANSFER,
            INPUTS["transfer"],
            run.fit.CACHED_BY,
        )
        e.calls.append(("features", keep))
        return bank, ["features"], SEAL

    def evaluate(torch, population, values, models, *, reverse):
        assert torch == "cpu" and population is bank
        assert values == ["features"] and models == (
            ("old", ()),
            ("new", ("mean", "scale")),
        )
        e.calls.append(("predict", reverse))

        def flags(keys):
            return dict(discard=bool(keys), blockers=keys)

        report = dict(
            semantic_sha256=e.seal,
            pairs=dict(arms=dict(alone=flags([]))),
            journey=flags(["reversal"]),
        )
        q = 1.0 if reverse else 2.0
        return report, {
            k: dict(n=n, p50=q, p95=q, p99=q) for k, n in run.votes._STAGES.items()
        }

    monkeypatch.setattr(run.exp, "source", lambda: dict(git="a" * 40))
    monkeypatch.setattr(run.fit.base, "verified", old)
    monkeypatch.setattr(run.fit, "verified", new)
    monkeypatch.setattr(run.cache, "verified", cache)
    monkeypatch.setattr(run.votes, "evaluate", evaluate)
    monkeypatch.setattr(run, "_unchanged", lambda *_: e.calls.append(("checked", True)))
    return e


def receipts(e):
    return [run.result(e.root, "cpu", i, INPUTS) for i in (1, 2)]


def write(e, rows):
    for name, row in zip(run.OUTPUTS, rows, strict=True):
        run.store.publish(e.root / name, encode(row))
    return [sha(encode(row)) for row in rows]


def test_source_roles_and_replication(scene):
    a, b = rows = receipts(scene)
    assert scene.calls == [
        (k, i if k not in ("predict", "checked") else (i == 2 or k == "checked"))
        for i in (1, 2)
        for k in ("before", "after", "features", "predict", "checked")
    ]
    assert a["performance"] != b["performance"]
    assert a["science"] == b["science"] and not a["production_authorized"]
    assert a["models"] == {"before": "wn5", "after": "wn8"}
    seals = write(scene, rows)
    assert run.verify(scene.root, "cpu", seals, INPUTS) == dict(
        changed=False,
        discard=True,
        blockers=["journey_reversal"],
        production_authorized=False,
    )
    assert scene.calls[:10] == scene.calls[10:]


@pytest.mark.parametrize(
    "where,code",
    [
        ("other", "population"),
        ("binding", "binding"),
        ("inventory", "bank"),
        ("seen", "population"),
        ("index", "replica"),
    ],
)
def test_no_vote_on_different_inventory(scene, where, code):
    e = scene
    if where == "other":
        e.other = {"earlier"}
    if where == "binding":
        e.seal = "0" * 64
    if where == "inventory":
        e.inventory["purpose"] = "fit"
    if where == "seen":
        e.seen.clear()
    with pytest.raises(Invalid, match="wn8r_" + code):
        run.result(e.root, "cpu", True if where == "index" else 1, INPUTS)
    assert ("checked", True) not in e.calls
    assert not list(e.root.iterdir())


@pytest.mark.parametrize(
    "case", ["result", "order", "timing", "rss", "swap", "file", "extra"]
)
def test_recovery_recomputes_even_sealed_rows(scene, case):
    rows = receipts(scene)
    b = rows[1]
    if case == "result":
        b["science"]["journey"]["blockers"] = []
    if case == "order":
        b["replica"] = 1
    if case == "timing":
        b["performance"]["mel"]["p50"] = 2
    if case == "rss":
        b["rss_kib"] = True
    if case == "extra":
        b["test"] = "injected"
    seals = write(scene, rows)
    if case == "swap":
        seals.reverse()
    if case == "file":
        (scene.root / run.OUTPUTS[1]).write_bytes(b"x")
    with pytest.raises(
        Invalid,
        match={
            "timing": "wn8v_times",
            "order": "wn8r_order",
            "rss": "wn8r_memory",
            "file": "ac7_seal",
            "swap": "ac7_seal",
        }.get(case, "wn8r_rebuild"),
    ):
        run.verify(scene.root, "cpu", seals, INPUTS)


def test_hidden_probability_drift_and_veto_union(scene):
    a, b = receipts(scene)
    for r in (a, b):
        r["science"]["journey"] = dict(discard=False, blockers=[])
    assert run.compare([a, b]) == dict(
        changed=False, discard=False, blockers=[], production_authorized=False
    )
    b = deepcopy(b)
    b["science"]["pairs"]["probabilities"] = [0.01, 0.01, 0.98]
    assert run.compare([a, b])["blockers"] == ["order_changed"]
    a["science"]["pairs"]["arms"]["alone"] = dict(discard=True, blockers=["control"])
    assert run.compare([a, b])["blockers"] == ["order_changed", "primary_control"]
    with pytest.raises(Invalid, match="wn8r_order"):
        run.compare([b, a])
    b["science"]["journey"]["discard"] = True
    with pytest.raises(Invalid, match="wn8r_veto"):
        run.compare([a, b])


@pytest.mark.parametrize(
    "exc,reason",
    [
        (Invalid("wn8r_order"), "wn8r_order"),
        (Invalid("wn8v_times"), "wn8v_times"),
        (Invalid("ac7_seal"), "ac7_seal"),
        (Invalid("wn8r_not_a_public_label"), "wn8r_failed"),
        (RuntimeError("wn8r_order"), "wn8r_failed"),
        (OSError("private path"), "wn8r_failed"),
    ],
)
def test_cli_closed_diagnostics(scene, monkeypatch, capsys, exc, reason):
    def fail(*_):
        raise exc

    monkeypatch.setattr(run.os, "umask", lambda *_: None)
    monkeypatch.setattr(run.fit.base.base, "runtime", lambda: "cpu")
    monkeypatch.setattr(run, "result", fail)
    args = [
        str(scene.root),
        "--replica",
        "1",
        "--train",
        *INPUTS["train"],
        "--transfer",
        *INPUTS["transfer"],
        "--weights",
        INPUTS["weights"],
    ]
    assert run.main(args) == 2
    assert capsys.readouterr() == ("", reason + "\n")
    assert not list(scene.root.iterdir())
