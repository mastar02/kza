"""Contract tests for the WN12 transfer, no real samples or external models."""

from copy import deepcopy
from types import SimpleNamespace as NS

import numpy as np
import pytest

from experiment import Invalid
from hybrid_run import encode, sha
import wake_events_run as run


def test_pins_and_roles():
    r = run.source()
    assert r["fit"]["wn8"] == r["previous"]["fit"]
    assert run.fit.model is not run.old.votes.model
    pins = [*run.TRAIN, *run.TRANSFER, *run.PRIOR, run.BASE, run.WEIGHTS]
    assert len(set(pins)) == 8 and all(run.fit.base.pin(x) == x for x in pins)


@pytest.mark.parametrize(
    "fault", ["valid", "producer", "order", "recipe", "cache", "permission", "drift"]
)
def test_prior_checks_both_producers_after_opening_pinned_files(
    tmp_path, monkeypatch, fault
):
    root = tmp_path.resolve()
    root.chmod(0o700)
    auth = run.source()
    rows = []
    for i in (1, 2):
        flags = dict(discard=True, blockers=["exposed"])
        rows.append(
            dict(
                git=run.ORIGINAL,
                schema="nexa-synthetic-wn8-transfer-v1",
                production_authorized=False,
                independent_validation=False,
                synthetic_only=True,
                transfer_agenda=run.old.TRANSFER,
                fit_agenda=run.fit.AGENDA,
                threshold=0.99,
                source=deepcopy(auth["previous"]),
                receipts=run.old._receipts(run.TRAIN, run.TRANSFER, run.BASE),
                replica=i,
                rss_kib=44,
                performance={
                    k: dict(n=n, p50=1, p95=2, p99=2)
                    for k, n in run.old.votes._STAGES.items()
                },
                science=dict(pairs=dict(arms=dict(alone=flags)), journey=flags),
            )
        )
    if fault == "producer":
        rows[1]["git"] = "f" * 40
    elif fault == "order":
        rows.reverse()
    elif fault == "recipe":
        rows[0]["source"]["plan"] = "a" * 64
    elif fault == "cache":
        rows[0]["receipts"]["weights"] = "2" * 64
    elif fault == "permission":
        rows[1]["production_authorized"] = True
    elif fault == "drift":
        rows[1]["science"]["new"] = 1
    pins = []
    for name, row in zip(run.old.OUTPUTS, rows, strict=True):
        raw = encode(row)
        pins.append(sha(raw))
        run.store.publish(root / name, raw)
    monkeypatch.setattr(run, "PRIOR", pins)
    if fault == "valid":
        assert encode(run._prior(root, auth)) == encode(rows)
    else:
        with pytest.raises(
            Invalid, match="wn12r_order" if fault == "drift" else "wn12r_prior"
        ):
            run._prior(root, auth)


@pytest.fixture
def scene(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    root.chmod(0o700)
    samples = []
    traces = []
    slots = []
    matrices = []
    for i, (part, j) in enumerate([("ba15", 0), ("wn4v", 1), ("fj1", 0)]):
        raw = np.full(320, i + 1, np.float32)
        key = sha(raw.tobytes())
        matrix = np.full((1, 1280), i + 1, np.float32)
        slots.append((part, j, key, raw))
        matrices.append([part, j, key, 1, sha(matrix.astype("<f2").tobytes())])
        samples.append(matrix)
    seal = sha(encode(matrices))
    bank = NS(
        before=dict(ba15=[dict(probs=None)], wn4v=[dict(probs=None), dict(probs=None)]),
        journey_rows=[dict(id="a"), dict(id="b")],
        slots=slots,
        cases={},
        inventory=lambda: {"n": 3},
        split=NS(exposures={"train"}, windows={"slice"}),
    )
    prior = dict(
        semantic_sha256=seal, journey_rows=[dict(wn5=[0.0, 1.0, 0.0]), dict(wn5=None)]
    )
    obj = NS(
        root=root, bank=bank, seal=seal, prior=prior, values=samples, traces=traces
    )
    monkeypatch.setattr(run, "N", 3)
    monkeypatch.setattr(run.exp, "source", lambda: dict(git="1" * 40))
    monkeypatch.setattr(run.old, "TRANSFER", sha(encode(bank.inventory())))
    monkeypatch.setattr(run, "_prior", lambda *_: [dict(science=prior)] * 2)
    monkeypatch.setattr(run.fit, "_unchanged", lambda *_: None)
    monkeypatch.setattr(run.fit, "files", lambda *a: {"digest": a[-1]})
    monkeypatch.setattr(
        run.old.votes, "_population", lambda _: dict(ba15=1, wn4v=1, fj1=1)
    )
    monkeypatch.setattr(run.old.votes.pairs, "compare", lambda *_: dict(checked=True))
    monkeypatch.setattr(
        run.old.votes.journey.score, "summarize", lambda *_: dict(seen=True)
    )
    monkeypatch.setattr(
        run.score, "summarize", lambda *_: dict(discard=True, blockers=["loss"])
    )
    locked = run.store.locked

    def read(path, pin):
        if path.name in run.OUTPUTS:
            return locked(path, pin)
        assert pin in run.PRIOR + run.TRANSFER
        return b""

    monkeypatch.setattr(run.store, "locked", read)

    def fit(torch, raw, inputs, weights, trainer, *, replica):
        assert (raw, inputs, weights, trainer) == (
            root,
            run.TRAIN,
            run.WEIGHTS,
            run.TRAINER,
        )
        traces.append(("fit", replica))
        return ("events", "scale"), {"train"}, {"slice"}

    monkeypatch.setattr(run.fit, "verified", fit)

    def cached(raw, role, agenda, pins, producer, *, keep):
        assert (raw, role, agenda, pins, producer) == (
            root,
            "transfer",
            run.old.TRANSFER,
            run.TRANSFER,
            run.fit.CACHED_BY,
        )
        traces.append(("cache", keep))
        return bank, samples, obj.seal

    monkeypatch.setattr(run.fit.cache, "verified", cached)

    def predict(torch, net, params, x):
        assert (net, params) == ("events", "scale") and not x.flags.writeable
        traces.append(int(x[0, 0]))
        return ((0.0, 0.0, 1.0), (0.0, 1.0, 0.0), (1.0, 0.0, 0.0))[int(x[0, 0]) - 1]

    monkeypatch.setattr(run.fit.model, "classify", predict)
    return obj


def _pair(scene):
    return [run.result(scene.root, None, i) for i in (1, 2)]


def _files(scene, rows):
    pins = []
    for name, row in zip(run.OUTPUTS, rows, strict=True):
        raw = encode(row)
        run.store.publish(scene.root / name, raw)
        pins.append(sha(raw))
    return pins


def test_full_roundtrip_preserves_absences_and_reverses_only_reads(scene):
    baseline = deepcopy(scene.bank.before)
    rows = _pair(scene)
    assert scene.traces == [
        ("fit", 1),
        ("cache", 1),
        1,
        2,
        3,
        ("fit", 2),
        ("cache", 2),
        3,
        2,
        1,
    ]
    assert scene.bank.before == baseline
    assert scene.bank.journey_rows == [dict(id="a"), dict(id="b")]
    doc = rows[0]["science"]
    assert doc["journey_rows"] == [
        dict(id="a", wn5=[0.0, 1.0, 0.0], wn6=(1.0, 0.0, 0.0)),
        dict(id="b", wn5=None, wn6=None),
    ]
    assert doc["observations"]["wn4v"] == [
        dict(probs=None),
        dict(probs=(0.0, 1.0, 0.0)),
    ]
    assert doc == rows[1]["science"]
    check = run.verify(scene.root, None, _files(scene, rows))
    assert check == dict(
        changed=False, discard=True, blockers=["loss"], production_authorized=False
    )
    assert scene.traces[:10] == scene.traces[10:]


@pytest.mark.parametrize(
    "change,reason",
    [
        ("transfer", "wn12r_bank"),
        ("input", "wn12r_matrices"),
        ("seal", "wn12r_link"),
        ("crop", "wn8v_steps"),
        ("missing", "wn12r_link"),
    ],
)
def test_transfer_fail_closed(scene, change, reason):
    if change == "transfer":
        scene.bank.split.windows = {"other"}
    elif change == "input":
        scene.values[1][:] = 1.0
    elif change == "seal":
        scene.seal = "0" * 64
    elif change == "crop":
        scene.bank.slots[0][3].resize(640, refcheck=False)
    elif change == "missing":
        scene.values.pop()
    with pytest.raises(Invalid, match=reason):
        run.result(scene.root, None, 1)


@pytest.mark.parametrize("field", ["source", "summary", "science", "replica", "extra"])
def test_even_a_new_pin_cannot_hide_different_observations(scene, field):
    rows = _pair(scene)
    rows[1][field] = None
    with pytest.raises(Invalid, match="wn12r_rebuild"):
        run.verify(scene.root, None, _files(scene, rows))


def test_compare_does_not_mask_probability_drift_or_bad_clocks(scene):
    rows = _pair(scene)
    rows[1]["science"]["journey_rows"][0]["wn6"] = (0.999, 0.0, 0.001)
    assert run.compare(rows)["blockers"] == ["loss", "order_changed"]
    with pytest.raises(Invalid, match="wn12r_order"):
        run.compare(rows[::-1])
    rows[0]["classifier_ms"]["p95"] = True
    with pytest.raises(Invalid, match="wn12r_cost"):
        run.compare(rows)
