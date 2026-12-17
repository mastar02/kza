"""WN14-R. Synthetic bindings, both local read orders and reconstructed comparisons."""

from copy import deepcopy
import json
from types import SimpleNamespace as NS

import numpy as np
import pytest

from experiment import Invalid
from hybrid_run import encode, sha
import test_wake_fusion_score as fixture
import wake_fusion_run as r

ledger = fixture.ledger
PIN = "f" * 64


def test_frozen_lineage(monkeypatch):
    runner = r.source()
    assert runner["previous"] == r.events.source()
    assert runner["fit"] == r.fit.source()
    monkeypatch.setattr(r.score, "PRIMARY", "events")
    with pytest.raises(Invalid, match="wn14r_source"):
        r.source()


def test_fields_cover_full_denominator_and_historical_blanks(ledger, monkeypatch):
    bank, wn8 = ledger
    monkeypatch.setitem(r.TRANSFER, "turbo", wn8["semantic_sha256"])
    original = encode([bank.before, bank.journey_rows, wn8])
    first = next(j for part, j, *_ in bank.slots if part == "fj1")
    answer = fixture._candidate(bank, fj1=[(first, fixture.ON)])
    ready = r.votes._population(bank)
    outputs = [
        answer["journey_rows"][j]["wn6"]
        if part == "fj1"
        else tuple(answer["observations"][part][j]["probs"])
        for part, j, *_ in bank.slots
    ]
    result = r._views(bank, wn8, ready, outputs)
    assert encode(result) == encode(answer)
    assert encode([bank.before, bank.journey_rows, wn8]) == original
    assert sum(v is None for v in r.score._vectors(result)) == 173


@pytest.fixture
def small(monkeypatch):
    pairs, slots, bindings = [], [], []
    for i, t in enumerate((12, 16, 12, 20)):
        x = np.full((t, 1280), i, dtype="<f4")
        p = np.zeros((t - 1, 41), dtype="<f4")
        p[:, i] = 1
        x.flags.writeable = p.flags.writeable = False
        pairs.append((x, p))
        slots.append(("ba15", i, str(i) * 64, range(t * 320)))
        bindings.append(["ba15", i, str(i) * 64, t, sha(x.astype("<f2")), sha(p)])
    bank = NS(slots=slots)
    seals = dict(r.TRANSFER, paired=sha(encode(bindings)))
    monkeypatch.setattr(r, "TRANSFER", seals)
    monkeypatch.setattr(r.events, "N", 4)
    monkeypatch.setattr(r.votes, "_population", lambda b: {} if b is bank else None)
    asked = []

    def infer(torch, net, params, pair):
        assert (torch, net, params) == ("cpu", 11, 22)
        i = int(pair[0][0, 0])
        asked.append(i)
        p = fixture._vote(i / 4, 0.0)
        return dict.fromkeys(r.score.RULES, p)

    monkeypatch.setattr(r.fit.model, "classify", infer)
    monkeypatch.setattr(r, "_views", lambda b, p, r, answers: answers)
    monkeypatch.setattr(r.score, "summarize", lambda b, a, c, d: sha(encode(d)))
    return NS(
        args=("cpu", (11, 22), bank, pairs, seals, (1, 2)),
        asked=asked,
        xs=pairs,
        slots=slots,
    )


def test_same_canonical_decisions_opposite_reads(small):
    left = r._evaluate(*small.args, False)
    right = r._evaluate(*small.args, True)
    assert small.asked == [0, 1, 2, 3, 3, 2, 1, 0]
    assert left[:2] == right[:2] and left[2]["n"] == right[2]["n"] == 4
    assert left[0]["both"] == [fixture._vote(i / 4, 0.0) for i in range(4)]


@pytest.mark.parametrize(
    "fault",
    ["position", "chars", "turbo", "slot", "clock", "mutable", "missing", "votes"],
)
def test_no_one_sided_rebinding_or_partial_votes(small, monkeypatch, fault):
    xs = small.xs
    if fault == "position":
        xs[0], xs[2] = xs[2], xs[0]
    elif fault == "chars":
        xs[0] = (xs[0][0], xs[2][1])
    elif fault == "turbo":
        xs[0] = (xs[2][0], xs[0][1])
    elif fault == "slot":
        small.slots[0] = ("ba15", 2, *small.slots[0][2:])
    elif fault == "clock":
        xs[0] = xs[1]
    elif fault == "mutable":
        xs[0][1].flags.writeable = True
    elif fault == "missing":
        xs.pop()
    elif fault == "votes":
        monkeypatch.setattr(r.fit.model, "classify", lambda *_: {"both": fixture.ON})
    with pytest.raises(Invalid):
        r._evaluate(*small.args, True)


def _row(i):
    return dict(
        replica=i,
        science=dict(test=i * 0.0),
        summary=dict(discard=False, blockers=[]),
        classifier_ms=dict(n=2567, p50=i, p95=10, p99=20),
        rss_kib=i * 1024,
    )


def test_prior_reads_both_sealed_results_and_rejects_wrong_references(
    tmp_path, monkeypatch
):
    root = tmp_path.resolve()
    root.chmod(0o700)
    previous = {"synthetic": True}
    runner = {"previous": previous}
    before = [dict(science={"semantic_sha256": r.TRANSFER["turbo"]}) for _ in (1, 2)]
    monkeypatch.setattr(
        r.events, "_prior", lambda x, y: before if (x, y) == (root, previous) else None
    )

    def write(bad=None):
        pins = []
        for i, name in enumerate(r.events.OUTPUTS, 1):
            row = dict(
                _row(i),
                schema="nexa-synthetic-wn12-transfer-v1",
                git=r.ORIGINAL,
                production_authorized=False,
                independent_validation=False,
                physical_actions_measured=False,
                synthetic_only=True,
                transfer_agenda=r.events.old.TRANSFER,
                weights=r.events.WEIGHTS,
                trained_by=r.events.TRAINER,
                fit=r.events.TRAIN,
                cache=r.events.TRANSFER,
                before=r.events.PRIOR,
                source=previous,
                science=before[i - 1]["science"],
            )
            if bad and i == 2:
                row.update(bad)
            raw = encode(row)
            (root / name).write_bytes(raw)
            (root / name).chmod(0o600)
            pins.append(sha(raw))
        monkeypatch.setattr(r, "PRIOR", tuple(pins))

    write()
    assert r._prior(root, runner) == [(x["science"], x["science"]) for x in before]
    for bad in (
        {"replica": True},
        {"production_authorized": True},
        {"source": {}},
        {"weights": "f" * 64},
        {"synthetic_only": False},
        {"different": True},
    ):
        write(bad)
        with pytest.raises(Invalid, match="wn14r_"):
            r._prior(root, runner)


@pytest.mark.parametrize(
    "fault", ["clean", "different", "rebuild", "rss", "timing", "missing", "order"]
)
def test_rebuild_twice_and_recheck_receipts(tmp_path, monkeypatch, fault):
    root = tmp_path.resolve()
    root.chmod(0o700)
    pins = []
    rows = []
    for i, name in enumerate(r.OUTPUTS, 1):
        row = _row(i)
        if i == 2:
            if fault == "different":
                row["science"]["test"] = 1.0
            elif fault == "rss":
                row["rss_kib"] = True
            elif fault == "timing":
                row["classifier_ms"]["n"] = 2566
        rows.append(deepcopy(row))
        raw = encode(row)
        r.store.publish(root / name, raw)
        pins.append(sha(raw))
    seen = []

    def result(d, t, i, f):
        assert (d, t, f) == (root, "cpu", PIN)
        seen.append(i)
        if i == 2 and fault == "missing":
            (root / r.OUTPUTS[0]).unlink()
        if i == 2 and fault == "rebuild":
            rows[1]["science"]["test"] = 1.0
        rows[i - 1]["rss_kib"] = 999
        rows[i - 1]["classifier_ms"]["p50"] = 0.5
        return rows[i - 1]

    monkeypatch.setattr(r, "result", result)
    if fault in {"clean", "different"}:
        res = r.verify(root, "cpu", PIN, pins)
        assert seen == [1, 2]
        assert res["production_authorized"] is False
        assert res["discard"] is res["changed"] is (fault == "different")
    else:
        if fault == "order":
            pins.reverse()
        with pytest.raises((Invalid, OSError)):
            r.verify(root, "cpu", PIN, pins)


def test_cli_never_includes_private_exception_details(tmp_path, monkeypatch, capsys):
    root = tmp_path.resolve()
    root.chmod(0o700)

    def fail(*args):
        raise RuntimeError("secret")

    monkeypatch.setattr(r, "result", fail)
    monkeypatch.setattr(r.fit.base.base, "runtime", lambda: "cpu")
    args = [str(root), "--fit", PIN, "--replica", "1"]
    prev = r.os.umask(0o077)
    try:
        assert r.main(args) == 1
        assert capsys.readouterr().err == "wn14r_failed\n"
        monkeypatch.setattr(r, "result", lambda *_: _row(1))
        assert r.main(args) == 0
        assert capsys.readouterr().out.strip() == sha(encode(_row(1)))
        assert json.loads((root / r.OUTPUTS[0]).read_bytes()) == _row(1)
        assert r.main(args) == 1
        assert capsys.readouterr().err == "wn14r_occupied\n"
    finally:
        r.os.umask(prev)
