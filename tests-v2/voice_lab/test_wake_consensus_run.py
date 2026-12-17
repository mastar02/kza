"""Synthetic offline checks of the WN11 join, with no weights or real archives."""

from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

from experiment import Invalid
from hybrid_run import encode, sha
from test_wake_complete_score import OFF, ON, REJECT
import test_wake_literal_score as fixtures
import wake_consensus_run as run

enc, lit = run.enc, run.lit
sample, grid = fixtures.sample, fixtures.grid
VOTES = (ON, OFF, REJECT)


def _index(root, bank, i, frames):
    directory = enc.cache._folder(root, "transfer", i)
    directory.mkdir(mode=0o700)
    n = len(frames)
    sample = [4500, 60, 0]
    blob = enc.cache._report(
        enc.fit.CACHED_BY,
        enc.cache.source(),
        {},
        bank.inventory(),
        i,
        frames,
        dict(before=sample, ready=sample, load_ms=2.0),
        dict(
            rss_kib=1,
            encode_ms=dict(n=n, p50=1, p95=2, p99=3),
            samples=[[k, sample] for k in (*range(0, n, 10), n)],
        ),
    )
    run.store.publish(directory / enc.cache.REPORT, blob)
    return sha(blob)


def _save(root, names, rows):
    raw = [encode(r) for r in rows]
    for file, data in zip(names, raw, strict=True):
        run.store.publish(root / file, data)
    return tuple(map(sha, raw))


def test_cli_full_grid_real_bind_and_previous_scores(
    grid, tmp_path, monkeypatch, capsys
):
    """Exercise native report writers, both real comparisons and the real join."""
    root = tmp_path.resolve()
    root.chmod(0o700)
    bank, *_ = grid
    monkeypatch.setattr(run.exp, "source", lambda: dict(git="1" * 40))
    monkeypatch.setattr(lit, "source", lambda root: dict(cache=lit.cache.source()))
    agenda = sha(encode(bank.inventory()))
    monkeypatch.setattr(enc, "TRANSFER", agenda)
    monkeypatch.setattr(lit.cache, "AGENDA", agenda)
    monkeypatch.setattr(lit.prior.old.fit.base, "runtime", lambda: "cpu")
    for f in (lit.prior.old.fit, lit.prior.fit):
        monkeypatch.setattr(f, "files", lambda *_: {})
    nets = (("dummy", ("net",)), bank.split.exposures, bank.split.windows)
    monkeypatch.setattr(lit.journey, "_nets", lambda *_: nets)
    monkeypatch.setattr(enc, "_models", lambda *_: nets)
    monkeypatch.setattr(enc, "_unchanged", lambda *_: None)
    monkeypatch.setattr(lit.cache, "_end", lambda *_: None)

    frames, features, old, wn8 = [], [], [], []
    obs = deepcopy(bank.before)
    rows = [dict(r, wn5=None, wn6=None) for r in bank.journey_rows]
    for k, (part, j, pin, clip) in enumerate(bank.slots):
        frames.append([part, j, pin, len(clip) // 320, sha(encode(k))])
        x = np.zeros((lit.cache.front.char.steps(len(clip)), 41), dtype="<f4")
        x[:, k % 3] = 1
        x.setflags(write=False)
        features.append(x)
        p8 = VOTES[(k + 1) % 3]
        wn8.append(p8)
        if part == "fj1":
            old.append(OFF)
            rows[j].update(wn5=OFF, wn6=p8)
        else:
            old.append(tuple(bank.before[part][j]["probs"]))
            obs[part][j]["probs"] = p8
    indices = tuple(_index(root, bank, i, frames) for i in (1, 2))
    monkeypatch.setattr(run, "INDEX", indices)
    encoder_seal = sha(encode(frames))
    science = dict(
        semantic_sha256=encoder_seal,
        ready=enc.votes._population(bank),
        observations=obs,
        journey_rows=rows,
        pairs=lit.prior.pairs.compare(bank.before, obs),
        journey=lit.journey.score.summarize(bank.cases, rows),
    )
    times = {k: dict(n=n, p50=1, p95=2, p99=3) for k, n in enc.votes._STAGES.items()}
    monkeypatch.setattr(
        enc.cache, "verified", lambda *a, **kw: (bank, (), encoder_seal)
    )
    monkeypatch.setattr(enc.votes, "evaluate", lambda *a, **kw: (science, times))
    receipts = enc._receipts(("a" * 64, "b" * 64), indices, "c" * 64)
    w8 = [enc.result(root, "cpu", i, receipts) for i in (1, 2)]
    monkeypatch.setattr(run, "ENCODER", _save(root, enc.OUTPUTS, w8))

    # WN9's genuine binding sees a full synthetic posterior matrix per slot.
    def mel(torch, model, clip, costs):
        costs["mel"].append(1)
        costs["baseline"].append(1)
        return OFF

    monkeypatch.setattr(lit.journey, "_baseline", mel)
    monkeypatch.setattr(
        lit.lexicon, "masses", lambda x: fixtures._mass(int(x[0].argmax()))
    )
    monkeypatch.setattr(
        lit.prior.fit.model, "classify", lambda torch, net, x: VOTES[x[0].argmax()]
    )
    seal = sha(encode(lit.cache._blocks(bank.slots, features)[1]))
    ctc = []
    for i in (1, 2):
        folder = lit.cache._folder(root, i)
        folder.mkdir(mode=0o700)
        run.store.publish(folder / lit.cache.INDEX, encode(i))
        ctc.append(sha(encode(i)))
    orders = []

    def verified(root, pins, producer, *, replica):
        assert list(pins) == ctc and producer == lit.CACHED_BY
        orders.append(replica)
        return bank, features, seal

    monkeypatch.setattr(lit.cache, "verified", verified)
    records, groups, fj, _ = lit._predictions("cpu", nets[0], bank, features, False)
    a = dict(observations=groups, pairs=lit.prior.pairs.compare(bank.before, groups))
    b = lit.journey.score.summarize(bank.cases, fj)
    monkeypatch.setattr(lit, "_references", lambda *_: [a, b])
    w9 = [lit.result(root, "cpu", i, ctc) for i in (1, 2)]
    monkeypatch.setattr(run, "LITERAL", _save(root, lit.OUTPUTS, w9))

    # Only the CLI may read the fake receipts. No new encoder inference.
    monkeypatch.setattr(enc.votes, "evaluate", lambda *_: pytest.fail("inference"))
    expected = run.score.summarize(
        bank, old, [r[6] for r in records], wn8, [r[5] for r in records]
    )
    orders.clear()
    args = [str(root), "--wn8", *run.ENCODER, "--wn9", *run.LITERAL]
    assert run.main(args) == 0
    pin = capsys.readouterr().out.strip()
    raw = run.store.locked(root / run.OUTPUT, pin)
    report = run.store.record(raw, "bad")
    assert encode(report) == raw
    assert report["after"] == expected
    assert report["before"]["wn8"] == enc.compare(w8)
    assert report["before"]["wn9"]["blockers"] == w9[0]["metrics"]["blockers"]
    assert report["decisions_sha256"] == expected["decisions_sha256"]
    assert report["summary_sha256"] == sha(encode(expected))
    assert report["discard"] is True and report["blockers"] == expected["blockers"]
    assert (
        not report["production_authorized"] and not report["physical_actions_measured"]
    )
    c = next(iter(bank.cases.values()))
    assert all(t.encode() not in raw for t in (c["id"], c["text"], bank.slots[0][2]))
    assert run.main([*args, "--verify", pin]) == 0
    assert capsys.readouterr().out.strip() == pin
    assert orders == [1, 2, 1, 2]
    assert run.main(args) == 2 and capsys.readouterr().err.strip() == "wn11r_occupied"
    assert run.main([*args, "--verify", "a" * 64]) == 2
    assert orders == [1, 2, 1, 2]

    # A correctly signed but inconsistent proof must still fail its own checks.
    drift = deepcopy(science)
    drift["journey_rows"][1]["wn5"] = (0.0, 1.0, 0.0)
    with pytest.raises(Invalid, match="wn11r_fj"):
        run._encoder(root, 1, bank, drift, fj)
    drift = deepcopy(science)
    drift["pairs"]["arms"]["alone"]["blockers"] = ["invented"]
    with pytest.raises(Invalid, match="wn11r_encoder"):
        run._encoder(root, 1, bank, drift, fj)
    drift = deepcopy(science)
    drift["journey_rows"].pop(0)
    with pytest.raises(Invalid, match="wn11r_fj"):
        run._encoder(root, 1, bank, drift, fj)
    changed = dict(w9[0], decisions_sha256="0" * 64)
    with pytest.raises(Invalid, match="wn11r_literal"):
        run._pass(root, "cpu", 1, w8[0], changed)
    w8[0]["production_authorized"] = True
    changed_raw = encode(w8[0])
    (root / enc.OUTPUTS[0]).write_bytes(changed_raw)
    with pytest.raises(Invalid, match="ac7_seal"):
        run._recheck(root, ctc)
    monkeypatch.setattr(run, "ENCODER", (sha(changed_raw), run.ENCODER[1]))
    with pytest.raises(Invalid, match="wn11r_header"):
        run._receipts(root, run._source(root), "wn8")


@pytest.mark.parametrize(
    "bad",
    [
        "position",
        "order",
        "missing",
        "key",
        "bool",
        "steps",
        "digest",
        "part",
        "replica",
    ],
)
def test_index_rejects_even_resealed_links(tmp_path, monkeypatch, bad):
    root = tmp_path.resolve()
    inv = dict(count=2)
    bank = SimpleNamespace(
        inventory=lambda: inv,
        slots=[("ba15", 0, "1" * 64, range(2560)), ("fj1", 6, "2" * 64, range(3840))],
    )
    frames = [
        [part, j, pin, len(clip) // 320, "3" * 64] for part, j, pin, clip in bank.slots
    ]
    if bad == "position":
        frames[1][1] = 1
    elif bad == "order":
        frames.reverse()
    elif bad == "missing":
        frames.pop()
        inv["count"] = 1
    elif bad == "part":
        frames[0][0] = "wn4v"
    elif bad == "replica":
        pass
    else:
        key, value = {
            "key": (2, "4" * 64),
            "bool": (1, False),
            "steps": (3, 9),
            "digest": (4, "aa"),
        }[bad]
        frames[0][key] = value
    replica = 2 if bad == "replica" else 1
    pin = _index(root, bank, replica, frames)
    if replica == 2:
        enc.cache._folder(root, "transfer", 2).rename(
            enc.cache._folder(root, "transfer", 1)
        )
    monkeypatch.setattr(enc, "TRANSFER", sha(encode(inv)))
    monkeypatch.setattr(run, "INDEX", (pin, "f" * 64))
    with pytest.raises(Invalid, match="wn11r_index|wn5_pin"):
        run._index(root, 1, bank)


@pytest.mark.parametrize(
    "a,b",
    [
        (run.LITERAL, run.ENCODER),
        (run.ENCODER[::-1], run.LITERAL),
        (run.ENCODER, run.LITERAL[::-1]),
        ((run.ENCODER[0],) * 2, run.LITERAL),
        (run.ENCODER, run.LITERAL[:1]),
        (run.ENCODER, ("1" * 64, "2" * 64)),
    ],
)
def test_cli_digests_fix_families_and_order_before_loading(tmp_path, monkeypatch, a, b):
    root = tmp_path.resolve()
    root.chmod(0o700)
    monkeypatch.setattr(run, "result", lambda *_: pytest.fail("late check"))
    with pytest.raises(Invalid):
        run.run(root, a, b)
    assert not (root / run.OUTPUT).exists()


def test_reconstruction_is_required_even_when_digest_matches(
    tmp_path, monkeypatch, capsys
):
    root = tmp_path.resolve()
    root.chmod(0o700)
    args = [str(root), "--wn8", *run.ENCODER, "--wn9", *run.LITERAL]
    monkeypatch.setattr(run, "result", lambda *_: dict(discard=True))
    raw = encode(dict(discard=1))  # Equal with Python's ==, different canonical bytes.
    run.store.publish(root / run.OUTPUT, raw)
    assert run.main([*args, "--verify", sha(raw)]) == 2
    assert capsys.readouterr().err.strip() == "wn11r_output"
    assert run.store.locked(root / run.OUTPUT) == raw

    def bad(*_):
        raise Invalid("wn11r_literal private_canary")

    monkeypatch.setattr(run, "result", bad)
    assert run.main([*args, "--verify", sha(raw)]) == 2
    captured = capsys.readouterr()
    assert captured.out == "" and captured.err.strip() == "wn11r_failed"


@pytest.mark.parametrize(
    "field,other", [("decisions_sha256", "2" * 64), ("discard", 1), ("blockers", [])]
)
def test_rejects_different_order_even_when_decisions_or_totals_match(
    monkeypatch, field, other
):
    monkeypatch.setattr(run.exp, "source", lambda: {})
    monkeypatch.setattr(run, "_source", lambda *_: {})
    monkeypatch.setattr(run, "_receipts", lambda *_: [{}, {}])
    monkeypatch.setattr(enc, "compare", lambda *_: {"changed": False})
    monkeypatch.setattr(lit, "_compare", lambda *_: "0" * 64)
    monkeypatch.setattr(lit.prior.old.fit.base, "runtime", lambda: "cpu")
    base = dict(decisions_sha256="1" * 64, blockers=["risk"], discard=True)
    monkeypatch.setattr(
        run, "_pass", lambda root, t, i, *_: base if i == 1 else base | {field: other}
    )
    with pytest.raises(Invalid, match="wn11r_order"):
        run.result(None)
