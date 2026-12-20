"""Synthetic inputs only. No ASR model or household interface."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from experiment import Invalid
from hybrid_run import encode, sha
import delivery_ipa as run


def _pcm(n):
    a = np.arange(1280 * n, dtype="<i2") - 5
    pcm = np.frombuffer((a.astype("<f4") / np.float32(32768)).tobytes(), "<f4")
    return a, pcm


@pytest.fixture
def corpus(monkeypatch, tmp_path):
    root = tmp_path.resolve()
    root.chmod(0o700)
    pairs = [_pcm(n) for n in (1, 2, 3)]
    clips = [(sha(p.tobytes()), sha(raw.tobytes()), len(p)) for raw, p in pairs]
    keys = [k for k, _, _ in clips]
    pcm = {k: p for k, (_, p) in zip(keys, pairs, strict=True)}
    cases = {k: dict(classification=i) for i, k in enumerate("abc")}
    ledger = dict.fromkeys(cases)
    base = {k: dict(bits={}) for k in cases}
    layout = {
        k: dict(views=dict(left=dict(key=p), right=None))
        for k, p in zip(cases, keys, strict=True)
    }
    pin = sha(encode([cases, ledger, base, clips, list(layout.items())]))
    h = SimpleNamespace(
        root=root,
        pairs=pairs,
        keys=keys,
        cases=cases,
        ledger=ledger,
        base=base,
        pcm=pcm,
        layout=layout,
        visits=[],
        builds=[],
        pin=pin,
        current="a",
    )
    monkeypatch.setattr(run, "EVIDENCE", pin)
    monkeypatch.setattr(run, "COUNT", len(keys))
    monkeypatch.setattr(
        run.edges, "load", lambda root: (h.cases, h.ledger, h.base, h.pcm, h.layout)
    )
    monkeypatch.setattr(
        run, "_source", lambda root: ({}, dict(git=h.current, inputs=pin))
    )

    def engine(paths, threads, r):
        assert not paths and threads == 2
        r["runtime"] = dict(provider="CPUExecutionProvider", threads=threads)
        h.builds.append(threads)

        def read(raw):
            h.visits.append(sha(raw))
            return run.phonetic.ipa.Evidence(
                0.81, 0.7, 0.05, (0.01,) * len(run.phonetic.ipa.GAPS)
            )

        return read

    monkeypatch.setattr(run.phonetic.ipa, "Engine", engine)

    def score(c, b, m, a, z):
        assert list(c) == list(cases) == list(b) == list(m)
        masks = {
            k: a["readings"][k]["kept"]["selected"]
            and z["readings"][k]["kept"]["selected"]
            for k in keys
        }
        return dict(n=len(keys), kept=sum(masks.values()))

    monkeypatch.setattr(run.margins, "report", score)
    return h


def test_two_orders_include_every_clip_and_warmup(corpus, capsys):
    h = corpus
    plan = run.run(h.root, preflight=True)
    assert not h.visits and not (h.root / run.FOLDER).exists()
    seal = run.run(h.root)
    folder = h.root / run.FOLDER
    data = run._locked(folder / run.INDEX, seal)
    assert sha(encode(data["plan"])) == plan
    expected = [sha(a.tobytes()) for a, p in h.pairs]
    assert h.visits == [expected[0], *expected, expected[0], *expected[::-1]]
    assert run.main([str(h.root), "--verify", seal]) == 0
    assert capsys.readouterr().out == seal + "\n"
    assert h.builds == [2, 2]
    with pytest.raises(Invalid, match="ft67_new"):
        run.run(h.root)
    with pytest.raises(Invalid):
        run.run(h.root, verify="0" * 64)
    h.current = "b"
    with pytest.raises(Invalid, match="ft67_plan"):
        run.run(h.root, verify=seal)


@pytest.mark.parametrize(
    "change", "summary reverse direction clip digest decision schedule extra".split()
)
def test_resealed_report_still_needs_reconstruction(corpus, change):
    h = corpus
    seal = run.run(h.root)
    folder = h.root / run.FOLDER
    path = folder / run.INDEX
    data = run._locked(path, seal)
    k = h.keys[0]
    name = run.REPORT if change == "summary" else run.ORDERS[1]
    row = run._locked(folder / name, data["outputs"][name])
    if change == "summary":
        row["kept"] -= 1
    if change == "reverse":
        row["readings"].pop(k)
    if change == "direction":
        row["reverse"] = False
    if change == "clip":
        row["readings"][k]["pcm"] = "0" * 64
    if change == "digest":
        row["timing"]["pcm16_sequence_sha256"] = "3" * 64
    if change == "decision":
        row["readings"][k]["kept"]["selected"] = False
    if change == "schedule":
        data["plan"]["inputs"] = "0" * 64
    if change == "extra":
        (folder / "junk").touch()
    raw = encode(row)
    (folder / name).write_bytes(raw)
    data["outputs"][name] = sha(raw)
    path.write_bytes(encode(data))
    with pytest.raises(Invalid):
        run.run(h.root, verify=sha(encode(data)))
    assert h.builds == [2, 2]


@pytest.mark.parametrize(
    "change", "alias fpzero length order layout missing renamed mutable".split()
)
def test_pcm_or_label_change_prevents_inference(corpus, change, capsys):
    h = corpus
    key = h.keys[0]
    if change == "alias":
        h.pcm[key] = h.pcm[h.keys[1]]
    if change == "fpzero":
        h.pcm[key] = np.frombuffer(np.full(1280, -0.0, "<f4").tobytes(), "<f4")
    if change == "length":
        h.pcm[key] = np.frombuffer(h.pcm[key].tobytes()[:-4], "<f4")
    if change == "order":
        h.pcm = dict(reversed(h.pcm.items()))
    if change == "layout":
        h.layout["a"]["views"]["left"]["key"] = h.keys[2]
    if change == "missing":
        h.pcm.pop(key)
    if change == "renamed":
        h.cases["a"]["classification"] = 9
    if change == "mutable":
        h.pcm[key] = h.pcm[key].copy()
    assert run.main([str(h.root)]) == 1
    assert capsys.readouterr() == ("", "ft67_invalid\n")
    assert not h.visits and not (h.root / run.FOLDER).exists()


def test_final_inventory_check_is_required(corpus, monkeypatch):
    h = corpus
    original = run._metrics

    def mutate(*args):
        answer = original(*args)
        h.cases["a"]["classification"] = 6
        return answer

    monkeypatch.setattr(run, "_metrics", mutate)
    with pytest.raises(Invalid, match="ft67_inputs"):
        run.run(h.root)
    assert h.builds == [2, 2] and not (h.root / run.FOLDER).exists()


def test_readers_require_canonical_metadata(corpus):
    h = corpus
    folder = h.root / run.FOLDER
    seal = run.run(h.root)
    path = folder / run.INDEX
    raw = json.dumps(run._locked(path, seal), indent=1).encode()
    path.write_bytes(raw)
    with pytest.raises(Invalid, match="ft67_bytes"):
        run.run(h.root, verify=sha(raw))
