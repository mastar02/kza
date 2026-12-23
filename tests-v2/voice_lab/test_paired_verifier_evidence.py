"""A campaign cannot be reconstructed from projected decisions or one pass."""

from itertools import product
from pathlib import Path

import pytest

from experiment import Invalid
from hybrid_run import encode, sha
import paired_verifier_evidence as proof
import paired_verifier_score as score
import test_paired_verifier_score as projected

fixture = projected.fixture


def write(path, raw):
    path.write_bytes(raw)
    path.chmod(0o600)


@pytest.fixture
def archive(tmp_path, fixture, monkeypatch):
    root = tmp_path.resolve()
    root.chmod(0o700)
    target = root / "historical"
    folder = root / proof.ARCHIVE
    folder.mkdir(mode=0o700)
    rows, answers, columns = projected.complete(fixture)
    raw = projected.source(monkeypatch, rows)
    write(root / "hp1037-a.json", raw)
    receipts = {
        "forward": b"first 100\nsecond 200\n",
        "reverse": b"second 201\nfirst 103\n",
    }
    seals = {}
    for order, data in receipts.items():
        name, _ = proof.RECEIPTS[order]
        write(root / name, data)
        seals[order] = (name, sha(data))
    monkeypatch.setattr(proof, "RECEIPTS", seals)
    files = {}
    for parts in product(proof.ORDERS, proof.VIEWS, proof.VIEWS):
        name = "-".join(parts) + ".jsonl"
        files[name] = encode(list(parts))
        write(folder / name, files[name])
    inputs = {k: sha(k.encode()) for k in files}
    index = dict(
        schema="hp1043-v1",
        synthetic_only=True,
        ft63=proof.FT63,
        hp=proof.GENERATOR,
        house=proof.HOUSE,
        bank=sha(raw),
        verifier={o: s for o, (_, s) in seals.items()},
        inputs=inputs,
        outputs={k: sha(v) for k, v in files.items()},
    )
    write(folder / "index.json", encode(index))
    monkeypatch.setattr(proof, "INDEX", sha(encode(index)))
    monkeypatch.setattr(proof, "_origin", lambda scorer: "a" * 40)
    calls = []

    def replay(path, binary, pin, source, readings, *, stored):
        assert (path, binary, pin, source) == (root, target, proof.HOUSE, raw)
        assert readings == receipts and stored == files
        calls.append(pin)
        return rows, answers, files.copy(), inputs.copy(), columns

    monkeypatch.setattr(proof.replay, "replay", replay)
    return root, target, calls, index


def test_public_report_reopens_all_inputs_and_exposes_only_aggregates(archive):
    root, binary, calls, _ = archive
    out = score.report(root, binary)
    assert calls == [proof.HOUSE]
    assert out["evidence"]["index"] == proof.INDEX
    assert out["evidence"]["evaluator"] == "a" * 40
    assert out["evidence"]["generator"] == proof.GENERATOR
    assert {o: d["sha256"] for o, d in out["evidence"]["verifier"].items()} == {
        o: pin for o, (_, pin) in proof.RECEIPTS.items()
    }
    assert out["synthetic_only"] and not out["production_authorized"]
    assert out["n"] == 65 and len(out["cells"]) == 9
    assert not any(
        s in encode(out) for s in (b"private-", b"first 103", b"synthetic 2")
    )


@pytest.mark.parametrize(
    "change",
    [
        "reverse",
        "swap",
        "timing",
        "projection",
        "bank",
        "index",
        "extra",
        "missing",
        "permissions",
        "link",
    ],
)
def test_wrong_seal_fails_before_replay(archive, change):
    root, binary, calls, index = archive
    folder = root / proof.ARCHIVE
    fw, rv = (root / proof.RECEIPTS[k][0] for k in proof.ORDERS)
    first, second, *_ = sorted(proof.FILES)
    if change == "reverse":
        write(rv, b"".join(reversed(fw.read_bytes().splitlines(keepends=True))))
    elif change == "swap":
        left, right = fw.read_bytes(), rv.read_bytes()
        write(fw, right)
        write(rv, left)
    elif change == "timing":
        write(fw, fw.read_bytes().replace(b"100", b"101"))
    elif change == "projection":
        write(folder / first, (folder / second).read_bytes())
    elif change == "bank":
        write(root / "hp1037-a.json", b"{}")
    elif change == "index":
        write(folder / "index.json", encode(index | dict(hp="0" * 40)))
    elif change == "extra":
        write(folder / "new.jsonl", b"[]")
    elif change == "missing":
        (folder / first).rename(root / first)
    elif change == "permissions":
        fw.chmod(0o644)
    else:
        fw.rename(root / "renamed")
        fw.symlink_to(root / "renamed")
    with pytest.raises(Invalid):
        score.report(root, binary)
    assert not calls


@pytest.mark.parametrize(
    "field",
    [
        "ft63",
        "hp",
        "house",
        "bank",
        "inputs",
        "outputs",
        "verifier",
        "synthetic_only",
        "schema",
    ],
)
def test_wrong_context_even_if_new_index_digest_is_trusted(archive, field, monkeypatch):
    root, binary, calls, index = archive
    raw = encode(index | {field: None})
    write(root / proof.ARCHIVE / "index.json", raw)
    monkeypatch.setattr(proof, "INDEX", sha(raw))
    with pytest.raises(Invalid, match="hp1064_index"):
        score.report(root, binary)
    assert not calls


@pytest.mark.parametrize("change", ["inputs", "outputs", "receipt", "head"])
def test_reject_changed_state_during_replay(archive, change, monkeypatch):
    root, binary, calls, _ = archive
    original = proof.replay.replay

    def altered(*args, **kwargs):
        result = original(*args, **kwargs)
        if change in {"inputs", "outputs"}:
            mapping = result[3 if change == "inputs" else 2]
            keys = list(mapping)
            mapping[keys[0]] = mapping[keys[1]]
        elif change == "receipt":
            write(root / proof.RECEIPTS["forward"][0], b"changed")
        else:
            monkeypatch.setattr(proof, "_origin", lambda scorer: "b" * 40)
        return result

    monkeypatch.setattr(proof.replay, "replay", altered)
    with pytest.raises(Invalid):
        score.report(root, binary)
    assert calls == [proof.HOUSE]


def test_refuse_to_use_the_evaluator_itself_as_the_historical_checkout():
    assert Path(proof.__file__).parent == proof.replay.echo.exp.LAB
    with pytest.raises(Invalid, match="hp1064_origin"):
        proof._origin(score.__file__)
