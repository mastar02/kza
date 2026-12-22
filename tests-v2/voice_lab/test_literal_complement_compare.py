"""WN15-Q: synthetic metadata, silence and tiny sealed CPU receipts, no model."""

from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
import stat

import numpy as np
import pytest

from experiment import Invalid
from hybrid_run import encode, sha
from literal_complement import Bank, Wave
import literal_complement_ba as ba
import literal_complement_collect as f
import literal_complement_compare as q
import literal_complement_score as score
from test_literal_complement_collect import ORIGINAL, WK482, _sources
from test_literal_complement_score import _ba15, _give

CANARY = "synthetic-private-marker"
BLOCKS = [f"case-{i}={i:064x}" for i in range(16)]


@pytest.fixture
def root(tmp_path, monkeypatch):
    path = tmp_path.resolve()
    path.chmod(0o700)

    def git(cmd):
        assert cmd[:3] == ["git", "-C", str(Path(q.__file__).resolve().parents[2])]
        return "1" * 40 if cmd[3] == "rev-parse" else ""

    monkeypatch.setattr(q.exp, "version", git)
    return path


@pytest.fixture
def ba15(root, monkeypatch):
    batch = _ba15()
    _give(batch, 0)
    cell = dict(
        score=score.summarize("ba15", *batch),
        observations_sha256="e" * 64,
        votes_sha256="c" * 64,
    )
    pairs = {k: {a: deepcopy(cell) for a in q.ARMS["ba15"]} for k in q.ORDERS}

    def check(path):
        assert root == path
        return pairs

    monkeypatch.setattr(ba, "verified", check)
    return pairs


def _bank(n, variant):
    waves = [
        Wave(*x, "unpublished", False, 0, None, None, None)
        for x in score._population("fj1", n)
    ]
    pcm = [np.frombuffer(bytes(4 * m), "<f4") for m in (3840, 5120, 6400)]
    pcm.sort(key=sha)
    slots = [(sha(x), len(x)) for x in pcm]
    by_size = {m: k for k, (_, m) in enumerate(slots)}

    def add(i, m, text):
        slot = by_size[m]
        waves[i] = replace(
            waves[i],
            status="complete",
            samples=m,
            slot=slot,
            pcm_sha256=slots[slot][0],
            first=text,
        )

    off = next(
        (i for i, w in enumerate(waves) if w.literal and w.expected == "off_light"), 0
    )
    add(off, 5120, "Nexa, apagá")
    add(-1, 6400, CANARY)
    add(-2, 3840, None)
    reverse = waves.copy()
    if variant == "text":
        reverse[-1] = replace(waves[-1], first=CANARY + "!")
    if variant == "control":
        assert waves[-1].control
        reverse[-1] = replace(waves[-1], first="Nexa, la luz")
    if variant == "cut":
        reverse[off] = replace(waves[off], cut=True)
    if variant == "swap":
        other = off + 1
        assert waves[off].expected == waves[other].expected and waves[other].literal
        reverse[other] = replace(waves[off], index=waves[other].index)
        reverse[off] = replace(waves[other], index=waves[off].index)
    return Bank(waves, reverse, slots, pcm, "b" * 64)


def _bound(bank, blocks, pair):
    specs = f.inputs.lp5._specs(blocks)
    return replace(bank, seal=f.inputs._seal(pair[1], specs, {}, bank))


def _fixture(root, monkeypatch, nblocks=16, variant=None, *, pair=ORIGINAL):
    blocks = BLOCKS[:nblocks]
    bank = _bound(_bank(q.SIZES[nblocks], variant), blocks, pair)
    calls = []
    _sources(monkeypatch, *pair)
    monkeypatch.setattr(f.reader, "source", lambda: f.READER)

    def load(path, specs):
        assert (path, specs) == (root, blocks)
        calls.append("load")
        return bank

    def check(path, specs, received):
        assert (path, specs) == (root, blocks) and received is bank
        calls.append("recheck")

    monkeypatch.setattr(f.inputs, "load", load)
    monkeypatch.setattr(f.inputs, "recheck", check)
    # Keep the WN15-R verifier, fingerprints and canonical timing checks real.
    identity, slots = f.reader._identity(bank)
    pins = []
    for i in (1, 2):
        rows = []
        for k in f.reader.reader._order(len(slots), i):
            key, m = slots[k]
            if m < 5120:
                rows.append([k, key, m, None, None, None])
                continue
            vote = [2, 3] if m == 5120 or variant == "control" else [0, 0]
            if variant == "vote" and m == 6400 and i == 2:
                vote = [1, 1]
            rows.append([k, key, m, vote, m * 1000, 1000])
        proc = dict(elapsed_ns=20_000_000, cpu_ns=5000, rss_before_kib=500, rss_kib=520)
        body, _ = f.reader._receipt(identity, slots, i, rows, proc)
        q.store.publish(f.reader._path(root, bank, i), body)
        pins.append(sha(body))
    return bank, dict(blocks=blocks, reviews=pins), calls


def _open(path, pin):
    raw = q.store.locked(path, pin)
    doc = json.loads(raw)
    assert raw == encode(doc)
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert doc["synthetic_only"] and not doc["production_authorized_by_report"]
    assert all(x not in raw for x in (b"Nexa", CANARY.encode(), b'"rows"', b'"first"'))
    return doc


def test_ba15_cli_exact_pin_no_replacement_and_rebuild(root, ba15, capsys):
    args = [str(root), "--ba15"]
    assert q.main(args) == 0
    stream = capsys.readouterr()
    pin = stream.out.strip()
    assert not stream.err and stream.out == pin + "\n" and q._pin(pin)
    out = root / "wn15-ba15.json"
    doc = _open(out, pin)
    assert doc["inputs"]["prior"] == ba.VERIFY
    assert doc["passes"] == ba15 and not doc["discard"]
    assert set(doc["comparisons"]) == set(q.ARMS["ba15"])
    assert (
        q.main(args + ["--verify", pin]) == 0 and capsys.readouterr().out == pin + "\n"
    )
    with pytest.raises(Invalid, match="wn15q_new"):
        q.evaluate(root, ba15=True)
    ba15["reverse"]["veto"]["votes_sha256"] = "9" * 64
    with pytest.raises(Invalid, match="wn15q_drift"):
        q.evaluate(root, ba15=True, verify=pin)
    assert _open(out, pin) == doc


def test_no_ba15_arm_can_cancel_another(root, ba15):
    batch = _ba15()
    _give(batch, 0)
    _give(batch, 48)
    ba15["reverse"]["observe"]["score"] = score.summarize("ba15", *batch)
    pin = q.evaluate(root, ba15=True)
    doc = _open(root / "wn15-ba15.json", pin)
    assert doc["discard"] and doc["blockers"] == [
        "control_positive",
        "decisions_order",
        "score_order",
    ]
    assert not doc["comparisons"]["veto"]["blockers"]
    assert not doc["passes"]["forward"]["observe"]["score"]["discard"]


@pytest.mark.parametrize("pair", [ORIGINAL, WK482])
@pytest.mark.parametrize("size", [142, 222, 1204])
def test_canonical_fj_receipts_per_wave_and_partial_veto(
    root, monkeypatch, ba15, size, pair
):
    n = {142: 2, 222: 3, 1204: 16}[size]
    bank, kwargs, calls = _fixture(root, monkeypatch, n, pair=pair)
    pin = q.evaluate(root, **kwargs)
    path = root / f"wn15-fj1-{size}.json"
    doc = _open(path, pin)
    assert doc["discard"] is (size != 1204)
    assert ("partial_inventory" in doc["blockers"]) is (size != 1204)
    assert doc["inputs"]["bank"] == bank.seal
    assert doc["inputs"]["inputs_source"] == pair[1]
    assert doc["inputs"]["reader_source"] == f.READER
    assert doc["inputs"]["reviews"] == kwargs["reviews"]
    assert doc["inputs"]["blocks"] == [b.split("=")[1] for b in BLOCKS[:n]]
    assert doc["changed_slots"] == 0 and all(
        doc["comparisons"]["solo"]["same"].values()
    )
    for order in q.ORDERS:
        entry = doc["passes"][order]["solo"]
        waves = getattr(bank, order)
        assert entry["votes_sha256"] == sha(
            encode(
                [[w.index, {5120: [2, 3], 6400: [0, 0]}.get(w.samples)] for w in waves]
            )
        )
        assert entry["observations_sha256"] == sha(
            encode(
                [
                    [w.index, w.status, w.cut, w.samples, w.pcm_sha256, w.first]
                    for w in waves
                ]
            )
        )
        assert entry["score"]["waves"] == size
        timing = doc["timings"][order]
        assert timing["total"]["ms"] == dict(n=2, p50=5.12, p95=6.4, p99=6.4)
        assert timing["warm"]["ms"]["n"] == 1 and timing["cold_includes_preparation"]
        assert (
            timing["process"]["rss_kib"] == 520 and timing["counts"]["too_short"] == 1
        )
    assert doc["timings"]["forward"]["cold_ns"] != doc["timings"]["reverse"]["cold_ns"]
    assert not any(key.encode() in path.read_bytes() for key, _ in bank.slots)
    assert q.evaluate(root, verify=pin, **kwargs) == pin
    assert calls == ["load", "recheck"] * 2
    ref = _open(root / "wn15-ba15.json", q.evaluate(root, ba15=True))
    assert q.discard(ref, doc) is (size != 1204)
    assert q.discard(ref) and q.discard(fj1=doc) and q.discard(doc, ref)
    doc.update(discard=False, blockers=[])
    assert q.discard(ref, doc) is (size != 1204)
    del doc["passes"]["reverse"]
    assert q.discard(ref, doc)


@pytest.mark.parametrize("before,after", [(ORIGINAL, WK482), (WK482, ORIGINAL)])
def test_receipts_cannot_be_relabelled(root, monkeypatch, before, after):
    bank, kwargs, _ = _fixture(root, monkeypatch, 2, pair=before)
    _sources(monkeypatch, *after)
    updated = _bound(bank, kwargs["blocks"], after)
    assert updated.seal != bank.seal
    monkeypatch.setattr(f.inputs, "load", lambda *_: updated)
    with pytest.raises(Invalid, match="^wn15r_rebuild$"):
        q.evaluate(root, **kwargs)
    assert not (root / "wn15-fj1-142.json").exists()


@pytest.mark.parametrize("before,after", [(ORIGINAL, WK482), (WK482, ORIGINAL)])
def test_switch_during_verification_never_publishes(root, monkeypatch, before, after):
    _, kwargs, calls = _fixture(root, monkeypatch, 2, pair=before)
    verify = f.reader.verified

    def switch(*args, **options):
        votes = verify(*args, **options)
        _sources(monkeypatch, *after)
        return votes

    monkeypatch.setattr(f.reader, "verified", switch)
    with pytest.raises(Invalid, match="^wn15f_version$"):
        q.evaluate(root, **kwargs)
    assert calls == ["load"]
    assert not (root / "wn15-fj1-142.json").exists()


@pytest.mark.parametrize(
    "variant, reasons",
    [
        ("text", {"observations_order"}),
        ("vote", {"votes_order", "slot_order"}),
        ("swap", {"observations_order", "votes_order", "decisions_order"}),
        ("control", {"observations_order", "control_positive", "decisions_order"}),
        ("cut", {"observations_order", "no_off_gain", "no_gain"}),
    ],
)
def test_disagreement_cannot_be_averaged(root, monkeypatch, variant, reasons):
    _, kwargs, _ = _fixture(root, monkeypatch, variant=variant)
    pin = q.evaluate(root, **kwargs)
    result = _open(root / "wn15-fj1-1204.json", pin)
    assert result["discard"] and reasons <= set(result["blockers"])
    same = result["comparisons"]["solo"]["same"]
    if variant == "text":
        assert same == dict(observations=False, votes=True, decisions=True, score=True)
    if variant == "vote":
        assert (
            result["changed_slots"] == 1 and same["observations"] and same["decisions"]
        )
    if variant == "swap":
        a, b = [result["passes"][k]["solo"]["score"] for k in q.ORDERS]
        assert a["all"] == b["all"] and not a["discard"] and not b["discard"]
    if variant == "control":
        assert result["passes"]["forward"]["solo"]["score"]["blockers"] == []
        assert (
            result["passes"]["reverse"]["solo"]["score"]["controls"]["anchored"][
                "positive"
            ]
            == 1
        )


@pytest.mark.parametrize(
    "failure", ["reversed", "spoof", "repeated", "late", "slot", "source"]
)
def test_rejects_invalid_order_or_replacement(root, monkeypatch, failure):
    bank, kwargs, _ = _fixture(root, monkeypatch, 2)
    if failure == "reversed":
        kwargs["reviews"].reverse()
    elif failure == "repeated":
        kwargs["reviews"][1] = kwargs["reviews"][0]
    elif failure == "spoof":
        kwargs["reviews"][0] = "9" * 64
    elif failure == "late":

        def replace_review(*args):
            f.reader._path(root, bank, 1).write_bytes(b"modified")

        monkeypatch.setattr(f.inputs, "recheck", replace_review)
    elif failure == "slot":
        bank.reverse[-1] = replace(bank.reverse[-1], slot=-1)
    else:
        heads = iter(["1" * 40, "2" * 40])
        monkeypatch.setattr(
            q.exp, "version", lambda a: next(heads) if a[3] == "rev-parse" else ""
        )
    with pytest.raises(Invalid):
        q.evaluate(root, **kwargs)
    assert not (root / "wn15-fj1-142.json").exists()


@pytest.mark.parametrize(
    "options",
    [
        [],
        ["--ba15", "--block", "abc"],
        ["--ba15", "--reviews", "a", "b"],
        ["--ba15", "--ba15"],
        ["--block", "a"],
        ["--ba15", "--verify", "a", "--verify", "b"],
    ],
)
def test_exclusive_cli_no_untrusted_output(root, options, capsys):
    with pytest.raises(SystemExit) as exc:
        q.main([str(root / CANARY), *options])
    capture = capsys.readouterr()
    assert exc.value.code == 2 and not capture.out and CANARY not in capture.err


def test_fj_cli_never_echoes_exception_or_replaces_a_symlink(root, monkeypatch, capsys):
    _, kwargs, _ = _fixture(root, monkeypatch, 2)
    args = [
        str(root),
        "--block",
        BLOCKS[0],
        "--block",
        BLOCKS[1],
        "--reviews",
        *kwargs["reviews"],
    ]

    def fail(*args):
        raise Invalid(CANARY)

    with monkeypatch.context() as m:
        m.setattr(f, "recheck", fail)
        assert q.main(args) == 1
        cap = capsys.readouterr()
        assert not cap.out and cap.err == "wn15q_invalid\n"
    path = root / "wn15-fj1-142.json"
    path.symlink_to(root / "missing")
    assert q.main(args) == 1 and path.is_symlink() and not (root / "missing").exists()
    path.unlink()
    assert q.main(args) == 0
    pin = capsys.readouterr().out.strip()
    assert q.main(args + ["--verify", pin]) == 0
    assert capsys.readouterr().out == pin + "\n"


@pytest.mark.parametrize("change", ["missing", "mixed", "unauthorized", "unmarked"])
def test_inconsistent_cell_or_lost_arm_never_produces_a_pin(root, ba15, change):
    data = ba15["reverse"]["veto"]["score"]
    if change == "missing":
        del ba15["forward"]["observe"]
    elif change == "mixed":
        data.update(bench="fj1")
    elif change == "unauthorized":
        data.update(production_authorized_by_report=True)
    else:
        data.update(blockers=["lost"], discard=False)
    with pytest.raises(Invalid):
        q.evaluate(root, ba15=True)
    assert not (root / "wn15-ba15.json").exists()


def test_verify_never_creates_or_accepts_a_resealed_modified_report(root, ba15):
    path = root / "wn15-ba15.json"
    with pytest.raises(Invalid):
        q.evaluate(root, ba15=True, verify="0" * 64)
    assert not path.exists()
    pin = q.evaluate(root, ba15=True)
    doc = _open(path, pin)
    doc["passes"]["forward"]["current"]["score"]["all"]["anchored"]["lost"] = 1
    raw = encode(doc)
    path.write_bytes(raw)
    for expected in (pin, sha(raw)):
        with pytest.raises(Invalid):
            q.evaluate(root, ba15=True, verify=expected)
    assert path.read_bytes() == raw
