"""WN13-I. Synthetic BA15 replicas with real GR5 ordering and WLA3 transport."""

from copy import deepcopy
from itertools import islice
import json
import os
from types import SimpleNamespace

import numpy as np
import pytest

from experiment import Invalid
from fresh_bank import to_wave
from hybrid_run import encode, sha
import literal_delivery_inputs as lab

gr = lab.gr
F = gr.cpu.STEP


def _write(path, data):
    path.write_bytes(data)
    path.chmod(0o600)


@pytest.fixture
def small(tmp_path, monkeypatch):
    # Three real schema entries. Replace only the generator, hashes, population
    # constants and the old ASR-bound acquisition, not the verifier or catalog.
    root = tmp_path.resolve()
    root.chmod(0o700)
    controls = list(islice(gr.inputs.bank.grid(), 3))
    cases = {}
    for i, c in enumerate(controls):
        onset = 38400 + 320 * (c["seed"] % 4)
        end = onset + 16000
        n = ((end + F - 1) // F + 66) * F
        x = np.random.default_rng(i).integers(-32768, 32768, size=n, dtype="<i2")
        x[2 * F : 2 * F + 3] = [-32768, 0, 32767]
        wav = to_wave(x.tobytes())
        k = c["id"]
        cases[k] = dict(c, onset=onset, end=end, samples=n, clipped=0, sha256=sha(wav))
        for bank in lab.COPIES:
            (root / bank).mkdir(mode=0o700, exist_ok=True)
            _write(root / bank / (k + ".wav"), wav)
    raw = b"".join(encode(r) for r in cases.values())
    for bank in lab.COPIES:
        _write(root / bank / "manifest.jsonl", raw)
    monkeypatch.setattr(gr.inputs.bank, "_cases", lambda: controls)
    monkeypatch.setattr(gr.inputs, "MANIFEST", sha(raw))
    monkeypatch.setattr(gr.inputs, "CASES", len(cases))
    monkeypatch.setattr(
        gr.inputs, "FRAMES", sum(c["samples"] for c in cases.values()) // F
    )
    a, b, unused = cases
    runs = {
        arm: {k: dict(id=k, sha256=c["sha256"], clips=[]) for k, c in cases.items()}
        for arm in gr.reads.ARMS
    }
    # The late start is encountered first. Two arms share each of two clips.
    for name, offset in zip(gr.reads.ARMS, (2, 1, 2), strict=True):
        runs[name][a]["clips"] = [dict(start=F * offset, end=F * (offset + 3))]
        if name != "current":
            runs[name][b]["clips"] = [dict(start=F, end=F * 4)]
    rows = []
    for key, offset in ((a, 2), (a, 1), (b, 1)):
        wav = (root / lab.COPIES[0] / (key + ".wav")).read_bytes()
        start = offset * F
        sig = np.frombuffer(wav, dtype="<i2", count=3 * F, offset=44 + 2 * start)
        rows.append([key, start, start + 3 * F, sha(sig.astype("<f4") / 32768.0)])
    monkeypatch.setattr(gr, "COUNT", 3)
    monkeypatch.setattr(lab, "FRAMES", 9)
    monkeypatch.setattr(gr, "INTERVALS", sha(encode(rows)))
    summary = b"synthetic"
    monkeypatch.setattr(gr, "SUMMARY", sha(summary))
    monkeypatch.setattr(
        gr.acquisition, "_score", lambda _: ((cases, runs, None), summary, [])
    )
    monkeypatch.setattr(gr.acquisition, "_bound", lambda *_: None)
    prior = gr.inventory(root)
    catalog = lab.wla.inputs.catalog(prior)
    assert catalog == encode(rows)
    _write(root / lab.wla.CATALOG, catalog)
    return SimpleNamespace(
        root=root, bank=prior, cases=cases, rows=rows, a=a, b=b, unused=unused
    )


def test_index_roundtrip_no_models_or_training_and_byte_parity(
    small, monkeypatch, capsys
):
    root = small.root
    monkeypatch.setattr(
        lab.wla.inputs, "_training", lambda _: ((set(), ()), (set(), ()), set())
    )
    pcm_old, keys_old, _ = lab.wla.inputs.restore(root, encode(small.rows))

    def forbidden(*args):
        pytest.fail("opened another checkout, ledger or training set")

    for module, entry in (
        (lab.wla.inputs, "_training"),
        (gr, "inventory"),
        (gr, "source"),
        (lab.exp, "source"),
    ):
        monkeypatch.setattr(module, entry, forbidden)
    before = set(root.rglob("*"))
    assert lab.main([str(root)]) == 0
    path = root / lab.INDEX
    assert set(root.rglob("*")) == before | {path}
    assert path.stat().st_mode & 0o777 == 0o600
    raw = path.read_bytes()
    seal = capsys.readouterr().out.strip()
    assert seal == sha(raw)
    obj = json.loads(raw)
    assert (
        raw == encode(obj)
        and obj["synthetic_only"]
        and not obj["production_authorized"]
    )
    assert obj["manifest"] == lab.manifest(small.bank.keys, small.bank.pcm)
    assert obj["manifest"]["keys_sha256"] == sha(encode(keys_old))
    assert obj["manifest"]["rows"] == [
        [key, len(x)] for key, x in zip(keys_old, pcm_old, strict=True)
    ]
    for c in small.cases.values():
        assert not any(v.encode() in raw for v in (c["id"], c["text"], c["voice"]))
    assert lab.main([str(root), "--verify", seal]) == 0
    assert capsys.readouterr().out.strip() == seal
    keys, pcm = lab.verified(root, seal)
    assert type(keys) is type(pcm) is list and keys == keys_old == small.bank.keys
    assert np.shares_memory(pcm[0], pcm[1]) and not np.shares_memory(pcm[0], pcm[2])
    for x, y, z in zip(pcm, pcm_old, small.bank.pcm, strict=True):
        assert x.tobytes() == y.tobytes() == z.tobytes()
        assert x.dtype == np.dtype("<f4") and x.flags.c_contiguous
        with pytest.raises(ValueError):
            x.setflags(write=True)
    assert lab.main([str(root)]) == 1
    assert path.read_bytes() == raw


def test_share_only_covered_ranges_and_restore_first_occurrence():
    x = np.arange(12, dtype="<f4")
    spans = [(8, 10, 0), (4, 6, 1), (1, 5, 2)]
    views = dict(lab._views(x, spans))
    assert views[0].base != views[1].base and views[1].base is views[2].base
    assert (len(views[0].base) + len(views[1].base)) == 7 * 4
    for lo, hi, i in spans:
        assert views[i].tobytes() == x[lo:hi].tobytes()


@pytest.mark.parametrize(
    "problem",
    [
        "order",
        "duplicate",
        "span_duplicate",
        "boolean",
        "unaligned",
        "empty",
        "long",
        "wrong_key",
        "foreign",
        "extra",
        "fewer",
        "encoding",
        "upper",
        "syntax",
    ],
)
def test_geometry_and_inventory_rejected_even_with_fixture_seal(
    small, monkeypatch, problem
):
    rows = deepcopy(small.rows)
    if problem == "order":
        rows.reverse()
    elif problem == "duplicate":
        rows[0][3] = rows[2][3]
    elif problem == "span_duplicate":
        rows[1][:3] = rows[0][:3]
    elif problem == "boolean":
        rows[0][1] = False
    elif problem == "unaligned":
        rows[1][1] += 1
    elif problem == "empty":
        rows[1][2] = rows[1][1]
    elif problem == "long":
        rows[0][2] = 10**9
    elif problem == "wrong_key":
        rows[0][3], rows[1][3] = rows[1][3], rows[0][3]
    elif problem == "foreign":
        rows[2][0] = "../outside"
    elif problem == "extra":
        rows[1].append(None)
    elif problem == "fewer":
        rows.pop()
    elif problem == "upper":
        rows[1][3] = rows[1][3].upper()
    raw = (
        b"{"
        if problem == "syntax"
        else encode(rows) + (b" " if problem == "encoding" else b"")
    )
    monkeypatch.setattr(gr, "INTERVALS", sha(raw))
    path = small.root / lab.wla.CATALOG
    path.write_bytes(raw)
    with pytest.raises(Invalid):
        lab.produce(small.root)
    assert not (small.root / lab.INDEX).exists()


@pytest.mark.parametrize(
    "problem",
    [
        "unused",
        "active",
        "both",
        "manifest",
        "mode",
        "symlink",
        "hardlink",
        "extra",
        "catalog",
    ],
)
def test_even_unused_replica_waves_remain_required(small, problem):
    root = small.root
    first, second = [root / c for c in lab.COPIES]
    name = (small.unused if problem == "unused" else small.a) + ".wav"
    path = second / name
    if problem == "mode":
        path.chmod(0o644)
    elif problem == "symlink":
        path.unlink()
        path.symlink_to(first / name)
    elif problem == "hardlink":
        path.unlink()
        os.link(first / name, path)
    elif problem == "extra":
        _write(first / "extra", b"no")
    elif problem == "manifest":
        _write(second / "manifest.jsonl", b"{}\n")
    elif problem == "catalog":
        _write(root / lab.wla.CATALOG, encode(list(reversed(small.rows))))
    else:
        corrupt = path.read_bytes()[:-2] + b"xx"
        _write(path, corrupt)
        if problem == "both":
            _write(first / name, corrupt)
    with pytest.raises(Invalid):
        lab.produce(root)
    assert not (root / lab.INDEX).exists()


@pytest.mark.parametrize(
    "problem",
    [
        "extra",
        "order",
        "resize",
        "producer",
        "wrong_digest",
        "flag",
        "format",
        "newline",
        "link",
    ],
)
def test_resealed_manifest_cannot_override_source_order_or_policy(small, problem):
    root = small.root
    lab.produce(root)
    path = root / lab.INDEX
    obj = json.loads(path.read_bytes())
    if problem == "extra":
        obj["other"] = True
    elif problem == "order":
        rows = obj["manifest"]["rows"]
        rows.reverse()
        obj["manifest"]["rows_sha256"] = sha(encode(rows))
        obj["manifest"]["keys_sha256"] = sha(encode([row[0] for row in rows]))
    elif problem == "resize":
        obj["manifest"]["rows"][1][1] -= F
    elif problem == "producer":
        obj["source"]["modules"]["endpoint_reads.py"] = "0" * 64
    elif problem == "wrong_digest":
        obj["source"]["catalog"] = "0" * 64
    elif problem == "flag":
        obj["synthetic_only"] = 1
    elif problem == "format":
        obj["manifest"]["format"] = ">f4"
    elif problem == "link":
        os.link(path, root / "alias")
    raw = encode(obj) + (b"\n" if problem == "newline" else b"")
    path.write_bytes(raw)
    with pytest.raises(Invalid):
        lab.verified(root, sha(raw))


@pytest.mark.parametrize("bad", [None, True, "", "0" * 63, "Z" * 64, "A" * 64, 1])
def test_missing_or_invalid_pin_cannot_bypass_locked_read(small, bad):
    with pytest.raises(Invalid, match="wn13_pin"):
        lab.verified(small.root, bad)


@pytest.mark.parametrize(
    "bad",
    [
        float("nan"),
        float("inf"),
        1.0,
        -1.1,
        0.5 / 32768,
        -0.0,
        "order",
        "dtype",
        "short",
        "empty",
        "channels",
        "stride",
        "frames",
    ],
)
def test_manifest_checks_s16_and_lengths(small, bad):
    pcm = small.bank.pcm
    if bad == "dtype":
        pcm[0] = pcm[0].astype("<f8")
    elif bad == "short":
        pcm[0] = pcm[0][:-1]
    elif bad == "empty":
        pcm[0] = pcm[0][:0]
    elif bad == "channels":
        pcm[0] = pcm[0].reshape(-1, 2)
    elif bad == "stride":
        pcm[0] = pcm[0][::2]
    elif bad == "frames":
        pcm[0] = pcm[0][F:]
    elif bad != "order":
        pcm[0][0] = bad
    keys = [sha(x.tobytes()) for x in pcm]
    if bad == "order":
        keys.reverse()
    with pytest.raises(Invalid):
        lab.manifest(keys, pcm)


@pytest.mark.parametrize("change", ["same_inode_bytes", "module", "catalog"])
def test_midread_drift_detected_even_before_publish(small, monkeypatch, change):
    orig = lab.manifest

    def swap(*args):
        result = orig(*args)
        if change == "same_inode_bytes":
            path = small.root / lab.COPIES[1] / (small.unused + ".wav")
            moved = path.with_name("next")
            _write(moved, path.read_bytes())
            moved.replace(path)
        elif change == "module":
            monkeypatch.setattr(gr, "SUMMARY", "0" * 64)
        else:
            (small.root / lab.wla.CATALOG).write_bytes(b"bad")
        return result

    monkeypatch.setattr(lab, "manifest", swap)
    with pytest.raises(Invalid):
        lab.produce(small.root)
    assert not (small.root / lab.INDEX).exists()


def test_closed_failure_without_diagnostic_leak(tmp_path, monkeypatch, capsys):
    def fail(*args):
        raise RuntimeError("synthetic secret")

    monkeypatch.setattr(lab, "produce", fail)
    assert lab.main([str(tmp_path)]) == 1
    out = capsys.readouterr()
    assert not out.out and out.err == "wn13_inputs_invalid\n"


def test_full_cardinality_with_shared_synthetic_buffers_and_pinned_plans():
    # Match only the envelope, never claim to reproduce the real GR5 contents.
    assert len(gr.inputs.bank._cases()) == gr.inputs.CASES == 1152
    assert gr.inputs.FRAMES == 143349 and gr.COUNT == 521 and lab.FRAMES == 22158
    assert lab.source()["catalog"] == gr.INTERVALS
    frames, extra = divmod(lab.FRAMES, gr.COUNT)
    signal = np.arange((frames + 1) * F + gr.COUNT, dtype="<i2").astype("<f4") / 32768.0
    pcm = [signal[i : i + (frames + int(i < extra)) * F] for i in range(gr.COUNT)]
    keys = [sha(x) for x in pcm]
    proof = lab.manifest(keys, pcm)
    assert sum(x[1] for x in proof["rows"]) == 28_362_240
    assert proof["keys_sha256"] == sha(encode(keys))
    assert proof["rows_sha256"] == sha(encode(proof["rows"]))
