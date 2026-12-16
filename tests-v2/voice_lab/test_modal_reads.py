"""LQ1-R. Generated signals and artificial capture/ASR, local files only."""

import json
import os

import numpy as np
import pytest

import modal_reads as m
import modal_reserve as lq
import test_speaker_reads as toy
from experiment import Invalid
from fresh_bank import publish
from hybrid_run import encode, sha
from test_endpoint_reserve import synth


def repin(folder):
    data = b"".join(
        f"{sha((folder / name).read_bytes())}  {name}\n".encode()
        for name in sorted(m.FILES)
    )
    (folder / "output.pins").write_bytes(data)
    return folder.name, sha(data)


def pin_bank(bank, patch):
    manifest = bank / "manifest.jsonl"
    files = [manifest, *sorted(bank.glob("*.wav"))]
    listing = b"".join(
        f"{sha(p.read_bytes())}  {p.name}\n".encode("ascii") for p in files
    )
    patch.setattr(m, "MANIFEST", sha(manifest.read_bytes()))
    patch.setattr(m, "PINS", sha(listing))


def setup(root, patch, *, full=False):
    # KS2's doubles supply just the local model, runtime and telemetry.
    # Keep their separate synthetic folder as a cross-bank negative control.
    t = toy.setup(root, patch)
    t.bank = root / "lq1-bank-a"
    t.folder = root / "rc40lq1b1"
    t.out = root / "lq1-rc40lq1r1"
    t.bank.mkdir(mode=0o700)
    t.folder.mkdir(mode=0o700)
    if not full:
        two = list(lq.grid())[:2]
        patch.setattr(m, "COUNT", len(two))
        patch.setattr(lq, "grid", lambda: iter(two))
    t.rows = []
    pairs = lq.recipe()["pairs"]
    for case in lq.grid():
        pieces = [synth(case["voice_index"], p) for p in lq.parts(case["item"], pairs)]
        row, wav = lq.ea._mix(case, *pieces)
        publish(t.bank / (row["id"] + ".wav"), wav)
        t.rows.append(row)
    publish(t.bank / "manifest.jsonl", b"".join(map(encode, t.rows)))
    pin_bank(t.bank, patch)

    # Reuse the native synthetic recorder rather than inventing new traces.
    (t.folder / "inputs.sha").write_bytes(b"lq1-synthetic-only\n")
    patch.setattr(m, "INPUTS", sha((t.folder / "inputs.sha").read_bytes()))
    with patch.context() as local:
        local.setattr(m.ks, "MANIFEST", m.MANIFEST)
        toy.capture(t.bank, t.folder, t.rows)
    for path in list(t.folder.glob("*ks1*")):
        path.rename(path.with_name(path.name.replace("ks1", "lq1")))
    (t.folder / "commit").write_text(m.PRODUCER + "\n")
    t.binding = repin(t.folder)
    return t


@pytest.fixture
def small(tmp_path, monkeypatch):
    return setup(tmp_path.resolve(), monkeypatch)


def invoke(t, capsys, *args):
    argv = [str(t.root), str(t.out), "--capture", *t.binding, *args]
    status = m.main(argv)
    return status, capsys.readouterr().out


def test_frozen_bank_is_bound_to_both_streams_and_verifies_offline(
    tmp_path, monkeypatch, capsys
):
    t = setup(tmp_path.resolve(), monkeypatch, full=True)
    status, line = invoke(t, capsys)
    assert status == 0 and line == sha((t.out / m.ks.REPORT).read_bytes()) + "\n"
    assert len(t.calls) == 6
    for a, b in zip(t.calls[::2], t.calls[1::2], strict=True):
        assert np.array_equal(b, np.pad(a, (5120, 0)))
    monkeypatch.setattr(m.ks, "_decode", toy.must_not_run)
    monkeypatch.setattr(m.ks.br.recognize, "gpu_mib", toy.must_not_run)
    cases, events, columns, report = m.load_verified(
        t.root, t.out, t.binding, line.strip()
    )
    assert len(cases) == 288 and list(cases.values()) == t.rows
    assert report["schema"] == "nexa-lq1-reads-v1" and report["split"] == "lq1"
    assert report["signals"] == 288 and report["unique_pairs"] == 3
    assert report["deliveries"] == 5 and report["source"]["git"] == toy.GIT
    assert report["manifest"] == m.MANIFEST and report["bank_pins"] == m.PINS
    assert report["capture"]["commit"] == m.PRODUCER
    assert report["capture"]["seal"] == t.binding[1]
    assert report["synthetic_only"] and not report["production_authorized_by_report"]
    assert report["files"] == {a: sha(c) for a, c in columns.items()}
    assert list(events) == list(columns) == ["cur", "h90"]
    assert all([r["id"] for r in stream] == list(cases) for stream in events.values())
    a, b, c = map(json.loads, columns["cur"].splitlines())
    d, e = map(json.loads, columns["h90"].splitlines())
    assert (a["clip"], b["clip"], c["clip"]) == (0, 1, 0)
    assert (a["kind"], d["kind"]) == (1, 5)
    assert (a["command_tail"], d["command_tail"]) == ("quiet", "continued")
    assert a["reads"] == d["reads"] != c["reads"] == e["reads"]
    assert b"synthetic-" not in encode(report)


@pytest.mark.parametrize(
    "fault",
    [
        "manifest",
        "bank_pin",
        "row",
        "order",
        "geometry",
        "extra",
        "wav",
        "link",
        "alias",
        "mode",
        "capture",
        "producer",
        "inputs",
        "cache",
        "policy",
        "trace",
        "frame",
        "swapped",
        "ks2",
        "escape",
    ],
)
def test_only_canonical_evidence_reaches_decode(small, fault, monkeypatch, capsys):
    t = small
    wave = t.bank / (t.rows[0]["id"] + ".wav")
    manifest = t.bank / "manifest.jsonl"
    if fault == "manifest":
        manifest.write_bytes(manifest.read_bytes() + b"\n")
    elif fault == "bank_pin":
        monkeypatch.setattr(m, "PINS", "f" * 64)
    elif fault in ("row", "order", "geometry"):
        if fault == "row":
            t.rows[0]["expected"] = "on"
        elif fault == "geometry":
            t.rows[0]["second_start"] += 1
        else:
            t.rows.reverse()
        manifest.write_bytes(b"".join(map(encode, t.rows)))
        pin_bank(t.bank, monkeypatch)
    elif fault == "extra":
        (t.bank / "metadata").touch()
    elif fault == "wav":
        raw = bytearray(wave.read_bytes())
        raw[-1] ^= 1
        wave.write_bytes(raw)
    elif fault == "link":
        wave.rename(t.root / "copy")
        wave.symlink_to(t.root / "copy")
    elif fault == "alias":
        os.link(wave, t.root / "alias")
    elif fault == "mode":
        manifest.chmod(0o644)
    elif fault == "capture":
        t.binding = t.folder.name, "f" * 64
    elif fault in ("producer", "inputs", "cache"):
        name = {"producer": "commit", "inputs": "inputs.sha", "cache": m.SCORES}[fault]
        (t.folder / name).write_bytes(b"{}\n")
        t.binding = repin(t.folder)
    elif fault == "frame":
        path = t.folder / m.SCORES
        archive = json.loads(path.read_bytes())["bank"]
        archive["waves"][0]["signal"]["frames"][0] = "a" * 64
        body = toy.compact(dict(sha256=sha(toy.compact(archive)), bank=archive))
        path.write_bytes(body)
        for p in t.folder.glob("*.cache.json"):
            meta = json.loads(p.read_bytes())
            p.write_bytes(encode(dict(meta, cache_sha256=sha(body))))
        t.binding = repin(t.folder)
        with pytest.raises(Invalid, match="^frame_digest$"):
            m._inputs(t.root, t.binding)
    elif fault in ("policy", "trace", "swapped"):
        path = t.folder / "h90-lq1.jsonl"
        side = t.folder / "h90-lq1.jsonl.cache.json"
        rows = [json.loads(b) for b in path.read_bytes().splitlines()]
        meta = json.loads(side.read_bytes())
        if fault == "trace":
            rows[0]["trace"][0][1] = 0.07
        elif fault == "policy":
            meta["policy"]["probe_min"] = 0.70
        else:
            rows.reverse()
        body = b"".join(map(encode, rows))
        path.write_bytes(body)
        side.write_bytes(encode(dict(meta, capture_sha256=sha(body))))
        t.binding = repin(t.folder)
    elif fault == "ks2":
        other = t.root / "rc40ks2a2"
        t.binding = other.name, sha((other / "output.pins").read_bytes())
    else:
        t.binding = "../rc40lq1b1", t.binding[1]
    monkeypatch.setattr(m.ks, "_decode", toy.must_not_run)
    assert invoke(t, capsys) == (2, "LQ1 rejected\n")
    assert not t.out.exists()


def test_drift_in_capture_during_decode_leaves_nothing_published(small, monkeypatch):
    run = m.ks._decode

    def replace(*args):
        columns = run(*args)
        (small.folder / "commit").write_text("0" * 40 + "\n")
        return columns

    monkeypatch.setattr(m.ks, "_decode", replace)
    with pytest.raises(Invalid, match="^ks2_binding$"):
        m._run(small.root, small.out, small.binding, None)
    assert small.calls and not small.out.exists()


@pytest.mark.parametrize(
    "fault",
    ["seal", "git", "schema", "pin", "missing", "shared", "metadata", "permute"],
)
def test_offline_reconstruction_rejects_inconsistent_columns_or_report(
    small, fault, monkeypatch, capsys
):
    t = small
    status, seal = invoke(t, capsys)
    assert status == 0
    seal = seal.strip()
    monkeypatch.setattr(m.ks, "_decode", toy.must_not_run)
    assert invoke(t, capsys, "--seal", seal) == (0, seal + "\n")
    report, column = t.out / m.ks.REPORT, t.out / "h90.jsonl"
    data = json.loads(report.read_bytes())
    if fault == "seal":
        seal = "0" * 64
    elif fault == "missing":
        column.unlink()
    else:
        if fault == "schema":
            data["schema"] = "nexa-ks2-reads-v1"
        elif fault == "git":
            data["source"]["git"] = "8" * 40
        elif fault == "pin":
            data["bank_pins"] = "a" * 64
        else:
            rows = [json.loads(b) for b in column.read_bytes().splitlines()]
            if fault == "shared":
                rows[0]["reads"][0]["text"] = "changed synthetic result"
            elif fault == "metadata":
                rows[0]["command_tail"] = "quiet"
            else:
                rows.reverse()
            body = b"".join(map(encode, rows))
            column.write_bytes(body)
            data["files"]["h90"] = sha(body)
        report.write_bytes(encode(data))
        seal = sha(report.read_bytes())
    assert invoke(t, capsys, "--seal", seal) == (2, "LQ1 rejected\n")


def test_closed_destinations_and_seal_only_api(small, monkeypatch, capsys):
    t = small
    monkeypatch.setattr(m.ks, "_decode", toy.must_not_run)
    for seal in (None, "", "F" * 64):
        with pytest.raises(Invalid, match="^lq1_seal$"):
            m.load_verified(t.root, t.out, t.binding, seal)
    t.out.mkdir()
    for dest in (
        t.out,
        t.root / "lq1-bank-b",
        t.root / "ks2-label",
        t.bank / t.out.name,
    ):
        t.out = dest
        assert invoke(t, capsys) == (2, "LQ1 rejected\n")
