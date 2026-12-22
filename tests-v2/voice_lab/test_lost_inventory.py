"""Synthetic-only binding of P12 observations and their historical readers."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest

import experiment as exp
from hybrid_run import encode, sha
import lost_inventory as inv


@dataclass(frozen=True)
class Fixture:
    at: int


def _entries():
    pcm = {}
    rows = []
    for i in range(1204):
        # 117 additional items (57 requests, 60 controls), 312 ordinary
        # (44 reference hits + 88 variants + 180 controls) and 775 other
        # (11 misses, 22 variants and 742 controls).
        if i < 117:
            control = i >= 57
            origin = "new"
        elif i < 429:
            control = i >= 249
            origin = "ordinary"
        else:
            control = i >= 462
            origin = "unpublished"
        eligible = i < 25
        goal = (
            "f02"
            if i < 2
            else "f01"
            if eligible or 117 <= i < 161 or 429 <= i < 440
            else None
        )
        missed = eligible or 429 <= i < 440
        clip = None
        if i < 117 or 455 <= i < 469:
            data = np.full(1280 * 3, 0.25 if i % 2 else 0.125, dtype="<f4").tobytes()
            clip = sha(data)
            pcm.setdefault(clip, np.frombuffer(data, "<f4"))
        rows.append(
            dict(
                key=f"synthetic-{i}",
                cohort="control" if control else "action",
                origin=origin,
                goal=goal,
                eligible=eligible,
                missed=missed,
                reference="nexa apaga la luz"
                if i < 2
                else "nexa prende la luz"
                if not control
                else "sin pedido",
                outcome="timely"
                if origin == "new"
                else "cancelled"
                if clip
                else "no_start",
                start=0 if clip else None,
                end=3840 if clip else None,
                clip=clip,
            )
        )
    return rows, pcm


def _witnesses(entries):
    return {
        e["key"]: {k: e["reference"] for k in ("turbo", *inv.ENGINES)}
        for e in entries
        if e["origin"] == "new"
    }


def test_exhaustive_join_and_missing_observations():
    entries, pcm = _entries()
    inv._population(entries, pcm)
    assert inv._counts(entries)["closed"] == 131
    assert inv._counts(entries)["references"] == {
        "new": 25,
        "ordinary": 44,
        "unpublished": 11,
    }
    a = _witnesses(entries)
    a[entries[0]["key"]]["rnnte"] = ""
    pairs = inv._panels(entries, a)
    assert len(pairs) == 8
    assert pairs["rnnte"]["f02"]["paired"]["shared_exact"] == 1
    assert pairs["canary"]["f02"]["paired"]["shared_exact"] == 2
    assert pairs["cohere"]["controls"]["n"] == 60
    assert pairs["omni"]["variants"]["n"] == 32
    assert b"apaga la luz" not in encode(pairs)
    for key in ("cohere", "turbo"):
        bad = _witnesses(entries)
        bad[entries[0]["key"]].pop(key)
        with pytest.raises(exp.Invalid, match="archive"):
            inv._panels(entries, bad)


@pytest.mark.parametrize(
    "bad",
    [
        "range",
        "unaligned",
        "extra",
        "missing",
        "size",
        "order",
        "empty",
        "pcm",
        "duplicate",
        "f02",
        "control",
    ],
)
def test_inventory_rejected(bad):
    entries, pcm = _entries()
    k = entries[0]["clip"]
    if bad == "range":
        entries[0]["start"] = -1280
    if bad == "unaligned":
        entries[0].update(start=1, end=3841)
    if bad == "extra":
        pcm["1" * 64] = pcm[k]
    if bad == "missing":
        entries[0].update(clip=None, start=None, end=None)
    if bad == "size":
        entries[0]["end"] = 5120
    if bad == "order":
        pcm = dict(reversed(pcm.items()))
    if bad == "empty":
        entries[-1]["start"] = 0
    if bad == "pcm":
        pcm[k] = pcm[k].copy()
    if bad == "duplicate":
        entries[0]["key"] = entries[1]["key"]
    if bad == "f02":
        entries[0]["goal"] = "f03"
    if bad == "control":
        entries[57]["cohort"] = "query"
    with pytest.raises(exp.Invalid, match="wk314"):
        inv._population(entries, pcm)


def _roof(monkeypatch):
    roof = dict(
        production_authorized_by_report=False,
        synthetic_only=True,
        training_permitted=True,
        independent_validation=False,
        physical_actions_measured=False,
        source=inv.WK300,
        seal=inv.SEAL,
        drift=0,
        summaries={s: dict(veto={}) for s in inv.PARTS},
        rows={s: sha(encode([{"at": 1}])) for s in inv.PARTS},
    )
    monkeypatch.setattr(inv, "CEILING", sha(encode(roof)))
    return {p: [Fixture(1)] for p in inv.PARTS}, roof


@pytest.mark.parametrize("bad", ["veto", "drift", "receipt", "sample", "other"])
def test_no_relabeling(monkeypatch, bad):
    rows, roof = _roof(monkeypatch)
    inv._bind(rows, roof)
    if bad == "veto":
        roof["summaries"]["reverse"]["veto"] = {"changed": 1}
    if bad == "drift":
        roof["drift"] = 1
    if bad == "receipt":
        roof["rows"]["reverse"] = "0" * 64
    if bad == "sample":
        rows["reverse"] = [Fixture(2)]
    if bad == "other":
        roof["production_authorized_by_report"] = True
    monkeypatch.setattr(inv, "CEILING", sha(encode(roof)))
    with pytest.raises(exp.Invalid, match="ceiling"):
        inv._bind(rows, roof)


def test_private_files_roundtrip(tmp_path, monkeypatch):
    import closing_inputs
    import lost_archive
    import lost_pulses

    root = tmp_path.resolve()
    root.chmod(0o700)
    entries, pcm = _entries()
    rows, roof = _roof(monkeypatch)
    archive = _witnesses(entries)
    monkeypatch.setattr(inv, "ARCHIVE", sha(encode(archive)))
    monkeypatch.setattr(inv, "origin", lambda: {"revision": "test"})
    monkeypatch.setattr(inv, "_source", lambda r: (inv.origin(), 1))
    monkeypatch.setattr(closing_inputs, "verify", lambda r, s: (rows, roof))
    monkeypatch.setattr(lost_pulses, "inventory", lambda r, items: (entries, pcm))
    monkeypatch.setattr(lost_archive, "load", lambda r, items, p: archive)
    pin = inv.run(root)
    assert inv.run(root, pin) == pin
    doc, target, _ = inv.opened(root, pin)
    assert (
        not doc["counterfactuals_read"] and not doc["production_authorized_by_report"]
    )
    assert all(not x.flags.writeable for x in target.values())
    with pytest.raises(exp.Invalid, match="exists"):
        inv.run(root)
    for file in (root / inv.FOLDER).iterdir():
        assert file.stat().st_mode & 0o777 == 0o600
    archive[entries[1]["key"]]["turbo"] = "changed"
    with pytest.raises(exp.Invalid, match="archive_drift"):
        inv.run(root, pin)
    extra = root / inv.FOLDER / "unlisted"
    extra.write_bytes(b"")
    with pytest.raises(exp.Invalid, match="files"):
        inv.opened(root, pin)


def test_cli_sanitizes(monkeypatch, capsys):
    calls = []

    def reject(root, verify=None):
        calls.append((root, verify))
        raise OSError("sensitive")

    monkeypatch.setattr(inv, "run", reject)
    assert inv.main(["root", "--verify", "pin"]) == 1 and calls == [
        (Path("root"), "pin")
    ]
    assert capsys.readouterr() == ("", "wk314_invalid\n")
