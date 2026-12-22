"""CR187. Reopen all synthetic tapes against an inert FT58 fixture."""

from copy import deepcopy
import logging
import os
from types import SimpleNamespace

import numpy as np
import pytest

import cross_reader_run as cross
from experiment import Invalid
from hybrid_run import encode, sha
import test_ct2_report as prior
import test_ct2_rescue as catalog
import test_transfer_router as wire

trial, lab = prior.trial, prior.lab
training, vd54, design = catalog.training, catalog.vd54, catalog.design
cs = cross.cs
reader = cs.reader


def _inputs(slots, pcm, layout):
    rows = [(case, "forward", None, wave, marks) for case, wave, marks in slots]
    windows = {
        v: [
            None if wave is None else [item[v]] if item[v] else []
            for (_, wave, _), item in zip(slots, layout, strict=True)
        ]
        for v in cross.VIEWS
    }
    originals = pcm.copy()
    # Unrelated, padded keys must be checked but never routed.
    for i in range(len(pcm), 1580):
        originals[sha(encode(["unused", i]))] = None
    return SimpleNamespace(slots=rows), originals, windows


@pytest.fixture
def pair(design, trial, lab, monkeypatch):
    t = trial
    s, slots, pcm, layout, tapes, receipts, overlap = design
    monkeypatch.setattr(cs, "BINARY", lab.pin)
    monkeypatch.setattr(cs.prior, "BINARY", lab.pin)
    monkeypatch.setattr(cs, "READER", lab.head)
    monkeypatch.setattr(reader, "_source", lambda: dict(checkout=lab.head))
    monkeypatch.setattr(
        reader.catalog, "load", lambda *args: (slots, pcm, layout, overlap)
    )
    exported = reader.export.run(t.root)
    monkeypatch.setattr(cs, "EXPORTED", exported)
    raw = b"fixture"
    reader.store.store_new(t.root, t.root / "ft97-vd54", {reader.ft97.SUMMARY: raw})
    monkeypatch.setitem(cs.BASELINES, s, sha(raw))
    lab.respond = lambda rows: wire._stdout([receipts[r["key"]] for r in rows])

    def acquire(root, inventory, o, a):
        assert inventory is pcm
        return deepcopy(tapes[o][a]), dict(
            before=[6100, 54, 3],
            load_ns=10,
            samples=[[2100, 60, 70]] * (1 + (len(pcm) + 31) // 32),
            process_maxrss_kib=4096,
        )

    monkeypatch.setattr(reader, "_acquire", acquire)
    pins = [reader.run(t.root, s, sha(raw), exported, *p) for p in reader.SCHEDULE]
    monkeypatch.setattr(reader, "_acquire", lambda *a: pytest.fail("unexpected ASR"))
    pin = cs.prior.run(t.root, lab.binary, s, sha(raw), exported, pins)
    monkeypatch.setattr(cross, "WT102", pin)
    t.inputs = _inputs(slots, pcm, layout)
    t.layout = layout
    t.pcm = pcm
    t.slots = slots
    t.args = t.root, lab.binary
    t.folder = t.root / cross.OUTPUT
    t.historical = []
    t.specs = tuple((k, cross.guard.VD_READERS[k]) for k in cross.REVIEWERS)
    t.rechecked = []
    t.identity = (((1, 2), dict(runner=lab.head)), ({"synthetic": True}, {}), t.specs)
    t.ordered = True
    t.divergent = 0

    def passes(root, source, data, item):
        assert root == t.root and item in t.specs and data is t.inputs
        t.historical.append(item)
        forward = {
            k: dict(text="", status="empty", tokens=1 if item[0] == "q17" else None)
            if k in pcm
            else "UNUSED"
            for k in data[1]
        }
        backward = dict(reversed(forward.items())) if t.ordered else dict(forward)
        return (forward, backward), t.divergent

    monkeypatch.setattr(cross, "_source", lambda *args: t.identity)
    monkeypatch.setattr(
        cross,
        "SIZES",
        tuple(sum(x[v] is not None for x in layout) for v in cross.VIEWS),
    )
    monkeypatch.setattr(cross, "LAYOUT", sha(encode(layout)))
    monkeypatch.setattr(cross.journey, "_blocks", lambda rows: None)
    monkeypatch.setattr(cross.ft56, "_inventory", lambda *args: t.inputs)
    monkeypatch.setattr(cross.ft56, "_passes", passes)
    monkeypatch.setattr(cross.alt, "_recheck", lambda *args: t.rechecked.append(args))
    return t


def test_recheck_every_covered_column_and_keep_only_aggregates(pair, capsys):
    t = pair
    pin = cross.run(*t.args)
    raw = (t.folder / cs.ft97.SUMMARY).read_bytes()
    document = cs.store.record(raw, "fixture")
    assert pin == sha(raw)
    assert all(document[k] is v for k, v in cross.FLAGS.items())
    assert document["review"]["readers"] == dict(t.specs)
    assert document["primary"]["comparison"] == cross.WT102
    assert document["panel"]["groups"]["request"]["n"] == 120
    assert document["panel"]["groups"]["missed/control"]["n"] == 118
    assert b"UNUSED" not in raw and b"Nexa" not in raw and b'"text":' not in raw
    with pytest.raises(Invalid, match="^cr187_exists$"):
        cross.run(*t.args)
    args = [*map(str, t.args), "--verify", pin]
    assert cross.main(args) == 0 and capsys.readouterr() == (pin + "\n", "")
    assert t.historical == list(t.specs) * 2
    assert t.rechecked == [(t.root, t.identity[1][0], t.specs)] * 2
    assert cross.main([*args, "--verify", pin]) == 1
    assert capsys.readouterr() == ("", "cr187_invalid\n")
    path = t.folder / cs.ft97.SUMMARY
    changed = encode(dict(document, production_authorized_by_report=True))
    path.write_bytes(changed)
    with pytest.raises(Invalid, match="^cr187_verify$"):
        cross.run(*t.args, verify=sha(changed))


@pytest.mark.parametrize(
    "fault,code",
    [
        ("different_wave", "cr187_case"),
        ("different_script", "cr187_case"),
        ("width", "cr187_size"),
        ("missing", "cr187_clip"),
        ("changed_bytes", "cr187_pcm"),
        ("ordering", "cr187_order"),
        ("divergence", "cr187_order"),
    ],
)
def test_no_unaligned_or_unverified_readings(pair, fault, code):
    t = pair
    rows, originals, columns = t.inputs
    if fault in ("different_script", "different_wave"):
        c, o, p, x, m = rows.slots[0]
        if fault == "different_script":
            c = dict(c, text="CANARY")
        else:
            x = np.zeros_like(x)
        rows.slots[0] = (c, o, p, x, m)
    elif fault == "width":
        originals.popitem()
    elif fault == "missing":
        columns["short"][0] = []
    elif fault == "changed_bytes":
        old = next(iter(t.pcm))
        t.pcm = dict(t.pcm)
        changed = t.pcm[old].copy()
        changed[0] += 1
        t.pcm[old] = changed
    elif fault == "ordering":
        t.ordered = False
    else:
        t.divergent = 1
    with pytest.raises(Invalid, match="^" + code + "$"):
        cross._review(*t.args, t.identity, t.slots, t.pcm, t.layout)
    assert not t.folder.exists()


@pytest.mark.parametrize(
    "fault,reason",
    [
        ("arm", "cr187_drift"),
        ("replay", "cr187_changed"),
        ("proposal", "cr187_changed"),
        ("flag", "cr187_panel"),
        ("missing", "cr187_panel"),
        ("reviewer", "cr187_changed"),
    ],
)
def test_drift_never_reaches_publication(pair, monkeypatch, fault, reason):
    real = cross.score.report

    def transfer(*args):
        panel = real(*args)
        if fault == "arm":
            args[3]["forward"]["base"][0]["cpu_ns"] += 1
        elif fault == "replay":
            next(iter(args[5]["ctces"][1].values()))["status"] = "bad"
        elif fault == "proposal":
            args[6].clear()
        elif fault == "flag":
            panel["physical_actions_measured"] = 0
        elif fault == "missing":
            del panel["groups"]["missed/request"]
        else:
            pair.identity = (pair.identity[0], pair.identity[1], pair.specs[:-1])
        return panel

    monkeypatch.setattr(cross.score, "report", transfer)
    with pytest.raises(Invalid, match="^" + reason + "$"):
        cross.run(*pair.args)
    assert not pair.folder.exists()


@pytest.mark.parametrize(
    "raised,status", [(ValueError("CANARY"), 1), (KeyboardInterrupt(), 130)]
)
def test_cli_closes_exceptions_and_restores_process(
    monkeypatch, capsys, raised, status
):
    def stop(**kwargs):
        raise raised

    monkeypatch.setattr(cross, "run", stop)
    prior_mask = os.umask(0o027)
    level = logging.root.manager.disable
    try:
        assert cross.main(["/private", "/binary"]) == status
        assert capsys.readouterr() == ("", "cr187_invalid\n" if status == 1 else "")
        assert logging.root.manager.disable == level
    finally:
        seen = os.umask(prior_mask)
    assert seen == 0o027
