"""Synthetic HF211 proposals. Never ask a model or an actuator to respond."""

import json

import pytest

import dsp_speech as run
from experiment import Invalid
from hybrid_run import encode, sha
import test_ct2_outcome as ct
import test_edge_reads as native

study = native.study
lp = run.lp


@pytest.fixture
def paired(study, monkeypatch):
    args, outer, real, calls, _, receipts, _ = study
    root = args[0]
    slots = []
    groups = {s: {p: [] for p in run.POLICIES} for s in run.SOURCES}
    pcm = {}
    for i, item, _, parts in outer["ba1"]:
        case, wave, marks = item
        slot = (dict(case, split="design"), wave, marks)
        slots.append(slot)
        tags = tuple(run.resume.ft97._groups("vd54", i, slot))
        part = parts["candidate"]
        pcm[part["key"]] = real[part["key"]]
        for policy in ("web1", "both"):
            views = {v: part.copy() for v in run.VIEWS}
            groups["bed"][policy].append((i, slot, tags, views))
    assert len(pcm) == 1 and len(slots) == 2
    monkeypatch.setattr(run, "GRID", sha(encode(run._grid(groups, pcm))))
    monkeypatch.setattr(run, "_load", lambda where: (groups, pcm))
    monkeypatch.setattr(run.adapter, "_snapshot", lambda folder: 23)
    raw = encode(dict(synthetic=True))
    run.store.store_new(root, root / run.FOLDER, {"summary.json": raw})
    monkeypatch.setattr(run, "SELECTION", sha(raw))
    tapes = ct._tapes(pcm, "Nexa apaga la luz")

    def read(where, waves, compute, order, arm):
        assert where == root and waves is pcm and compute == "float32"
        calls.append((order, arm))
        return dict(load_ns=110, rows=tapes[order][arm], rss_kib=680)

    def inspect(where, binary, seal, waves, columns):
        assert where == root and binary == args[1] and seal == lp.fixture.BINARY
        assert waves is pcm and columns == tapes
        return receipts.copy()

    monkeypatch.setattr(lp.cpu, "_read", read)
    monkeypatch.setattr(lp.fixture.prior.link, "inspect", inspect)
    return args, groups, pcm, calls, tapes


def test_replay_retains_denominators_without_rereading(paired):
    args, groups, pcm, calls, tapes = paired
    tapes["reverse"]["wla2"][0]["avg_logprob"] = -0.5
    seal = run.run(*args)
    assert run.run(*args, verify=seal) == seal
    assert calls == list(lp.reader.SCHEDULE)
    blob = run.store.locked(args[0] / "hf211-float32" / "summary.json", seal)
    assert b"Nexa apaga la luz" not in blob
    d = json.loads(blob)
    assert d["experiment"] == "hf211" and d["results_are_proposals"]
    assert d["synthetic_only"] and not d["production_authorized_by_report"]
    assert not d["native_output"] and not d["independent_detectors"]
    assert d["source"]["windows"]["files"]["DSP_SPEECH.md"] == run.PLAN
    assert d["inventory"] == run._grid(groups, pcm)
    assert d["inventory"]["offers"] == 4 and d["inventory"]["distinct"] == 1
    assert d["cost"]["stability"]["wla2"]["any_changed"] == 1
    assert d["veto_any"] and all(d["reader_veto"].values())
    assert d["distinct_texts"] == 1
    for order, arm in lp.reader.SCHEDULE:
        empty = d["panels"]["native"]["web1"][order][arm]
        assert empty["n"] == 0 and empty["web1"] is None and not empty["veto"]
        pair = d["panels"]["bed"]["both"][order][arm]
        assert pair == d["panels"]["bed"]["web1"][order][arm]
        assert pair["n"] == 2 and pair["veto"] and pair["control_exposure"] == [1]
    with pytest.raises(Invalid, match="hf211_exists"):
        run.run(*args)


@pytest.mark.parametrize(
    "fault",
    (
        "plan",
        "compute",
        "receipt",
        "digest",
        "groups",
        "order",
        "key",
        "tags",
        "end",
        "offset",
        "extra",
        "case",
        "view",
    ),
)
def test_input_failures_precede_any_reader(paired, monkeypatch, fault):
    args, groups, pcm, calls, _ = paired
    rows = groups["bed"]["web1"]
    i, slot, tags, views = rows[0]
    if fault == "plan":
        monkeypatch.setattr(run, "PLAN", "d" * 64)
    elif fault == "receipt":
        monkeypatch.setattr(run, "SELECTION", "a" * 64)
    elif fault == "compute":
        args = (*args[:2], "float16")
    elif fault == "digest":
        monkeypatch.setattr(run, "GRID", "0" * 64)
    elif fault == "groups":
        groups["bed"].pop("sp12")
    elif fault == "order":
        rows.reverse()
    elif fault == "key":
        views["web1"]["key"] = "0" * 64
    elif fault == "tags":
        rows[0] = (i, slot, tags + ("control",), views)
    elif fault == "end":
        views["web1"]["end"] -= 640
    elif fault == "offset":
        views["sp12"]["start"] += 1280
    elif fault == "extra":
        views["sp12"]["x"] = None
    elif fault == "case":
        slot[0]["text"] = "Otro ejemplo"
    elif fault == "view":
        del views["raw"]
    with pytest.raises(Invalid):
        run.run(*args)
    assert not calls


@pytest.mark.parametrize(
    "fault", ("snapshot", "column", "resume", "verify", "mutation")
)
def test_cannot_change_cost_or_mix_saved_columns(paired, monkeypatch, fault):
    args, groups, _, calls, tapes = paired
    if fault in ("snapshot", "mutation"):
        old = lp.fixture.prior.link.inspect

        def inspect(*a):
            result = old(*a)
            if fault == "mutation":
                a[-1]["forward"]["base"][0]["avg_logprob"] = -0.375
            else:
                monkeypatch.setattr(run.adapter, "_snapshot", lambda path: 34)
            return result

        monkeypatch.setattr(lp.fixture.prior.link, "inspect", inspect)
        with pytest.raises(Invalid, match="hf211_changed|hf211_recheck"):
            run.run(*args)
        assert not (args[0] / "hf211-float32").exists()
    else:
        seal = run.run(*args)
        if fault == "column":
            path = args[0] / "hf211-float32-reverse-base" / "summary.json"
            path.write_bytes(path.read_bytes() + b" ")
        opts = dict(verify="0" * 64 if fault == "verify" else seal)
        if fault == "resume":
            opts["prefix"] = (seal,)
        with pytest.raises(Invalid):
            run.run(*args, **opts)
    assert calls == list(lp.reader.SCHEDULE)
