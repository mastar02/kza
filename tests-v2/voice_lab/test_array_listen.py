"""Synthetic integration doubles for the six CT2 passes after AR226."""

import copy
import json
from types import SimpleNamespace

import pytest

import array_listen as lab
from experiment import Invalid
from hybrid_run import encode, sha
import test_array_alternate_score as examples


@pytest.fixture
def batch(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    root.chmod(0o700)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    sample = examples._Fixture()
    sample.add(0, [examples._ON, examples._OFF, "", "hola"])
    sample.add(1, ["", examples._ON, examples._DESK, "hola"])
    cases, slots, pcm, tapes = sample.inputs()
    tape = sha(encode(list(pcm)))
    monkeypatch.setattr(lab, "TAPE", tape)
    info = dict(
        weights=dict(binaries={a: sha(a.encode()) for a in lab.reader.ARMS}), tape=tape
    )
    source = ((0, b"", {}, cases), {}, info)
    monkeypatch.setattr(lab, "_source", lambda path: source)
    monkeypatch.setattr(lab, "_inventory", lambda path: (*source, (cases, slots, pcm)))
    calls = []

    def acquire(path, p, order, arm):
        assert path == root and p is pcm
        calls.append((order, arm))
        return copy.deepcopy(tapes[arm, order]), dict(
            before=[5000, 40, 0],
            load_ns=202,
            process_maxrss_kib=2121,
            samples=[[2200, 40, 0], [2100, 43, 25]],
        )

    monkeypatch.setattr(lab.reader, "_acquire", acquire)
    return root, calls, source, pcm


def test_preflight_and_comparison_reopen_with_no_reader(batch, capsys):
    root, calls, source, pcm = batch
    assert lab.main([str(root)]) == 0
    p = capsys.readouterr().out.strip()
    assert lab.run(root, [], p) == p and calls == []
    pins = []
    for args in lab.reader.SCHEDULE:
        pin = lab.run(root, list(args))
        assert lab.run(root, list(args), pin) == pin
        pins.append(pin)
    result = lab.run(root, pins)
    assert lab.run(root, pins, result) == result
    assert calls == list(lab.reader.SCHEDULE)
    data = json.loads((root / (lab.PREFIX + "-results") / "summary.json").read_bytes())
    assert data["source"] == source[2] and data["results"]["unique_signals"] == len(pcm)
    assert data["results"]["veto"] and not data["authorization_measured"]
    assert data["results"]["mixtures"] == 696
    assert all(
        a["vetoes"]["wrong_request_formula"] for a in data["results"]["arms"].values()
    )
    with pytest.raises(Invalid, match="ar228_exists"):
        lab.run(root, [])
    with pytest.raises(Invalid, match="ar228_exists"):
        lab.run(root, pins)
    with pytest.raises(Invalid, match="ar228_exists"):
        lab.run(root, ["forward", "base"])
    with pytest.raises(Invalid):
        lab.run(root, pins, "0" * 64)
    assert lab.main([str(root), "--verify", p, "--verify", p]) == 1
    s = capsys.readouterr()
    assert not s.out and s.err == "ar228_invalid\n"


@pytest.mark.parametrize(
    ("k", "why"),
    [
        ("standin", "ar228_tape"),
        ("order", "ar228_tape"),
        ("origin", "ar228_tape"),
        ("clock", "wt102r_telemetry"),
        ("rows", "wt102_row"),
        ("extra", "ar228_tape"),
        ("header", "ar228_missing"),
        ("mix", "wt102u_duplicate"),
        ("layout", "ar228_changed"),
    ],
)
def test_resealed_cell_cannot_change_reader_or_parent(batch, k, why):
    root, calls, source, pcm = batch
    pins = [lab.run(root, list(args)) for args in lab.reader.SCHEDULE]
    path = lab._path(root, lab.reader.SCHEDULE[0]) / "summary.json"
    d = json.loads(path.read_bytes())
    if k == "standin":
        d["arm"] = "wla1"
    elif k == "order":
        d["order"] = "reverse"
    elif k == "origin":
        d["source"]["tape"] = "d" * 64
    elif k == "clock":
        d["telemetry"]["load_ns"] = True
    elif k == "rows":
        d["rows"].reverse()
    elif k == "extra":
        d["privacy"] = {}
    elif k == "header":
        del d["telemetry"]
    elif k == "layout":
        # Preserve valid, independently checked PCM but change traversal
        # between the fresh layout and the final integrity check.
        key = next(iter(pcm))
        pcm[key] = pcm.pop(key)
    elif k == "mix":
        pins[3] = pins[0]
    if k == "layout":
        with pytest.raises(Invalid, match=why):
            lab.run(root, [])
    else:
        raw = encode(d)
        path.write_bytes(raw)
        pins[0] = sha(raw)
        with pytest.raises(Invalid, match=why):
            lab.run(root, pins)
    assert len(calls) == 6 and not (root / (lab.PREFIX + "-results")).exists()


@pytest.mark.parametrize(
    "args",
    [["base", "forward"], ["forward", "other"], ["reverse"], ["base"] * 5, ["a"] * 7],
)
def test_bad_plan_fails_closed(batch, args):
    root, calls, *_ = batch
    with pytest.raises(Invalid, match="ar228_cell|ar228_args"):
        lab.run(root, args)
    assert not calls


@pytest.fixture
def acoustic(tmp_path, monkeypatch):
    """Real AR228 binding and AR226 receipt reconstruction. No native or CT2 run."""
    root = tmp_path.resolve()
    root.chmod(0o700)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setattr(lab.reader, "_acquire", lambda *args: pytest.fail("decoder"))
    producer = "1af0b4044adebcf9e5c946a2444fe18b873c7ce2"
    git = {
        ("git", "merge-base", producer, "HEAD"): producer,
        (
            "git",
            "diff",
            "--no-renames",
            "--name-only",
            "--diff-filter=a",
            producer,
            "HEAD",
            "--",
        ): "",
        ("git", "rev-parse", "--show-toplevel"): str(lab.exp.ROOT),
    }
    monkeypatch.setattr(lab.exp, "version", lambda argv: git[tuple(argv)])

    # Four peers per publication, one repeated signal. Vary lengths so a
    # reordering of the layout is observable independently of the count.
    sample = examples._Fixture()
    for i in range(66):
        sample.add(
            i, [str(min(4 * i + j, 262)) for j in range(4)], size=(i % 4 + 1) * 640
        )
    cases, slots, pcm, _ = sample.inputs()
    for key, case in cases.items():
        case["sha256"] = sha(key.encode())
    assert len(slots) == 1392 and len(pcm) == 263
    monkeypatch.setattr(lab, "TAPE", sha(encode(list(pcm))))
    state = dict(
        source=dict(git="a" * 40, runners={"array_lab.rs": sha(b"rust")}),
        protocol=lab.capture.PROTOCOL,
        **lab.capture.FLAGS,
    )
    original = copy.deepcopy(state)
    original["source"]["git"] = producer
    monkeypatch.setattr(lab.capture, "_scope", lambda folder: (state, cases))
    meta = dict(
        source=dict(checkout=state["source"]["git"], options=lab.reader.reads._WORKER),
        binaries={a: sha(a.encode()) for a in lab.reader.ARMS},
    )

    def weights(path, suite, pin, exported):
        assert (path, suite, pin, exported) == (root, "vd54", lab.ANCHOR, lab.EXPORTED)
        return ("weights",), meta

    monkeypatch.setattr(lab.reader, "_scope", weights)
    folder = root / lab.capture.OUTPUT
    grid = lab.capture.plan(cases)
    trace = dict(pcm_sha256=sha(b"test"), vad=[0], primary=[0])
    files = {
        "plan.json": encode(grid),
        "trajectories.jsonl": encode(trace),
        "observed.jsonl": b"{}\n" * 1392,
    }
    lab.STORE.store_new(root, folder, files)

    def population(path, plan, rows, cache):
        assert path == root and plan == grid and len(rows) == 1392
        assert cache == {trace["pcm_sha256"]: [0.0]}
        return slots, pcm

    monkeypatch.setattr(lab.capture, "_population", population)
    receipt, _, _ = lab.capture._inspect(root, folder, original, cases, lab.BINARY)
    lab.STORE.publish(folder / "summary.json", receipt)
    monkeypatch.setattr(lab, "ACOUSTIC", sha(receipt))
    return SimpleNamespace(
        root=root,
        folder=folder,
        git=git,
        state=state,
        original=original,
        cases=cases,
        slots=slots,
        pcm=pcm,
        receipt=receipt,
        meta=meta,
    )


def test_source_inventory_and_layout_bind_the_two_revisions(acoustic):
    t = acoustic
    snaps, header, info, data = lab._inventory(t.root)
    files = {
        name: lab.exp.LAB / name
        for name in (
            "array_listen.py",
            "array_alternate_score.py",
            "ct2_cost.py",
            "measure.py",
            "corpus.py",
        )
    }
    assert snaps == (
        lab.capture.bank._snapshot(t.folder),
        t.receipt,
        t.state,
        t.cases,
        ("weights",),
        lab.exp.stamps(files),
    )
    assert header == t.original and t.state["source"]["git"] == "a" * 40
    assert info == dict(
        acoustic=sha(t.receipt),
        native=lab.BINARY,
        producer=lab.PRODUCER,
        tape=sha(encode(list(t.pcm))),
        scorer="a" * 40,
        protocol=lab.capture.PROTOCOL,
        weights=t.meta,
        files={name: sha(p.read_bytes()) for name, p in files.items()},
    )
    assert data[0] is t.cases and data[1] is t.slots and data[2] is t.pcm
    pin = lab.run(t.root, [])
    expected = encode(
        dict(
            schema="nexa-synthetic-ar226-layout-v1",
            **lab.FLAGS,
            source=info,
            sizes=[x.size for x in t.pcm.values()],
            schedule=lab.reader.SCHEDULE,
        )
    )
    assert pin == sha(expected) and lab.run(t.root, [], pin) == pin
    assert (t.root / "ar226-ct2-layout" / "summary.json").read_bytes() == expected


@pytest.mark.parametrize(
    "fault", ["receipt", "slots-", "slots+", "pcm-", "pcm+", "order"]
)
def test_bank_identity_is_mandatory(acoustic, monkeypatch, fault):
    t = acoustic
    rebuilt, slots, pcm = t.receipt, t.slots.copy(), t.pcm.copy()
    if fault == "receipt":
        rebuilt = encode(dict(json.loads(rebuilt), runner="0" * 64))
    elif fault == "slots-":
        slots.pop()
    elif fault == "slots+":
        slots.append(slots[-1])
    elif fault == "pcm-":
        pcm.popitem()
    elif fault == "pcm+":
        extra = -next(iter(pcm.values()))
        extra.flags.writeable = False
        pcm[sha(extra.tobytes())] = extra
    else:
        pcm = dict(reversed(pcm.items()))
        assert pcm.keys() == t.pcm.keys()
    if fault.startswith("pcm"):
        # A wrong inventory size must fail even if its own order is pinned.
        monkeypatch.setattr(lab, "TAPE", sha(encode(list(pcm))))
    lab.reader.reads._plan(pcm, "forward")
    assert (
        sum(
            (
                rebuilt != t.receipt,
                len(slots) != 1392,
                len(pcm) != 263,
                sha(encode(list(pcm))) != lab.TAPE,
            )
        )
        == 1
    )
    monkeypatch.setattr(lab.capture, "_inspect", lambda *args: (rebuilt, slots, pcm))
    with pytest.raises(Invalid, match="^ar228_bank$"):
        lab._inventory(t.root)


@pytest.mark.parametrize(
    ("command", "answer"),
    [("merge-base", "0" * 40), ("diff", "changed.rs"), ("rev-parse", "/wrong")],
)
def test_reject_different_producer_or_changed_files_before_loading(
    acoustic, monkeypatch, command, answer
):
    t = acoustic
    argv = next(argv for argv in t.git if argv[1] == command)
    t.git[argv] = answer
    monkeypatch.setattr(lab.capture, "_scope", lambda *_: pytest.fail("late check"))
    with pytest.raises(Invalid, match="^ar228_parent$"):
        lab._source(t.root)


@pytest.mark.parametrize(
    ("fault", "why"),
    [
        ("extra", "ar228_inventory"),
        ("missing", "ar228_inventory"),
        ("summary", "ac7_seal"),
        ("artifact", "ar228_bank"),
        ("permissions", "ac7_private"),
        ("checkout", "ar228_reader"),
        ("options", "ar228_reader"),
        ("reader", "ar228_code"),
        ("location", "ar228_local"),
    ],
)
def test_original_files_and_reader_bindings_are_mandatory(
    acoustic, monkeypatch, fault, why
):
    t = acoustic
    path = t.folder / "observed.jsonl"
    if fault == "extra":
        lab.STORE.publish(t.folder / "extra", b"extra")
    elif fault == "missing":
        path.unlink()
    elif fault == "summary":
        (t.folder / "summary.json").write_bytes(t.receipt + b"\n")
    elif fault == "artifact":
        path.write_bytes(path.read_bytes().replace(b"{}", b"{ }", 1))
    elif fault == "permissions":
        path.chmod(0o644)
    elif fault in ("checkout", "options"):
        t.meta["source"][fault] = "0" * len(t.meta["source"][fault])
    elif fault == "reader":
        monkeypatch.setattr(lab.ct2_report, "read", object())
    else:
        monkeypatch.setattr(lab.score, "__file__", str(path))
    with pytest.raises(Invalid, match=f"^{why}$"):
        lab._inventory(t.root)


@pytest.mark.parametrize("field", ["sizes", "schedule"])
def test_resealing_a_reordered_layout_does_not_validate_it(acoustic, field):
    t = acoustic
    lab.run(t.root, [])
    path = t.root / "ar226-ct2-layout" / "summary.json"
    doc = json.loads(path.read_bytes())
    doc[field].reverse()
    raw = encode(doc)
    assert raw != path.read_bytes()
    path.write_bytes(raw)
    with pytest.raises(Invalid, match="^ar228_verify$"):
        lab.run(t.root, [], sha(raw))


def test_final_file_snapshot_before_publishing_layout(acoustic, monkeypatch):
    t = acoustic
    preview = lab._preview

    def change(*args):
        raw = preview(*args)
        path = t.folder / "observed.jsonl"
        path.write_bytes(path.read_bytes() + b" ")
        return raw

    monkeypatch.setattr(lab, "_preview", change)
    with pytest.raises(Invalid, match="^ar228_changed$"):
        lab.run(t.root, [])
    assert not (t.root / "ar226-ct2-layout").exists()
