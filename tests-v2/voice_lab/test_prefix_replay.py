"""FT93-R. Fabricated FT85, FT89-R and FT92-W inventories, no model I/O."""

from collections import Counter
import json
from types import SimpleNamespace

import pytest

from experiment import Invalid
from hybrid_run import encode, sha
import prefix_replay as lab
from test_causal_reads import measure
from test_prefix_words import _bank, CONTROL, OFF

# Worker modules as used by the FT92-W CPU producer at 2ff6e194.
REVIEW = lab.whisper.rw.WORKER / "nexa_ml" / "review.py"
SLOT = lab.whisper.rw.WORKER / "nexa_ml" / "slot.py"
FT92_SLOT = "6b056efb8e314e6baea1c464de4b318e69530d99db3450fb55075dfe5c3f3cf3"
FT92_REVIEW = "51af4991bb5d2af2044ab294e8d556ce4ee152758c9ca8b29409e4795c14b19c"


def test_current_worker_cannot_replay_the_historical_cpu_run(monkeypatch):
    monkeypatch.setattr(lab.exp, "source", lambda: dict(git="d" * 40))
    assert lab.exp.digest(SLOT) != FT92_SLOT
    assert lab.exp.digest(REVIEW) != FT92_REVIEW
    assert lab._sources(False)["git"] == "d" * 40
    with pytest.raises(Invalid, match="^ft93r_source$"):
        lab._sources(True)


@pytest.mark.parametrize(
    "module,digest", [("review", FT92_REVIEW), ("slot", FT92_SLOT)]
)
def test_mixed_worker_cannot_replay_the_historical_cpu_run(monkeypatch, module, digest):
    monkeypatch.setattr(lab.exp, "source", lambda: dict(git="d" * 40))
    current = lab.whisper._source

    def mixed_cpu():
        source = current()
        source["worker"][module] = digest
        return source

    monkeypatch.setattr(lab.whisper, "_source", mixed_cpu)
    with pytest.raises(Invalid, match="^ft93r_source$"):
        lab._sources(True)


def _observed(name, pcm, difference):
    data = measure(pcm)
    if name in ("q17", *lab.consensus.OPTIONAL):
        data["diagnostics"] = None
    for rows in data["passes"]:
        if name == "q17":
            for row in rows:
                row["read"]["tokens"] = 1
        for row in rows:
            if row["key"] == next(iter(pcm)):
                row["read"].update(text=OFF, status="ok")
    last = data["passes"][1][-1]["read"]
    if name == "q17" and difference == "tokens":
        last["tokens"] = 2
    if name == "q17" and difference == "status":
        data["passes"][0][0]["read"]["tokens"] = 64
        last.update(tokens=64, status="truncated")
    if name == "nano" and difference == "text":
        last["text"] = OFF.upper()
    if name == "review-cpu" and difference == "risk":
        last["text"] = CONTROL
    return data


@pytest.fixture
def build(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    root.chmod(0o700)
    monkeypatch.setattr(lab.exp, "source", lambda: dict(git="d" * 40))
    # Simulate just the worker in these historical FT92-W inventories.
    # Keep all other source checks and the full FT93-R producer pins.
    current = lab.whisper._source

    def historical_cpu():
        source = current()
        source["worker"]["review"] = FT92_REVIEW
        source["worker"]["slot"] = FT92_SLOT
        return source

    monkeypatch.setattr(lab.whisper, "_source", historical_cpu)
    engines = {k: dict(test=k) for k in lab.consensus.NAMES}
    monkeypatch.setattr(
        lab.base, "CONTEXT", {k: sha(encode(v)) for k, v in engines.items()}
    )

    def forbidden(*a, **kw):
        pytest.fail("unexpected inference or model access")

    for module in (lab.vd, lab.whisper):
        for field in ("_infer", "_runtime"):
            monkeypatch.setattr(module, field, forbidden)

    def create(suite="vd54", extended=False, difference=None):
        calls = []
        sig = dict(streams={k: sha(k.encode()) for k in lab.base.bank._paths(suite)})
        geom = sha(encode(sig))
        lab.store.store_new(
            root, root / ("ft85r-" + suite), {"summary.json": encode(sig)}
        )
        (root / lab.base.bank.FOLDERS[suite]).mkdir(mode=0o700)
        slots, runs = _bank(dict(extra=1), dict(request=False), ba1=suite == "ba1")
        pcm = lab.base.words.matrix(slots, runs)

        def read(path, bank, ordered):
            assert (
                path == root
                and bank == suite
                and ordered == list(sig["streams"].values())
            )
            calls.append(bank)
            return slots, runs, sig

        monkeypatch.setattr(lab.base.bank, "_read", read)
        specs, dirs = [], {}
        for name in lab.consensus.NAMES + (lab.consensus.OPTIONAL if extended else ()):
            cpu = name in lab.consensus.OPTIONAL
            kind = "ft92w" if cpu else "ft89r"
            module = lab.whisper if cpu else lab.base
            source = module._source()
            source["reader"]["git"] = lab.PRODUCERS[kind][0]
            engine = lab.whisper._engine(name, "int8") if cpu else engines[name]
            observed = _observed(name, pcm, difference)
            files = lab.base._outputs(
                source, suite, geom, name, engine, (slots, runs, pcm), observed
            )
            if cpu:
                index = json.loads(files["index.json"])
                files["index.json"] = encode(dict(index, schema=lab.whisper.SCHEMA))
            dirs[name] = root / f"{kind}-{suite}-{name}"
            lab.store.store_new(root, dirs[name], files)
            specs.append(name + "=" + sha(files["index.json"]))
        return SimpleNamespace(
            root=root,
            calls=calls,
            specs=specs,
            dirs=dirs,
            geom=geom,
            suite=suite,
            args=(root, suite, geom, specs),
            out=root / f"ft93r-{suite}-{len(specs)}",
            cli=[str(root), suite, "--geometry", geom, "--readers", *specs],
        )

    return create


@pytest.mark.parametrize(("suite", "extended"), [("ba1", False), ("vd54", True)])
def test_cli_rebuild_once_per_reader_and_twice_per_geometry(
    build, suite, extended, monkeypatch, capsys
):
    r = build(suite, extended)
    seen = Counter()
    original = lab.store.locked

    def locked(path, *args, **kwargs):
        if path.name == "passes.json":
            seen[path.parent] += 1
        return original(path, *args, **kwargs)

    monkeypatch.setattr(lab.store, "locked", locked)
    assert lab.main(r.cli) == 0
    assert r.calls == [suite, suite]
    assert seen == Counter(r.dirs.values())
    assert set(lab._snapshot(r.out)[1]) == {
        "index.json",
        "forward.json",
        "reverse.json",
    }
    contents = {p.name: original(p) for p in r.out.iterdir()}
    pin = sha(contents["index.json"])
    captured = capsys.readouterr()
    assert captured.out == pin + "\n" and captured.err == ""
    idx = json.loads(contents["index.json"])
    assert idx["slots"] == (1204 if suite == "ba1" else 240)
    assert (
        idx["bank"] == suite and idx["geometry"] == r.geom and idx["distinct_pcm"] == 3
    )
    assert idx["synthetic_only"] and not idx["production_authorized_by_report"]
    assert not idx["functional_success_measured"] and not idx["independent_validation"]
    assert not idx["divergent"] and not idx["reports_differ"]
    assert idx["source"]["git"] == "d" * 40
    assert set(idx["source"]["producers"]) == (
        {"ft89r", "ft92w"} if extended else {"ft89r"}
    )
    assert {n: m["index_sha256"] for n, m in idx["readers"].items()} == lab._specs(
        r.specs
    )
    assert contents["forward.json"] == contents["reverse.json"]
    assert idx["files"] == {k: sha(v) for k, v in contents.items() if k != "index.json"}
    report = json.loads(contents["forward.json"])
    assert set(report["families"]) == set(r.dirs)
    assert report["positions"]["a"]["families_2"]["guarded"]["matched_complete"] == [0]
    for raw in contents.values():
        assert encode(json.loads(raw)) == raw
        assert all(
            t not in raw for t in (b"Nexa", str(r.root).encode(), b"fictional-script-")
        )
    before = lab._snapshot(r.out)
    assert lab.main([*r.cli, "--verify", pin]) == 0
    assert capsys.readouterr().out == pin + "\n"
    assert seen == Counter([*r.dirs.values(), *r.dirs.values()])
    with pytest.raises(Invalid, match="ft93r_exists"):
        lab.run(*r.args)
    assert lab._snapshot(r.out) == before


@pytest.mark.parametrize(
    ("difference", "name"),
    [("tokens", "q17"), ("text", "nano"), ("risk", "review-cpu"), ("status", "q17")],
)
def test_divergence_even_if_consensus_is_identical(build, difference, name):
    r = build(extended=True, difference=difference)
    pin = lab.run(*r.args)
    idx = json.loads(lab.store.locked(r.out / "index.json", pin))
    assert idx["divergent"] and idx["reports_differ"] == (
        difference in ("risk", "status")
    )
    changed = idx["readers"][name]
    assert (
        changed["divergent"] == 1
        and changed["forward_sha256"] != changed["reverse_sha256"]
    )
    assert changed["differences"]["text" if difference == "risk" else difference] == 1
    assert sum(c["divergent"] for c in idx["readers"].values()) == 1
    if difference == "risk":
        for order, expected in (("forward", [0]), ("reverse", [])):
            report = json.loads(lab.store.locked(r.out / (order + ".json")))
            assert (
                report["positions"]["a"]["families_2"]["guarded"]["matched_complete"]
                == expected
            )
    assert lab.run(*r.args, pin) == pin


def test_reader_list_and_options_are_closed(build, capsys):
    r = build()
    a = r.specs
    for bad in (
        a[:-1],
        a + [a[0]],
        a[:-1] + [a[1]],
        a[:-1] + ["other=" + "0" * 64],
        a[:-1] + ["q17=" + "A" * 64],
        a[:-1] + ["q17=" + a[0].split("=")[1]],
        a[:-1] + ["q17=" + "1" * 63],
        a[:-1] + ["review-cpu=" + "0" * 64],
    ):
        with pytest.raises(Invalid):
            lab.run(*r.args[:3], bad)
    for extra in (
        ["--verify", "1" * 64, "--verify", "1" * 64],
        ["--geometry", r.geom],
        ["--readers", *a],
    ):
        assert lab.main([*r.cli, *extra]) == 2
    captured = capsys.readouterr()
    assert captured.out == "" and captured.err == "FT93-R invalid\n" * 3
    assert not r.out.exists()


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ("git", "ft93r_identity"),
        ("module", "ft93r_identity"),
        ("worker", "ft93r_identity"),
        ("geometry", "ft93r_identity"),
        ("bank", "ft93r_identity"),
        ("name", "ft93r_identity"),
        ("engine", "ft93r_engine"),
        ("whisper", "ft93r_whisper"),
        ("backend", "ft92w_backend"),
        ("schema", "ft93r_receipt"),
        ("reverse_order", "vd54i_order"),
        ("samples", "vd54i_order"),
        ("missing", "vd54i_length"),
        ("tokens", "vd54i_tokens"),
        ("cost", "ft93r_receipt"),
        ("report", "ft93r_receipt"),
        ("noncanonical", "ft93r_receipt"),
        ("extra", "ft93r_receipt"),
    ],
)
def test_resealed_incompatible_inputs_fail_before_publication(build, change, reason):
    cpu = change in ("whisper", "backend", "schema", "worker")
    name = "review-cpu" if cpu else "q17" if change == "tokens" else "rnnte"
    r = build(extended=cpu)
    folder = r.dirs[name]
    idx = folder / "index.json"
    doc = json.loads(idx.read_bytes())
    if change == "git":
        doc["source"]["reader"]["git"] = "d" * 40
    elif change == "module":
        doc["source"]["modules"]["prefix_words"] = "0" * 64
    elif change == "worker":
        doc["source"]["worker"]["review"] = lab.exp.digest(REVIEW)
    elif change in ("bank", "geometry", "name"):
        doc[change] = {"bank": "ba1", "geometry": "1" * 64, "name": "ctces"}[change]
    elif change == "engine":
        doc["engine"] = {"test": "nano"}
    elif change == "whisper":
        doc["engine"]["decoder"]["beam"] = 5
    elif change == "backend":
        doc["engine"]["decoder"]["backend"] = "auto"
    elif change == "schema":
        doc["schema"] = "nexa-synthetic-ft89r-v1"
    elif change == "cost":
        doc["summary"]["divergent"] = 1
    elif change == "extra":
        lab.store.publish(folder / "extra", b"{}")
    elif change == "report":
        path = folder / "forward.json"
        path.write_bytes(encode({"empty": True}))
        doc["files"][path.name] = sha(path.read_bytes())
    else:
        path = folder / "passes.json"
        data = json.loads(path.read_bytes())
        rows = data["passes"][1]
        if change == "reverse_order":
            rows.reverse()
        elif change == "samples":
            rows[0]["samples"] += 1
        elif change == "missing":
            rows.pop()
        elif change == "tokens":
            rows[-1]["read"]["tokens"] = True
        path.write_bytes(encode(data) + (b" " if change == "noncanonical" else b""))
        doc["files"][path.name] = sha(path.read_bytes())
    idx.write_bytes(encode(doc))
    r.specs[list(r.dirs).index(name)] = name + "=" + sha(idx.read_bytes())
    with pytest.raises(Invalid, match=reason):
        lab.run(*r.args)
    assert not r.out.exists()


@pytest.mark.parametrize(
    "change",
    [
        "input_pin",
        "geometry_pin",
        "removed",
        "symlink",
        "output_pin",
        "output_body",
        "output_extra",
    ],
)
def test_external_authentication_and_immutable_output(build, change, capsys):
    r = build()
    args = r.cli.copy()
    if change.startswith("output_"):
        pin = lab.run(*r.args)
        args.extend(["--verify", "f" * 64 if change == "output_pin" else pin])
        if change == "output_body":
            (r.out / "reverse.json").write_bytes(b"{}")
        if change == "output_extra":
            lab.store.publish(r.out / "extra.json", b"{}")
        previous = lab._snapshot(r.out)
    elif change == "input_pin":
        args[5] = "rnnte=" + "f" * 64
    elif change == "geometry_pin":
        args[3] = "e" * 64
    else:
        path = r.dirs["rnnte"] / "forward.json"
        path.unlink()
        if change == "symlink":
            path.symlink_to(path.with_name("reverse.json"))
    assert lab.main(args) == 2
    captured = capsys.readouterr()
    assert captured.out == "" and captured.err == "FT93-R invalid\n"
    if change.startswith("output_"):
        assert previous == lab._snapshot(r.out)
    else:
        assert not r.out.exists()


@pytest.mark.parametrize(
    "change", ["after_read", "stream", "geometry", "source", "order", "reader_source"]
)
def test_changes_during_replay_are_rejected(build, monkeypatch, change):
    r = build()
    original = lab.base._inventory

    def altered(*args):
        slots, runs, pcm = original(*args)
        if len(r.calls) == 2:
            if change == "after_read":
                (r.dirs["rnnte"] / "passes.json").write_bytes(b"{}")
            elif change == "stream":
                lab.store.publish(
                    r.root / lab.base.bank.FOLDERS[r.suite] / "new.jsonl", b"{}"
                )
            elif change == "geometry":
                (r.root / "ft85r-vd54" / "summary.json").write_bytes(b"{}")
            elif change == "source":
                monkeypatch.setattr(lab.exp, "source", lambda: dict(git="e" * 40))
            elif change == "reader_source":
                source = lab.base._source()
                source["modules"]["measure"] = "2" * 64
                monkeypatch.setattr(lab.base, "_source", lambda: source)
            else:
                pcm = dict(reversed(list(pcm.items())))
        return slots, runs, pcm

    monkeypatch.setattr(lab.base, "_inventory", altered)
    with pytest.raises(
        Invalid, match="ft93r_source" if change == "reader_source" else "ft93r_drift"
    ):
        lab.run(*r.args)
    assert not r.out.exists()


def test_identical_readings_cannot_produce_two_scores(build, monkeypatch):
    r = build()
    original = lab.consensus.report

    def inconsistent(slots, runs, columns):
        data = original(slots, runs, columns)
        data["groups"]["all"]["scheduled"] += int(
            list(columns["nano"])[0] > list(columns["nano"])[-1]
        )
        return data

    monkeypatch.setattr(lab.consensus, "report", inconsistent)
    with pytest.raises(Invalid, match="ft93r_repeat"):
        lab.run(*r.args)
    assert not r.out.exists()


@pytest.mark.parametrize("folder", ["reader", "output"])
def test_verify_includes_late_changes_to_already_checked_files(
    build, monkeypatch, folder
):
    r = build()
    pin = lab.run(*r.args)
    check = lab.vd._verify

    def drift(*args):
        check(*args)
        target = r.out if folder == "output" else r.dirs["q17"]
        (target / "reverse.json").write_bytes(b"{}")

    monkeypatch.setattr(lab.vd, "_verify", drift)
    with pytest.raises(Invalid, match="ft93r_changed"):
        lab.run(*r.args, pin)
