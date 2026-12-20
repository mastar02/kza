"""Exercise FT59 pin, history, drift and file checks with synthetic receipts."""

from copy import deepcopy
import json
from unittest.mock import patch
import pytest

import delivery_project as d
from experiment import Invalid
from hybrid_run import encode, sha


def synthetic(root):
    files = {k: encode(dict(n=i)) for i, k in enumerate(sorted(d._FILES))}
    m = dict(
        schema="nexa-synthetic-ft58-v1",
        **d.p.POLICY,
        reader_commit=d.p.readers.READER,
        reader_source=d.p.readers.SOURCE,
        binary=d.p.BINARY,
        binary_commit=d.p.BUILT_AT,
        baseline=d.delivery.offline.BASELINE,
        specifications=d._digest(d.delivery.offline.SPECS),
        readers={k: sha(("old-" + k).encode()) for k in d.p.readers.NAMES},
        files={k: sha(v) for k, v in files.items()},
    )
    files["index.json"] = encode(m)
    d.stage.store_new(root, root / "ft58-projection", files)
    return sha(files["index.json"])


def make(native):
    def groups():
        return {
            k: dict(
                n=n,
                absent=u,
                empty=1,
                truncated=0,
                aligned_light=13 if k == "request" else 0,
            )
            for k, n, u in (
                ("request", 222, 90),
                ("control", 982, 802),
                ("off_literal", 6, 2),
            )
        }

    def lexical():
        return {
            k: dict(
                n=g["n"],
                native=dict(
                    status=dict(
                        absent=g["absent"],
                        empty=1,
                        truncated=0,
                        ok=g["n"] - g["absent"] - 1,
                    )
                ),
            )
            for k, g in groups().items()
        }

    def light():
        return {
            k: dict(n=n)
            for k, n in (
                ("request", 13),
                ("control", 0),
                ("request_cut", 3),
                ("control_cut", 0),
                ("request_no_cut_flag", 10),
                ("control_no_cut_flag", 0),
                ("off_literal", 6),
                ("light", 13),
            )
        }

    sides = ("forward", "reverse")
    return dict(
        fence=dict(
            **d.p.POLICY,
            waves=1204,
            published=312,
            ledger=d.delivery.LEDGER,
            baseline=d.delivery.offline.BASELINE,
            clock="source_samples_no_dispatch_time",
            repeats_are_independent=False,
            arms={
                name: {
                    side: {
                        k: dict(groups=light(), off_literal=[None] * 6)
                        for k in ("short", "pause")
                    }
                    for side in sides
                }
                for name in native
            },
        ),
        projection=dict(
            **d.p.POLICY,
            ledger=d.delivery.LEDGER,
            baseline=d.delivery.offline.BASELINE,
            readers=d._digest(native),
            arms={
                name: {side: dict(groups=groups()) for side in sides}
                for name in d.ext.arms(native)
            },
        ),
        words=dict(
            **d.p.POLICY,
            waves=1204,
            published=312,
            engines={name: {side: lexical() for side in sides} for name in native},
        ),
    )


@pytest.fixture
def fixed(tmp_path, monkeypatch):
    return scenario(tmp_path, monkeypatch)


def scenario(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    root.chmod(0o700)
    pins = {n: sha(("new-" + n).encode()) for n in d.delivery.ALTERNATIVES}
    parent = synthetic(root)
    monkeypatch.setattr(d.p, "_source", lambda: dict(files={"x": "y"}))
    monkeypatch.setattr(d.p.router, "_target", lambda path, pin: (path, pin))
    monkeypatch.setattr(
        d, "_schedule", lambda *_: ([1], {k: [0, 1] for k in d.p.readers.NAMES})
    )
    monkeypatch.setattr(d, "_score", lambda *args: make(args[-1]))
    return root, root / "binary", parent, pins


def test_guard_every_file_and_recompute_verification(fixed):
    root = fixed[0]
    digest = d.run(*fixed)
    assert d.run(*fixed, verify=digest) == digest
    out = root / "ft59-projection"
    raw = (out / "index.json").read_bytes()
    assert sha(raw) == digest
    m = json.loads(raw)
    assert m["parent"] == fixed[2] and m["original"] == d.delivery.ORIGINAL
    assert (
        m["synthetic_only"]
        and not m["independent_validation"]
        and not m["physical_actions_measured"]
    )
    for name in m["files"]:
        entry = out / name
        old = entry.read_bytes()
        entry.write_bytes(b"{}")
        with pytest.raises(Invalid):
            d.run(*fixed, verify=digest)
        entry.write_bytes(old)
    with pytest.raises(Invalid):
        d.run(*fixed)
    assert (out / "index.json").read_bytes() == raw
    assert d.run(*fixed, verify=digest) == digest


@pytest.mark.parametrize(
    "error",
    [
        "missing",
        "duplicate",
        "mixed",
        "unplanned",
        "typo",
        "foreign",
        "parent_pin",
        "parent_extra",
        "parent_file",
        "parent_flag",
        "parent_schema",
        "parent_count",
    ],
)
def test_foreign_schedules_cannot_call_program(fixed, error):
    root, binary, parent, pins = fixed
    folder = root / "ft58-projection"
    if error == "missing":
        del pins["ctces"]
    if error == "duplicate":
        pins["rnnte"] = pins["ctces"]
    if error == "mixed":
        pins["q17"] = sha(b"old-ctces")
    if error == "unplanned":
        pins["turbo"] = sha(b"turbo")
    if error == "typo":
        pins["nano"] = "b" * 63
    if error == "foreign":
        pins["cohere"] = None
    if error == "parent_pin":
        parent = "c" * 64
    if error == "parent_extra":
        (folder / "unexpected").touch()
    if error == "parent_file":
        (folder / "window.json").write_bytes(b"{}")
    if error in ("parent_flag", "parent_schema", "parent_count"):
        entry = folder / "index.json"
        m = json.loads(entry.read_bytes())
        if error == "parent_flag":
            m["independent_validation"] = 0
        if error == "parent_schema":
            m["schema"] = "bad"
        if error == "parent_count":
            m["files"].pop("window.json")
        entry.write_bytes(encode(m))
        parent = d._digest(m)
    with patch.object(d.p.router, "_target") as target, pytest.raises(Invalid):
        d.run(root, binary, parent, pins)
    target.assert_not_called()
    assert not (root / "ft59-projection").exists()


@pytest.mark.parametrize(
    "error",
    [
        "program",
        "source",
        "inventory",
        "score",
        "identity",
        "corrupt",
        "changed",
        "flag",
        "parent",
    ],
)
def test_dynamic_mismatch_aborts_atomically(fixed, monkeypatch, error):
    if error == "program":
        t = iter([0, 1])
        monkeypatch.setattr(d.p.router, "_target", lambda *_: next(t))
    if error == "source":
        t = iter([0, 1])
        monkeypatch.setattr(d.p, "_source", lambda: next(t))
    if error == "inventory":
        val = d._schedule(fixed[0], {}, fixed[3])
        t = iter([val, ([2], val[1])])
        monkeypatch.setattr(d, "_schedule", lambda *_: next(t))

    def changed(*args):
        m = make(args[-1])
        if error == "score":
            m["projection"]["arms"]["nano"]["reverse"]["groups"]["request"][
                "truncated"
            ] = 2
        if error == "identity":
            m["projection"]["ledger"] = "x"
        if error == "corrupt":
            m["words"]["engines"]["turbo"]["forward"]["control"]["n"] += 1
        if error == "changed":
            args[-2].append(2)
        if error == "flag":
            m["projection"]["physical_actions_measured"] = True
        if error == "parent":
            (fixed[0] / "ft58-projection" / "projection.json").write_bytes(b"{}")
        return m

    monkeypatch.setattr(d, "_score", changed)
    with pytest.raises(Invalid):
        d.run(*fixed)
    assert not (fixed[0] / "ft59-projection").exists()


def test_alternative_loaders_share_every_canonical_source():
    cases = {"a": 1, "b": 2}
    ledger = dict(a=None, b=2)
    baseline = dict(a=1, b=2)
    names = ("turbo", "rnnte")
    readers = {k: [] for k in names}
    batch = (cases, [], [], readers, ledger, baseline)
    parent = {
        "inputs": d._digest(batch),
        "readers": dict.fromkeys(d.p.readers.NAMES, "a" * 64),
    }
    observed = (cases, ledger, baseline, readers)
    with (
        patch.object(d.p, "_read", return_value=batch),
        patch.object(d.delivery, "load", return_value=observed) as load,
    ):
        assert d._schedule(None, parent, None) == (batch, readers)
        for i in range(4):
            data = deepcopy(list(observed))
            data[i].pop(next(iter(data[i])))
            load.return_value = data
            with pytest.raises(Invalid):
                d._schedule(None, parent, None)
        load.return_value = observed
        with pytest.raises(Invalid):
            d._schedule(None, parent | {"inputs": "f" * 64}, None)


def test_repeated_router_receipt_must_be_identical_between_populations():
    original = {"a": True}
    parent = dict(outcomes=d._digest(original), distinct_texts=1, files={}, readers={})
    batch = tuple(range(6))
    with (
        patch.object(d.p.router, "inspect", side_effect=[original, {"a": False}]),
        patch.object(d.p, "_report", return_value={}),
        patch.object(d.p, "_check"),
        pytest.raises(Invalid, match="ft59_disagreement"),
    ):
        d._score(None, None, parent, batch, {})


def test_changed_warning_order_rejected_before_comparison():
    old = dict(overlay=dict(tails=d._digest([0, 1])))
    parent = dict(
        outcomes=d._digest({}),
        distinct_texts=0,
        files={"overlay.json": d._digest(old["overlay"])},
        readers={},
    )
    with (
        patch.object(d.p.router, "inspect", return_value={}),
        patch.object(d.p, "_report", return_value=old),
        patch.object(d.p, "_check"),
        patch.object(d.p.veto, "align", return_value=[1, 0]),
        patch.object(d.delivery_fence, "report") as report,
        pytest.raises(Invalid, match="ft59_tails"),
    ):
        d._score(None, None, parent, tuple(range(6)), {})
    report.assert_not_called()


@pytest.mark.parametrize("change", ["clock", "limit", "group", "pinned", "reference"])
def test_timing_table_fails_closed(change):
    names = dict.fromkeys(d.p.readers.NAMES, 0)
    tables = make(names)
    entry = tables["fence"]
    panel = entry["arms"]["turbo"]["reverse"]["pause"]
    if change == "clock":
        entry["clock"] = "dispatch"
    if change == "limit":
        entry["production_authorized_by_report"] = True
    if change == "group":
        panel["groups"]["control"]["n"] -= 1
    if change == "pinned":
        entry["ledger"] = "b" * 64
    if change == "reference":
        panel["off_literal"].pop()
    with pytest.raises(Invalid):
        d._validate(tables, names)


def test_native_aligned_light_cannot_count_all_requests_or_only_non_cut():
    native = dict.fromkeys(d.p.readers.NAMES, 0)
    tables = make(native)
    d._validate(tables, native)
    arm = tables["fence"]["arms"]["nano"]["reverse"]["short"]["groups"]
    for k, n in (
        ("request", 222),
        ("request_cut", 0),
        ("request_no_cut_flag", 11),
        ("off_literal", 4),
        ("light", 12),
    ):
        old = arm[k]["n"]
        arm[k]["n"] = n
        with pytest.raises(Invalid, match="ft59_light_population"):
            d._validate(tables, native)
        arm[k]["n"] = old
    # Changing the partition and table together still cannot contradict the router.
    arm["request_cut"]["n"] = 4
    arm["request"]["n"] = arm["light"]["n"] = 14
    with pytest.raises(Invalid, match="ft59_light_population"):
        d._validate(tables, native)


def test_validate_every_single_and_paired_arm():
    native = dict.fromkeys(d.p.readers.NAMES, 0)
    assert len(d.ext.arms(native)) == 21
    for k in ("nano+turbo", "unplanned"):
        tables = make(native)
        records = tables["projection"]["arms"]
        if k in records:
            del records[k]
        else:
            records[k] = {}
        with pytest.raises(Invalid, match="ft59_tables"):
            d._validate(tables, native)


def test_verification_failure_keeps_publication_absent(fixed):
    with (
        patch.object(d.vd, "_verify", side_effect=Invalid("injected")),
        pytest.raises(Invalid, match="injected"),
    ):
        d.run(*fixed)
    assert {p.name for p in fixed[0].iterdir()} == {"ft58-projection"}
    assert d.run(*fixed)


def test_failed_report_never_prints_input(fixed, capsys):
    root, binary, parent, pins = fixed
    args = [
        str(root),
        "--binary",
        str(binary),
        "--parent",
        parent,
        *[v for k, x in pins.items() for v in ("--" + k, x)],
    ]
    with patch.object(d, "_score", side_effect=KeyError("secret input")):
        assert d.main(args) == 2
    streams = capsys.readouterr()
    assert not streams.out and streams.err.strip() == '{"error":"ft59_invalid"}'
