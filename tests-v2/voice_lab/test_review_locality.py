"""RW13. Only synthetic RW6 receipts; no affinity change or native worker."""

import sys
from types import SimpleNamespace

import pytest

import review_locality as run
import review_locality_boot as boot
import review_locality_inputs as inp
import review_locality_score as score
import test_review_perf as prior
from experiment import Invalid
from verifier_io import encode, sha

PLAN = {"rw6": prior.PLAN}
PIN = sha(encode(PLAN))


def fixture(n):
    job = boot.job(n)
    perf = prior.block(job["rw6_ordinal"])
    perf["affinity"] = len(job["cpus"])
    for read in perf["calls"]:
        ms = 4_000 if job["arm"] == "free" else 3_800
        read.update(prior.usage(ms), worker_ms=ms)
    return score.receipt(n, PIN, perf, job["cpus"], [4] * 36)


def reseal(records, n):
    row = records[n]
    row.pop("sha256")
    row["sha256"] = sha(encode(row))


@pytest.fixture()
def records():
    return [fixture(n) for n in range(12)]


def summarize(records):
    return score.summarize(records, prior.GRID, PIN)


def test_registered_groups_mirror_both_orders_and_compare_each_contemporary_control(
    records,
):
    result = summarize(records)
    expected = {
        "free": [0, 5, 7, 10],
        "local": [1, 4, 8, 9],
        "spread": [2, 3, 6, 11],
    }
    for arm, positions in expected.items():
        rows = result[arm]["passes"]
        assert [r["ordinal"] for r in rows] == positions
        assert [r["reference"] for r in rows] == expected["free"]
        assert [r["delta"]["faster"] for r in rows] == [0 if arm == "free" else 16] * 4
        assert not result[arm]["vetoes"]
        assert result[arm]["pooled"]["count"] == 64
        for i, n in enumerate(positions):
            spec = boot.job(n)
            assert spec["arm"] == arm and spec["group"] == 1 + i // 2
            assert spec["reverse"] == (i % 2 == 1)
            assert spec["rw6_ordinal"] == (7 if i % 2 else 0)
    assert [boot.job(n)["cpus"] for n in (1, 2, 6, 8)] == [
        [1, 2, 3, 4],
        [1, 7, 13, 19],
        [4, 10, 16, 22],
        [19, 20, 21, 22],
    ]
    for r in records[10]["rw6_block"]["calls"]:
        r.update(prior.usage(3900), worker_ms=3900)
    reseal(records, 10)
    result = summarize(records)
    assert result["local"]["vetoes"] == ["9_speed"]
    assert result["spread"]["vetoes"] == ["11_speed"]


def test_clocks_do_not_mask_warmup_text_or_tiny_score_drift(records):
    records[5]["rw6_block"]["warmup"]["text_sha256"] = "a" * 64
    row = records[9]["rw6_block"]["calls"][0]
    row["scores"][1] += 1e-12
    row.update(score.rw6.fingerprints(row["scores"]))
    for n in (5, 9):
        reseal(records, n)
    results = summarize(records)
    assert results["free"]["passes"][1]["vs_first"]["warmup"]["text_sha256"] == [16]
    assert all("unstable_control" in results[a]["vetoes"] for a in ("local", "spread"))
    assert {"9_repeat", "9_parity"} <= set(results["local"]["vetoes"])
    diff = results["local"]["passes"][-1]["vs_free"]["calls"]
    assert diff["f64_sha256"] == [15] and diff["f32_sha256"] == []


def test_block_thresholds_are_inclusive_except_for_rpc_budget():
    baseline = [prior.usage(4000) for _ in range(16)]
    measurements = [prior.usage(3800) for _ in range(16)]
    for b, m in zip(baseline, measurements, strict=True):
        b.update(after_bytes=100, peak_kib=100)
        m.update(after_bytes=105, peak_kib=105, cpu_ns=b["cpu_ns"] * 105 // 100)
    assert not score.limits(measurements, baseline, False)
    measurements[0]["cpu_ns"] += 1
    measurements[0].update(after_bytes=106, peak_kib=106, wall_ns=18_000 * 10**6)
    assert set(score.limits(measurements, baseline, False)) == {
        "tail",
        "cpu",
        "budget",
        "rss",
        "hwm",
    }


@pytest.mark.parametrize(
    "path,bad",
    [
        (("plan_sha256",), "0" * 64),
        (("job", "ordinal"), True),
        (("job", "arm"), "spread"),
        (("allowed",), [1, 7, 13, 19]),
        (("checked_threads", 0), False),
        (("checked_threads",), [4] * 35),
        (("rw6_block", "nice"), 14),
        (("rw6_block", "threads"), 2),
        (("rw6_block", "affinity"), 48),
        (("rw6_block", "backend"), "int8"),
        (("rw6_block", "calls", 4, "peak_kib"), 11),
        (("rw6_block", "load", "wall_ns"), None),
        (("rw6_block", "warmup", "wall_ns"), None),
        (("rw6_block", "calls", 0, "wall_ns"), "100"),
        (("rw6_block", "calls", 1, "pcm_sha256"), "1" * 64),
        (("rw6_block", "calls", 1, "text"), prior.SECRET),
        (("unexpected",), prior.SECRET),
    ],
)
def test_bad_receipt_rejected_even_with_rebuilt_block_seal(records, path, bad):
    entry = records[1]
    for key in path[:-1]:
        entry = entry[key]
    entry[path[-1]] = bad
    reseal(records, 1)
    with pytest.raises(Invalid):
        summarize(records)


def test_invalid_input_timer_does_not_hide_an_unrelated_validator_error(
    records, monkeypatch
):
    perf = records[1]["rw6_block"]
    perf["calls"][3]["wall_ns"] = []
    reseal(records, 1)
    with pytest.raises(Invalid, match="^rw13_receipt$"):
        score.validate(records[1], 1, prior.GRID, PIN)

    def bug(*args):
        raise TypeError(prior.SECRET)

    monkeypatch.setattr(score.rw6, "validate", bug)
    with pytest.raises(TypeError):
        score.validate(fixture(1), 1, prior.GRID, PIN)


@pytest.mark.parametrize("phase", ["warmup", "last"])
@pytest.mark.parametrize(
    "field,bad,reason",
    [
        ("wall_ns", True, "rw13_receipt"),
        ("wall_ns", False, "rw13_receipt"),
        ("wall_ns", None, "rw13_receipt"),
        ("wall_ns", "100", "rw13_receipt"),
        ("wall_ns", 4e9, "rw13_receipt"),
        ("worker_ms", True, "rw6_read"),
        ("worker_ms", False, "rw6_read"),
        ("worker_ms", None, "rw6_read"),
        ("worker_ms", "100", "rw6_read"),
    ],
)
def test_timer_types_are_checked_before_wall_division(
    records, phase, field, bad, reason
):
    block = records[1]["rw6_block"]
    read = block["warmup"] if phase == "warmup" else block["calls"][-1]
    read[field] = bad
    reseal(records, 1)
    with pytest.raises(Invalid) as error:
        score.validate(records[1], 1, prior.GRID, PIN)
    assert error.value.args == (reason,)


@pytest.mark.parametrize("value", [float("inf"), float("nan")])
def test_nonfinite_worker_timer_cannot_be_sealed_or_validated(records, value):
    row = records[1]
    row["rw6_block"]["warmup"]["worker_ms"] = value
    with pytest.raises(ValueError):
        encode(row)
    # No canonical bytes exist. Even before checking the seal, RW6 must
    # reject the in-memory read at its own type guard.
    with pytest.raises(Invalid, match="^rw6_read$"):
        score.validate(row, 1, prior.GRID, PIN)


@pytest.mark.parametrize(
    "shape", ["valid", "missing", "null", "empty", "short", "long", "dict", "string"]
)
def test_malformed_warmup_with_mixed_faults_preserves_the_closed_cli_reason(
    tmp_path, monkeypatch, capsys, records, shape
):
    # RW6 rejects the shape of calls before indexing or timing any read.
    # Only a full block reaches the division protected by RW13.
    doc = run.report(PLAN, PIN, records)
    block = doc["records"][1]["rw6_block"]
    block["warmup"]["wall_ns"] = prior.SECRET
    assert len(block["calls"]) == 16
    if shape == "missing":
        del block["calls"]
    elif shape == "null":
        block["calls"] = None
    elif shape == "empty":
        block["calls"] = []
    elif shape == "dict":
        block["calls"] = {str(i): row for i, row in enumerate(block["calls"])}
    elif shape == "string":
        block["calls"] = "X" * 16
    elif shape in ("short", "long"):
        block["calls"][0]["wall_ns"] = None
        if shape == "short":
            block["calls"].pop()
        else:
            block["calls"].append(block["calls"][-1])
    reseal(doc["records"], 1)
    root = tmp_path.resolve()
    path = root / "report.json"
    raw = encode(doc)
    assert encode(run.parse(raw.decode())) == raw
    path.write_bytes(raw)
    path.chmod(0o600)
    setup_run(monkeypatch, lambda: pytest.fail("rechecked an invalid receipt"))
    monkeypatch.setattr(run, "launch", lambda *_: pytest.fail("inferred during verify"))
    monkeypatch.setattr(
        sys, "argv", ["rw13", str(root), str(path), "--verify", sha(raw)]
    )
    assert run.main() == 1
    reason = "rw13_receipt" if shape == "valid" else "rw6_block"
    assert capsys.readouterr() == ("", f"RW13 {reason}\n")


@pytest.mark.parametrize("key", ["load", "calls", "warmup"])
def test_incomplete_rw6_objects_keep_their_original_rejection(records, key):
    perf = records[1]["rw6_block"]
    read = perf["calls"][1] if key == "calls" else perf[key]
    del read["cpu_ns"]
    reseal(records, 1)
    reason = "rw6_block" if key == "load" else "rw6_read"
    with pytest.raises(Invalid, match=f"^{reason}$"):
        score.validate(records[1], 1, prior.GRID, PIN)


def test_missing_repeated_reversed_and_tampered_blocks(records):
    with pytest.raises(Invalid):
        summarize(records[1:])
    with pytest.raises(Invalid):
        summarize([records[0], *records[:-1]])
    with pytest.raises(Invalid):
        summarize(records[::-1])
    records[1]["rw6_block"]["calls"][0]["wall_ns"] += 1
    with pytest.raises(Invalid):
        summarize(records)
    records[1]["rw6_block"]["calls"].reverse()
    reseal(records, 1)
    with pytest.raises(Invalid):
        summarize(records)


def setup_run(monkeypatch, check):
    monkeypatch.setattr(run, "parent", lambda: None)
    monkeypatch.setattr(inp, "bind", lambda _: (PLAN, [], check, PIN))
    monkeypatch.setattr(run, "launch", lambda path, n, pin: fixture(n))


def test_frozen_replay_runs_no_worker_and_rejects_fully_resealed_edits(
    monkeypatch, tmp_path, capsys
):
    root = tmp_path.resolve()
    path = root / "local.json"
    checks = []
    setup_run(monkeypatch, lambda: checks.append(True))
    assert run.run(root, path, preflight=True) == PIN and not path.exists()
    monkeypatch.setattr(sys, "argv", ["rw13", str(root), str(path)])
    assert run.main() == 0
    captured = capsys.readouterr()
    raw = path.read_bytes()
    assert captured.out == sha(raw) + "\n"
    assert captured.err.splitlines() == [f"RW13_PLAN {PIN}"] + [
        f"RW13_DONE {i}" for i in range(1, 13)
    ]
    assert run.parse(raw)["records"][0]["rw6_block"]["warmup"]["text_sha256"] == sha(
        f"{prior.SECRET}16".encode()
    )
    assert prior.SECRET.encode() not in raw
    assert path.stat().st_mode & 0o777 == 0o600
    assert not run.parse(raw)["production_authorized_by_report"]
    monkeypatch.setattr(run, "launch", lambda *args: pytest.fail("reran worker"))
    assert run.run(root, path, verify=sha(raw)) == sha(raw)
    assert len(checks) == 3
    with pytest.raises(Invalid, match="^rw13_location$"):
        run.run(root, path)
    with pytest.raises(Invalid, match="^rw13_seal$"):
        run.run(root, path, verify="0" * 64)
    for field in ("summary", "records", "plan", "production_authorized_by_report"):
        doc = run.parse(raw)
        if field == "records":
            doc["records"][1]["allowed"][0] = 0
            reseal(doc["records"], 1)
        else:
            doc[field] = True
        path.write_bytes(encode(doc))
        reason = "rw13_binding" if field == "records" else "rw13_replay"
        with pytest.raises(Invalid, match=f"^{reason}$"):
            run.run(root, path, verify=sha(path.read_bytes()))


def test_failed_close_cannot_publish(monkeypatch, tmp_path):
    failure = Invalid("rw13_drift")

    def reject():
        raise failure

    setup_run(monkeypatch, reject)
    root = tmp_path.resolve()
    with pytest.raises(Invalid) as error:
        run.run(root, root / "local.json")
    assert error.value is failure
    assert not list(root.iterdir())


def test_an_output_created_during_execution_is_never_replaced(
    monkeypatch, tmp_path, capsys
):
    root = tmp_path.resolve()
    path = root / "local.json"
    other = b"other output"
    setup_run(monkeypatch, lambda: path.write_bytes(other))
    monkeypatch.setattr(sys, "argv", ["rw13", str(root), str(path)])
    assert run.main() == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.splitlines() == [
        f"RW13_PLAN {PIN}",
        *(f"RW13_DONE {i}" for i in range(1, 13)),
        "RW13 unavailable",
    ]
    assert list(root.iterdir()) == [path] and path.read_bytes() == other


def test_delta_joins_unequal_durations_by_crop_not_position():
    refs = [dict(index=i, **prior.usage(3000 + 1000 * i)) for i in range(3)]
    calls = [
        dict(
            row,
            wall_ns=row["wall_ns"] - faster * 10**6,
            cpu_ns=row["cpu_ns"] + extra * 10**6,
        )
        for row, faster, extra in zip(refs, (3, 5, 1), (10, 200, 30), strict=True)
    ]
    assert score.delta(calls[::-1], refs) == {
        "faster": 3,
        "same": 0,
        "slower": 0,
        "wall_ms": {"p50": -3, "p95": -1, "maximum": -1},
        "cpu_ms": {"p50": 30, "p95": 200, "maximum": 200},
    }


def test_control_reports_absolute_limits_separately_from_parity_drift(records):
    calls = records[5]["rw6_block"]["calls"]
    for c in calls:
        c.update(prior.usage(4200))
    assert score.limits(calls, calls, True) == []
    for c in calls:
        c.update(prior.usage(4201))
    calls[0].update(prior.usage(18_000), cpu_ns=18_000 * 5 * 10**6)
    reseal(records, 5)
    result = summarize(records)
    assert result["free"]["vetoes"] == ["5_median", "5_budget", "5_cores"]
    # RW13 reports absolute limits of the free control. Only output drift
    # invalidates both alternatives. Their paired limits are still applied.
    for arm in ("local", "spread"):
        assert not result[arm]["vetoes"]
        assert result[arm]["passes"][1]["reference"] == 5


@pytest.mark.parametrize("part", ["load", "warmup", "calls"])
def test_internal_measurement_timeout_checks_every_stage(records, part):
    perf = records[1]["rw6_block"]
    call = perf["calls"][8] if part == "calls" else perf[part]
    call["wall_ns"] = 1200 * 10**9
    reseal(records, 1)
    score.validate(records[1], 1, prior.GRID, PIN)
    call["wall_ns"] += 1
    reseal(records, 1)
    with pytest.raises(Invalid, match="^rw13_measurement$"):
        score.validate(records[1], 1, prior.GRID, PIN)


@pytest.mark.parametrize(
    "fault,reason",
    [
        ("mode", "rw13_seal"),
        ("absent", "rw13_seal"),
        ("symlink", "rw13_seal"),
        ("hardlink", "rw13_seal"),
        ("fifo", "rw13_seal"),
        ("directory", "rw13_seal"),
        ("malformed", "rw13_replay"),
        ("list", "rw13_replay"),
        ("missing", "rw13_replay"),
        ("null", "rw13_replay"),
        ("duplicate", "rw13_replay"),
        ("non_utf8", "rw13_replay"),
        ("null_records", "rw13_count"),
        ("scalar_records", "rw13_count"),
    ],
)
def test_cold_replay_rejects_invalid_file_or_document(
    tmp_path, monkeypatch, fault, reason
):
    import os

    root = tmp_path.resolve()
    path = root / "report.json"
    setup_run(monkeypatch, lambda: pytest.fail("rechecked an invalid document"))
    monkeypatch.setattr(run, "launch", lambda *_: pytest.fail("inferred during verify"))
    data = {
        "malformed": b"{",
        "list": encode([]),
        "null": encode(None),
        "duplicate": b'{"records":[],"records":[]}\n',
        "non_utf8": b'{"records":"\xff"}\n',
        "null_records": encode({"records": None}),
        "scalar_records": encode({"records": 123}),
    }.get(fault, encode({}))
    if fault == "directory":
        path.mkdir()
    elif fault == "fifo":
        os.mkfifo(path)
    elif fault in ("symlink", "hardlink"):
        real = root / "other.json"
        real.write_bytes(data)
        (os.symlink if fault == "symlink" else os.link)(real, path)
    elif fault != "absent":
        path.write_bytes(data)
    if fault != "absent":
        path.chmod(0o644 if fault == "mode" else 0o600)
    try:
        with pytest.raises(Invalid, match=f"^{reason}$"):
            run.run(root, path, verify=sha(data))
    finally:
        if fault == "directory":
            path.chmod(0o700)


@pytest.mark.parametrize("reason", ["rw13_replay", "rw13_output"])
def test_recursion_exhausted_in_decoder_is_a_closed_error(monkeypatch, reason):
    def reject(_):
        raise RecursionError(prior.SECRET)

    monkeypatch.setattr(run, "parse", reject)
    with pytest.raises(Invalid, match=f"^{reason}$"):
        run._object(encode({}), reason)


@pytest.mark.parametrize(
    "pin,read_expected",
    [
        ("", False),
        ("0" * 63, False),
        ("f" * 65, False),
        (sha(encode({})).upper(), False),
        (sha(encode({})) + "\n", False),
        ("g" * 64, False),
        (False, False),
        ("0" * 64, True),
    ],
)
def test_verify_requires_the_external_lowercase_digest_before_parsing(
    tmp_path, monkeypatch, pin, read_expected
):
    root = tmp_path.resolve()
    path = root / "report.json"
    raw = encode({})
    path.write_bytes(raw)
    path.chmod(0o600)
    setup_run(monkeypatch, lambda: pytest.fail("unexpected recheck"))
    reads, hashed, rejected = [], [], []
    original = run._Reports.read
    sm = inp.rw6.sm
    sha256 = sm.hashlib.sha256

    def hash_bytes(data):
        hashed.append(data)
        return sha256(data)

    def observed(self, file, digest):
        reads.append((file, digest))
        try:
            return original(self, file, digest)
        except Invalid as error:
            rejected.append(error.args)
            raise

    # Observe only the sealed-file module. Keep its real byte hashing and
    # leave process-wide hashlib (including the independent digest) intact.
    monkeypatch.setattr(sm, "hashlib", SimpleNamespace(sha256=hash_bytes))
    monkeypatch.setattr(run._Reports, "read", observed)
    monkeypatch.setattr(
        run, "_object", lambda *_: pytest.fail("parsed an unsealed file")
    )
    with pytest.raises(Invalid, match="^rw13_seal$"):
        run.run(root, path, verify=pin)
    # A malformed pin must not reach the sealed reader. Only the valid
    # but wrong digest reaches its byte check and fails there before parsing.
    if read_expected:
        assert reads == [(path, pin)] and hashed == [raw]
        assert sha(raw) != pin and rejected == [("sm1_changed",)]
    else:
        assert not reads and not hashed and not rejected


@pytest.mark.parametrize("kind", ["git", "ancestor", "worktree_ancestor", "alias"])
def test_both_rw6_and_the_report_reject_untrusted_verify_roots(
    tmp_path, monkeypatch, kind
):
    base = tmp_path.resolve()
    real = base / "laboratory"
    if kind == "worktree_ancestor":
        (base / ".git").touch()
        real /= "nested"
    real.mkdir(parents=True)
    root = real
    if kind == "alias":
        root = real.parent / "alias"
        root.symlink_to(real, target_is_directory=True)
    elif kind == "ancestor":
        (base / ".git").mkdir()
    elif kind == "git":
        (root / ".git").touch()
    output = root / "report.json"
    raw = encode({})
    output.write_bytes(raw)
    output.chmod(0o600)
    monkeypatch.setattr(run, "parent", lambda: None)
    monkeypatch.setattr(inp, "provenance", lambda: {})
    monkeypatch.setattr(inp.rw6, "crops", lambda *_: pytest.fail("opened inputs"))
    # The normal verifier binds the canonical external root before the bank.
    expected = "rw6_root" if kind == "alias" else "path_inside_git"
    with pytest.raises(Invalid, match=f"^{expected}$"):
        run.run(root, output, verify=sha(raw))
    # Even independently of RW6, each report read checks the whole path.
    with pytest.raises(Invalid, match="^rw13_seal$"):
        run._sealed(output, sha(raw))


def test_programmatic_run_cannot_combine_verification_and_preflight(
    tmp_path, monkeypatch
):
    root = tmp_path.resolve()
    monkeypatch.setattr(run, "parent", lambda: pytest.fail("ambiguous mode"))
    with pytest.raises(Invalid, match="^rw13_mode$"):
        run.run(root, root / "report.json", preflight=True, verify=PIN)


@pytest.mark.parametrize(
    "extra", [["--" + prior.SECRET], ["--verify", PIN, "--preflight"]]
)
def test_invalid_cli_modes_cannot_print_arguments(monkeypatch, capsys, extra):
    monkeypatch.setattr(sys, "argv", ["rw13", prior.SECRET, "report.json", *extra])
    with pytest.raises(SystemExit) as stop:
        run.main()
    assert stop.value.code == 2
    assert capsys.readouterr() == ("", "Opciones inválidas. Consultá --help.\n")


@pytest.mark.parametrize("when", ["first", "closing"])
def test_mode_check_is_bound_to_the_inode_read_and_rechecked(
    tmp_path, monkeypatch, when
):
    root = tmp_path.resolve()
    path = root / "report.json"
    setup_run(monkeypatch, lambda: None)
    pin = run.run(root, path)
    read = inp.rw6.sm._Files.read
    changed = []

    def loosen():
        path.chmod(0o644)
        changed.append(path)

    def change(self, path, requested):
        # Previous code checked 0600 before acquiring any identity.
        loosen()
        return read(self, path, requested)

    if when == "first":
        monkeypatch.setattr(inp.rw6.sm._Files, "read", change)
    else:
        setup_run(monkeypatch, loosen)
    with pytest.raises(Invalid, match="^rw13_seal$"):
        run.run(root, path, verify=pin)
    assert changed == [path]


@pytest.mark.parametrize(
    "code",
    [
        Invalid("rw13_drift"),
        Invalid("rw13_mode"),
        Invalid("rw13_drift", prior.SECRET),
        Invalid("rw13_mode", prior.SECRET),
        Invalid(prior.SECRET),
        ValueError(prior.SECRET),
        SystemExit(0),
        SystemExit(prior.SECRET),
    ],
)
def test_failed_cli_reports_only_closed_reasons(tmp_path, monkeypatch, capsys, code):
    calls = []

    def fail(*a, **kw):
        calls.append(kw["root"])
        raise code

    monkeypatch.setattr(run, "run", fail)
    monkeypatch.setattr(sys, "argv", ["rw13", str(tmp_path), str(tmp_path / "a.json")])
    assert run.main() == 1
    assert calls == [tmp_path]
    expected = {
        ("rw13_drift",): "rw13_drift",
        ("rw13_mode",): "rw13_mode",
    }.get(code.args, "unavailable")
    assert capsys.readouterr() == ("", f"RW13 {expected}\n")
