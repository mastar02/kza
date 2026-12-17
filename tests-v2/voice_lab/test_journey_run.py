"""Contract tests of the FJ1-R runner. No audio, GPU, network or house."""

import asyncio
from contextlib import asynccontextmanager
from copy import deepcopy
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from experiment import Invalid
from hybrid_run import encode, sha
import journey_asr
import journey_identity as provenance
import journey_inputs as src
from journey_identity import worker
import test_journey_join as fixtures
import journey_run as run


def bank(n=81):
    return {
        f"x-{i}": dict(cohort="reference", initial="on_off" if i % 2 else "off_off")
        for i in range(n)
    }


def row(case):
    return dict(
        schema="nexa-synthetic-journey-r1",
        case=case,
        origin_ms=100,
        offset_ms=-1,
        end_ms=150,
        consent_continuous=True,
        drain_timeout=False,
        events=[],
        speech=[],
        chunks=[],
        audio={},
        house={},
        history={},
        catalog={},
    )


def manifest(names):
    result = dict.fromkeys(names, "c" * 64)
    if worker.nbest.WORKER in names:
        result[worker.nbest.WORKER] = worker.si.RUNNERS[worker.nbest.WORKER]
    return result


def source(git="b" * 40):
    return dict(
        git=git,
        dirty=False,
        runners=manifest(provenance.RUNNERS),
        journey=manifest(provenance.BASE),
    )


def registry():
    result = fixtures.server(fixtures.call())
    result["identity"].update(
        device="cuda:0",
        compute_type="float16",
        weights=dict(worker.si.TURBO),
        environment=dict(worker.ENV),
        packages={
            **worker.nbest.PINS,
            **dict.fromkeys(("grpcio", "protobuf", "numpy", "tokenizers"), "1.0.0"),
        },
        sources=manifest(provenance.SOURCES),
        slot="stt-command",
        max_pending=8,
        vad_filter=False,
        language="es",
        default_beam=1,
        max_audio_seconds=120.0,
    )
    return result


def test_schedule_reverses_full_arm_before_paging():
    cases = bank()
    for order in src.ORDERS:
        options = dict(src.DEFAULTS, order=order)
        a = src.schedule(cases, options)
        b = src.schedule(cases, dict(options, batch=1))
        assert (len(a), len(b)) == (80, 1)
        keys = list(cases)
        assert [v["id"] for v in a + b] == (keys if order == "forward" else keys[::-1])
        assert all(v["initial"] == cases[v["id"]]["initial"] for v in a + b)
        with pytest.raises(Invalid):
            src.schedule(cases, dict(options, batch=2))


def test_wiring_fixed_excluded_and_overrides():
    cases = bank()
    for i, k in enumerate(src.SMOKE):
        cases[k] = dict(initial="on_off", cohort="control" if i == 2 else "reference")
    options = dict(
        src.DEFAULTS,
        arm="wiring",
        initial="off_on",
        scene="tie",
        model="turn_on",
        fault="ignore_first",
    )
    assert src.schedule(cases, options) == [
        dict(id=k, initial="off_on", scene="tie", model="turn_on", fault="ignore_first")
        for k in src.SMOKE
    ]
    cases[src.SMOKE[2]]["cohort"] = "reference"
    with pytest.raises(Invalid):
        src.schedule(cases, options)


@pytest.mark.parametrize(
    "m",
    [
        dict(batch=-1),
        dict(batch=True),
        dict(scene="active"),
        dict(order=None),
        dict(extra=1),
        dict(model="gpu"),
        dict(fault="ignore"),
        dict(initial="ambient"),
        dict(arm="live"),
    ],
)
def test_closed_options(m):
    with pytest.raises(Invalid):
        src.schedule(bank(), dict(src.DEFAULTS, **m))


def test_alignment_uses_whole_entry():
    order = src.schedule(bank(2), src.DEFAULTS)
    obs = [row(o) for o in order]

    def check(data):
        return src.rows(b"".join(encode(x) for x in data), order)

    assert check(obs) == obs
    for bad in (
        [],
        obs[:-1],
        obs[::-1],
        obs * 2,
        [obs[0]] * 2,
        [obs[0], dict(obs[1], case=dict(order[1], scene="tie"))],
        [dict(obs[0], schema="older"), obs[1]],
        [obs[0], dict(obs[1], audio=None)],
    ):
        with pytest.raises(Invalid):
            check(bad)


def test_receipts_complete_and_accounted():
    good = registry()
    run.check_calls(good)
    for bad in (
        dict(inflight=1),
        dict(calls=[]),
        dict(counts=dict(good["counts"], cancelled=1)),
        dict(warmup=good["calls"][0]),
        dict(schema="old"),
    ):
        with pytest.raises(Invalid):
            run.check_calls({**good, **bad})
    for bad in (
        dict(index=False),
        dict(index=1),
        dict(elapsed_ns=-1),
        dict(status="PENDING"),
    ):
        with pytest.raises(Invalid):
            run.check_calls(dict(good, calls=[dict(good["calls"][0], **bad)]))
    run.check_calls(
        dict(
            good,
            calls=[*good["calls"], dict(index=1, status="CANCELLED", elapsed_ns=0)],
            counts=dict(good["counts"], cancelled=1),
        )
    )


def test_environment_no_external_target(monkeypatch):
    monkeypatch.setenv("SECRET", "canary")
    env = src.environment(Path("/lab"), Path("/local"), "1" * 64)
    assert env["CUDA_VISIBLE_DEVICES"] == ""
    assert "SECRET" not in env and "HOME" not in env
    assert env["NEXA_FJ_RUN"] == "/local" and env["ORT_DYLIB_PATH"].startswith("/lab/")


@pytest.fixture
def fake(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    root.chmod(0o700)
    wt = root / "wt"
    binary = wt / "target/release/deps" / ("voice_lab-" + "1" * 16)
    binary.parent.mkdir(mode=0o700, parents=True)
    opts = dict(src.DEFAULTS)
    cases = bank(2)
    order = src.schedule(cases, opts)
    raw = b"".join(encode(row(o)) for o in order)
    margin = b"".join(
        encode(dict(row(o), schema="nexa-synthetic-journey-lp5-b-r1")) for o in order
    )
    script = (
        b"""#!/bin/sh
set -eu
test "$#" = 5
test "$1" = '--ignored'
test "$2" = '--exact'
test "$4" = '--test-threads=1'
test "$5" = '--nocapture'
test "$NEXA_FJ_RUN" = "$PWD"
test -f input.json
umask 077
case "$3" in
journey::live_synthetic_house)
cat > receipts.jsonl <<'OBS'
"""
        + raw
        + b"""OBS
;;
journey::live_synthetic_margin)
cat > receipts.jsonl <<'OBS'
"""
        + margin
        + b"""OBS
;;
*) exit 7 ;;
esac
echo canary
echo 'test result: ok. 1 passed; 0 failed;'
"""
    )
    binary.write_bytes(script)
    binary.chmod(0o700)
    git = "a" * 40

    def identity(w, *args):
        assert w == wt
        return {
            ("rev-parse", "HEAD"): git,
            ("status", "--porcelain", "--untracked-files=all"): "",
            ("rev-parse", "--show-toplevel"): str(wt),
        }[args]

    monkeypatch.setattr(src, "git", identity)
    monkeypatch.setattr(src, "native_assets", lambda _: src.ASSETS)
    monkeypatch.setattr(src, "bank", lambda _: cases)
    monkeypatch.setattr(run, "source", source)

    @asynccontextmanager
    async def serve(r, path):
        assert r == root and not list(path.iterdir())
        yield SimpleNamespace(snapshot=registry)

    monkeypatch.setattr(journey_asr, "serve", serve)
    return root, root / "fj1-unit", wt, binary, git, sha(script), opts


def test_pinned_release_file(fake):
    root, out, wt, binary, git, pin, opts = fake
    assert src.target(wt, binary, git, pin)["test"] == src.TEST
    for path, ref, digest in (
        (binary, "c" * 40, pin),
        (binary, git, "0" * 64),
        (root / "bad", git, pin),
    ):
        with pytest.raises(Invalid):
            src.target(wt, path, ref, digest)
    alt = binary.with_name("voice_lab-" + "2" * 16)
    alt.symlink_to(binary)
    with pytest.raises(Invalid):
        src.target(wt, alt, git, pin)
    binary.chmod(0o722)
    with pytest.raises(Invalid):
        src.target(wt, binary, git, pin)


@pytest.mark.asyncio
async def test_transaction(fake, capsys):
    root, out, *_ = fake
    assert len(await run.run(*fake, preflight=True)) == 64
    assert not out.exists()
    seal = await run.run(*fake)
    assert not any(capsys.readouterr())
    cases, rows, calls, index = run.verified(root, out, seal)
    assert len(cases) == len(rows) == 2 and calls == registry()
    assert index["native"]["wall_ns"] > 0 and index["independent_validation"] is False
    assert all(b"canary" not in f.read_bytes() for f in out.iterdir())
    with pytest.raises(Invalid):
        await run.run(*fake)
    with pytest.raises(Invalid):
        run.verified(root, out, "0" * 64)
    extra = out / "surprise"
    extra.touch()
    with pytest.raises(Invalid):
        run.verified(root, out, seal)
    extra.unlink()
    (out / "receipts.jsonl").write_bytes(b"")
    with pytest.raises(Invalid):
        run.verified(root, out, seal)


@pytest.mark.asyncio
async def test_no_drift_or_output_on_failure(fake, monkeypatch):
    root, out, *_ = fake
    calls = iter(("a" * 40, "b" * 40))
    monkeypatch.setattr(run, "source", lambda: source(next(calls)))
    with pytest.raises(Invalid, match="fj_changed"):
        await run.run(*fake)
    assert not os.path.lexists(out)


@pytest.mark.asyncio
async def test_new_seal_cannot_hide_nonconforming_index(fake):
    root, out, *_ = fake
    pin = await run.run(*fake)
    *_, index = run.verified(root, out, pin)
    i = out / "index.json"

    def fails(body):
        i.write_bytes(body)
        with pytest.raises(Invalid) as invalid:
            run.verified(root, out, sha(body))
        assert "canary" not in str(invalid.value)

    for path, value in [
        (("source",), None),
        (("source", "git"), provenance.PRODUCER),
        (("source", "git"), "B" * 40),
        (("source", "dirty"), 0),
        (("source", "runners", "/canary"), "a" * 64),
        (("source", "runners", "Cargo.lock"), "not-a-hash"),
        (("source", "journey"), {}),
        (("source", "journey", "journey.py/../canary.py"), "a" * 64),
        (("source", "journey", "journey_run.py"), False),
        (("source", "journey", "journey_asr.py"), "a" * 64),
        (("source", "message"), "canary"),
        (("binary", "path"), "target/release/deps/../canary"),
        (("binary", "test"), "run-other"),
        (("binary", "sha256"), None),
        (("binary", "message"), "canary"),
        (("cases",), 2.0),
        (("physical_actions_measured",), 0),
        (("options", "batch"), False),
        (("message",), "canary"),
        (("native",), None),
        (("native", "message"), "canary"),
        (("native", "clock"), "wall"),
        (("native", "cpu_sys_s"), 0),
        (("native", "cpu_user_s"), -1.0),
        (("native", "wall_ns"), True),
        (("native", "child_peak_rss_kib"), 0),
        (("native", "stdout_sha256"), "canary"),
        (("files",), None),
        (("files", "asr.json"), None),
        (("files", "receipts.jsonl"), False),
        (("files", "../canary"), "f" * 64),
    ]:
        altered = deepcopy(index)
        node = altered
        for part in path[:-1]:
            node = node[part]
        node[path[-1]] = value
        fails(encode(altered))
    data = encode(index)
    for bad in (
        b'{"canary":null}',
        b"[]",
        b'{"x":"canary"',
        b'{"cases":2,' + data[1:],
        b'{"canary":NaN,' + data[1:],
        b'{"canary":1e999,' + data[1:],
        data + b" ",
    ):
        fails(bad)
    # Later producer with another journey module, no historical Git access.
    index["source"]["journey"]["journey_more.py"] = "d" * 64
    i.write_bytes(encode(index))
    assert run.verified(root, out, sha(encode(index)))[-1] == index


@pytest.mark.asyncio
async def test_resealed_outputs_and_genuine_failed_attempts(fake):
    root, out, *_ = fake
    pin = await run.run(*fake)
    _, rows, calls, index = run.verified(root, out, pin)

    def put(receipts, reads):
        for k, raw in zip(run.OUTPUTS[:2], (receipts, reads), strict=True):
            (out / k).write_bytes(raw)
            index["files"][k] = sha(raw)
        data = encode(index)
        (out / "index.json").write_bytes(data)
        return run.verified(root, out, sha(data))

    raw = (out / "receipts.jsonl").read_bytes()
    for bad in (
        dict(origin_ms=False),
        dict(consent_continuous=0),
        dict(offset_ms=True),
        dict(events=[fixtures.event("asr", {}, True)]),
        dict(speech=[True]),
        dict(chunks=[{}]),
        dict(message="canary"),
    ):
        with pytest.raises(Invalid):
            put(encode(dict(rows[0], **bad)) + encode(rows[1]), encode(calls))
    for bad in (raw[:-1], raw + b"\n", raw.replace(b"100", b"1e999", 1)):
        with pytest.raises(Invalid):
            put(bad, encode(calls))
    for bad in (
        dict(load_ns=True),
        dict(inflight=False),
        dict(message="canary"),
        dict(counts=dict(calls["counts"], ok=True)),
        dict(warmup=dict(calls["warmup"], pcm_sha256="f" * 64)),
        dict(identity=dict(calls["identity"], max_pending=True)),
        dict(identity=dict(calls["identity"], weights={})),
        dict(identity=dict(calls["identity"], environment={})),
        dict(identity=dict(calls["identity"], sources={})),
        dict(identity=dict(calls["identity"], packages={"canary": 1})),
    ):
        with pytest.raises(Invalid):
            put(raw, encode(dict(calls, **bad)))
    for bad in (
        dict(message="canary"),
        dict(pcm_bytes=False),
        dict(avg_logprob=1e100),
        dict(beam_size=1),
        dict(worker_ms=5),
        dict(text_sha256=None),
    ):
        with pytest.raises(Invalid):
            put(raw, encode(dict(calls, calls=[dict(calls["calls"][0], **bad)])))
    for body in (b"\xff", b'{"calls":[],' + encode(calls)[1:], encode(calls) + b"\n"):
        with pytest.raises(Invalid):
            put(raw, body)
    # Transport failures, timeouts, lost consent, no events and zero calls
    # remain visible to the downstream scorer instead of shrinking the cohort.
    rows[0].update(consent_continuous=False, drain_timeout=True)
    raw = b"".join(map(encode, rows))
    for records in (
        (),
        (fixtures.call(status="CANCELLED"), fixtures.call(status="UNAVAILABLE")),
    ):
        failures = dict(fixtures.server(*records), identity=calls["identity"])
        assert put(raw, encode(failures))[1:3] == (rows, failures)


@pytest.mark.asyncio
async def test_no_publication_for_malformed_or_mutated_measurement(fake, monkeypatch):
    measure = run.measure

    async def broken(root, binary, order, *, test):
        perf, raw, reads = await measure(root, binary, order, test=test)
        return dict(perf, cpu_sys_s=float("nan")), raw, reads

    monkeypatch.setattr(run, "measure", broken)
    with pytest.raises(Invalid):
        await run.run(*fake)
    assert not fake[1].exists()

    async def mutated(root, binary, order, *, test):
        result = await measure(root, binary, order, test=test)
        # Same requested cases but changed options in the original mutable map.
        fake[-1]["initial"] = "off_off"
        return result

    monkeypatch.setattr(run, "measure", mutated)
    with pytest.raises(Invalid, match="fj_changed"):
        await run.run(*fake)
    assert not fake[1].exists()


@pytest.mark.asyncio
async def test_archive_replacement_even_with_identical_bytes(fake, monkeypatch):
    root, out, *_ = fake
    pin = await run.run(*fake)
    locked = run.storage.locked

    def replace(path, *args):
        result = locked(path, *args)
        if path.name == "asr.json":
            other = root / "swap"
            other.write_bytes(result)
            other.chmod(0o600)
            other.replace(path)
        return result

    monkeypatch.setattr(run.storage, "locked", replace)
    with pytest.raises(Invalid, match="fj_changed"):
        run.verified(root, out, pin)


@pytest.mark.asyncio
async def test_bounded_native_output_and_exact_result(fake, capsys):
    root, _, _, binary, *_ = fake
    success = "test result: ok. 1 passed; 0 failed;"

    async def invoke(script):
        binary.write_text("#!/bin/sh\n" + script + "\n")
        async with asyncio.timeout(6):
            return await run.native(binary, root, {"PATH": "/usr/bin:/bin"}, 2)

    for command in (
        "printf '%4096s\\n' canary",
        "yes canary | head -n 512",
        "while true; do printf '%4096s' canary; done",
    ):
        with pytest.raises(Invalid, match="fj_stdout"):
            await invoke(command + f"\necho '{success}'")
    for line in ("canary " + success, success + " canary", success + "\n" + success):
        with pytest.raises(Invalid, match="fj_native"):
            await invoke(f"echo '{line}'")
    report = success + " 0 ignored; 0 measured; 12 filtered out; finished in 1.25s"
    transcript = f"FJ1 complete 8080\ncanary\n{report}"
    perf = await invoke(f"echo '{transcript}'")
    assert perf["stdout_sha256"] == sha((transcript + "\n").encode())
    assert not any(capsys.readouterr())


def test_cli_does_not_echo_internal_diagnostics(monkeypatch, capsys):
    class Secret(Exception):
        def __str__(self):
            raise AssertionError("should not be formatted")

    monkeypatch.setattr(
        run.sys, "argv", ["journey_run.py", "root", "folder", "--verify", "a" * 64]
    )
    monkeypatch.setattr(os, "umask", lambda _: None)
    monkeypatch.setattr(run.resource, "setrlimit", lambda *_: None)
    for error in (
        Secret(),
        Invalid("fj_canary"),
        Invalid({"canary": True}),
        SystemExit(0),
        KeyboardInterrupt(),
        asyncio.CancelledError(),
        Invalid("fj_drain"),
    ):

        def fail(*_, err=error):
            raise err

        monkeypatch.setattr(run, "verified", fail)
        assert run.main() == 1
        expected = "fj_drain" if error.args == ("fj_drain",) else "fj_failure"
        assert capsys.readouterr() == ("", expected + "\n")


def test_lp5_cli_one_binary_two_separate_authenticated_wire_formats(
    fake, monkeypatch, capsys
):
    root, out, wt, binary, git, pin, opts = fake
    monkeypatch.setattr(os, "umask", lambda _: None)
    monkeypatch.setattr(run.resource, "setrlimit", lambda *_: None)
    monkeypatch.setenv("NEXA_FJ_LATE_PREFIX", "1")
    args = ["--wt", str(wt), "--binary", str(binary), "--revision", git, "--pin", pin]

    def cli(folder, *extra):
        monkeypatch.setattr(
            run.sys, "argv", ["journey_run.py", str(root), str(folder), *extra]
        )
        assert run.main() == 0
        stdout, stderr = capsys.readouterr()
        assert stderr == "" and provenance.digest(stdout.strip())
        return stdout.strip()

    expected = src.schedule(bank(2), opts)
    a = cli(out, *args, "--preflight")
    b = cli(out, *args, "--late-prefix", "--preflight")
    assert a != b and not out.exists()
    assert "NEXA_FJ_LATE_PREFIX" not in src.environment(root, root, pin)
    for folder, selector, test, schema, pre in (
        (out, [], "journey::live_synthetic_house", "nexa-synthetic-journey-r1", a),
        (
            root / "fj1-b",
            ["--late-prefix"],
            "journey::live_synthetic_margin",
            "nexa-synthetic-journey-lp5-b-r1",
            b,
        ),
    ):
        seal = cli(folder, *args, *selector)
        path = folder / "receipts.jsonl"
        raw = path.read_bytes()
        assert raw == b"".join(encode(dict(row(c), schema=schema)) for c in expected)
        assert cli(folder, "--verify", seal) == seal
        _, rows, calls, index = run.verified(root, folder, seal)
        assert rows == [row(c) for c in expected] and calls == registry()
        assert index["binary"] == dict(src.target(wt, binary, git, pin), test=test)
        assert index["options"] == opts and index["files"][path.name] == sha(raw)
        fixed = {k: v for k, v in index.items() if k not in ("native", "files")}
        assert sha(encode(fixed)) == pre and sha(encode(index)) == seal
        assert all(r["schema"] == schema for r in src.rows(raw, expected, test=test))
        rows[0]["schema"] = "canary"
        assert path.read_bytes() == raw
        monkeypatch.setattr(
            run.sys,
            "argv",
            [
                "journey_run.py",
                str(root),
                str(folder),
                "--verify",
                seal,
                "--late-prefix",
            ],
        )
        assert run.main() == 1 and capsys.readouterr() == ("", "fj_verify_mode\n")


@pytest.mark.asyncio
@pytest.mark.parametrize("late", [False, True])
async def test_no_relabelling_or_mixing_even_after_resealing(fake, late):
    root, out, *_ = fake
    seal = await run.run(*fake, late_prefix=late)
    _, rows, _, index = run.verified(root, out, seal)
    current, other = (
        (src.MARGIN_TEST, src.TEST) if late else (src.TEST, src.MARGIN_TEST)
    )
    assert index["binary"]["test"] == current
    schema, unexpected = map(src.wire_schema, (current, other))
    good = [dict(r, schema=schema) for r in rows]
    wrong = [dict(r, schema=unexpected) for r in rows]
    for label, data in (
        (current, wrong),
        (current, [good[0], wrong[1]]),
        (current, [wrong[0], good[1]]),
        (other, good),
        (current + "-suffix", good),
        (None, good),
        (True, good),
    ):
        raw = b"".join(map(encode, data))
        index["binary"]["test"] = label
        index["files"]["receipts.jsonl"] = sha(raw)
        encoded = encode(index)
        (out / "receipts.jsonl").write_bytes(raw)
        (out / "index.json").write_bytes(encoded)
        with pytest.raises(Invalid):
            run.verified(root, out, sha(encoded))


@pytest.mark.asyncio
async def test_well_formed_historical_source_cannot_attest_margin(fake, monkeypatch):
    root, out, *_ = fake
    # Simulate an otherwise completely recognized historical source and
    # historical ASR. Only its inability to emit LP5 should exclude it.
    historical = source(provenance.PRODUCER)
    monkeypatch.setattr(provenance, "SOURCE", sha(encode(historical)))
    monkeypatch.setattr(
        provenance, "WORKER", sha(encode(registry()["identity"]["sources"]))
    )
    monkeypatch.setattr(run, "source", lambda: historical)
    with pytest.raises(Invalid, match="fj_producer"):
        await run.run(*fake, late_prefix=True, preflight=True)
    assert not out.exists()
    seal = await run.run(*fake)
    _, rows, _, index = run.verified(root, out, seal)
    assert index["binary"]["test"] == src.TEST
    index["binary"]["test"] = src.MARGIN_TEST
    raw = b"".join(encode(dict(r, schema=src.MARGIN_SCHEMA)) for r in rows)
    index["files"]["receipts.jsonl"] = sha(raw)
    encoded = encode(index)
    (out / "index.json").write_bytes(encoded)
    (out / "receipts.jsonl").write_bytes(raw)
    with pytest.raises(Invalid, match="fj_producer"):
        run.verified(root, out, sha(encoded))


@pytest.mark.asyncio
async def test_reject_unbound_name_and_schema_before_publication(fake, monkeypatch):
    root, out, wt, binary, *_ = fake
    with pytest.raises(Invalid, match="fj_binary"):
        await run.native(binary, root, {}, 2, test="journey::live_synthetic")
    with pytest.raises(Invalid, match="fj_binary_args"):
        await run.run(*fake, late_prefix=1)
    before = binary.read_bytes()
    binary.write_bytes(before.replace(src.MARGIN_SCHEMA.encode(), src.SCHEMA.encode()))
    drifted = (*fake[:5], sha(binary.read_bytes()), fake[-1])
    with pytest.raises(Invalid, match="fj_alignment"):
        await run.run(*drifted, late_prefix=True)
    assert not out.exists()
    binary.write_bytes(before)
    target = src.target

    def switched(*args, **kwargs):
        return dict(target(*args, **kwargs), test=src.TEST)

    monkeypatch.setattr(src, "target", switched)
    with pytest.raises(Invalid, match="fj_binary"):
        await run.run(*fake, preflight=True, late_prefix=True)
    assert not out.exists()
