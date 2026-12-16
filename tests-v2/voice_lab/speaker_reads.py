"""KS2. Bind the sealed KS1 capture to one EA13 Turbo pair per distinct interval."""

from __future__ import annotations

from contextlib import contextmanager, redirect_stdout, suppress
import ctypes
import fcntl
import os
from pathlib import Path
import re
import stat
import sys
import time

import boundary_reads as br
import endpoint_reads as ep
import experiment as exp
import guard_pressure
import rearm_proof_inputs as native
import rebind_reads as binder
import speaker_reserve as ks
from boundary_audit import read
from experiment import require
from flow_pairs_inputs import unique
from hybrid_run import encode, sha
from name_cover import native_score
from phase_repeat_inputs import parse

MANIFEST = "d51c69dcbe5fbbdbca023f19138f5a107e5f8d313c481c5828584af5dc286ee9"
PROTOCOL = "35cdd01d8d855f1c1c082ea66fee9d7a2f896ed66aa4336099615492004e2278"
PRODUCER = "61e9d9ab4b81489fb971e46e5bbdc4c518537f11"
INPUTS = "d7169c15772c3287f48150504c6977549326886b921a068578e45049afe9b4c0"
SCORES = "ks1.scores.json"
FILES = {"commit", "inputs.sha", SCORES} | {
    arm + "-ks1.jsonl" + ext for arm in ep.MODES for ext in ("", ".cache.json")
}
TIMERS = {arm + "-ks1.time" for arm in ep.MODES}
OUTPUTS = {arm + ".jsonl" for arm in ep.MODES}
REPORT = "report.json"


def _key():
    return _cache_key(MANIFEST)


def _cache_key(manifest):
    return dict(
        format=binder.CACHE,
        manifest=manifest,
        adapter=[exp.digest(exp.ROOT / p) for p in binder.ADAPTERS],
        ort=ep.ORT,
        arch="x86_64",
        rate=16000,
        frame=1280,
        vad=ep.VAD,
        primary=binder.PRIMARY,
        bank=True,
        probe=binder.PROBE,
    )


def _capture(root, capture):
    return _bound_capture(
        root,
        capture,
        pattern=r"rc40ks2a[1-9][0-9]{0,3}",
        producer=PRODUCER,
        inputs=INPUTS,
        files=FILES,
        timers=TIMERS,
    )


def _bound_capture(root, capture, *, pattern, producer, inputs, files, timers):
    label, pin = capture
    require(
        re.fullmatch(pattern, label) and re.fullmatch(ep.DIGEST, pin),
        "ks2_capture",
    )
    path = root / label
    require(exp.outside(path) == path and path.is_dir(), "ks2_folder")
    names = {p.name for p in path.iterdir()}
    required = files | {"output.pins"}
    require(
        required <= names <= required | timers
        and all(stat.S_ISREG((path / name).lstat().st_mode) for name in names & timers),
        "ks2_inventory",
    )
    pins = ep.inventory(path, pin, files)
    data = {name: read(path / name, ep.LIMIT) for name in files}
    require(
        all(sha(body) == pins[k] for k, body in data.items())
        and data["commit"] == (producer + "\n").encode()
        and pins["inputs.sha"] == inputs,
        "ks2_binding",
    )
    return data, dict(label=label, commit=producer, seal=pin, files=pins)


def _streams(cases, data, pins, key):
    return _native_streams(cases, data, pins, key, "ks1")


def _native_streams(cases, data, pins, key, suite):
    events = {}
    for arm in ep.MODES:
        name = f"{arm}-{suite}.jsonl"
        rows = [parse(line) for line in data[name].splitlines()]
        ep.trace.trace._capture(rows, cases)
        side = parse(data[name + ".cache.json"])
        writer = arm == "h90"
        lookup = side["replay_lookup_sum_ms"]
        require(
            side.keys() == guard_pressure.SIDECAR
            and type(side["cases"]) is type(side["frames"]) is int
            and side["trace_wake_timing"]
            == ("native_ms" if writer else "recorded_native_ms")
            and (lookup is None if writer else binder.timing(lookup))
            and binder.timing(side["recorded_wake_sum_ms"])
            and binder.timing(side["pipeline_wall_sum_ms"]),
            "ks2_cache_meta",
        )
        ep.trace.binding(
            side,
            key if writer else dict(key, probe=None),
            key,
            pins[suite + ".scores.json"],
            pins[name],
            rows,
            writer,
        )
        events[arm] = rows
    return events


def _check_frames(bank, events, waves):
    for record, cur, h90 in zip(waves, events["cur"], events["h90"], strict=True):
        wav = read(bank / (cur["id"] + ".wav"), 2**20)
        require(sha(wav) == cur["sha256"], "ks2_wav")
        raw = wav[44:]  # The bank verified the canonical header and frame count.
        ticks, _ = native.signal(record, cur, raw)
        # signal() binds VAD, both heads, native timing and every PCM frame
        # to cur. H90 sees max(bank, P12 if P12 >= 0.90_f32 else 0).
        for tick, a, b in zip(ticks, cur["trace"], h90["trace"], strict=True):
            merged = max(
                tick.bank, tick.probe if tick.probe >= binder.PROBE_MIN else 0.0
            )
            require(
                a[0] == b[0] and a[2] == b[2] and native_score(b[1]) == merged,
                "ks2_probe_trace",
            )
        for clip in cur["clips"] + h90["clips"]:
            unique(raw, clip)


def _inputs(root, capture):
    bank = root / "ks1-bank-a"
    ks.verify(root, bank, MANIFEST)
    body = read(bank / "manifest.jsonl", 2**20)
    require(sha(body) == MANIFEST, "ks2_manifest")
    cases = {row["id"]: row for row in map(parse, body.splitlines())}
    data, meta = _capture(root, capture)
    pack = parse(data[SCORES])
    key = _key()
    waves = pack["bank"]["waves"]
    require(native.archive_sha(key, waves) == meta["files"][SCORES], "ks2_archive")
    events = _streams(cases, data, meta["files"], key)
    _check_frames(bank, events, waves)
    return bank, cases, events, meta


def _context(meta):
    require(exp.digest(exp.LAB / "SPEAKER_CAPTURE.md") == PROTOCOL, "ks2_protocol")
    result = ep.context(
        "ks1", dict(manifest=MANIFEST, capture=meta, cache=meta["files"][SCORES])
    )
    result["schema"] = "nexa-ks2-reads-v1"
    result["dependencies"].update(
        {
            name: exp.digest(exp.LAB / name)
            for name in (
                "SPEAKER_CAPTURE.md",
                "SPEAKER_RESERVE.md",
                "SPEAKER_READS.md",
                "speaker_reads.py",
                "speaker_reserve.py",
                "rearm_proof_inputs.py",
                "bridge_proof_inputs.py",
                "rebind_reads.py",
                "flow_pairs_inputs.py",
                "boundary_trace.py",
                "guard_pressure.py",
                "causal_cover_cache.py",
            )
        }
    )
    return result


def _decode(root, bank, cases, events):
    br.fa._environment()
    model, load = br.fa._model(root)
    worker = br.fa._worker()
    samples, calls = [], 0

    def sample():
        reading = br.fa._sample()
        samples.append([calls, reading, br.recognize.gpu_mib()])
        if reading[1] >= 74:
            time.sleep(0.65)

    def infer(_arm, _index, pcm):
        nonlocal calls
        if calls % 10 == 0:
            sample()
        calls += 1
        return br.decode(model, worker, pcm)

    with redirect_stdout(sys.stderr):
        columns, totals = ep.compare(cases, events, bank, infer=infer)
    sample()
    require(calls == totals["unique_pairs"], "ks2_pairs")
    return columns, dict(**totals, load=load, samples=samples)


def _inventory(out):
    identity = ks._directory(out)
    expected = OUTPUTS | {REPORT}
    require({p.name for p in out.iterdir()} == expected, "ks2_outputs")
    for name in expected:
        info = (out / name).lstat()
        require(
            stat.S_ISREG(info.st_mode)
            and stat.S_IMODE(info.st_mode) == 0o600
            and info.st_nlink == 1
            and info.st_size <= ep.LIMIT,
            "ks2_private",
        )
    return identity


def _column(out, arm):
    path = out / (arm + ".jsonl")
    # A genuine arm with zero publications has a private empty column.
    return read(path, ep.LIMIT) if path.lstat().st_size else b""


def _check_output(out, identity, columns, body):
    require(
        _inventory(out) == identity
        and all(_column(out, arm) == v for arm, v in columns.items()),
        "ks2_columns",
    )
    require(
        read(out / REPORT, 2**20) == body and _inventory(out) == identity,
        "ks2_final",
    )


@contextmanager
def _directory(path, parent=None):
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_DIRECTORY, dir_fd=parent)
    try:
        yield fd
    finally:
        os.close(fd)


def _install(parent, source, destination, node):
    # os.rename may silently replace an empty directory. Never fall back to it.
    libc = ctypes.CDLL(None)
    if sys.platform == "linux":
        rename, exclusive = libc.renameat2, 1  # RENAME_NOREPLACE
    elif sys.platform == "darwin":
        rename, exclusive = libc.renameatx_np, 4  # RENAME_EXCL
    else:
        raise exp.Invalid("ks2_unsupported")
    arg = (ctypes.c_int, ctypes.c_char_p)
    rename.argtypes = (*arg, *arg, ctypes.c_uint)
    rename.restype = ctypes.c_int
    current = os.stat(source, dir_fd=parent, follow_symlinks=False)
    require(os.path.samestat(current, node), "ks2_stage")
    require(
        rename(parent, os.fsencode(source), parent, os.fsencode(destination), exclusive)
        == 0,
        "ks2_install",
    )


def _commit(parent, out, columns, body):
    stage = out.with_name(".ks2-" + os.urandom(16).hex())
    os.mkdir(stage.name, 0o700, dir_fd=parent)
    files = {arm + ".jsonl": columns[arm] for arm in ep.MODES}
    files[REPORT] = body
    created = {}
    with _directory(stage.name, parent) as fd:
        node = os.fstat(fd)
        identity = (node.st_dev, node.st_ino)
        try:
            require(ks._directory(stage) == identity, "ks2_stage")
            for name, raw in files.items():
                flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
                with os.fdopen(os.open(name, flags, 0o600, dir_fd=fd), "wb") as f:
                    created[name] = os.fstat(f.fileno())
                    require(f.write(raw) == len(raw), "ks2_partial")
                    f.flush()
                    os.fsync(f.fileno())
            os.fsync(fd)
            _check_output(stage, identity, columns, body)
            _install(parent, stage.name, out.name, node)
            os.fsync(parent)
        except BaseException:
            # A signal can arrive *after* rename. Only touch our original
            # staging entry and files, never the destination or another tree.
            with suppress(OSError):
                current = os.stat(stage.name, dir_fd=parent, follow_symlinks=False)
                if os.path.samestat(current, node):
                    for name, stamp in created.items():
                        item = os.stat(name, dir_fd=fd, follow_symlinks=False)
                        if os.path.samestat(item, stamp):
                            os.unlink(name, dir_fd=fd)
                    os.rmdir(stage.name, dir_fd=parent)
            raise
    return identity


def _recheck(root, bank, capture):
    ks.verify(root, bank, MANIFEST)
    return _context(_capture(root, capture)[1])


def _run(root, out, capture, seal):
    with _destination(root, out, seal, r"ks2-[a-z0-9-]{1,48}") as parent:
        return _evaluate(root, out, capture, seal, parent)


def _evaluate(root, out, capture, seal, parent):
    return _paired_reads(
        root,
        out,
        capture,
        seal,
        parent,
        inputs=_inputs,
        context=_context,
        recheck=_recheck,
    )


@contextmanager
def _destination(root, out, seal, pattern):
    require(
        root == exp.outside(root)
        and root.is_dir()
        and out.parent == root
        and not out.is_symlink()
        and out == exp.outside(out)
        and re.fullmatch(pattern, out.name),
        "ks2_path",
    )
    if seal is not None:
        yield None
        return
    with _directory(root) as parent:
        fcntl.flock(parent, fcntl.LOCK_EX | fcntl.LOCK_NB)
        require(not os.path.lexists(out), "ks2_exists")
        yield parent


def _paired_reads(root, out, capture, seal, parent, *, inputs, context, recheck):
    """Generate or replay a sealed pair using the calling suite's fixed checks."""
    new = seal is None
    if not new:
        identity = _inventory(out)
        body = read(out / REPORT, 2**20)
        require(sha(body) == seal, "ks2_report")
    bank, cases, events, meta = inputs(root, capture)
    initial = context(meta)
    stamps = br.si.weights(root)
    if new:
        columns, telemetry = _decode(root, bank, cases, events)
        body = encode(
            dict(**initial, **telemetry, files={k: sha(v) for k, v in columns.items()})
        )
    else:
        columns = {arm: _column(out, arm) for arm in ep.MODES}
    report = parse(body)
    files = {arm: sha(v) for arm, v in columns.items()}
    require(
        len(body) <= 2**20
        and columns.keys() == set(ep.MODES)
        and encode(report) == body
        and report["files"] == files
        and all(
            len(raw) <= ep.LIMIT
            and raw.count(b"\n") == sum(len(e["clips"]) for e in events[arm])
            for arm, raw in columns.items()
        )
        and report["load"].keys() == {"before", "load_ms", "ready"}
        and binder.timing(report["load"]["load_ms"])
        and all(type(s[0]) is int for s in report["samples"]),
        "ks2_evidence",
    )
    _, totals = ep.compare(cases, events, bank, inputs=columns)
    ep.validate(body, initial, totals, files)
    require(
        recheck(root, bank, capture) == initial and br.si.weights(root) == stamps,
        "ks2_drift",
    )
    if new:
        identity = _commit(parent, out, columns, body)
    _check_output(out, identity, columns, body)
    return cases, events, columns, report


def load_verified(
    root: Path, out: Path, capture_tuple: tuple[str, str], seal: str
) -> tuple[dict, dict, dict, dict]:
    """Rebuild a sealed KS2 selection without model construction or inference."""
    require(type(seal) is str and re.fullmatch(ep.DIGEST, seal), "ks2_seal")
    return _run(root, out, capture_tuple, seal)


def main(argv=None):
    p = exp.Parser(description=__doc__, allow_abbrev=False)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--capture", nargs=2, required=True)
    p.add_argument("--seal")
    a = p.parse_args(argv)
    try:
        run = _run if a.seal is None else load_verified
        report = run(a.root, a.out, tuple(a.capture), a.seal)[-1]
        print(sha(encode(report)))
        return 0
    except Exception:
        print("KS2 rejected")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
