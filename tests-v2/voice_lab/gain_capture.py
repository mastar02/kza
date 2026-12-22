"""AG350. Run the unmodified CPU capture bench on synthetic S16 waveforms.

Each invocation renders one complete schedule. Only the acquisition reads the
native process output directly. Replay reconstructs every input and binds the
supplied index to the complete stream, including timings and shadow readings.
"""

from contextlib import contextmanager
import os
from pathlib import Path
import re
import stat
import subprocess
import sys

import numpy as np

import experiment as exp
from experiment import require
import fresh_bank
import gain_events
import gain_frames
from hybrid_run import encode, sha
import journey_inputs as fj
import profile_stage as stage

PLAN = "f8a21d8b9259aef4451a529a14aa0f93d3298e12e40ba3cec5db13b3c2c945d2"
REVISION = "6f5b40bb0336b8fb02f9acfe421ee48e657244c2"
BINARY = "5c18bffaa7847edf72a04abb16b783ab1c40678d9f38594fa4f08e698cf5b898"
PROFILES = ("plain", "local", "global")
LEVELS = ("native", "weak")
ORDERS = ("forward", "reverse")
FORWARD = tuple((level, profile) for level in LEVELS for profile in PROFILES)
SCHEDULE = tuple(("forward", *args) for args in FORWARD) + tuple(
    ("reverse", *args) for args in reversed(FORWARD)
)
INDEX, STREAM = "index.json", "events.jsonl"
STATUS = dict(
    synthetic_only=True,
    physical_actions_measured=False,
    production_authorized_by_report=False,
    independent_validation=False,
)


def _source():
    require(
        exp.digest(exp.LAB / "CAUSAL_GAIN.md") == PLAN
        and os.environ.get("CUDA_VISIBLE_DEVICES") == "",
        "ag350_cpu",
    )
    modules = {}
    for module in (
        sys.modules[__name__],
        gain_events,
        gain_frames,
        fresh_bank,
        fj,
        stage,
        exp,
    ):
        name = "gain_capture" if module is sys.modules[__name__] else module.__name__
        path = exp.LAB / (name + ".py")
        require(
            Path(module.__file__) == path == path.resolve(strict=True), "ag350_module"
        )
        modules[name] = exp.digest(path)
    return dict(driver=exp.source()["git"], modules=modules, plan=PLAN)


def _binary(wt, path):
    require(
        wt.is_absolute()
        and wt == wt.resolve(strict=True) != exp.ROOT
        and path == path.resolve(strict=True)
        and path.is_relative_to(wt),
        "ag350_path",
    )
    relative = path.relative_to(wt).as_posix()
    require(
        re.fullmatch(
            r"target/debug/(?:deps/voice_lab-[0-9a-f]{16}|build/nexa-audiod/([0-9a-f]{16})/out/voice_lab-\1)",
            relative,
        )
        and path.is_file()
        and os.access(path, os.X_OK),
        "ag350_test",
    )
    info = path.stat()
    require(
        stat.S_IMODE(info.st_mode) & 0o6022 == 0
        and info.st_uid == os.getuid()
        and exp.digest(path) == BINARY
        and fj.git(wt, "rev-parse", "--show-toplevel") == str(wt)
        and fj.git(wt, "rev-parse", "HEAD") == REVISION
        and not fj.git(wt, "status", "--porcelain", "--untracked-files=all"),
        "ag350_binary",
    )
    return dict(
        git=REVISION, sha256=BINARY, test="synthetic_capture", relative=relative
    )


def _basis(root, wt, binary):
    cases = fj.bank(root)
    identity = dict(
        source=_source(),
        native=_binary(wt, binary),
        assets=fj.native_assets(root),
        matrix=fj.MATRIX,
    )
    return cases, identity


def _pcm(root, case):
    original = stage.locked(
        root / case["split"] / (case["id"] + ".wav"), case["sha256"]
    )
    pcm = original[44:]
    require(
        len(pcm) == 2 * case["samples"] and fresh_bank.to_wave(pcm) == original,
        "ag350_wave",
    )
    return pcm


def _transform(pcm, level, profile):
    body, stats = gain_frames.render(pcm, level, profile)
    require(type(body) is bytes and len(body) == len(pcm), "ag350_length")
    # Secondary check using float64 only on S16 integers divided by a power of two.
    values = np.frombuffer(pcm, dtype="<i2").astype(np.int32)
    base = values if level == "native" else np.rint(values / 8).astype(np.int32)
    out = np.frombuffer(body, dtype="<i2").astype(np.int32)
    require(
        np.array_equal(out, base)
        if profile == "plain"
        else np.array_equal(out[np.abs(out) >= 32441], base[np.abs(out) >= 32441])
        and np.all(np.abs(out) >= np.abs(base))
        and np.all(np.abs(out) <= 4 * np.abs(base))
        and np.array_equal(np.sign(out), np.sign(base)),
        "ag350_scale",
    )
    require(
        stats["samples"] == len(out)
        and stats["frames"] * 1280 == len(out)
        and stats["changed_samples"] == int(np.count_nonzero(out != base))
        and stats["rails_after"] == int(np.count_nonzero(np.abs(out) >= 32441))
        and stats["rails_before"] == stats["rails_after"],
        "ag350_gain",
    )
    if level == "weak" and profile != "plain":
        require(np.array_equal(out, 4 * base), "ag350_weak")
    return body, stats


def _render(root, cases, step):
    order, level, profile = step
    rows, signals, pcm = {}, {}, {}
    for key in cases if order == "forward" else reversed(cases):
        case = cases[key]
        data, stats = _transform(_pcm(root, case), level, profile)
        rows[key] = dict(
            case, schema="nexa-synthetic-v1", sha256=sha(fresh_bank.to_wave(data))
        )
        signals[key] = stats
        pcm[key] = data
    return rows, signals, pcm


def _manifest(rows):
    return b"".join(
        encode(
            dict(
                schema="nexa-synthetic-v1",
                id=k,
                split=c["split"],
                samples=c["samples"],
                sha256=c["sha256"],
            )
        )
        for k, c in rows.items()
    )


@contextmanager
def _inputs(root, rows, pcm):
    # Use the same inode-bound scratch directory as the profile lab. Only
    # the per-condition JSONL survives a successful or interrupted invocation.
    base = stage.private(root, folder=True)
    with stage.ks._directory(root) as parent:
        require(os.path.samestat(base, os.fstat(parent)), "ag350_root")
        with stage._scratch(root, parent) as (folder, node):
            names = {"manifest.jsonl"}
            manifest = _manifest(rows)
            with (folder / "manifest.jsonl").open("xb") as f:
                f.write(manifest)
            for k, c in rows.items():
                require(
                    re.fullmatch("[a-z0-9A-Z-]{1,96}", k) and c["id"] == k, "ag350_key"
                )
                names.add(k + ".wav")
                with (folder / (k + ".wav")).open("xb") as f:
                    f.write(fresh_bank.to_wave(pcm[k]))
            yield folder
            require(
                os.path.samestat(node, stage.private(folder, folder=True))
                and {p.name for p in folder.iterdir()} == names
                and stage.locked(folder / "manifest.jsonl") == manifest,
                "ag350_bank",
            )
            for k, c in rows.items():
                stage.locked(folder / (k + ".wav"), c["sha256"])


def _execute(root, wt, binary, output, folder):
    env = dict(
        PATH="/usr/bin:/bin",
        LC_ALL="C",
        CUDA_VISIBLE_DEVICES="",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        ORT_DYLIB_PATH=str(root / "assets/lib/libonnxruntime.so"),
        NEXA_LAB_MODELS=str(root / "assets/models"),
        NEXA_LAB_CAPTURE=str(output),
        NEXA_LAB_BANK=str(folder),
        NEXA_LAB_THRESHOLD="0.4",
    )
    command = [
        str(binary),
        "--test-threads=1",
        "--ignored",
        "--exact",
        "synthetic_capture",
    ]
    result = subprocess.run(
        command,
        cwd=wt,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        env=env,
        timeout=5400,
    )
    require(
        result.returncode == 0
        and result.stdout.count(b"test result: ok. 1 passed; 0 failed; 0 ignored;")
        == 1,
        "ag350_capture",
    )


def _audit(cases, identity, step, rendered, raw):
    rows, signals, pcm = rendered
    events = gain_events.validate(rows, raw, pcm)
    require(tuple(events) == tuple(rows), "ag350_order")
    table = {
        k: dict(
            event=events[k], stable=gain_events.stable(events[k]), signal=signals[k]
        )
        for k in cases
    }
    receipt = encode(
        dict(
            schema="nexa-ag350-capture-v1",
            **STATUS,
            **identity,
            order=step[0],
            level=step[1],
            profile=step[2],
            count=len(cases),
            manifest=sha(_manifest(rows)),
            events=sha(raw),
            signals=sha(encode(signals)),
            stable=sha(encode({k: v["stable"] for k, v in table.items()})),
        )
    )
    return receipt, table


def _label(step):
    require(step in SCHEDULE, "ag350_step")
    return "ag350-" + "-".join(step)


def _load(root, cases, identity, step, pin):
    folder = root / _label(step)
    stage.private(folder, folder=True)
    require({p.name for p in folder.iterdir()} == {STREAM, INDEX}, "ag350_files")
    stored = stage.locked(folder / INDEX, pin)
    actual, table = _audit(
        cases, identity, step, _render(root, cases, step), stage.locked(folder / STREAM)
    )
    require(actual == stored, "ag350_replay")
    return table, stage.record(actual, "ag350_result")


def run(root, wt, binary, step, verify=None):
    out = root / _label(step)
    cases, identity = _basis(root, wt, binary)
    if verify is not None:
        _load(root, cases, identity, step, verify)
        require(_basis(root, wt, binary) == (cases, identity), "ag350_changed")
        return verify
    with stage.pending(root, out) as path:
        rendered = _render(root, cases, step)
        with _inputs(root, rendered[0], rendered[2]) as folder:
            _execute(root, wt, binary, path / STREAM, folder)
        raw = stage.locked(path / STREAM)
        receipt, _ = _audit(cases, identity, step, rendered, raw)
        stage.publish(path / INDEX, receipt)
        require(
            _basis(root, wt, binary) == (cases, identity)
            and stage.locked(path / INDEX) == receipt
            and stage.locked(path / STREAM) == raw
            and {p.name for p in path.iterdir()} == {STREAM, INDEX},
            "ag350_changed",
        )
    return sha(receipt)


def main(argv=None):
    parser = exp.Parser(description=__doc__, allow_abbrev=False)
    for field in ("root", "wt", "binary"):
        parser.add_argument(field, type=Path)
    for field, choices in (("order", ORDERS), ("level", LEVELS), ("profile", PROFILES)):
        parser.add_argument(field, choices=choices)
    parser.add_argument("--verify", action="append")
    mask = os.umask(0o077)
    try:
        opt = parser.parse_args(argv)
        require(opt.verify is None or len(opt.verify) == 1, "ag350_once")
        pin = run(
            opt.root,
            opt.wt,
            opt.binary,
            (opt.order, opt.level, opt.profile),
            opt.verify[0] if opt.verify else None,
        )
        print(pin)
        return 0
    except (Exception, KeyboardInterrupt):
        print("AG350 failed", file=sys.stderr)
        return 2
    finally:
        os.umask(mask)


if __name__ == "__main__":
    raise SystemExit(main())
