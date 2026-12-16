"""QD3. Reconstruct sealed QD2 inputs for synthetic Silero and primary capture."""

from __future__ import annotations

import io
import json
import os
import sys
import wave
from pathlib import Path

import experiment as exp
import late_pressure as sealed
import quiet_memory as q
from corpus import FRAME, HZ
from experiment import require

PROTOCOL = "d457133b886dfb598dab7ade6cc1774fb4fd4995"
REFERENCE = "020a4c476f49d168413157e4072587ef0f93ef9cc463d38a65b7e4080e39017a"
MEASUREMENTS = "6b337898681ccbfd360fb3381319f7b8f15d7c6e5545556694321da2a401e417"
ROWS = 522
MANIFEST = "manifest.jsonl"


def source():
    result = q.source()
    for name in ("quiet_replay.py", "QUIET_REPLAY.md", "late_pressure.py"):
        result["runners"]["tests-v2/voice_lab/" + name] = exp.digest(exp.LAB / name)
    return result


def wave_bytes(pcm):
    import numpy as np

    require(
        pcm.ndim == 1
        and pcm.dtype == np.dtype("<f4")
        and pcm.size % FRAME == 0
        and np.isfinite(pcm).all()
        and np.all((-1 <= pcm) & (pcm < 1)),
        "qd3_pcm",
    )
    s16 = (pcm * np.float32(32768)).astype("<i2")
    restored = s16.astype("<f4") / np.float32(32768)
    require(restored.tobytes() == pcm.tobytes(), "qd3_not_s16")
    data = io.BytesIO()
    with wave.open(data, "wb") as w:
        w.setparams((1, 2, HZ, 0, "NONE", ""))
        w.writeframes(s16.tobytes())
    energy = np.square(s16.reshape(-1, FRAME), dtype=np.int64).sum(axis=1)
    rms = (np.sqrt(energy / FRAME) / 32768).astype("<f4").tolist()
    return data.getvalue(), rms


def grid(bank):
    import numpy as np

    cases = q.validate(bank)
    stimuli = q.prefixes(bank, cases)
    for i, (family, level) in enumerate(q.TAILS):
        full, info = q.scene(family, level)
        tail = full[q.JOIN * FRAME : (q.JOIN + q.TAIL) * FRAME]
        for k, (group, signal) in enumerate([("control", None), *stimuli]):
            for p in q.LENGTHS:
                prefix = (
                    full[(q.JOIN - p) * FRAME : q.JOIN * FRAME]
                    if not k
                    else signal[: p * FRAME]
                )
                pcm = np.concatenate((prefix, tail))
                require(
                    pcm.size == (p + q.TAIL) * FRAME
                    and q.qf._sha(pcm[p * FRAME :]) == info["tail_sha256"],
                    "qd3_splice",
                )
                data, rms = wave_bytes(pcm)
                row = dict(
                    schema="nexa-synthetic-v1",
                    split="tune",
                    id=f"tune-{10+i}-{k:03}-{p}",
                    samples=pcm.size,
                    sha256=sealed.lp.sha(data),
                    pcm_f32le_sha256=q.qf._sha(pcm),
                    tail_sha256=info["tail_sha256"],
                    group=group,
                    tail=f"{family}_{level}",
                    prefix_frames=p,
                )
                yield row, data, rms
    require(q.validate(bank) == cases, "qd3_changed_bank")


def material(bank, directory, pin=None):
    """Use the generated grid as the sole allowlist, never user-provided WAV names."""
    sealed.external(bank)
    sealed.external(directory)
    require(
        bank.is_dir()
        and bank.name == "tune"
        and directory.parent.is_dir()
        and not directory.is_relative_to(bank)
        and not bank.is_relative_to(directory),
        "qd3_paths",
    )
    writing = pin is None
    if writing:
        directory.mkdir(mode=0o700)
    require(directory.is_dir() and not directory.is_symlink(), "qd3_directory")
    cases, levels, pins = {}, {}, {}
    manifest = bytearray()
    for case, data, rms in grid(bank):
        key = case["id"]
        require(key not in cases, "qd3_duplicate")
        cases[key] = case
        levels[key] = rms
        path = directory / (key + ".wav")
        if writing:
            with path.open("xb") as out:
                out.write(data)
        pins[path] = case["sha256"]
        manifest.extend(sealed.encode(case))
    require(
        len(cases) == ROWS
        and sum(c["group"] != "control" for c in cases.values()) == q.PAIRS,
        "qd3_incomplete_grid",
    )
    digest = sealed.lp.sha(manifest)
    file = directory / MANIFEST
    if writing:
        with file.open("xb") as out:
            out.write(manifest)
    else:
        require(pin == digest, "qd3_manifest")
    pins[file] = digest
    confirm(directory, pins)
    return cases, levels, pins


def confirm(directory, pins):
    require(set(directory.iterdir()) == set(pins), "qd3_unexpected_files")
    q.qf.signal.frozen.check_pins(pins)


def main(argv=None):
    parser = exp.Parser(description=__doc__, allow_abbrev=False)
    modes = parser.add_subparsers(dest="mode", required=True)
    for name in ("generate", "check"):
        sub = modes.add_parser(name, allow_abbrev=False)
        sub.add_argument("--bank", type=Path, required=True)
        sub.add_argument("--dir", type=Path, required=True)
        if name != "generate":
            sub.add_argument("--manifest", required=True)
    args = parser.parse_args(argv)
    previous = os.umask(0o077)
    try:
        before = source()
        cases, _, pins = material(args.bank, args.dir, getattr(args, "manifest", None))
        require(source() == before, "qd3_checkout")
        output = dict(cases=len(cases), sha256=pins[args.dir / MANIFEST])
        print(json.dumps(output, allow_nan=False, sort_keys=True))
        return 0
    except exp.Invalid as exc:
        print(str(exc), file=sys.stderr)
    except Exception:
        print("qd3_invalid_inputs", file=sys.stderr)
    finally:
        os.umask(previous)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
