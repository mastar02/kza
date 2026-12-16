"""QD7. Build and regenerate a sealed synthetic bank for native capture."""

from __future__ import annotations

import io
import json
import os
import sys
import wave
from pathlib import Path
from typing import NamedTuple

import numpy as np

import experiment as exp
import quiet_onsets as q
import quiet_replay as q3
from corpus import FRAME, HZ
from experiment import require
from quiet_replay import sealed

PROTOCOL = "3284481a0e7fc8f01ee54e7dc1c0c498f9301adf"
QD6 = "21b24f7a1d2a79b1ec030c548736695d5b739eb77eaccf1a6e86b40293ec7f61"
STRATA = (
    (1000, "steady", "white"),
    (3000, "steady", "mains"),
    (7050, "modulated", "white"),
    (7050, "modulated", "mains"),
)
CLIPS = {
    "tune-0-001-0": "off",
    "tune-1-000-1": "on",
    "tune-2-007-0": "room_off",
    "tune-0-005-1": "room_on",
    "tune-1-012-0": "time",
    "guard-0-000-0": "none",
    "guard-1-009-2": "none",
    "guard-2-016-0": "none",
    "guard-0-025-1": "none",
    "guard-1-042-0": "none",
}
GAPS = (28, 31, 32, 35, 48)
ARMS = ("tone", "shift", "floor")
ROWS = 612
sha = sealed.lp.sha


class Voice(NamedTuple):
    row: dict
    samples: np.ndarray


class Witness(NamedTuple):
    case: q.Case
    p: int
    floor: np.ndarray
    prefixes: dict


def reference(qd5, qd6, src):
    cold, runtime = q.baseline(qd5, src)
    old = sealed.parse(sealed.pinned(qd6, QD6))
    require(
        old["schema"] == "nexa-quiet-onsets-v1"
        and old["state"] == "complete"
        and old["preregistration"] == q.PROTOCOL
        and old["qd5_sha256"] == q.QD5
        and old["qd5_runtime"] == runtime
        and old["gates"] == q.t.GATES,
        "qd7_reference",
    )
    for name in ("quiet_onsets.py", "QUIET_ONSETS.md"):
        key = "tests-v2/voice_lab/" + name
        require(old["source"]["runners"][key] == src["runners"][key], "qd7_runner")
    result = q.campaign(cold, saved=old["rows"])
    require(q.t.q.digest(result) == old["measurements_sha256"], "qd7_reference_scores")
    return dict(zip(q.grid(q.positives(cold)), result["rows"], strict=True))


def witnesses(rows):
    floors = {k: q.t.q.qf.waveform(k, q.FLOORS[k]) for k in ("white", "mains")}
    for hz, profile, bg in STRATA:
        case = next(
            (
                c
                for c, r in rows.items()
                if c.kind == "seen"
                and c.background == bg
                and c.tone.hz == hz
                and c.tone.profile == profile
                and r["events"]["witness"]
                and r["events"]["new_low26"]
            ),
            None,
        )
        require(case is not None, "qd7_missing_witness")
        primary = rows[case]["events"]["primary"]
        p = primary["first"] - 1
        require(
            q.HISTORY <= p < q.N and p + 1 - q.HISTORY in primary["rises_after32"],
            "qd7_anchor",
        )
        prefixes = {}
        cases = (
            case,
            case._replace(kind="shift"),
            q.Case("background", bg, "none", None),
        )
        for arm, key in zip(ARMS, cases, strict=True):
            raw = q.mixture(key, {bg: floors[bg][: q.N * FRAME]})
            row = rows[key]
            values = q.decode(row["trace"])
            high = np.flatnonzero(
                values["primary"][: p + 1] >= np.float32(q.t.GATES["primary"])
            )
            require(
                q.t.q.qf._sha(raw) == row["s16"]
                and high.tolist() == ([p] if arm == "tone" else []),
                "qd7_control",
            )
            pins = {
                k + "_prefix_sha256": q.t.q.qf._sha(values[k][: p + 1])
                for k in ("primary", "vad")
            }
            prefixes[arm] = (raw[: (p + 1) * FRAME], pins)
        yield Witness(case, p, floors[bg], prefixes)


def load_voice(row, bank):
    data = sealed.pinned(bank / (row["id"] + ".wav"), row["sha256"])
    with wave.open(io.BytesIO(data)) as f:
        require(
            (f.getframerate(), f.getsampwidth(), f.getnchannels(), f.getnframes())
            == (HZ, 2, 1, row["samples"]),
            "qd7_format",
        )
        samples = np.frombuffer(f.readframes(f.getnframes()), "<i2")
    require(
        row["expected"] == CLIPS[row["id"]]
        and row["profile"] in {"near", "far", "pause"}
        and row["onset"] // FRAME == 30
        and row["end"] + 66 * FRAME <= len(samples) == row["samples"]
        and len(samples) % FRAME == 0,
        "qd7_voice",
    )
    return Voice(row, samples)


def voices(root):
    banks = {split: q3.proof.bank(root / split)[0] for split in ("tune", "guard")}
    result = []
    for key in CLIPS:
        split = key.split("-")[0]
        result.append(load_voice(banks[split][key], root / split))
    return result


def suffix(witness, voice, gap):
    p = witness.p
    start = (p + 1) * FRAME
    if voice is None:
        return witness.floor[start : start + 96 * FRAME], dict(
            source=None,
            source_sha256=None,
            split="guard",
            group="empty",
            expected="none",
            onset=None,
            end=None,
            trim=0,
        )
    row, data = voice
    offset = (p + gap - 30) * FRAME
    trim = max(0, start - offset)
    tail = np.concatenate(
        (witness.floor[start : max(start, offset)], data[trim:])
    ).astype("<i2", copy=False)
    onset, end = row["onset"] + offset, row["end"] + offset
    require(
        gap in GAPS
        and trim == (3 * FRAME if gap == 28 else 0)
        and trim < row["onset"]
        and onset // FRAME == p + gap
        and end + 66 * FRAME <= start + len(tail)
        and tail[onset - start :].tobytes() == data[row["onset"] :].tobytes(),
        "qd7_chronology",
    )
    return tail, dict(
        source=row["id"],
        source_sha256=row["sha256"],
        split=row["split"],
        group="request" if row["request"] else "control",
        expected=row["expected"],
        onset=onset,
        end=end,
        trim=trim,
    )


def grid(witnesses, voices):
    for slot, w in enumerate(witnesses):
        for i, voice in enumerate([None, *voices]):
            for gap in GAPS if voice else (0,):
                tail, marks = suffix(w, voice, gap)
                for a, arm in enumerate(ARMS):
                    prefix, pins = w.prefixes[arm]
                    pcm = np.concatenate((prefix, tail)).astype("<f4") / np.float32(
                        32768
                    )
                    data, rms = q3.wave_bytes(pcm)
                    key = f"{marks['split']}-{70+slot}-{i:03}-{3*gap+a}"
                    row = dict(
                        schema="nexa-synthetic-v1",
                        id=key,
                        sha256=sha(data),
                        samples=len(pcm),
                        pcm_f32le_sha256=q.t.q.qf._sha(pcm),
                        suffix_s16_sha256=q.t.q.qf._sha(tail),
                        slot=slot,
                        arm=arm,
                        gap=gap,
                        p=w.p,
                        tone=w.case.tone._asdict(),
                        background=w.case.background,
                        edge=w.case.edge,
                        **pins,
                        **marks,
                    )
                    yield row, data, rms


def material(directory, plans, phrases, pin):
    writing = pin is None
    if writing:
        directory.mkdir(mode=0o700)
    require(directory.is_dir() and not directory.is_symlink(), "qd7_directory")
    cases, levels, pins = {}, {}, {}
    manifest = bytearray()
    for case, data, rms in grid(plans, phrases):
        key = case["id"]
        require(key not in cases, "qd7_duplicate")
        cases[key], levels[key] = case, rms
        path = directory / (key + ".wav")
        if writing:
            with path.open("xb") as out:
                out.write(data)
        pins[path] = case["sha256"]
        manifest.extend(sealed.encode(case))
    require(len(cases) == ROWS, "qd7_grid")
    path = directory / q3.MANIFEST
    digest = sha(manifest)
    if writing:
        with path.open("xb") as out:
            out.write(manifest)
    else:
        require(pin == digest, "qd7_manifest")
    pins[path] = digest
    q3.confirm(directory, pins)
    return cases, levels, pins


def bank(args):
    root, qd5, qd6, directory = map(
        sealed.external, (args.root, args.qd5, args.qd6, args.dir)
    )
    require(
        root.is_dir()
        and directory.parent.is_dir()
        and directory.is_relative_to(root)
        and directory != root
        and directory.relative_to(root).parts[0]
        not in ("assets", "tune", "guard", "holdout", "blind")
        and not any(path.is_relative_to(directory) for path in (qd5, qd6)),
        "qd7_paths",
    )
    src = q.source()
    plans = list(witnesses(reference(qd5, qd6, src)))
    result = material(directory, plans, voices(root), args.manifest)
    for split in ("tune", "guard"):
        q3.proof.bank(root / split)
    q3.proof.check_pins({qd5: q.QD5, qd6: QD6})
    require(q.source() == src, "qd7_changed")
    return result


def arguments(parser):
    for name in ("root", "qd5", "qd6", "dir"):
        parser.add_argument("--" + name, type=Path, required=True)


def main(argv=None):
    parser = exp.Parser(description=__doc__, allow_abbrev=False)
    commands = parser.add_subparsers(dest="mode", required=True)
    for name in ("generate", "check"):
        cmd = commands.add_parser(name, allow_abbrev=False)
        arguments(cmd)
        if name == "check":
            cmd.add_argument("--manifest", required=True)
        else:
            cmd.set_defaults(manifest=None)
    args = parser.parse_args(argv)
    old = os.umask(0o077)
    try:
        cases, _, pins = bank(args)
        result = dict(
            waves=len(cases),
            unique=len({r["sha256"] for r in cases.values()}),
            frames=sum(c["samples"] // FRAME for c in cases.values()),
            manifest_sha256=pins[args.dir / q3.MANIFEST],
        )
        print(json.dumps(result, sort_keys=True))
        return 0
    except exp.Invalid as error:
        print(str(error), file=sys.stderr)
    except Exception:
        print("qd7_invalid_input", file=sys.stderr)
    finally:
        os.umask(old)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
