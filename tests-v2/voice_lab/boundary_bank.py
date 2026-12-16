"""EA2-B. Matched synthetic speech gaps and late corrections for the offline lab."""

from __future__ import annotations

import os
import re
import stat
import sys
from functools import lru_cache
from itertools import product
from pathlib import Path

import numpy as np

import corpus
import experiment as exp
import fresh_bank as bank
import fresh_wake as fw
from experiment import require
from hybrid_run import encode, sha

PROTOCOL = "4b1892c78e64e6a3d227599d832befd8653681363eb5bcc6c8debd18440a4f08"
PAUSES = (0, 240, 400, 480, 560, 640, 720, 800, 960)
PROFILES = ("natural", "soft_return", "far_echo")
ITEMS = (
    ("Nexa", "apagá la luz", "off"),
    ("Nexa", "prendé la luz", "on"),
    ("Nexa", "apagá la luz del escritorio", "off"),
    ("Nexa", "prendé el escritorio", "room_on"),
    ("Nexa", "¿qué hora es?", "time"),
    ("Nexa", "¿cómo está la luz del escritorio?", "state"),
    ("Nexo", "apagá la luz", "phonetic"),
    ("Ayer ensayamos la frase", "Nexa, apagá la luz", "quote"),
    ("Nexa", "no apagues la luz", "negated"),
    ("Nexa, apagá la luz", "no, dejala como está", "correction"),
    ("Nexa, prendé la luz", "no, dejala como está", "correction"),
    ("Nexa, prendé el escritorio", "no, cancelá el pedido", "correction"),
)


def grid():
    """Yield the closed, ordered manifest identity without text or outcomes."""
    rows = product(range(4), range(12), PAUSES, PROFILES)
    for ordinal, (voice, item, pause, profile) in enumerate(rows):
        yield dict(
            schema="nexa-synthetic-v1",
            split="tune",
            id=f"tune-ea2-{ordinal:04d}",
            voice=voice,
            item=item,
            profile=profile,
            pause_ms=pause,
            request=item < 6,
            category=ITEMS[item][2],
        )


def _piper(paths):
    import onnxruntime as ort
    from off_contrast_bank import voice

    ort.disable_telemetry_events()

    @lru_cache(maxsize=1)
    def model(index):
        return voice(paths, fw.VOICES[index])

    def synth(index, text, scale):
        require(scale == fw.VOICES[index][2], "ea2_scale")
        return model(index)(text)

    return synth


def _part(synth, voice, text):
    raw = fw._source(synth, voice, text, fw.VOICES[voice][2])
    left, right = fw._edges(raw)
    direct = raw[left:right]
    result = direct * fw._gain([direct], 0.040, 0.40)
    result.flags.writeable = False
    return result


def _render(case, first, second):
    """Position direct boundaries before adding any reflection or noise."""
    require(second.size >= 2560, "ea2_short_return")
    profile = case["profile"]
    voice = case["voice"]
    onset = fw.LEAD * fw.FRAME + 113 + 320 * voice
    first_end = onset + first.size
    second_start = first_end + 16 * case["pause_ms"]
    end = second_start + second.size
    room_end = end + 16 * fw.ECHOES[-1][0]
    count = ((room_end + fw.FRAME - 1) // fw.FRAME + fw.TAIL) * fw.FRAME
    direct = np.zeros(end - onset, dtype=np.float64)
    direct[: first.size] = first
    body = direct[second_start - onset :]
    body[:] = second
    if profile == "soft_return":
        body[:1920] *= 0.25
        body[1920:2560] *= 0.25 + 0.75 * np.arange(640) / 640
    distant = profile == "far_echo"
    if distant:
        direct *= 0.32
    # All conditions from one voice share the absolute noise timeline.
    mix = fw._noise([20261216, 3, voice], count, 0.0018 if distant else 0.0005)
    mix[onset:end] += direct
    if distant:
        for delay, coefficient in fw.ECHOES:
            shift = 16 * delay
            mix[onset + shift : end + shift] += coefficient * direct
    require(np.max(np.abs(mix)) < 0.94, "ea2_peak")
    pcm = np.rint(mix * 32768).astype("<i2")
    require(np.any(pcm.reshape(-1, fw.FRAME), axis=1).all(), "ea2_gap")
    wav = bank.to_wave(pcm.tobytes())
    return dict(
        **case,
        sha256=sha(wav),
        samples=count,
        onset=onset,
        first_end=first_end,
        second_start=second_start,
        end=end,
    ), wav


def waves(synth):
    """Keep each fragment once, independent of pause, item and treatment."""
    parts = {}
    for case in grid():
        voice = case["voice"]
        first, second, _ = ITEMS[case["item"]]
        for text in (first, second):
            if (voice, text) not in parts:
                parts[voice, text] = _part(synth, voice, text)
        yield _render(case, parts[voice, first], parts[voice, second])
    require(len(parts) == 60, "ea2_synthesis_count")


def _inputs(root):
    require(corpus.digest(exp.LAB / "BOUNDARY_BANK.md") == PROTOCOL, "ea2_protocol")
    paths, pins, stamps, source = bank.freeze_inputs(root / "assets" / "voices")
    helpers = {
        name: corpus.digest(exp.LAB / name)
        for name in ("boundary_bank.py", "off_contrast_bank.py")
    }
    return paths, pins, stamps, source, helpers


def _verify(path, pin):
    info = path.lstat()
    require(
        stat.S_ISREG(info.st_mode)
        and stat.S_IMODE(info.st_mode) == 0o600
        and info.st_nlink == 1
        and corpus.digest(path) == pin,
        "ea2_artifact",
    )


def freeze(root, out):
    require(
        root == exp.outside(root)
        and root.is_dir()
        and out.parent == root
        and re.fullmatch("ea2-[a-z0-9-]+", out.name)
        and out == exp.outside(out)
        and not os.path.lexists(out),
        "ea2_location",
    )
    state = _inputs(root)
    out.mkdir(mode=0o700)
    require(stat.S_IMODE(out.lstat().st_mode) == 0o700, "ea2_permissions")
    rows = []
    for row, wav in waves(_piper(state[0])):
        bank.publish(out / (row["id"] + ".wav"), wav)
        rows.append(row)
    require(
        len(rows) == 1296
        and {p.name for p in out.iterdir()} == {r["id"] + ".wav" for r in rows}
        and _inputs(root) == state,
        "ea2_drift",
    )
    for row in rows:
        _verify(out / (row["id"] + ".wav"), row["sha256"])
    raw = b"".join(map(encode, rows))
    pin = sha(raw)
    manifest = out / "manifest.jsonl"
    bank.publish(manifest, raw)
    _verify(manifest, pin)
    return pin


def main(argv=None):
    parser = exp.Parser(description=__doc__, allow_abbrev=False)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    a = parser.parse_args(argv)
    previous = os.umask(0o077)
    try:
        print(freeze(a.root, a.out))
    except Exception:
        print("ea2_generation_failed", file=sys.stderr)
        return 1
    finally:
        os.umask(previous)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
