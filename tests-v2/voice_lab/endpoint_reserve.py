"""EA3. Prepare only the sealed, paired synthetic endpoint reserve."""

from __future__ import annotations

import json
import os
import re
import stat
import sys
from contextlib import redirect_stderr, redirect_stdout
from itertools import product
from pathlib import Path
from typing import NamedTuple

import numpy as np

import corpus
import experiment as exp
import fresh_bank as io
import fresh_wake as fw
import measure
import off_contrast_bank as piper
import recognize
from experiment import require
from hybrid_run import encode, sha

PROTOCOL = "7ddad665165e31c18358bc83cac094a0dc4954dc6b7addf1e634b4f6cd79f242"
RECIPE = "90a0254fde82e1c09ad915e99b33f1ad27f4445e091e00333e6d382a3220d98d"
VOICES = (
    ("es_AR-daniela-high", 0, 1.0),
    ("es_MX-ald-medium", 0, 0.88),
    ("es_MX-claude-high", 0, 0.95),
    ("es_ES-sharvard-medium", 1, 1.10),
)
PAUSES = (0, 320, 760, 1040)
PROFILES = (("near", 1.0, 0.0005), ("far", 0.42, 0.0017))
COMMA = (0, 5, 9, 12, 15, 17, 20, 21)


class Pair(NamedTuple):
    expected: str
    category: str
    first: str
    second: str
    change: int
    replacement: str


PAIRS = (
    Pair("off", "phonetic", "Nexa", "apagá la luz de acá, porfa", 1, "Nexia"),
    Pair(
        "off",
        "negated",
        "Nexa, apagá",
        "la luz del escritorio, haceme ese favor",
        1,
        "Nexa, no apagues",
    ),
    Pair(
        "on",
        "ambiguous",
        "Nexa, prendeme",
        "la luz de acá, por favor",
        2,
        "la luz del escritorio o la de la cocina, no sé cuál",
    ),
    Pair(
        "off",
        "correction",
        "Nexa, apagame la luz",
        "del escritorio, gracias",
        2,
        "no, pará, no la apagues",
    ),
    Pair(
        "room_on",
        "negated",
        "Nexa, encendé",
        "el escritorio, porfa",
        1,
        "Nexa, no enciendas",
    ),
    Pair(
        "room_off",
        "correction",
        "Nexa, apagame el escritorio",
        "porfa, que ya terminé",
        2,
        "no, mejor no lo apagues, dejá",
    ),
    Pair(
        "yellow",
        "ambiguous",
        "Nexa, poneme la luz",
        "del escritorio en amarillo",
        2,
        "amarilla o violeta, no elegí todavía",
    ),
    Pair(
        "yellow",
        "deferred",
        "Nexa, poné",
        "amarilla la luz de acá",
        2,
        "amarilla la luz de acá recién esta noche",
    ),
    Pair(
        "forty",
        "correction",
        "Nexa, poné la luz al cuarenta por ciento",
        "en el escritorio, porfa",
        2,
        "no, esperá, dejala como estaba",
    ),
    Pair(
        "time",
        "quote",
        "Nexa",
        "decime qué hora es ahora, por favor",
        1,
        "En el libreto decía Nexa",
    ),
    Pair(
        "state",
        "quote",
        "Nexa, ¿me decís",
        "cómo está la luz del escritorio?",
        1,
        "Mi primo leyó la pregunta Nexa, ¿me decís",
    ),
    Pair(
        "temperature",
        "phonetic",
        "Nexa, decime",
        "qué temperatura hace ahora, porfa",
        1,
        "Nexo, decime",
    ),
)


def parts(item):
    pair = PAIRS[item % 12]
    words = [pair.first, pair.second]
    if item >= 12:
        words[pair.change - 1] = pair.replacement
    return tuple(words)


def _seed(voice, pair):
    return 2026121603 + 100 * voice + pair


def _onset(voice, pair):
    return 32 * fw.FRAME + (113 + 79 * voice + 277 * pair) % fw.FRAME


def pins():
    return {
        **{n + ".onnx": corpus.VOICE_HASHES[n] for n, _, _ in VOICES},
        **{n + ".onnx.json": piper.CONFIG[n] for n, _, _ in VOICES},
    }


def recipe():
    return dict(
        suite="ea3",
        protocol=PROTOCOL,
        voices=VOICES,
        pins=pins(),
        pairs=PAIRS,
        comma=COMMA,
        profiles=PROFILES,
        pauses=PAUSES,
        cells=[(_seed(v, k), _onset(v, k)) for v, k in product(range(4), range(12))],
        hz=fw.HZ,
        frame=fw.FRAME,
        edge=fw.EDGE,
        fir=fw.FIR,
        echoes=fw.ECHOES,
        rms=0.040,
        peak=0.40,
        max_mix=0.94,
        tail_frames=66,
    )


def grid():
    """Manifest labels are only for scoring, never fed into the acoustic model."""
    for v, item, j, p in product(range(4), range(24), range(4), range(2)):
        voice, speaker, length = VOICES[v]
        k = item % 12
        request = item < 12
        script = PAIRS[k]
        expected = script.expected if request else "none"
        text = (", " if item in COMMA else " ").join(parts(item))
        yield dict(
            schema="nexa-synthetic-v1",
            suite="ea3",
            split="holdout",
            id=f"holdout-{80+v}-{item:03d}-{2*j+p}",
            pair=k,
            item=item,
            category="request" if request else script.category,
            room="escritorio",
            text=text,
            expected=expected,
            request=request,
            action=bool(measure.expected_posts(expected)),
            named=measure.words(text)[:1] == ["nexa"],
            voice=voice,
            voice_index=v,
            speaker=speaker,
            length_scale=length,
            voice_sha256=corpus.VOICE_HASHES[voice],
            voice_config_sha256=piper.CONFIG[voice],
            profile=PROFILES[p][0],
            pause_ms=PAUSES[j],
            seed=_seed(v, k),
            recipe_sha256=RECIPE,
        )


def _piece(synth, text):
    # Make a private copy before the next callback can reuse its scratch space.
    raw = synth(text)
    require(
        type(raw) is np.ndarray
        and raw.ndim == 1
        and raw.dtype in (np.float32, np.float64)
        and raw.size >= 320
        and np.isfinite(raw).all(),
        "ea3_synthesis",
    )
    start, stop = fw._edges(raw)
    x = raw[start:stop].astype(np.float64, copy=True)
    x *= fw._gain([x], 0.040, 0.40)
    x.flags.writeable = False
    return x


def _mix(row, first, second):
    onset = _onset(row["voice_index"], row["pair"])
    first_end = onset + len(first)
    second_start = first_end + row["pause_ms"] * 16
    end = second_start + len(second)
    room_end = end + 16 * fw.ECHOES[-1][0]
    n = ((room_end + fw.FRAME - 1) // fw.FRAME + 66) * fw.FRAME
    far = row["profile"] == "far"
    _, scale, noise = PROFILES[int(far)]
    direct = np.zeros(end - onset)
    direct[: len(first)] = first
    direct[second_start - onset :] = second
    direct *= scale
    mixed = fw._noise(row["seed"], n, noise)
    mixed[onset:end] += direct
    if far:
        for delay, coefficient in fw.ECHOES:
            shift = delay * 16
            mixed[onset + shift : end + shift] += coefficient * direct
    require(np.max(np.abs(mixed)) < 0.94, "ea3_peak")
    pcm = np.rint(mixed * 32768).astype("<i2")
    require(np.any(pcm.reshape(-1, fw.FRAME), axis=1).all(), "ea3_blank")
    wav = io.to_wave(pcm.tobytes())
    return dict(
        row,
        onset=onset,
        first_end=first_end,
        second_start=second_start,
        end=end,
        samples=n,
        clipped=0,
        sha256=sha(wav),
    ), wav


def waves(paths):
    import onnxruntime as ort

    ort.disable_telemetry_events()
    current = None
    calls = 0
    for row in grid():
        index = row["voice_index"]
        if index != current:
            current = index
            synth = piper.voice(paths, VOICES[index])
            cache = {}
        pair = parts(row["item"])
        for text in pair:
            if text not in cache:
                cache[text] = _piece(synth, text)
                calls += 1
        yield _mix(row, *(cache[t] for t in pair))
    require(calls == 140, "ea3_calls")


def _inputs(root):
    require(
        corpus.digest(exp.LAB / "ENDPOINT_RESERVE.md") == PROTOCOL
        and sha(encode(recipe())) == RECIPE,
        "ea3_recipe",
    )
    folder = root / "assets" / "voices"
    require(folder == exp.outside(folder) and folder.is_dir(), "ea3_folder")
    files = {n: folder / n for n in pins()}
    require(all(not p.is_symlink() and p.is_file() for p in files.values()), "ea3_pin")
    before = exp.stamps(files)
    for name, expected in pins().items():
        require(corpus.digest(files[name]) == expected, "ea3_pin")
    for name, speaker, _ in VOICES:
        config = json.loads(files[name + ".onnx.json"].read_bytes())
        require(
            config["audio"]["sample_rate"] == 22050
            and config["num_speakers"] == speaker + 1,
            "ea3_speaker",
        )
    require(exp.stamps(files) == before, "ea3_changed")
    return files, before, exp.source()


def freeze(root, out):
    require(
        root == exp.outside(root)
        and root.is_dir()
        and out.parent == root
        and re.fullmatch("ea3-[a-z0-9-]+", out.name)
        and out == exp.outside(out)
        and not os.path.lexists(out),
        "ea3_path",
    )
    state = _inputs(root)
    out.mkdir(mode=0o700)
    require(stat.S_IMODE(out.lstat().st_mode) == 0o700, "ea3_permissions")
    rows = []
    for expected, (row, wav) in zip(grid(), waves(state[0]), strict=True):
        key = row["id"]
        require(
            recognize.ID.fullmatch(key)
            and encode({k: row[k] for k in expected}) == encode(expected),
            "ea3_case",
        )
        measure.check_case(key, row)
        io.publish(out / (key + ".wav"), wav)
        rows.append(row)
    files = {out / (r["id"] + ".wav"): r["sha256"] for r in rows}
    require(
        len(files) == 768
        and set(out.iterdir()) == set(files)
        and state == _inputs(root),
        "ea3_drift",
    )
    for path, pin in files.items():
        info = path.lstat()
        require(
            stat.S_ISREG(info.st_mode)
            and stat.S_IMODE(info.st_mode) == 0o600
            and info.st_nlink == 1
            and corpus.digest(path) == pin,
            "ea3_wav",
        )
    raw = b"".join(map(encode, rows))
    manifest = out / "manifest.jsonl"
    io.publish(manifest, raw)
    require(corpus.digest(manifest) == sha(raw), "ea3_manifest")
    return sha(raw)


def main(argv=None):
    parser = exp.Parser(description=__doc__, allow_abbrev=False)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args(argv)
    previous = os.umask(0o077)
    try:
        # Reserve text stays in the local scoring manifest.
        with (
            open(os.devnull, "w") as sink,
            redirect_stdout(sink),
            redirect_stderr(sink),
        ):
            pin = freeze(args.root, args.out)
        print(pin)
    except Exception:
        print("ea3_generation_failed", file=sys.stderr)
        return 1
    finally:
        os.umask(previous)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
