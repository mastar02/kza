"""BA15. Freeze or verify the synthetic addressed and unaddressed controls."""

from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
from itertools import groupby, product
from operator import itemgetter
import os
from pathlib import Path
import re
import sys

import numpy as np

import corpus
import endpoint_reserve as ea
import experiment as exp
import fresh_bank as io
import measure
import profile_stage as stage
from experiment import require
from hybrid_run import encode, sha

DOC = Path(__file__).with_name("ADDRESSED_CONTROLS.md")
PROTOCOL = "584c8fffc611d3a49575045bcc9ca42793454c33e1d8956369b1155931703cda"
RECIPE = "12fd66a8e645d03e53e76c2fbef4dfa1b5a3caa237c41d0ebbbe4bc1f24ec5b7"
VOICES = ea.VOICES
PROFILES = ("near", "far", "pause", "overlap")
CATEGORIES = ("request", "negated", "cancelled", "quoted", "confusable", "omitted")
PROGRAM = "Seguimos con las noticias de la tarde y la música de hoy"
PAUSE_MS = 560
ID = re.compile(r"blind-4[0-3]-0(?:[0-6][0-9]|7[01])-[0-3]")
COLS = ("onset", "end", "samples", "clipped")


def _scripts():
    raw = DOC.read_bytes()
    require(sha(raw) == PROTOCOL, "ba15_protocol")
    table = [
        tuple(s.strip() for s in line.split("|")[1:-1])
        for line in raw.decode().splitlines()
        if line.startswith("| ") and line[2].isdigit()
    ]
    require([r[0] for r in table] == list(map(str, range(12))), "ba15_table")
    for group in CATEGORIES:
        for key, target, request, negation in table:
            first = {
                "quoted": "En la tele se escucha Nexa",
                "confusable": "Nexia" if int(key) % 2 == 0 else "Nexo",
                "omitted": "",
            }.get(group, "Nexa")
            second = negation if group == "negated" else request
            if group == "cancelled":
                second += ", no, cancelá"
            yield group, target if group == "request" else "none", first, second


def _seed(voice, pair, profile):
    return 202612171000 + 1000 * voice + 10 * pair + profile


def recipe():
    return dict(
        suite="ba15",
        protocol=PROTOCOL,
        voices=VOICES,
        pins=ea.pins(),
        ea3=sha(encode(ea.recipe())),
        scripts=tuple(_scripts()),
        profiles=PROFILES,
        pause_ms=PAUSE_MS,
        television=PROGRAM,
        background=[(v + 1) % 4 for v in range(4)],
        seeds=[_seed(*c) for c in product(range(4), range(12), range(4))],
        hz=corpus.HZ,
        frame=corpus.FRAME,
    )


def grid():
    """All labels in the only accepted order. No model files are needed."""
    spec = recipe()
    require(sha(encode(spec)) == RECIPE, "ba15_recipe")
    for v, item, p in product(range(4), range(72), range(4)):
        voice, speaker, length = VOICES[v]
        group, expected, first, second = spec["scripts"][item]
        text = f"{first}, {second}" if first else second
        yield dict(
            schema="nexa-synthetic-v1",
            suite="ba15",
            split="blind",
            id=f"blind-{40 + v}-{item:03d}-{p}",
            pair=item % 12,
            item=item,
            category=group,
            room="escritorio",
            text=text,
            expected=expected,
            request=group == "request",
            action=bool(measure.expected_posts(expected)),
            named=measure.words(text)[:1] == ["nexa"],
            voice=voice,
            voice_index=v,
            speaker=speaker,
            length_scale=length,
            voice_sha256=corpus.VOICE_HASHES[voice],
            voice_config_sha256=ea.piper.CONFIG[voice],
            profile=PROFILES[p],
            pause_ms=PAUSE_MS if PROFILES[p] == "pause" and first else 0,
            seed=_seed(v, item % 12, p),
            recipe_sha256=RECIPE,
        )


def _cases():
    cases = tuple(grid())
    require(
        len({c["id"] for c in cases}) == len(cases) == 1152
        and all(ID.fullmatch(c["id"]) for c in cases),
        "ba15_grid",
    )
    return cases


def _mix(case, speech, background):
    mixed, marks = corpus.mix(
        speech, background, case["seed"], case["profile"], case["pause_ms"]
    )
    require(
        mixed.ndim == 1
        and mixed.dtype == np.float32
        and np.isfinite(mixed).all()
        and len(mixed) == marks["samples"]
        and marks["end"] - marks["onset"] == len(speech)
        and marks["clipped"] == np.count_nonzero(np.abs(mixed) >= 1),
        "ba15_mix",
    )
    units = np.clip(np.rint(mixed * 32768), -32768, 32767).astype("<i2")
    wav = io.to_wave(units.tobytes())
    return {**case, **marks, "sha256": sha(wav)}, wav


def _voice(cases, synth, media):
    cache = {}

    def piece(text):
        if text not in cache:
            cache[text] = ea._piece(synth, text)
        return cache[text]

    for case in cases:
        text = case["text"]
        if case["pause_ms"]:
            # Only the first comma separates pieces. Keep the cancellation
            # and any original punctuation together in the second piece.
            first, second = text.split(", ", 1)
            speech = np.concatenate(
                [piece(first), np.zeros(16 * case["pause_ms"]), piece(second)]
            )
        else:
            speech = piece(text)
        yield _mix(case, speech, media if case["profile"] == "overlap" else None)


def waves(paths):
    import onnxruntime as ort

    ort.disable_telemetry_events()
    for v, cases in groupby(_cases(), itemgetter("voice_index")):
        # Load one voice at a time. The program uses its own speaker and rate.
        media = ea._piece(ea.piper.voice(paths, VOICES[(v + 1) % 4]), PROGRAM)
        yield from _voice(cases, ea.piper.voice(paths, VOICES[v]), media)


def _check_row(case, row):
    require(
        type(row) is dict
        and row.keys() == {*case, *COLS, "sha256"}
        and all(type(row[k]) is type(v) and row[k] == v for k, v in case.items())
        and type(row["sha256"]) is str
        and re.fullmatch("[0-9a-f]{64}", row["sha256"])
        and all(type(row[k]) is int for k in COLS),
        "ba15_case",
    )
    start, stop, n, clipped = (row[k] for k in COLS)
    require(
        start == 38400 + 320 * (case["seed"] % 4)
        and stop - start > 16 * case["pause_ms"]
        and n == ((stop + 1279) // 1280 + 66) * 1280
        and 0 <= clipped <= n,
        "ba15_geometry",
    )
    measure.check_case(case["id"], row)


def _check_wav(row, wav):
    require(
        sha(wav) == row["sha256"]
        and len(wav) == 44 + 2 * row["samples"]
        and wav == io.to_wave(wav[44:]),
        "ba15_wav",
    )
    pcm = np.frombuffer(wav, "<i2", offset=44)
    # Rounding can add rails. Only the pre-quantization count is exact.
    require(
        np.any(pcm.reshape(-1, 1280), axis=1).all()
        and row["clipped"] <= np.count_nonzero((pcm == 32767) | (pcm == -32768)),
        "ba15_pcm",
    )


def _inspect(folder, pin):
    cases = _cases()
    names = {c["id"] + ".wav" for c in cases} | {"manifest.jsonl"}

    def snapshot():
        stage.private(folder, folder=True)
        files = {p.name: p for p in folder.iterdir()}
        require(
            files.keys() == names and not any(p.is_symlink() for p in files.values()),
            "ba15_listing",
        )
        return exp.stamps(files)

    before = snapshot()
    raw = stage.locked(folder / "manifest.jsonl")
    require(type(pin) is str and sha(raw) == pin, "ba15_pin")
    lines = raw.splitlines(keepends=True)
    require(len(lines) == len(cases), "ba15_count")
    seen, spans = set(), {}
    for case, line in zip(cases, lines, strict=True):
        row = stage.record(line, "ba15_row")
        _check_row(case, row)
        require(encode(row) == line, "ba15_encoding")
        # Continuous profiles reuse the same trimmed sentence, including
        # the omission controls even in the profile called “pause”.
        if not case["pause_ms"]:
            key = case["voice_index"], case["item"]
            length = row["end"] - row["onset"]
            require(spans.setdefault(key, length) == length, "ba15_span")
        require(row["sha256"] not in seen, "ba15_duplicate")
        seen.add(row["sha256"])
        _check_wav(row, stage.locked(folder / (case["id"] + ".wav")))
    require(before == snapshot(), "ba15_changed")
    return pin


def _paths(root, out):
    stage.private(root, folder=True)
    require(
        out.parent == root
        and out.name in ("ba15-bank-a", "ba15-bank-b")
        and not out.is_symlink()
        and out == exp.outside(out),
        "ba15_path",
    )


def verify(root: Path, out: Path, pin: str) -> str:
    """Reopen a complete sealed bank without any voice or inference engine."""
    _paths(root, out)
    return _inspect(out, pin)


def _inputs(root):
    folder = root / "assets" / "voices"
    require(
        folder == exp.outside(folder)
        and all((folder / name).lstat().st_nlink == 1 for name in ea.pins()),
        "ba15_assets",
    )
    return ea._inputs(root)


def freeze(root: Path, out: Path) -> str:
    _paths(root, out)
    require(not os.path.lexists(out), "ba15_exists")
    cases = _cases()
    state = _inputs(root)
    with stage.pending(root, out) as folder:
        lines = []
        for case, (row, wav) in zip(cases, waves(state[0]), strict=True):
            _check_row(case, row)
            io.publish(folder / (case["id"] + ".wav"), wav)
            lines.append(encode(row))
        raw = b"".join(lines)
        io.publish(folder / "manifest.jsonl", raw)
        pin = _inspect(folder, sha(raw))
        require(_inputs(root) == state, "ba15_drift")
    return pin


def main(argv=None):
    parser = exp.Parser(description=__doc__, allow_abbrev=False)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--verify", metavar="SHA256")
    args = parser.parse_args(argv)
    previous = os.umask(0o077)
    try:
        with (
            open(os.devnull, "w") as sink,
            redirect_stdout(sink),
            redirect_stderr(sink),
        ):
            if args.verify is None:
                pin = freeze(args.root, args.out)
            else:
                pin = verify(args.root, args.out, args.verify)
        print(pin)
        return 0
    except Exception:
        print("ba15_bank_failed", file=sys.stderr)
        return 1
    finally:
        os.umask(previous)


if __name__ == "__main__":
    sys.exit(main())
