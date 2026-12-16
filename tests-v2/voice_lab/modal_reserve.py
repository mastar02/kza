"""LQ1-A. Freeze only the preregistered synthetic modal request pairs."""

from __future__ import annotations

import os
import re
import sys
from contextlib import redirect_stderr, redirect_stdout
from itertools import product
from pathlib import Path

import endpoint_reserve as ea
import experiment as exp
import fresh_bank as io
import measure
from experiment import require
from hybrid_run import encode, sha
from speaker_reserve import _directory, _private

PROTOCOL = "4afd2232d0eda4a9978e77bfe4de0552f0acce19b33f07008a51a8d6b6260cdc"
RECIPE = "ca3b1a70cab705103b30ddffc532daaf97aadfe9bd8f51cf3ab9019c718809a9"
DOC = Path(__file__).with_name("MODAL_RESERVE.md")
VOICES = ea.VOICES
PROFILES = ("near", "far", "pause")
PAUSES = (0, 0, 600)
COLS = ("onset", "first_end", "second_start", "end", "samples", "clipped")
ID = re.compile(r"blind-9[0-3]-0(?:[01][0-9]|2[0-3])-[0-2]")


def _pairs():
    raw = DOC.read_bytes()
    require(sha(raw) == PROTOCOL, "lq1_protocol")
    entries = [
        tuple(s.strip() for s in line.split("|")[1:-1])
        for line in raw.decode().splitlines()
        if line.startswith("| ") and line[2].isdigit()
    ]
    require([r[0] for r in entries] == list(map(str, range(12))), "lq1_table")
    return tuple(
        ea.Pair(label, category, "Nexa", second, int(change), replacement)
        for _, label, second, category, change, replacement in entries
    )


def parts(item, pairs=None):
    script = (_pairs() if pairs is None else pairs)[item % 12]
    text = [script.first, script.second]
    if item >= 12:
        text[script.change - 1] = script.replacement
    return tuple(text)


def _seed(voice, pair):
    return 2026121611000 + 100 * voice + pair


def pins():
    return ea.pins()


def recipe():
    return dict(
        suite="lq1",
        protocol=PROTOCOL,
        ea3=sha(encode(ea.recipe())),
        voices=VOICES,
        pins=pins(),
        pairs=_pairs(),
        profiles=PROFILES,
        pauses=PAUSES,
        cells=[(_seed(v, k), ea._onset(v, k)) for v, k in product(range(4), range(12))],
    )


def grid():
    """Closed scoring labels in voice, item, profile order."""
    spec = recipe()
    require(sha(encode(spec)) == RECIPE, "lq1_recipe")
    pairs = spec["pairs"]
    for v, item, p in product(range(4), range(24), range(3)):
        voice, speaker, length = VOICES[v]
        k, request = item % 12, item < 12
        expected = pairs[k].expected if request else "none"
        text = ", ".join(parts(item, pairs))
        yield dict(
            schema="nexa-synthetic-v1",
            suite="lq1",
            split="blind",
            id=f"blind-{90 + v}-{item:03d}-{p}",
            pair=k,
            item=item,
            category="request" if request else pairs[k].category,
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
            voice_sha256=ea.corpus.VOICE_HASHES[voice],
            voice_config_sha256=ea.piper.CONFIG[voice],
            profile=PROFILES[p],
            pause_ms=PAUSES[p],
            seed=_seed(v, k),
            recipe_sha256=RECIPE,
        )


def waves(paths):
    import onnxruntime as ort

    ort.disable_telemetry_events()
    pairs = _pairs()
    current = None
    calls = 0
    for case in grid():
        v = case["voice_index"]
        if current != v:
            current = v
            synth = ea.piper.voice(paths, VOICES[v])
            cache = {}
        pair = parts(case["item"], pairs)
        for text in pair:
            if text not in cache:
                cache[text] = ea._piece(synth, text)
                calls += 1
        # EA3 applies attenuation and echoes only to "far".
        yield ea._mix(case, *(cache[t] for t in pair))
    require(calls == 100, "lq1_calls")


def _inputs(root):
    require(sha(encode(recipe())) == RECIPE, "lq1_recipe")
    folder = root / "assets" / "voices"
    require(folder == exp.outside(folder), "lq1_folder")
    for name in pins():
        path = folder / name
        require(not path.is_symlink() and path.lstat().st_nlink == 1, "lq1_link")
    # Also verifies all eight hashes, native rates, speaker counts and checkout.
    return ea._inputs(root)


def _check_row(case, row):
    """Check a manifest entry against one particular ordered grid case."""
    require(
        type(row) is dict
        and row.keys() == {*case, *COLS, "sha256"}
        and all(type(row[k]) is type(v) and row[k] == v for k, v in case.items())
        and type(row["sha256"]) is str
        and re.fullmatch("[0-9a-f]{64}", row["sha256"])
        and all(type(row[k]) is int for k in COLS),
        "lq1_case",
    )
    start, left, right, stop, n, clipped = (row[k] for k in COLS)
    require(
        start == ea._onset(case["voice_index"], case["pair"])
        and start < left <= right < stop
        and right - left == case["pause_ms"] * 16
        and n == ((stop + 137 * 16 + 1279) // 1280 + 66) * 1280
        and clipped == 0,
        "lq1_geometry",
    )
    measure.check_case(case["id"], row)


def _check(case, row, wav):
    _check_row(case, row)
    require(
        sha(wav) == row["sha256"]
        and len(wav) == 44 + 2 * row["samples"]
        and wav == io.to_wave(wav[44:]),
        "lq1_wav",
    )


def freeze(root: Path, out: Path) -> str:
    """Publish the manifest last, after checking every private, distinct WAV."""
    require(
        root == exp.outside(root)
        and root.is_dir()
        and out.parent == root
        and out.name in ("lq1-bank-a", "lq1-bank-b")
        and not os.path.lexists(out)
        and out == exp.outside(out),
        "lq1_path",
    )
    cases = list(grid())
    require(
        len(cases) == len({c["id"] for c in cases}) == 288
        and all(ID.fullmatch(c["id"]) for c in cases),
        "lq1_grid",
    )
    state = _inputs(root)
    out.mkdir(mode=0o700)
    directory = _directory(out)
    rows, seen = [], set()
    for case, (row, wav) in zip(cases, waves(state[0]), strict=True):
        _check(case, row, wav)
        require(row["sha256"] not in seen, "lq1_duplicate")
        seen.add(row["sha256"])
        require(_directory(out) == directory, "lq1_changed")
        io.publish(out / (case["id"] + ".wav"), wav)
        rows.append(row)
    files = {out / (r["id"] + ".wav"): r["sha256"] for r in rows}
    require(
        _directory(out) == directory
        and set(out.iterdir()) == set(files)
        and state == _inputs(root),
        "lq1_drift",
    )

    # Bind each private file across the reread and the last publish. lstat
    # never follows a replacement link, and ctime excludes read-only atime.
    def snapshot():
        return [(s.st_dev, s.st_ino, s.st_ctime_ns) for s in (p.lstat() for p in files)]

    before = snapshot()
    for path, pin in files.items():
        require(sha(_private(path)) == pin, "lq1_changed")
    raw = b"".join(map(encode, rows))
    manifest = out / "manifest.jsonl"
    require(_directory(out) == directory and snapshot() == before, "lq1_changed")
    io.publish(manifest, raw)
    require(
        _directory(out) == directory
        and set(out.iterdir()) == {*files, manifest}
        and snapshot() == before
        and _private(manifest) == raw,
        "lq1_manifest",
    )
    return sha(raw)


def main(argv=None):
    parser = exp.Parser(description=__doc__, allow_abbrev=False)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args(argv)
    previous = os.umask(0o077)
    try:
        with (
            open(os.devnull, "w") as sink,
            redirect_stdout(sink),
            redirect_stderr(sink),
        ):
            pin = freeze(args.root, args.out)
        print(pin)
    except Exception:
        print("lq1_generation_failed", file=sys.stderr)
        return 1
    finally:
        os.umask(previous)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
