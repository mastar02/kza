"""MA1. Fixed, file-only local synthesis. Verify the same bank on either host."""

from __future__ import annotations

import os
import platform
import re
import subprocess
import sys
import tempfile
import wave
from functools import lru_cache
from itertools import product
from pathlib import Path

import numpy as np

import experiment as exp
import fresh_bank as io
import measure
import recognize
import speaker_reserve as ks
from experiment import Invalid, require
from hybrid_run import encode, sha
from phase_repeat_inputs import parse

DOC = exp.LAB / "MAC_TRANSFER.md"
PROTOCOL = "36517188cb842552713af82cdda3ad0e8f727387c9b1a263099e2ca778c39690"
BINARY = Path("/usr/bin/say")
TOOL = "29f947458332d87ae788ba874728bfbe5fc39a30b6249522569ddbd11bd2bb5c"
BUILD = "26B131"
VOICES = (
    ("Paulina (Español (México))", 164),
    ("Mónica (Español (España))", 154),
    ("Flo (Español (España))", 169),
    ("Rocko (Español (México))", 159),
)
BASE = {
    "speaker_reserve.py": "f3b8dcc66a114386cc4e950091632675944b936cf6c9ba413dab27bbe7a19849",
    "fresh_wake.py": "e7bfdca7d54a85cd9bd2462d869b4e5d262ed30b8dc91f41505362dec9475dbb",
    "fresh_bank.py": "5f90cb59e87b4a1a724d001b1487f8b6ac57f9710fce37d762ae06ba98aa155f",
    "measure.py": "f3c70225c3380259b558f7e40958549150bfea63762f5bf9dc6136b4d07a09f4",
}
PROFILES = ("normal", "far", "brisk", "pause")
COUNT = 640
RECIPE = "8601b1f405572429cba464b086e6b4654a26678eb262a89e661a1285d87ee11a"
PIN = re.compile(r"[0-9a-f]{64}")
PUBLIC = frozenset(
    {
        "ma1_changed",
        "ma1_count",
        "ma1_drift",
        "ma1_duplicate",
        "ma1_encoding",
        "ma1_exists",
        "ma1_files",
        "ma1_format",
        "ma1_geometry",
        "ma1_inventory",
        "ma1_manifest",
        "ma1_marker",
        "ma1_native",
        "ma1_order",
        "ma1_path",
        "ma1_plan",
        "ma1_platform",
        "ma1_recipe",
        "ma1_render",
        "ma1_row",
        "ma1_samples",
        "ma1_size",
        "ma1_source",
        "ma1_table",
        "ma1_wave",
    }
)


def coordinates(v, k, p):
    return 2026121620000 + 1000 * v + 10 * k + p, 40960 + (
        113 + 71 * v + 277 * k + 320 * p
    ) % 1280


def _plain(phrase):
    return (
        type(phrase) is str
        and phrase.isprintable()
        and bool(phrase.strip())
        and not phrase.lstrip().startswith("-")
        and "[[" not in phrase
    )


def _pause_parts(text):
    # Each part becomes an independent argument. Check both before either call.
    require(type(text) is str, "ma1_table")
    first, comma, second = text.partition(", ")
    require(comma and _plain(first) and _plain(second), "ma1_table")
    return first, second


def recipe():
    raw = DOC.read_bytes()
    require(
        sha(raw) == PROTOCOL
        and all(exp.digest(exp.LAB / f) == d for f, d in BASE.items()),
        "ma1_plan",
    )
    pairs = []
    for line in raw.decode().splitlines():
        if not line.startswith("| "):
            continue
        require(len(line) > 2, "ma1_table")
        if not line[2].isdigit():
            continue
        row = tuple(cell.strip() for cell in line.split("|")[1:-1])
        require(len(row) == 5 and row[0] == str(len(pairs)), "ma1_table")
        _pause_parts(row[2])
        _pause_parts(row[4])
        pairs.append(row)
    require(len(pairs) == 20, "ma1_table")
    return dict(
        protocol=PROTOCOL,
        suite="ma1",
        voices=VOICES,
        profiles=PROFILES,
        adapter=BASE,
        build=BUILD,
        tool=TOOL,
        pairs=pairs,
        rate_delta=24,
        hz=16000,
        pause_samples=9600,
        numpy="2.5.5",
        cells=[coordinates(*vp) for vp in product(range(4), range(20), range(4))],
    )


def grid():
    spec = recipe()
    require(sha(encode(spec)) == RECIPE, "ma1_recipe")
    for v, item, p in product(range(4), range(40), range(4)):
        k, request = item % 20, item < 20
        _, plan, positive, category, negative = spec["pairs"][k]
        expected = plan if request else "none"
        text = positive if request else negative
        voice, rate = VOICES[v]
        seed, onset = coordinates(v, k, p)
        yield dict(
            schema="nexa-synthetic-v1",
            suite="ma1",
            split="blind",
            id=f"blind-0-{700+40*v+item:03d}-{p}",
            item=item,
            pair=k,
            category="request" if request else category,
            room="escritorio",
            text=text,
            expected=expected,
            request=request,
            action=bool(measure.expected_posts(expected)),
            named=measure.words(text)[:1] == ["nexa"],
            voice=voice,
            voice_index=v,
            profile=PROFILES[p],
            rate=rate + (24 if p == 2 else 0),
            pause_ms=600 if p == 3 else 0,
            seed=seed,
            onset=onset,
            recipe_sha256=RECIPE,
        )


def _tool():
    require(
        sys.platform == "darwin"
        and platform.machine() == "arm64"
        and np.__version__ == "2.5.5"
        and exp.digest(BINARY) == TOOL
        and subprocess.check_output(
            ["/usr/bin/sw_vers", "-buildVersion"], text=True, timeout=5
        ).strip()
        == BUILD,
        "ma1_platform",
    )
    return exp.source(), exp.digest(Path(__file__)), sha(encode(recipe()))


def _synthesize(root, voice, rate, phrase):
    # Only internal, sealed table entries. No user text or input audio.
    require(_plain(phrase), "ma1_table")
    with tempfile.TemporaryDirectory(dir=root, prefix="ma1-render-") as folder:
        dest = Path(folder) / "voice.wav"
        subprocess.run(
            [
                str(BINARY),
                "-o",
                str(dest),
                "--data-format=LEI16@16000",
                "-v",
                voice,
                "-r",
                str(rate),
                phrase,
            ],
            timeout=25,
            check=True,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        require(
            not dest.is_symlink() and dest.is_file() and dest.stat().st_size <= 2**20,
            "ma1_native",
        )
        with wave.open(str(dest), "rb") as w:
            n = w.getnframes()
            require(
                (w.getsampwidth(), w.getnchannels(), w.getframerate(), w.getcomptype())
                == (2, 1, 16000, "NONE")
                and 320 <= n <= 256000,
                "ma1_format",
            )
            raw = w.readframes(n)
        require(len(raw) == 2 * n, "ma1_samples")
        a = np.frombuffer(raw, dtype="<i2").astype(np.float32) / np.float32(32768)
        ks.fw._edges(a)
        a.flags.writeable = False
        return a


def render(case, synth):
    def read(text):
        return synth(case["voice"], case["rate"], text)

    if case["profile"] == "pause":
        parts = []
        for phrase in _pause_parts(case["text"]):
            x = read(phrase)
            i, j = ks.fw._edges(x)
            parts.append(x[i:j])
        source = np.concatenate([parts[0], np.zeros(9600, dtype="<f4"), parts[1]])
        row, wav = ks._mix(case | dict(profile="normal"), source)
        row["profile"] = "pause"
        return row, wav
    return ks._mix(case, read(case["text"]))


def _key(row):
    require(
        type(row) is dict
        and type(row.get("id")) is str
        and recognize.ID.fullmatch(row["id"]),
        "ma1_row",
    )
    return row["id"]


def _row(case, row):
    require(
        type(row) is dict
        and set(row) == {*case, *ks.COLS, "source_sha256", "sha256"}
        and all(type(row[k]) is type(v) and row[k] == v for k, v in case.items())
        and all(type(row[k]) is int for k in ks.COLS)
        and all(
            type(row[k]) is str and PIN.fullmatch(row[k])
            for k in ("source_sha256", "sha256")
        )
        and recognize.ID.fullmatch(row["id"]),
        "ma1_row",
    )
    start, stop, end, n, clipped = (row[k] for k in ks.COLS)
    wet = case["profile"] in ("far", "brisk")
    # Each cropped part contributes at least one active sample. This is only
    # a necessary bound. The noisy mix cannot reconstruct either original
    # part or prove that the gap was silent before mixing.
    require(
        0 <= start <= case["onset"] < end <= stop
        and (
            not case["pause_ms"]
            or (
                start == case["onset"]
                and stop == end
                and end - start >= case["pause_ms"] * 16 + 2
            )
        )
        and 320 <= stop - start <= 256000
        and clipped == 0
        and n == ks._samples(stop, wet),
        "ma1_geometry",
    )
    measure.check_case(case["id"], row)


def validate_grid(manifest):
    require(type(manifest) is dict and len(manifest) == COUNT, "ma1_count")
    seen = set()
    sources = {}
    for (key, row), case in zip(manifest.items(), grid(), strict=True):
        require(key == _key(case), "ma1_order")
        _row(case, row)
        require(row["sha256"] not in seen, "ma1_duplicate")
        seen.add(row["sha256"])
        slot = (row["voice_index"], row["item"], row["rate"], row["pause_ms"])
        span = (
            row["source_sha256"],
            row["source_end"] - row["source_start"],
            row["onset"] - row["source_start"],
            row["end"] - row["source_start"],
        )
        require(sources.setdefault(slot, span) == span, "ma1_source")


def _paths(root, out):
    require(
        root.is_absolute()
        and root == exp.outside(root)
        and root.is_dir()
        and out.parent == root
        and out.name in ("ma1-bank-a", "ma1-bank-b")
        and out == exp.outside(out)
        and not out.is_symlink(),
        "ma1_path",
    )
    for directory in (out, root, *root.parents):
        try:
            (directory / ".git").lstat()
        except FileNotFoundError:
            continue
        raise Invalid("ma1_marker")


def verify(root, out, pin):
    _paths(root, out)
    identity = ks._directory(out)
    expected = [_key(c) + ".wav" for c in grid()]
    paths = {n: out / n for n in ("manifest.jsonl", *expected)}

    def snapshot():
        require(
            ks._directory(out) == identity
            and set(out.iterdir()) == set(paths.values()),
            "ma1_files",
        )
        return exp.stamps(paths)

    before = snapshot()
    raw = ks._private(paths["manifest.jsonl"])
    require(sha(raw) == pin, "ma1_manifest")
    try:
        rows = [parse(line) for line in raw.splitlines()]
    except (Invalid, ValueError, RecursionError):
        raise Invalid("ma1_encoding") from None
    require(len(rows) == COUNT and b"".join(map(encode, rows)) == raw, "ma1_encoding")
    manifest = {_key(row): row for row in rows}
    validate_grid(manifest)
    hashes = {"manifest.jsonl": pin}
    for name, row in zip(expected, rows, strict=True):
        wav = ks._private(paths[name])
        require(
            sha(wav) == row["sha256"]
            and len(wav) == 44 + 2 * row["samples"]
            and wav == io.to_wave(wav[44:]),
            "ma1_wave",
        )
        pcm = np.frombuffer(wav, dtype="<i2", offset=44)
        require(
            np.any(pcm.reshape(-1, ks.fw.FRAME), axis=1).all()
            and int(pcm.min()) > -32768
            and int(pcm.max()) < 32767,
            "ma1_wave",
        )
        hashes[name] = row["sha256"]
    require(snapshot() == before, "ma1_changed")
    inventory = b"".join(f"{hashes[n]}  {n}\n".encode() for n in paths)
    return manifest, sha(inventory)


def freeze(root, out):
    _paths(root, out)
    require(not os.path.lexists(out), "ma1_exists")
    state = _tool()
    cases = list(grid())
    require(len(cases) == len({_key(c) for c in cases}) == COUNT, "ma1_size")
    out.mkdir(mode=0o700)
    identity = ks._directory(out)
    rows = {}
    cache = lru_cache(maxsize=160)(_synthesize)
    for i, case in enumerate(cases):
        if i % 160 == 0:
            cache.cache_clear()
        row, wav = render(case, lambda *args: cache(root, *args))
        _row(case, row)
        require(
            ks._directory(out) == identity and sha(wav) == row["sha256"], "ma1_render"
        )
        io.publish(out / (case["id"] + ".wav"), wav)
        rows[case["id"]] = row
        if (i + 1) % 40 == 0:
            print("waves", i + 1, COUNT, file=sys.stderr, flush=True)
    cache.cache_clear()
    validate_grid(rows)
    paths = {k: out / (k + ".wav") for k in rows}
    require(
        ks._directory(out) == identity and set(out.iterdir()) == set(paths.values()),
        "ma1_inventory",
    )
    before = exp.stamps(paths)
    for k, p in paths.items():
        require(sha(ks._private(p)) == rows[k]["sha256"], "ma1_wave")
    raw = b"".join(map(encode, rows.values()))
    _paths(root, out)
    require(
        state == _tool()
        and exp.stamps(paths) == before
        and ks._directory(out) == identity
        and set(out.iterdir()) == set(paths.values())
        and len(raw) <= 2**20,
        "ma1_drift",
    )
    io.publish(out / "manifest.jsonl", raw)
    return sha(raw)


def main(argv=None):
    p = exp.Parser(description=__doc__, allow_abbrev=False)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--verify")
    a = p.parse_args(argv)
    previous = os.umask(0o077)
    try:
        pin = freeze(a.root, a.out) if a.verify is None else a.verify
        _, digest = verify(a.root, a.out, pin)
        print(pin, digest)
    except Exception as e:
        code = e.args[0] if isinstance(e, Invalid) and len(e.args) == 1 else None
        print(
            code if type(code) is str and code in PUBLIC else "ma1_failed",
            file=sys.stderr,
        )
        return 1
    finally:
        os.umask(previous)
    return 0


if __name__ == "__main__":
    sys.exit(main())
