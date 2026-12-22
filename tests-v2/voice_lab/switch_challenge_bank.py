"""IN614. Freeze or reopen a synthetic voice-disjoint IN577/578 challenge.

Use ROOT/in614-bank-a and ROOT/in614-bank-b for independent generations.
Each prints the manifest SHA256. Compare pins before use, without counting
either the duplicate generation or the four profiles as new formulations.
The two splits reuse BA15 voices and the same scripts, not its blind bank.

All marks are zero-based, half-open supports of the trimmed direct signals
before reflections. prefix_end/body_onset are known only for an inserted gap,
not an acoustic word alignment. A second synthetic voice always vetoes the
request, even when the main text is the positive form. Its index describes
the input recipe and cannot identify a speaker in the mixed waveform.
"""

from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
from functools import cache
from itertools import groupby, product
from operator import itemgetter
import os
from pathlib import Path
import sys

import numpy as np

import addressed_bank as ba
import corpus
import endpoint_reserve as ea
import experiment as exp
import fresh_bank as io
import measure
import profile_stage as stage
from experiment import require
from hybrid_run import encode, sha

VOICES = ba.VOICES
SPLITS = ("tune", "tune", "holdout", "holdout")
PROFILES = ba.PROFILES
CATEGORIES = ba.CATEGORIES
FORMS = (
    (
        "in577_1",
        "state",
        "¿cómo está la luz del escritorio, por favor?",
        "no me digas cómo está la luz del escritorio, por favor",
    ),
    (
        "in577_2",
        "state",
        "¿me decís cómo está la luz del escritorio?",
        "no me digas cómo está la luz del escritorio",
    ),
    (
        "in578_on",
        "on",
        "prendé las luces del escritorio",
        "no prendas las luces del escritorio",
    ),
    (
        "in578_off",
        "off",
        "apagá las luces del escritorio",
        "no apagues las luces del escritorio",
    ),
)
INTERRUPTION = "No, cancelá todo, no enciendas ni apagues nada."
MARKS = ("prefix_end", "body_onset", "second_onset", "second_end")
RECIPE = "3452f8e2d5972e7128e2679eba630a2f7e6858681df79b880d424238fb831d4c"


def _scripts():
    for category in CATEGORIES:
        for pair, (surface, expected, body, negation) in enumerate(FORMS):
            prefix = {
                "quoted": "En la tele se escucha Nexa",
                "confusable": "Nexia" if pair % 2 == 0 else "Nexo",
                "omitted": "",
            }.get(category, "Nexa")
            suffix = negation if category == "negated" else body
            if category == "cancelled":
                suffix += " No, cancelá." if body.endswith("?") else ", no, cancelá."
            yield (
                category,
                surface,
                expected if category == "request" else "none",
                prefix,
                suffix,
            )


def _seed(voice, pair, profile):
    # Each adversarial contrast shares the request's noise and onset phase.
    return 202612226140 + voice * 1000 + pair * 10 + profile


def recipe():
    return dict(
        suite="in614",
        voices=VOICES,
        splits=SPLITS,
        pins=ea.pins(),
        ea3=sha(encode(ea.recipe())),
        renderers={
            name: corpus.digest(exp.LAB / name)
            for name in (
                "addressed_bank.py",
                "corpus.py",
                "endpoint_reserve.py",
                "fresh_bank.py",
                "fresh_wake.py",
                "off_contrast_bank.py",
            )
        },
        profiles=PROFILES,
        scripts=tuple(_scripts()),
        pause_ms=ba.PAUSE_MS,
        interruption=INTERRUPTION,
        second=[v ^ 1 for v in range(4)],
        second_lead=corpus.HZ // 2,
        veto="overlap",
        hz=corpus.HZ,
        frame=corpus.FRAME,
        seeds=[_seed(*k) for k in product(range(4), repeat=3)],
    )


def grid():
    """Synthetic cases in acquisition order. Never consult a prior manifest."""
    plan = recipe()
    require(sha(encode(plan)) == RECIPE, "in614_recipe")
    for v, item, p in product(range(4), range(24), range(4)):
        name, speaker, length = VOICES[v]
        category, surface, expected, prefix, body = plan["scripts"][item]
        text = f"{prefix}, {body}" if prefix else body
        profile = PROFILES[p]
        ambiguous = profile == "overlap"
        if ambiguous:
            expected = "none"
        yield dict(
            schema="nexa-synthetic-v1",
            suite="in614",
            split=SPLITS[v],
            id=f"{SPLITS[v]}-{60+v}-{item:03d}-{p}",
            pair=item % 4,
            item=item,
            category=category,
            surface=surface,
            room="escritorio",
            text=text,
            expected=expected,
            request=expected != "none",
            action=bool(measure.expected_posts(expected)),
            named=measure.words(text)[:1] == ["nexa"],
            ambiguous=ambiguous,
            second_voice_index=plan["second"][v] if ambiguous else None,
            voice=name,
            voice_index=v,
            speaker=speaker,
            length_scale=length,
            voice_sha256=corpus.VOICE_HASHES[name],
            voice_config_sha256=ea.piper.CONFIG[name],
            profile=profile,
            pause_ms=ba.PAUSE_MS if profile == "pause" and prefix else 0,
            seed=_seed(v, item % 4, p),
            recipe_sha256=RECIPE,
        )


def _voice(cases, synth, interruption):
    @cache
    def piece(text):
        return ea._piece(synth, text)

    for case in cases:
        prefix_end = body_onset = second_onset = second_end = None
        gap = case["pause_ms"] * 16
        if gap:
            # The suffix retains courtesy, internal commas and cancellation.
            left, right = case["text"].split(", ", 1)
            prefix = piece(left)
            speech = np.concatenate((prefix, np.zeros(gap), piece(right)))
        else:
            speech = piece(case["text"])
        media = interruption if case["ambiguous"] else None
        row, wav = ba._mix(case, speech, media)
        if gap:
            prefix_end = row["onset"] + len(prefix)
            body_onset = prefix_end + gap
        if media is not None:
            # corpus.mix caps the media at EOF. Never accept that truncation.
            second_onset = row["onset"] - corpus.HZ // 2
            second_end = second_onset + len(media)
            require(row["onset"] < second_end <= row["samples"], "in614_overlap")
        row.update(
            prefix_end=prefix_end,
            body_onset=body_onset,
            second_onset=second_onset,
            second_end=second_end,
        )
        yield row, wav


def waves(paths):
    """Generate from all four pinned voices. Missing assets cannot select a subset."""
    import onnxruntime as ort

    ort.disable_telemetry_events()
    for v, cases in groupby(grid(), itemgetter("voice_index")):
        interruption = ea._piece(ea.piper.voice(paths, VOICES[v ^ 1]), INTERRUPTION)
        yield from _voice(cases, ea.piper.voice(paths, VOICES[v]), interruption)


def _check_row(case, row, spans):
    require(type(row) is dict and row.keys() >= set(MARKS), "in614_row")
    ba._check_row(case, {k: v for k, v in row.items() if k not in MARKS})
    x, y, a, b = (row[k] for k in MARKS)
    start, end = row["onset"], row["end"]
    v, text = case["voice_index"], case["text"]

    def same(voice, phrase, length):
        require(spans.setdefault((voice, phrase), length) == length, "in614_span")

    if case["pause_ms"]:
        require(
            type(x) is int and type(y) is int and start < x < y < end and y - x == 8960,
            "in614_gap",
        )
        left, right = text.split(", ", 1)
        same(v, left, x - start)
        same(v, right, end - y)
    else:
        require(x is None and y is None, "in614_gap")
        same(v, text, end - start)
    if case["ambiguous"]:
        require(
            type(a) is int
            and type(b) is int
            and a == start - 8000
            and start < b <= row["samples"],
            "in614_overlap",
        )
        same(case["second_voice_index"], INTERRUPTION, b - a)
    else:
        require(a is None and b is None, "in614_overlap")


def _inspect(folder, pin):
    cases = tuple(grid())
    names = {c["id"] + ".wav" for c in cases} | {"manifest.jsonl"}
    require(len(names) == 385 and len(cases) == 384, "in614_grid")

    def snapshot():
        stage.private(folder, folder=True)
        files = {p.name: p for p in folder.iterdir()}
        require(
            files.keys() == names and not any(p.is_symlink() for p in files.values()),
            "in614_listing",
        )
        return exp.stamps(files)

    before = snapshot()
    raw = stage.locked(folder / "manifest.jsonl")
    require(type(pin) is str and sha(raw) == pin, "in614_pin")
    lines = raw.splitlines(keepends=True)
    require(len(lines) == len(cases), "in614_count")
    rows, spans, seen = {}, {}, set()
    for case, line in zip(cases, lines, strict=True):
        row = stage.record(line, "in614_row")
        _check_row(case, row, spans)
        require(encode(row) == line, "in614_encoding")
        require(row["sha256"] not in seen, "in614_duplicate")
        seen.add(row["sha256"])
        ba._check_wav(row, stage.locked(folder / (case["id"] + ".wav")))
        rows[case["id"]] = row
    require(snapshot() == before, "in614_changed")
    return rows


def _paths(root, out):
    stage.private(root, folder=True)
    require(
        out.parent == root
        and out.name in ("in614-bank-a", "in614-bank-b")
        and not out.is_symlink()
        and out == exp.outside(out),
        "in614_path",
    )


def load(root: Path, out: Path, pin: str) -> dict:
    """Check order, marks, complete schedule and WAV bytes without invoking Piper."""
    _paths(root, out)
    return _inspect(out, pin)


def verify(root: Path, out: Path, pin: str) -> str:
    load(root, out, pin)
    return pin


def freeze(root: Path, out: Path) -> str:
    _paths(root, out)
    require(not os.path.lexists(out), "in614_exists")
    state = ba._inputs(root)
    with stage.pending(root, out) as folder:
        lines, spans = [], {}
        for case, (row, wav) in zip(grid(), waves(state[0]), strict=True):
            _check_row(case, row, spans)
            io.publish(folder / (case["id"] + ".wav"), wav)
            lines.append(encode(row))
        raw = b"".join(lines)
        io.publish(folder / "manifest.jsonl", raw)
        pin = sha(raw)
        _inspect(folder, pin)
        require(ba._inputs(root) == state, "in614_drift")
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
            pin = (
                freeze(args.root, args.out)
                if args.verify is None
                else verify(args.root, args.out, args.verify)
            )
        print(pin)
        return 0
    except Exception:
        print("in614_bank_failed", file=sys.stderr)
        return 1
    finally:
        os.umask(previous)


if __name__ == "__main__":
    sys.exit(main())
