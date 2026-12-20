"""FT57-B. Seal label-blind Silero intervals on the synthetic BA1/FJ1 bank.

Only the solo desk channel is processed. All offsets are half-open sample
indices. Counts describe intervals, with no inference about active speech,
wake, addressee, permission or physical actions. No audio is written.
"""

from collections import Counter
from pathlib import Path
import subprocess
import sys

import numpy as np

from causal_inputs import PRESETS, _input
import causal_voice as voice
import experiment as exp
from experiment import Invalid, require
import function_journey as fj
from hybrid_run import encode, sha
import journey_crops as crops
import journey_inputs as journey
import profile_stage as stage
import voice_design_pass as vd

FOLDER = "ft57-transfer"
INDEX = "index.json"
BODIES = ("scores.json", "columns.json", "counts.json")
COHORTS = dict(reference=80, variant=142, control=982)


def _source():
    require(
        voice.FRAME == 1280
        and list(PRESETS.items()) == [("short", (3, 6, 2)), ("pause", (6, 14, 4))],
        "ft57b_policy",
    )
    files = (
        "causal_transfer",
        "causal_voice",
        "causal_inputs",
        "journey_inputs",
        "journey_crops",
        "function_journey",
        "boundary_trace",
        "sherpa_inputs",
        "voice_design_pass",
        "hybrid_run",
        "profile_stage",
        "experiment",
    )
    return dict(
        git=exp.source()["git"],
        files={name: exp.digest(exp.LAB / (name + ".py")) for name in files},
        worker=exp.digest(exp.ROOT / "workers/nexa-ml/src/nexa_ml/trial_voice.py"),
        vad=voice._worker()._MODEL_SHA,
    )


def _ledger(cases):
    # journey.bank already binds the ordered FJ1 matrix and three manifests.
    # JSON objects sort keys, so explicitly preserve insertion order here.
    require(
        type(cases) is dict
        and len(cases) == 1204
        and all(k == c["id"] and c["split"] in fj.SPLITS for k, c in cases.items())
        and len({c["sha256"] for c in cases.values()}) == len(cases)
        and Counter(c["cohort"] for c in cases.values()) == COHORTS,
        "ft57b_population",
    )
    return sha(encode(list(cases.items())))


def _wave(root, case):
    # _tracks validates the WAV header, length and SHA on the opened snapshot.
    tracks = crops._tracks(root, case, "solo")
    require(tracks.keys() == {"escritorio"}, "ft57b_room")
    wave, offset = tracks["escritorio"]
    require(
        type(offset) is int and offset == 0 and wave.size == case["samples"],
        "ft57b_track",
    )
    voice._validate(wave)
    wave.flags.writeable = False
    return wave


def _validate(values, n):
    # A Python float from the CPU reader must round-trip to the worker's f32.
    require(
        type(values) is list
        and len(values) * voice.FRAME == n
        and all(
            type(x) is float and 0 <= x <= 1 and float(np.float32(x)) == x
            for x in values
        ),
        "ft57b_scores",
    )


def _read(reader, wave):
    before = sha(wave)
    values = list(reader.peaks(wave))
    require(sha(wave) == before, "ft57b_mutation")
    _validate(values, wave.size)
    return values


def _views(root, cases, scores):
    # Reader.peaks resets the recurrent state for each wave. Reopen each
    # original in reverse order for an independent check of the first pass.
    reader = None
    if scores is None:
        reader = voice.Reader(root / "assets" / "models")
        scores = []
    else:
        require(type(scores) is list and len(scores) == len(cases), "ft57b_schedule")
        for c, values in zip(cases.values(), scores, strict=True):
            _validate(values, c["samples"])
    pcm = {}
    columns = {name: [] for name in PRESETS}
    for i, case in enumerate(cases.values()):
        wave = _wave(root, case)
        if reader is not None:
            scores.append(_read(reader, wave))
        for name, (lead, quiet, keep) in PRESETS.items():
            spans = voice.intervals(scores[i], lead=lead, quiet_frames=quiet, keep=keep)
            columns[name].append([_input(pcm, wave, p, pad=False) for p in spans])
    if reader is not None:
        for case, prior in zip(reversed(cases.values()), reversed(scores), strict=True):
            repeat = _read(reader, _wave(root, case))
            require(encode(repeat) == encode(prior), "ft57b_nondeterministic")
    require(all(sha(v) == k for k, v in pcm.items()), "ft57b_mutation")
    return scores, pcm, columns


def _counts(cases, columns):
    def summarize(rows):
        present = sum(bool(parts) for parts in rows)
        total = sum(map(len, rows))
        closed = sum(p["closed"] for parts in rows for p in parts)
        return dict(
            waves=len(rows),
            present=present,
            absent=len(rows) - present,
            intervals=total,
            closed=closed,
            uncertain=total - closed,
        )

    def groups(column, field, names):
        paired = list(zip(cases.values(), column, strict=True))
        return {
            name: summarize([parts for c, parts in paired if c[field] == name])
            for name in names
        }

    return {
        name: dict(
            all=summarize(column),
            by_split=groups(column, "split", fj.SPLITS),
            by_cohort=groups(column, "cohort", COHORTS),
        )
        for name, column in columns.items()
    }


def _files(cases, scores, pcm, columns, source, ledger):
    files = {
        "scores.json": encode(dict(scores=scores)),
        "columns.json": encode(columns),
        "counts.json": encode(_counts(cases, columns)),
    }
    files[INDEX] = encode(
        dict(
            schema="nexa-synthetic-ft57b-v1",
            synthetic_only=True,
            production_authorized_by_report=False,
            physical_actions_measured=False,
            independent_validation=False,
            source=source,
            matrix=journey.MATRIX,
            ledger=ledger,
            waves=len(cases),
            scene="solo",
            room="escritorio",
            passes=["forward", "reverse"],
            frame=voice.FRAME,
            presets=PRESETS,
            pad_samples=0,
            unique=len(pcm),
            pcm_order=sha(encode(list(pcm))),
            files={name: sha(body) for name, body in files.items()},
        )
    )
    require(all(0 < len(b) <= stage.LIMIT for b in files.values()), "ft57b_size")
    return files


def _sealed(folder, pin):
    require(type(pin) is str and vd.PINS.fullmatch(pin), "ft57b_pin")
    stage.private(folder, folder=True)
    index = stage.record(stage.locked(folder / INDEX, pin), "ft57b_index")
    files = index.get("files")
    require(
        type(files) is dict
        and files.keys() == set(BODIES)
        and {p.name for p in folder.iterdir()} == {*BODIES, INDEX}
        and all(type(v) is str and vd.PINS.fullmatch(v) for v in files.values()),
        "ft57b_files",
    )
    bodies = {name: stage.locked(folder / name, files[name]) for name in BODIES}
    doc = stage.record(bodies["scores.json"], "ft57b_scores")
    require(doc.keys() == {"scores"} and type(doc["scores"]) is list, "ft57b_scores")
    return index, doc["scores"]


def load(root, verify):
    """Issue a private seal or rebuild every crop from verified WAVs and scores."""
    stage.private(root, folder=True)
    folder = root / FOLDER
    scores = None
    if verify is None:
        require(not folder.exists() and not folder.is_symlink(), "ft57b_exists")
    else:
        index, scores = _sealed(folder, verify)
    source = _source()
    cases = journey.bank(root)
    ledger = _ledger(cases)
    if verify is not None:
        require(
            index.get("source") == source and index.get("ledger") == ledger,
            "ft57b_identity",
        )
    scores, pcm, columns = _views(root, cases, scores)
    files = _files(cases, scores, pcm, columns, source, ledger)
    require(
        ledger == _ledger(cases) == _ledger(journey.bank(root)) and _source() == source,
        "ft57b_drift",
    )
    if verify is None:
        stage.store_new(root, folder, files)
        verify = sha(files[INDEX])
    # Recompute all bytes, including the slot order, late intervals and counts.
    vd._verify(folder, verify, files)
    return verify, cases, scores, pcm, columns


def main(argv=None):
    p = exp.Parser(description=__doc__, allow_abbrev=False)
    p.add_argument("root", type=Path)
    p.add_argument("--verify")
    a = p.parse_args(argv)
    try:
        print(load(a.root, a.verify)[0])
    except (
        Invalid,
        OSError,
        ValueError,
        TypeError,
        LookupError,
        AttributeError,
        ArithmeticError,
        ImportError,
        RuntimeError,
        subprocess.SubprocessError,
    ):
        print('{"error":"ft57b_invalid"}', file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
