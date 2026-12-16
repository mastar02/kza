"""Generar o comprobar el banco QC1 de pares sintéticos para Nexa."""

from __future__ import annotations

import inspect
import json
import os
import platform
import re
import stat
import sys
from pathlib import Path

import corpus
import experiment as exp
import name_controls
import pair_challenge_audio as audio
import pair_challenge_plan as plan
from experiment import Invalid, require

MANIFEST = "manifest.jsonl"
RECEIPT = "run.json"
LAB = Path(__file__).resolve().parent
SOURCES = (
    "pair_challenge.py",
    "pair_challenge_audio.py",
    "pair_challenge_plan.py",
    "corpus.py",
    "measure.py",
    "name_controls.py",
    "experiment.py",
    "wake_contrast.py",
)


def encoded(row):
    return (
        json.dumps(
            row,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
        + "\n"
    ).encode()


def sources():
    return {name: corpus.digest(LAB / name) for name in SOURCES}


def _outside(path):
    require(path.is_absolute() and exp.outside(path) == path, "noncanonical_path")


def _bank(root):
    _outside(root)
    require(
        re.fullmatch("qc1(?:-[a-z0-9][a-z0-9-]{0,48})?", root.name)
        and root.parent.is_dir()
        and not any(
            p.name in {"tune", "holdout", "guard", "blind"} or (p / MANIFEST).exists()
            for p in root.parents
        ),
        "not_qc1_directory",
    )


def _read(path, limit):
    st = path.lstat()
    require(
        stat.S_ISREG(st.st_mode) and st.st_nlink == 1 and 0 < st.st_size <= limit,
        "invalid_file",
    )
    with path.open("rb") as handle:
        raw = handle.read(limit + 1)
    require(len(raw) == st.st_size, "changed_file")
    return raw


def _voices(root):
    _outside(root)
    pins = name_controls.voice_hashes()
    paths = {key: root / key for key in pins}
    require(len(paths) == 6 and len(plan.VOICES) == 3, "unexpected_voices")
    for name, path in paths.items():
        require(
            not path.is_symlink()
            and path.is_file()
            and corpus.digest(path) == pins[name],
            "unknown_voice",
        )
    return paths, exp.stamps(paths)


def _runtime():
    import numpy as np
    import onnxruntime as ort
    import scipy
    from piper_tts import PiperVoice

    ort.disable_telemetry_events()
    return dict(
        python=platform.python_version(),
        machine=platform.machine(),
        numpy=np.__version__,
        scipy=scipy.__version__,
        onnxruntime=ort.__version__,
        piper_module_sha256=corpus.digest(Path(inspect.getfile(PiperVoice))),
    )


def _metadata(commit, runtime, manifest_hash):
    require(re.fullmatch("[0-9a-f]{40}", commit), "invalid_revision")
    require(
        set(runtime)
        == {"machine", "python", "numpy", "scipy", "onnxruntime", "piper_module_sha256"}
        and all(re.fullmatch(r"[A-Za-z0-9.+_-]{1,80}", x) for x in runtime.values())
        and re.fullmatch("[0-9a-f]{64}", runtime["piper_module_sha256"]),
        "invalid_runtime",
    )
    return dict(
        schema="nexa-qc1-v1",
        suite=plan.SUITE,
        synthetic_only=True,
        pairs=len(plan.SCRIPTS),
        cases=plan.CASES,
        git=commit,
        sources=sources(),
        recipe_sha256=audio.digest(encoded([plan.SCRIPTS, plan.VOICES, plan.PROFILES])),
        voices=name_controls.voice_hashes(),
        runtime=runtime,
        manifest_sha256=manifest_hash,
    )


def _length(zone):
    if zone is None:
        return 0
    require(
        type(zone) is list
        and len(zone) == 2
        and all(type(i) is int for i in zone)
        and 0 <= zone[0] < zone[1],
        "invalid_span",
    )
    return zone[1] - zone[0]


def _inventory(root):
    paths = {MANIFEST: root / MANIFEST, RECEIPT: root / RECEIPT}
    for trial in plan.grid():
        for i in range(2):
            name = trial.key(i) + ".wav"
            paths[name] = root / name
    require(
        len(paths) == plan.CASES + 2
        and set(paths) == {p.name for p in root.iterdir()}
        and all(not p.is_symlink() and p.is_file() for p in paths.values()),
        "unexpected_inventory",
    )
    return exp.stamps(paths)


def _validate(root, pin):
    _bank(root)
    require(re.fullmatch("[0-9a-f]{64}", pin), "invalid_pin")
    before = _inventory(root)
    raw = _read(root / RECEIPT, 32_768)
    require(audio.digest(raw) == pin, "run_mismatch")
    meta = json.loads(raw)
    manifest = _read(root / MANIFEST, 1_048_576)
    require(
        encoded(_metadata(meta["git"], meta["runtime"], audio.digest(manifest))) == raw,
        "manifest_or_source_mismatch",
    )
    lines = manifest.splitlines(keepends=True)
    require(len(lines) == plan.CASES, "incomplete_grid")
    cases = {}
    sizes = {}
    for i, trial in enumerate(plan.grid()):
        pair = lines[2 * i : 2 * i + 2]
        a, b = map(json.loads, pair)
        lengths = (_length(a["shared"]), _length(a["contrast"]), _length(b["contrast"]))
        for piece, size in zip(trial.pieces(), lengths, strict=True):
            require(sizes.setdefault(piece, size) == size, "changed_piece_length")
        spans = plan.layout(trial, lengths)
        waves = [
            _read(root / (trial.key(role) + ".wav"), 44 + 2 * spans.samples)
            for role in range(2)
        ]
        for line, row in zip(pair, audio.labels(trial, spans, waves), strict=True):
            require(encoded(row) == line, "unexpected_row")
            cases[row["id"]] = row
    require(len({r["sha256"] for r in cases.values()}) == plan.CASES, "duplicate_wave")
    require(before == _inventory(root), "bank_changed")
    return cases, meta


def validate(root: Path, run_sha256: str) -> tuple[dict, dict]:
    """Read a complete external QC1 bank against its independently saved run pin."""
    try:
        return _validate(root, run_sha256)
    except (
        KeyError,
        TypeError,
        ValueError,
        OSError,
        RecursionError,
        OverflowError,
    ) as exc:
        raise Invalid("invalid_bank") from exc


def _write(path, data):
    with path.open("xb") as handle:
        handle.write(data)


def _generate(voices, root, reference=None):
    _bank(root)
    require(
        not root.is_relative_to(voices) and not voices.is_relative_to(root),
        "overlapping_paths",
    )
    require(reference is not None or not root.exists(), "output_exists")
    assets, stamps = _voices(voices)
    commit = exp.source()["git"]
    code = sources()
    runtime = _runtime()
    if reference is not None:
        require(runtime == reference["runtime"], "changed_runtime")
    inventory = audio.synthesize(assets)
    require(_voices(voices)[1] == stamps, "voices_changed")
    if reference is None:
        root.mkdir(mode=0o700)
    lines = []
    hashes = set()
    for trial in plan.grid():
        spans, waves = audio.assemble(trial, inventory)
        rows = audio.labels(trial, spans, waves)
        for row, wav in zip(rows, waves, strict=True):
            hashes.add(row["sha256"])
            lines.append(encoded(row))
            if reference is None:
                _write(root / (row["id"] + ".wav"), wav)
    require(len(hashes) == len(lines) == plan.CASES, "incomplete_or_duplicate")
    require(code == sources() and commit == exp.source()["git"], "sources_changed")
    raw = b"".join(lines)
    manifest_hash = audio.digest(raw)
    if reference is not None:
        require(manifest_hash == reference["manifest_sha256"], "regeneration_mismatch")
        return
    _write(root / MANIFEST, raw)
    receipt = encoded(_metadata(commit, runtime, manifest_hash))
    _write(root / RECEIPT, receipt)
    return audio.digest(receipt)


def main(argv=None):
    p = exp.Parser(description=__doc__, allow_abbrev=False)
    p.add_argument("--bank", type=Path, required=True)
    p.add_argument(
        "--voices", type=Path, help="Directorio externo de voces Piper de ajuste"
    )
    p.add_argument("--verify", help="SHA-256 externo de run.json")
    a = p.parse_args(argv)
    if a.voices is None and a.verify is None:
        p.error("missing operation")
    old = os.umask(0o077)
    try:
        pin = a.verify if a.verify is not None else _generate(a.voices, a.bank)
        _, meta = validate(a.bank, pin)
        if a.verify is not None and a.voices is not None:
            _generate(a.voices, a.bank, meta)
            validate(a.bank, pin)
        result = dict(
            suite=plan.SUITE,
            cases=plan.CASES,
            manifest_sha256=meta["manifest_sha256"],
            run_sha256=pin,
        )
        print(encoded(result).decode(), end="")
        return 0
    except Exception as exc:
        # Never echo a user-supplied path, a transcript or a library exception.
        code = str(exc) if isinstance(exc, Invalid) else type(exc).__name__
        print(json.dumps({"error": code}), file=sys.stderr)
        return 2
    finally:
        os.umask(old)


if __name__ == "__main__":
    raise SystemExit(main())
