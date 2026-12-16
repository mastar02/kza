"""Generar o verificar pedidos directos sintéticos. No ejecuta captura ni acciones.

generate DESTINO --voices DIRECTORIO crea tune/ y holdout/ fuera de Git.
Conservar la huella run_sha256 impresa. verify DESTINO --sha256 HUELLA
valida todos los guiones, voces declaradas, manifiestos y ondas de las dos
particiones. No leer una huella de la misma carpeta como prueba de origen.
"""

import json
import os
from pathlib import Path
import re
import sys
import tempfile

import direct_wishes_bank as bank
import experiment as exp
import island_reads_inputs as files
import paired_brain
from ablate_transcript import fingerprint, write_rows
from bridge_proof_inputs import check_pins
from experiment import require
from paired_brain_io import lines
from rebind_reads import same

SCHEMA = "nexa-synthetic-direct-wishes-v1"
DESIGN = "3daf99c90f9839c00fb168329a06063a5f26a820"
SIZES = dict(tune=324, holdout=216)
SHA = re.compile("[a-f0-9]{64}")
SOURCES = (
    "DIRECT_WISHES.md",
    "direct_wishes.py",
    "direct_wishes_bank.py",
    "off_contrast_bank.py",
    "corpus.py",
    "name_controls.py",
    "wake_contrast.py",
    "ablate_transcript.py",
    "experiment.py",
    "measure.py",
    "recognize.py",
    "rebind_reads.py",
    "paired_brain.py",
    "paired_brain_io.py",
    "island_reads_inputs.py",
    "bridge_proof_inputs.py",
)


def source():
    current = exp.source()
    current["runners"] = {name: exp.digest(exp.LAB / name) for name in SOURCES}
    return current


def protocol():
    return dict(
        design=DESIGN,
        scripts_sha256=bank.plan(),
        profiles=bank.PROFILES,
        seed=bank.SEED,
        sizes=SIZES,
        assets=bank.voices.pins(),
        speakers={s: bank.corpus.VOICES[s] for s in bank.SPLITS},
        frame=bank.corpus.FRAME,
        rate=bank.corpus.HZ,
        split_by_voice=True,
        blind=False,
    )


def _read(root, split, pin, seen, pins):
    folder = root / split
    path = folder / "manifest.jsonl"
    require(not folder.is_symlink() and SHA.fullmatch(pin), "invalid_manifest")
    check_pins({path: pin})
    pins[path] = pin
    records = bank.validate(folder, split, lines(path), seen, pins)
    require(len(records) == SIZES[split], "wrong_grid")
    return records


def load(root, pin, pins):
    path = root / "run.json"
    require(not root.is_symlink() and SHA.fullmatch(pin), "invalid_bank_pin")
    check_pins({path: pin})
    pins[path] = pin
    data = files.read_object(path)
    src = source()
    require(
        data["schema"] == SCHEMA
        and data["state"] == "complete"
        and data["synthetic_only"] is True
        and data["production_authorized_by_report"] is False
        and data["physical_actions_measured"] is False
        and data["rollout_eligible"] is False
        and data["source"]["dirty"] is False
        and re.fullmatch("[a-f0-9]{40}", data["source"]["git"])
        and same(data["source"]["runners"], src["runners"])
        and same(data["protocol"], protocol())
        and data["protocol_sha256"] == fingerprint(protocol())
        and set(data["manifest_sha256"]) == set(bank.SPLITS)
        and set(data["versions"]) == {"numpy", "scipy", "piper-tts", "onnxruntime"},
        "invalid_bank",
    )
    seen = set()
    result = {
        s: _read(root, s, data["manifest_sha256"][s], seen, pins) for s in bank.SPLITS
    }
    check_pins(pins)
    require(same(src, source()), "changed_sources")
    return result


def _build(voices, work):
    src = source()
    spec = protocol()
    paths = {name: voices / name for name in spec["assets"]}
    bound = {file: spec["assets"][name] for name, file in paths.items()}
    check_pins(bound)
    stamps = exp.stamps(paths)
    versions = bank.metadata()
    manifests = {}
    seen = set()
    for s in bank.SPLITS:
        folder = work / s
        folder.mkdir(mode=0o700)
        path = folder / "manifest.jsonl"
        write_rows(path, bank.generate(folder, s, paths))
        manifests[s] = exp.digest(path)
        _read(work, s, manifests[s], seen, bound)
    check_pins(bound)
    require(stamps == exp.stamps(paths) and same(src, source()), "changed_generation")
    return dict(
        schema=SCHEMA,
        state="complete",
        synthetic_only=True,
        physical_actions_measured=False,
        production_authorized_by_report=False,
        rollout_eligible=False,
        source=src,
        protocol=spec,
        protocol_sha256=fingerprint(spec),
        versions=versions,
        manifest_sha256=manifests,
    )


def publish(paths, writer):
    locations = [exp.outside(p) for p in paths]
    require(
        not any(p.is_symlink() for p in paths)
        and all(
            not p.is_relative_to(q)
            for i, p in enumerate(locations)
            for j, q in enumerate(locations)
            if i != j
        ),
        "overlapping_paths",
    )
    dest = locations[0]
    dest.mkdir(mode=0o700)
    reservation = dest.lstat()
    try:
        with tempfile.TemporaryDirectory(
            dir=dest.parent, prefix=".direct-wishes-"
        ) as private:
            work = Path(private) / "bank"
            work.mkdir(mode=0o700)
            result = writer(work)
            paired_brain.publish(work, dest, reservation, result)
    finally:
        if os.path.samestat(reservation, dest.lstat()):
            dest.rmdir()
    return result


def run(args):
    if args.mode == "generate":
        report = publish(
            [args.root, args.voices], lambda work: _build(args.voices, work)
        )
        pin = exp.digest(args.root / "run.json")
        manifests = report["manifest_sha256"]
    else:
        pins = {}
        pin = args.sha256
        load(args.root, pin, pins)
        manifests = {s: pins[args.root / s / "manifest.jsonl"] for s in bank.SPLITS}
    return dict(state="complete", run_sha256=pin, manifest_sha256=manifests, rows=SIZES)


def execute(reader, args):
    mask = os.umask(0o077)
    try:
        status = reader(args)
    except Exception:
        print("No se pudo verificar el ensayo sintético.", file=sys.stderr)
        return 2
    finally:
        os.umask(mask)
    print(json.dumps(status, sort_keys=True))
    return 0


def main(argv=None):
    p = exp.Parser(description=__doc__, allow_abbrev=False)
    sub = p.add_subparsers(dest="mode", required=True)
    for mode in ("generate", "verify"):
        command = sub.add_parser(mode, allow_abbrev=False)
        command.add_argument("root", type=Path)
        if mode == "generate":
            command.add_argument("--voices", type=Path, required=True)
        else:
            command.add_argument("--sha256", required=True)
    return execute(run, p.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
