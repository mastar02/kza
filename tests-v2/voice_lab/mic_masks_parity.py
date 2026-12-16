"""Validar las cuatro vistas sintéticas derivadas de MM1 con Silero y Brain nativos."""

import hashlib
import json
import os
import signal
import struct
import sys
import tempfile
import time
from pathlib import Path

import experiment as exp
import mic_masks as mm1
import mic_masks_parity_native as native
import mic_masks_signal as dsp
import phase_repeat_inputs as inventory
import wake_signal as wake
from experiment import require
from nbest import fingerprint
from phase_repeat import publish

PLAN = "9d6d75c4409d4680be6fe8be1e506e07cc49b10dde509ad69626c8d3cf95f195"
INDEX = "35d13cade6c4785c20cee43190e52a296db5acb259c295fef83903a510b3925d"
ROWS = {
    "tune": "9620e22655128582c3e0ee125ea446e60b2d0f15c6848a2f28586f3acc34cce2",
    "guard": "b5918b350edd9b8e579c3c72a38079ff87a43e614a7c47bab5cdd6d153432dda",
    "holdout": "87870e1a7e8dfd9c5a30d8a2aacdf1c97a1e89d2fe4732df16b884d75203f77b",
}
VIEWS = ("A", "B", "C", "A160")
RANKS = {"first": 1, "second": -1, "tie": 0, "absent": -2}
HEADER = dict(
    schema="nexa-synthetic-mic-masks-parity-v1",
    synthetic_only=True,
    actions_measured=False,
    production_authorized_by_report=False,
)


def witness(rows):
    """Expected hashes only from the pinned MM1 output. No model calls."""
    hashes = {
        k: hashlib.sha256()
        for k in ("pcm", "probabilities", "classes", "ratios", "ranks")
    }
    near_vad = near_cut = available = 0

    def pack(key, *ints):
        hashes[key].update(
            struct.pack(
                "<" + "i" * len(ints),
                *(i if i is not None else -(1 << 31) for i in ints),
            )
        )

    for row in rows:
        for key in VIEWS:
            view = row["views"][key]
            hashes["pcm"].update(view["s16le_sha256"].encode("ascii"))
            hashes["pcm"].update(struct.pack("<I", view["clipped"]))
            bits = view["vad_bits"]
            hashes["probabilities"].update(struct.pack("<87I", *bits))
            hashes["classes"].update(row["masks"][key].encode("ascii"))
            near_vad += sum(
                min(abs(x - wake.f32(0.2)), abs(x - 0.5)) <= wake.f32(1e-5)
                for x in dsp.unpack(bits)
            )
        hashes["classes"].update(row["masks"]["window"].encode("ascii"))
        for pair in ("A/B", "A/C", "B/C", "A160/B"):
            for source in ("first", "second", "window"):
                record = row["pairs"][pair][source]
                pack(
                    "ratios",
                    record["voice"],
                    record["background"],
                    *record["ratios_tenths"],
                )
                delta = record["delta_tenths"]
                pack("ranks", delta, RANKS[record["rank"]])
                available += delta is not None
                near_cut += delta is not None and 29 <= abs(delta) <= 31
    return dict(
        rows=len(rows),
        near_vad=near_vad,
        near_cut=near_cut,
        available=available,
        **{k: v.hexdigest() for k, v in hashes.items()},
    )


def inputs(lab, folder, ort):
    plan = (
        (exp.LAB / "MIC_MASKS_PARITY.md")
        .read_bytes()
        .partition("\n## Reproducción".encode())[0]
    )
    require(dsp.sha(plan) == PLAN, "wrong_registration")
    saved = inventory.checked(folder / "run.json", INDEX)
    local = mm1.protocol()
    old = saved["protocol"]
    current = local["source"]
    # The parent commit now also includes the new test and its driver. Preserve
    # the exact MM1 signal generation, Rust adapter, and projection sources.
    contract = (
        "Cargo.lock",
        "crates/nexa-audiod/src/hw/onnx/mod.rs",
        "crates/nexa-audiod/src/channel_comparison.rs",
        "crates/nexa-brain/src/pipeline/review/archive/channels.rs",
        "tests-v2/voice_lab/mic_masks_signal.py",
        "tests-v2/voice_lab/mic_levels_signal.py",
        "tests-v2/voice_lab/wake_signal.py",
        "tests-v2/voice_lab/bridge_proof_inputs.py",
    )
    model = lab / mm1.WEIGHTS
    require(
        saved["state"] == "complete"
        and saved["synthetic_only"] is True
        and all(current["runners"][k] == old["source"]["runners"][k] for k in contract)
        and old["numpy"] == local["numpy"]
        and model == exp.outside(model)
        and exp.digest(model) == old["vad_sha256"] == dsp.MODEL,
        "mm1_source",
    )
    for path in (
        # These sources were not separately pinned by MM1. Include their
        # actual hashes in both MM1-P pre/postflight checks and --verify.
        "Cargo.toml",
        "crates/nexa-audiod/Cargo.toml",
        "crates/nexa-audiod/src/dsp.rs",
        "crates/nexa-audiod/src/traits.rs",
        "crates/nexa-proto/Cargo.toml",
        "crates/nexa-proto/build.rs",
        "crates/nexa-proto/src/lib.rs",
        "crates/nexa-proto/proto/nexa/v1/audio.proto",
        "crates/nexa-proto/proto/nexa/v1/control.proto",
        "crates/nexa-proto/proto/nexa/v1/common.proto",
        "crates/nexa-proto/proto/nexa/v1/memory.proto",
        native.TEST,
        "tests-v2/voice_lab/mic_masks_parity.py",
        "tests-v2/voice_lab/mic_masks_parity_native.py",
        "tests-v2/voice_lab/MIC_MASKS_PARITY.md",
    ):
        current["runners"][path] = exp.digest(exp.ROOT / path)
    ort_pin = exp.digest(ort)
    datasets = {}
    for split, pin in ROWS.items():
        path = folder / (split + ".jsonl")
        bank = saved["banks"][split]
        cases, info = mm1.frozen.bank(lab / split)
        require(
            info == bank["inputs"]
            and path == exp.outside(path)
            and pin == bank["rows_sha256"] == exp.digest(path)
            and ort_pin == bank["cache_key"]["ort"],
            "mm1_bank",
        )
        rows = [
            inventory.parse(line)
            for line in path.read_text(encoding="utf8").splitlines()
        ]
        selected = [c for c in cases.values() if c["profile"] == "near"]
        require(len(rows) == len(selected) == mm1.NEAR[split], "wrong_near_count")
        for row, case in zip(rows, selected, strict=True):
            require(
                row["sha256"] == case["sha256"]
                and row["id"] == case["id"]
                and row["mixing"]["onset"] == case["onset"]
                and row["mixing"]["end"] == case["end"],
                "wrong_case",
            )
        datasets[split] = (selected, rows)
    metadata = dict(
        plan_sha256=PLAN,
        mm1_sha256=INDEX,
        series=ROWS,
        source=current,
        model_sha256=dsp.MODEL,
        ort_sha256=ort_pin,
        numpy=local["numpy"],
    )
    return metadata, datasets


def generate(lab, datasets, pipe):
    for split, (cases, rows) in datasets.items():
        for i, (case, row) in enumerate(zip(cases, rows, strict=True), 1):
            waves, mixing = dsp.signals(case, wake.reference(lab / split, case))
            require(
                fingerprint(mixing) == fingerprint(row["mixing"]), "changed_mixture"
            )
            for name in VIEWS:
                samples = waves[name]
                _, _, meta = dsp.capture(samples)
                require(
                    all(v == row["views"][name][k] for k, v in meta.items()),
                    "changed_capture",
                )
                if pipe is not None:
                    data = samples.astype("<f4", copy=False).tobytes()
                    require(pipe.write(data) == len(data), "short_write")
            if pipe is not None and (i % 25 == 0 or i == len(rows)):
                print(split, i, len(rows), flush=True)


def execute(lab, folder, ort, temp=None, saved=None):
    metadata, datasets = inputs(lab, folder, ort)
    expected = {split: witness(rows) for split, (_, rows) in datasets.items()}
    if saved is None:
        binary = native.build()
        pin = exp.digest(binary)
        result = temp / "witness.json"
        with native.stream(binary, folder, lab / mm1.WEIGHTS, ort, result) as pipe:
            generate(lab, datasets, pipe)
        require(exp.digest(binary) == pin, "changed_test")
        measured = inventory.parse(result.read_text(encoding="utf8"))
    else:
        require(
            fingerprint(saved["metadata"]) == fingerprint(metadata), "changed_metadata"
        )
        generate(lab, datasets, None)
        measured, pin = saved["banks"], saved["binary_sha256"]
    for split, bank in expected.items():
        for key, value in bank.items():
            require(measured[split][key] == value, "mismatch_" + split + "_" + key)
    require(
        fingerprint(measured) == fingerprint(expected)
        and fingerprint(inputs(lab, folder, ort)[0]) == fingerprint(metadata),
        "parity_changed",
    )
    return dict(metadata=metadata, banks=measured, binary_sha256=pin)


def run(args):
    require(
        not any(p.is_symlink() for p in (args.output, args.lab, args.mm1)), "symlink"
    )
    target, lab, folder, ort = map(
        exp.outside, (args.output, args.lab, args.mm1, args.ort)
    )
    roots = [folder, lab / "assets", lab / "blind", *(lab / s for s in ROWS)]
    require(
        target.parent.is_dir()
        and all(
            not p.is_relative_to(target) and not target.is_relative_to(p) for p in roots
        ),
        "overlap",
    )
    index = target / "run.json"
    if args.verify is not None:
        saved = inventory.checked(index, args.verify)
        require(
            saved["state"] == "complete"
            and all(
                saved[k] == v and type(saved[k]) is type(v) for k, v in HEADER.items()
            ),
            "wrong_report",
        )
        execute(lab, folder, ort, saved=saved)
        require(exp.digest(index) == args.verify, "changed_report")
        return dict(state="verified", sha256=args.verify, **HEADER)
    target.mkdir(mode=0o700)
    reserve = target.lstat()
    started = time.monotonic()
    with tempfile.TemporaryDirectory(dir=target.parent, prefix=".mm1-p-") as root:
        temp = Path(root)
        work = temp / "publish"
        work.mkdir(mode=0o700)
        try:
            report = execute(lab, folder, ort, temp=temp)
        except (Exception, KeyboardInterrupt):
            publish(work, target, reserve, dict(state="error", **HEADER))
            raise
        publish(
            work,
            target,
            reserve,
            dict(
                state="complete", wall_s=time.monotonic() - started, **HEADER, **report
            ),
        )
    return dict(state="complete", sha256=exp.digest(index), **HEADER)


def main(argv=None):
    parser = exp.Parser(description=__doc__, allow_abbrev=False)
    parser.add_argument("output", type=Path)
    for flag in ("lab", "mm1", "ort"):
        parser.add_argument("--" + flag, required=True, type=Path)
    parser.add_argument("--verify", metavar="RUN_SHA256")
    args = parser.parse_args(argv)
    mask = os.umask(0o077)
    try:
        print(json.dumps(run(args), sort_keys=True))
        return 0
    except exp.Invalid as error:
        print("Paridad MM1 inválida.", str(error), file=sys.stderr)
    except (Exception, KeyboardInterrupt):
        print("Falló el control nativo de MM1.", file=sys.stderr)
    finally:
        os.umask(mask)
    return 2


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, exp.terminate)
    sys.exit(main())
