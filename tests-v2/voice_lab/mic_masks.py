"""MM1. Comparación de canales con máscaras Silero sobre tres bancos sintéticos."""

import json
import os
import signal
import sys
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path

import bridge_proof_inputs as frozen
import corpus
import experiment as exp
import mic_levels_signal as audio
import mic_masks_score as score
import mic_masks_signal as dsp
import phase_repeat_inputs as inventory
import wake_signal as wake
from experiment import require
from guard_pressure import CACHES
from mic_levels import NEAR
from nbest import fingerprint
from phase_repeat import publish

REGISTRATION = "779db07b8a955dcfea052e547114e93cd90c4f25"
PLAN = "76caf1d1b3493a867e637e1856f2381a8fa85a1e4c811c761697a6d8bd36f1e4"
WEIGHTS = "assets/models/vad/silero_vad.onnx"
HEADER = dict(
    schema="nexa-synthetic-mic-masks-v1",
    synthetic_only=True,
    wake_measured=False,
    asr_measured=False,
    actions_measured=False,
    production_authorized_by_report=False,
)


def protocol():
    import numpy as np

    plan = (
        (exp.LAB / "MIC_MASKS.md")
        .read_bytes()
        .partition("\n## Reproducción".encode())[0]
    )
    require(dsp.sha(plan) == PLAN, "wrong_registration")
    source = wake.source()
    for filename in (
        "mic_masks.py",
        "mic_masks_signal.py",
        "mic_masks_score.py",
        "MIC_MASKS.md",
        "mic_levels.py",
        "mic_levels_signal.py",
        "guard_pressure.py",
        "phase_repeat.py",
        "phase_repeat_inputs.py",
        "nbest.py",
    ):
        source["runners"]["tests-v2/voice_lab/" + filename] = exp.digest(
            exp.LAB / filename
        )
    for path in (
        "crates/nexa-audiod/src/hw/onnx/mod.rs",
        "crates/nexa-audiod/src/channel_comparison.rs",
        "crates/nexa-brain/src/pipeline/review/archive/channels.rs",
    ):
        source["runners"][path] = exp.digest(exp.ROOT / path)
    return dict(
        registration=REGISTRATION,
        plan_sha256=PLAN,
        source=source,
        numpy=np.__version__,
        python=sys.version.split()[0],
        onnxruntime=dsp.ORT,
        cpu_threads=1,
        vad_sha256=dsp.MODEL,
        caches=CACHES,
        near=NEAR,
        hz=corpus.HZ,
        frame=corpus.FRAME,
        frames=wake.FRAMES,
        chunk=dsp.CHUNK,
        context=dsp.CONTEXT,
        max_abs_error=dsp.TOLERANCE,
        levels=audio.LEVELS,
        prefix=audio.PREFIX,
        pole=audio.POLE,
        gain_db=0,
        suppressed_samples=dsp.SUPPRESS,
        quantization="round_even_clip_f32_x32768",
        pairs=score.PAIRS,
        background_lt=score.FLOOR,
        voice_ge=0.5,
        min_frames=score.MINIMUM,
        cut_tenths=score.CUT,
        algebra=score.control(),
    )


def cache_file(lab, split):
    return lab / f"rc24b-cache-{split}" / "inference.json"


def archive(path, info):
    """Pin exact Rust archive bytes before parsing any field or score."""
    require(path == exp.outside(path) and path.is_file(), "wrong_cache_path")
    data = path.read_bytes()
    require(dsp.sha(data) == CACHES[info["split"]], "wrong_cache_pin")
    archive = json.loads(data)["bank"]
    key = archive["key"]
    require(
        key["vad"] == dsp.MODEL
        and key["manifest"] == info["manifest_sha256"]
        and key["rate"] == corpus.HZ
        and key["frame"] == corpus.FRAME
        and len(archive["waves"]) == info["cases"],
        "wrong_cache_key",
    )
    return archive


def summarize(rows):
    checks = [row["cache_check"] for row in rows]
    return dict(
        near=len(rows),
        parity=dict(
            max_abs_error=max(c["max_abs_error"] for c in checks),
            **{
                k: sum(c[k] for c in checks)
                for k in ("frames", "bits_changed", "classes_changed")
            },
        ),
        end_outside=sum(r["mixing"]["end_outside"] for r in rows),
        exceeded={
            k: sum(r["mixing"]["levels"][k]["exceeded"] for r in rows)
            for k in audio.LEVELS
        },
        clipped_samples={
            k: sum(r["views"][k]["clipped"] for r in rows) for k in dsp.VIEWS
        },
        intervention_changed=sum(
            r["views"]["A"]["s16le_sha256"] != r["views"]["A160"]["s16le_sha256"]
            for r in rows
        ),
        **score.summarize(rows),
    )


def series(lab, work, split, session, saved):
    bank = lab / split
    cases, info = frozen.bank(bank)
    trace = archive(cache_file(lab, split), info)
    path = work / (split + ".jsonl")
    if saved is not None:
        require(
            not path.is_symlink() and exp.digest(path) == saved["rows_sha256"],
            "changed_rows",
        )
    rows = []
    with path.open("x" if saved is None else "r", encoding="utf8") as stream:
        for case, item in zip(cases.values(), trace["waves"], strict=True):
            require(
                case["id"] == item["signal"]["id"]
                and case["sha256"] == item["signal"]["wav"],
                "cache_order",
            )
            if case["profile"] != "near":
                continue
            old = None if saved is None else inventory.parse(stream.readline())
            row = dsp.observe(
                case, wake.reference(bank, case), item, session=session, saved=old
            )
            if old is None:
                stream.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
                if (len(rows) + 1) % 25 == 0:
                    print(split, len(rows) + 1, NEAR[split], flush=True)
            else:
                require(fingerprint(row) == fingerprint(old), "changed_observation")
            rows.append(row)
        require(
            len(rows) == NEAR[split] and (saved is None or not stream.read(1)),
            "wrong_row_count",
        )
    return dict(
        inputs=info,
        cache_key=trace["key"],
        rows_sha256=exp.digest(path),
        **summarize(rows),
    )


def execute(lab, work, saved=None):
    recipe = protocol()
    path = lab / WEIGHTS
    require(
        path == exp.outside(path) and exp.digest(path) == dsp.MODEL, "wrong_weights"
    )
    if saved is None:
        session = dsp.runtime(path.read_bytes())
    else:
        require(fingerprint(saved["protocol"]) == fingerprint(recipe), "wrong_protocol")
        session = None
    banks = {
        s: series(lab, work, s, session, None if saved is None else saved["banks"][s])
        for s in wake.BANKS
    }
    for split, report in banks.items():
        cache = cache_file(lab, split)
        rows = work / (split + ".jsonl")
        require(
            frozen.bank(lab / split)[1] == report["inputs"]
            and cache == exp.outside(cache)
            and exp.digest(cache) == CACHES[split]
            and not rows.is_symlink()
            and exp.digest(rows) == report["rows_sha256"],
            "changed_inputs",
        )
    require(
        path == exp.outside(path)
        and exp.digest(path) == dsp.MODEL
        and fingerprint(protocol()) == fingerprint(recipe),
        "changed_source",
    )
    if saved is not None:
        require(fingerprint(saved["banks"]) == fingerprint(banks), "changed_summary")
    return dict(protocol=recipe, banks=banks)


def run(args):
    require(not args.lab.is_symlink() and not args.output.is_symlink(), "symlink")
    lab, target = exp.outside(args.lab), exp.outside(args.output)
    roots = [
        lab / "assets",
        lab / "blind",
        *(lab / s for s in wake.BANKS),
        *(cache_file(lab, s).parent for s in wake.BANKS),
    ]
    require(
        lab.is_dir()
        and target.parent.is_dir()
        and all(
            not target.is_relative_to(p) and not p.is_relative_to(target) for p in roots
        ),
        "overlap",
    )
    if args.verify is not None:
        index = target / "run.json"
        saved = inventory.checked(index, args.verify)
        require(
            saved["state"] == "complete"
            and all(
                saved[k] == v and type(saved[k]) is type(v) for k, v in HEADER.items()
            ),
            "wrong_report",
        )
        execute(lab, target, saved)
        require(exp.digest(index) == args.verify, "changed_report")
        return dict(state="verified", sha256=args.verify, **HEADER)
    target.mkdir(mode=0o700)
    reservation = target.lstat()
    start = dict(started_utc=datetime.now(UTC).isoformat(), **HEADER)
    wall, cpu = time.monotonic(), time.process_time()
    with tempfile.TemporaryDirectory(dir=target.parent, prefix=".mic-masks-") as temp:
        work = Path(temp) / "series"
        work.mkdir(mode=0o700)
        try:
            result = execute(lab, work)
            publish(
                work,
                target,
                reservation,
                start
                | result
                | dict(
                    state="complete",
                    wall_s=time.monotonic() - wall,
                    cpu_s=time.process_time() - cpu,
                    completed_utc=datetime.now(UTC).isoformat(),
                ),
            )
        except (Exception, KeyboardInterrupt):
            failure = Path(temp) / "failure"
            failure.mkdir(mode=0o700)
            publish(failure, target, reservation, start | dict(state="error"))
            raise
    return dict(state="complete", sha256=exp.digest(target / "run.json"), **HEADER)


def main(argv=None):
    parser = exp.Parser(description=__doc__, allow_abbrev=False)
    parser.add_argument("output", type=Path)
    parser.add_argument("--lab", required=True, type=Path)
    parser.add_argument("--verify", metavar="RUN_SHA256")
    args = parser.parse_args(argv)
    original, mask = os.environ.copy(), os.umask(0o077)
    try:
        env = exp.environment()
        os.environ.clear()
        os.environ.update(
            env,
            OMP_NUM_THREADS="1",
            OPENBLAS_NUM_THREADS="1",
            MKL_NUM_THREADS="1",
            VECLIB_MAXIMUM_THREADS="1",
        )
        print(json.dumps(run(args), sort_keys=True))
        return 0
    except exp.Invalid as error:
        print("Ensayo MM1 inválido.", str(error), file=sys.stderr)
    except (Exception, KeyboardInterrupt):
        print("No se pudo validar el ensayo MM1.", file=sys.stderr)
    finally:
        os.environ.clear()
        os.environ.update(original)
        os.umask(mask)
    return 2


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, exp.terminate)
    sys.exit(main())
