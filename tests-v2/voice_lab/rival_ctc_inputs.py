"""Frozen synthetic inputs. Open one split at a time, after the tune seal."""

import hashlib
import platform
from argparse import Namespace
from pathlib import Path

import contrast_names
import experiment as exp
import initial_ctc as ctc
import measure
import phase_repeat_inputs as inventory
import rate_views
import recognize
import rival_ctc_paths as paths
import rival_ctc_text as text
import signal_views
from experiment import require
from nbest import fingerprint

REGISTRATION = "3967e17508c62bb78742d78117ef296f03b16f69"
PLAN = "3ba0a2e8a4d6f3bd1a031be926c0901e82845320f77a40d27dd371bf6a930ad8"
ORDER = ("tune", "guard", "holdout", "controls")
THREADS = 2


def protocol(args: Namespace) -> tuple[dict, dict, dict]:
    """Validate only code, model, version and pin declarations at startup."""
    src = inventory.source()
    for name in (
        "word_gap_score.py",
        "word_gap_signal.py",
        "third_vote_report.py",
        "third_vote_inputs.py",
        "ablate_transcript.py",
        "rebind_reads.py",
        "rival_ctc.py",
        "rival_ctc_inputs.py",
        "rival_ctc_paths.py",
        "rival_ctc_text.py",
        "rival_ctc_score.py",
        "RIVAL_CTC.md",
    ):
        src["runners"]["tests-v2/voice_lab/" + name] = exp.digest(exp.LAB / name)
    plan = (
        (exp.LAB / "RIVAL_CTC.md")
        .read_bytes()
        .partition("\n## Ejecución reproducible".encode())[0]
    )
    require(
        hashlib.sha256(plan).hexdigest() == PLAN
        and tuple(inventory.COUNTS) == ORDER
        and all(getattr(args, s)[2] == inventory.PINS[s] for s in ORDER),
        "wrong_registration",
    )
    assets = exp.outside(args.assets)
    files = {k: assets / "char" / k for k in ctc.PINS["char"]}
    for path in files.values():
        require(exp.outside(path) == path and path.is_file(), "bad_path")
    stamps = exp.stamps(files)
    require(
        {k: exp.digest(p) for k, p in files.items()} == ctc.PINS["char"]
        and fingerprint(
            inventory.checked(files["vocab.json"], ctc.PINS["char"]["vocab.json"])
        )
        == fingerprint(paths.VOCAB)
        and stamps == exp.stamps(files),
        "wrong_char_model",
    )
    settings = vars(contrast_names.decoder_options(assets, "plain"))
    settings.pop("assets")
    runtime = dict(
        python=platform.python_version(),
        arch=platform.machine(),
        provider="CPUExecutionProvider",
        threads=THREADS,
        numpy=rate_views.version("numpy"),
        onnxruntime=rate_views.version("onnxruntime"),
    )
    recipe = dict(
        source=src,
        registration=REGISTRATION,
        plan_sha256=PLAN,
        archive_options=settings,
        pins=inventory.PINS,
        order=list(ORDER),
        char=ctc.PINS["char"],
        cpu=runtime,
        views=text.VIEWS,
        first_only=True,
        floor=text.FLOOR,
        odds=text.ODDS,
        max_chars=text.MAX_CHARS,
        selection="none",
        primary="turbo",
        synthetic=True,
    )
    return recipe, files, stamps


def reference(args: Namespace, split: str, recipe: dict) -> tuple:
    """Check the original capture, first text and Parakeet shadow as a unit."""
    params = getattr(args, split)
    entries, expected, info, cases = inventory.reference(
        split, params, recipe["source"], recipe["archive_options"]
    )
    native = {}
    if cases is not None:
        source = measure.rows_by_clip(Path(params[1]).with_name("reads.jsonl"))
        require(len(source) == len(expected), "shadow_count")
        for item in expected:
            key = item["id"], item["clip"]
            row = source[key]
            require(
                fingerprint(row) == item["original_row_sha256"]
                and type(row["kind"]) is int
                and row["kind"] in (1, 5)
                and type(row["solo"]) is type(row["leading_speech_cut"]) is bool
                and row["leading_speech_cut"] == item["reference"]["leading_speech_cut"]
                and isinstance(row["shadow"], str),
                "wrong_shadow",
            )
            native[key] = {k: row[k] for k in ("kind", "solo", "shadow")}

    def first():
        for (item, pcm), original in zip(entries(), expected, strict=True):
            require(fingerprint(item) == fingerprint(original), "changed_entry")
            if item["clip"]:
                continue
            key = item["id"]
            s16 = signal_views.pcm_units(pcm).astype("<i2").tobytes()
            require(
                len(pcm) == item["samples"]
                and ctc.steps(len(pcm)) > 0
                and recognize.pcm_digest(pcm) == item["pcm_f32le_sha256"],
                "wrong_signal",
            )
            yield (
                dict(
                    input=item,
                    pcm16le_sha256=hashlib.sha256(s16).hexdigest(),
                    expected=cases[key]["expected"] if cases is not None else None,
                    native=native[key, 0] if cases is not None else None,
                ),
                pcm,
            )

    return first, dict(info, first_rows=sum(r["clip"] == 0 for r in expected)), cases
