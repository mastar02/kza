"""Decode only the attributable 80 ms extensions in a pinned synthetic rise report."""

import os
import sys
import time
from collections import Counter
from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace

import direct_wishes_evidence as evidence
import experiment as exp
import measure
import pair_failure as output
import recognize
import rise_reads_inputs as inputs
from ablate_transcript import fingerprint, write_rows
from bridge_proof_inputs import check_pins
from experiment import require
from rebind_reads import same
from rise_reads_inputs import ARMS, SPLITS

SCHEMA = "nexa-synthetic-rise-reads-v1"
PAD = 320 * 16
DECISIONS = {arm: arm + ".decisions.jsonl" for arm in ARMS}
OPTIONS = dict(
    engine="turbo",
    device="cuda",
    precision="float16",
    cpu_threads=2,
    beam=5,
    hints=False,
    vad=False,
    prompt=None,
    vocabulary=None,
    reread=320,
    pad=0,
)


def _runtime(assets):
    from nexa_ml import whisper_slot

    require(
        Path(whisper_slot.__file__).resolve()
        == exp.ROOT / "workers/nexa-ml/src/nexa_ml/whisper_slot.py",
        "different_worker",
    )
    packages = {k: version(k) for k in ("numpy", "faster-whisper", "ctranslate2")}
    start = time.perf_counter()
    decoder = recognize.load_whisper(SimpleNamespace(assets=assets, **OPTIONS))
    return decoder, dict(
        load_ms=round((time.perf_counter() - start) * 1000, 2), packages=packages
    )


def _crop(data, geometry):
    import numpy as np

    start, end = geometry["start"], geometry["end"]
    require(
        0 <= start < end <= len(data) // 2 and end - start == geometry["samples"],
        "crop_bounds",
    )
    pcm = np.frombuffer(data[2 * start : 2 * end], dtype="<i2").astype(
        np.float32
    ) / np.float32(32768)
    require(recognize.pcm_digest(pcm) == geometry["pcm_f32le_sha256"], "wrong_crop")
    return pcm


def _read(decoder, pcm, item, case, clip, corpus):
    import numpy as np

    native = recognize.pcm_digest(pcm)
    padded = np.pad(pcm, (PAD, 0))
    extra = recognize.pcm_digest(padded)
    start = time.perf_counter()
    cpu = time.process_time()
    first = decoder(pcm)
    cpu_ms = round((time.process_time() - cpu) * 1000, 2)
    latency = round((time.perf_counter() - start) * 1000, 2)
    start = time.perf_counter()
    second = decoder(padded)
    elapsed = round((time.perf_counter() - start) * 1000, 2)
    require(
        recognize.pcm_digest(pcm) == native and recognize.pcm_digest(padded) == extra,
        "decoder_changed_input",
    )
    key, i = item["id"], item["ordinal"]
    row = dict(
        schema=case["schema"],
        id=key,
        clip=i,
        sha256=item["sha256"],
        samples=len(pcm),
        latency_ms=latency,
        cpu_ms=cpu_ms,
        reads=[first, second],
        reread_ms=elapsed,
        reread_padding_ms=320,
        **{k: v for k, v in clip.items() if k not in ("start", "end")},
    )
    evidence._read(row, key, i, case, clip)
    ref = None
    if len(item["labels"]) == 1:
        ref = measure.words(corpus[item["labels"][0]["source"]]["text"])
    summary = dict(
        decision_sha256=fingerprint(row),
        pcm_f32le_sha256=native,
        padded_pcm_f32le_sha256=extra,
        command_tail=clip["command_tail"],
        readings=[
            dict(
                sha256=fingerprint(h),
                words=len(measure.words(h["text"])),
                reference_words=len(ref) if ref else None,
                errors=measure.edits(ref, measure.words(h["text"])) if ref else None,
            )
            for h in row["reads"]
        ],
    )
    return row, summary


def recipe(args):
    return dict(
        design=inputs.DESIGN,
        geometry_sha256=args.sha256,
        changes_sha256=args.changes_sha256,
        captures=inputs.native.REVISIONS,
        splits=list(SPLITS),
        model_files=inputs.MODEL,
        options=OPTIONS,
        device_index=0,
        language="es",
        alternation=list(ARMS),
        tail=dict(pairs_ms=250, other="native"),
        padded_samples=PAD,
        shared_model=True,
        synthetic_only=True,
    )


def _evaluate(args, work):
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "0", "only_gpu_zero")
    src = inputs.source()
    pins = {}
    selected, skipped, blocked, corpus = inputs.select(args, pins)
    protocol = recipe(args)
    scripts = {a: [] for a in ARMS}
    results = []
    runtime = None
    if selected:
        assets = inputs.weights(args.assets)
        decoder, runtime = _runtime(args.assets)
        for n, (item, case, clips) in enumerate(selected):
            root = getattr(args, item["split"])
            key = item["id"]
            check_pins({root / (key + ".wav"): item["sha256"]})
            data = inputs.geometry._pcm(root, key, case)
            pcm = {a: _crop(data, item["arms"][a]) for a in ARMS}
            require(
                pcm["variant"][inputs.geometry.score.FRAME :].tobytes()
                == pcm["base"].tobytes(),
                "different_shared_samples",
            )
            order = ARMS if n % 2 == 0 else ARMS[::-1]
            readings = {}
            for a in order:
                decision, summary = _read(decoder, pcm[a], item, case, clips[a], corpus)
                scripts[a].append(decision)
                readings[a] = summary
            results.append(item | dict(order=list(order), readings=readings))
        require(assets == inputs.weights(args.assets), "changed_model")
    for arm, path in DECISIONS.items():
        write_rows(work / path, scripts[arm])
    write_rows(work / "cases.jsonl", results)
    write_rows(work / "skipped.jsonl", skipped)
    artifacts = {
        name: exp.digest(work / name)
        for name in (*DECISIONS.values(), "cases.jsonl", "skipped.jsonl")
    }
    check_pins(pins)
    require(same(src, inputs.source()), "changed_source")
    return dict(
        schema=SCHEMA,
        scope="synthetic_only",
        state="complete",
        source=src,
        protocol=protocol,
        protocol_sha256=fingerprint(protocol),
        runtime=runtime,
        artifacts=artifacts,
        cases_sha256=artifacts["cases.jsonl"],
        changes=len(results) + len(skipped),
        eligible=len(results),
        excluded=len(skipped),
        by_split={
            k: dict(
                eligible=sum(r["split"] == k for r in results),
                excluded=sum(r["split"] == k for r in skipped),
            )
            for k in SPLITS
        },
        exclusions=dict(Counter(k for row in skipped for k in row["reasons"])),
        waves_with_blockers=blocked,
        geometry_veto=bool(blocked or skipped),
        asr_measured=bool(results),
        isolated_clips=True,
        effects_measured=False,
        redeliveries_measured=False,
        physical_actions_measured=False,
        service_latency_measured=False,
        production_authorized_by_report=False,
        rollout_eligible=False,
    )


def run(args):
    roots = [
        args.output,
        args.compare,
        args.base,
        args.variant,
        *(getattr(args, k) for k in SPLITS),
        args.assets / "models" / exp.WHISPER["turbo"],
    ]
    require(
        not args.assets.is_symlink()
        and not exp.outside(args.output).is_relative_to(exp.outside(args.assets)),
        "assets_path",
    )
    result = output.publish(roots, lambda work: _evaluate(args, work))
    report = inputs.native.files.read_object(args.output / "run.json")
    return result | {
        k: report[k]
        for k in (
            "eligible",
            "excluded",
            "waves_with_blockers",
            "geometry_veto",
            "artifacts",
        )
    }


def main(argv=None):
    p = exp.Parser(description=__doc__, allow_abbrev=False)
    for name in ("compare", "base", "variant", "assets", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--sha256", required=True)
    p.add_argument("--changes-sha256", required=True)
    for split in SPLITS:
        p.add_argument("--" + split, type=Path, required=True)
    return output.execute_cli(run, p.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
