"""Contrastar una pausa fonética y el mismo prefijo sobre 977 recortes sintéticos."""

import itertools
import json
import os
import resource
import signal
import sys
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path

import contrast_names as plain
import experiment as exp
import phase_repeat as phase
import phase_repeat_inputs as inventory
import rate_views
import recognize
import signal_views
import word_gap_inputs as inputs
import word_gap_score as score
import word_gap_signal as audio
from experiment import require
from nbest import fingerprint

SCHEMA = "nexa-synthetic-word-gap-v1"
CYCLE = tuple(itertools.permutations(audio.VIEWS))
RECIPE = dict(
    hz=audio.HZ,
    inserted_samples=audio.INSERT,
    max_samples=audio.MAX_SAMPLES,
    name_rule=vars(audio.RULE),
    min_vowel_peak=audio.MIN_PEAK,
    cycle=CYCLE,
    cycle_index="treated_within_split",
    warmup_zeros=phase.WARMUP,
    abstention="inherit_neutral",
    splits=list(inventory.COUNTS),
    references=inventory.PINS,
)


def order(boundary, ordinal):
    if boundary["reason"] == "insert":
        return list(CYCLE[ordinal % len(CYCLE)])
    return ["neutral"]


def location(boundary, pcm):
    if boundary["reason"] != "insert":
        require(
            "at" not in boundary
            and boundary["reason"]
            in {
                "too_short",
                "name_posterior",
                "initial_alignment",
                "no_second_vowel",
                "blank_count",
                "uncertain_vowels",
                "weak_marks",
                "no_valley",
            },
            "invalid_abstention",
        )
        return None
    first, second = boundary["marks"]
    kept = boundary["anchored"] - boundary["coda"]
    require(
        kept >= audio.RULE.cutoff
        and kept > audio.RULE.margin * (boundary["rival"] + boundary["coda"])
        and 1 <= boundary["blanks"] == second - first - 1 <= 10
        and len(boundary["peaks"]) == 2
        and audio.MIN_PEAK <= min(boundary["peaks"])
        and max(boundary["peaks"]) <= 1,
        "invalid_alignment",
    )
    valley = audio.valley(signal_views.pcm_units(pcm), first, second)
    require(
        valley["reason"] == "insert"
        and fingerprint({k: boundary[k] for k in valley}) == fingerprint(valley),
        "invalid_location",
    )
    return valley["at"]


def evaluate(split, index, ordinal, item, pcm, locate, decode, protocol):
    started, cpu = time.perf_counter(), time.process_time()
    raw = item["pcm_f32le_sha256"]
    require(
        0 < len(pcm) == item["samples"] <= audio.MAX_SAMPLES
        and audio.digest(pcm) == raw,
        "changed_input",
    )
    boundary, locator_ms, locator_cpu = audio.timed(locate, pcm)
    point = location(boundary, pcm)
    sequence = order(boundary, ordinal)
    views = {k: audio.infer(pcm, k, point, raw, decode) for k in sequence}
    if point is None:
        for k in ("prefix", "gap"):
            views[k] = audio.inherited(views["neutral"])
    require(audio.digest(pcm) == raw, "changed_source")
    row = dict(
        schema=SCHEMA,
        split=split,
        index=index,
        order=sequence,
        protocol_sha256=protocol,
        input={k: v for k, v in item.items() if k != "neutral"},
        archive=item["neutral"],
        boundary=boundary,
        placement_ms=locator_ms,
        placement_cpu_ms=locator_cpu,
        views=views,
        serial_ms=round((time.perf_counter() - started) * 1000, 3),
        serial_cpu_ms=round((time.process_time() - cpu) * 1000, 3),
    )
    row["contrasts"] = score.contrasts(row)
    return row


def verify(row, split, index, ordinal, ref, pcm, pin):
    base = row["input"]
    raw = base["pcm_f32le_sha256"]
    require(
        row["schema"] == SCHEMA
        and row["split"] == split
        and type(row["index"]) is int
        and row["index"] == index
        and row["protocol_sha256"] == pin
        and "neutral" not in base
        and fingerprint(base | {"neutral": row["archive"]}) == fingerprint(ref)
        and len(pcm) == base["samples"]
        and audio.digest(pcm) == raw,
        "wrong_reference",
    )
    point = location(row["boundary"], pcm)
    sequence = order(row["boundary"], ordinal)
    views = row["views"]
    require(
        row["order"] == sequence
        and set(views) == set(audio.VIEWS)
        and [k for k, v in views.items() if v["inherited"] is False] == sequence,
        "wrong_order",
    )
    for k, v in views.items():
        if k not in sequence:
            require(
                fingerprint(v) == fingerprint(audio.inherited(views["neutral"])),
                "not_inherited",
            )
            continue
        rate_views.check_read(v)
        expected = audio.proof(pcm, audio.prepare(pcm, k, point), k, point, raw)
        require(
            fingerprint({f: v[f] for f in expected}) == fingerprint(expected)
            and all(
                type(v[t]) in (float, int) and v[t] >= 0
                for t in ("prepare_ms", "decode_ms")
            )
            and v["latency_ms"] == round(v["prepare_ms"] + v["decode_ms"], 3),
            "wrong_view",
        )
    require(
        fingerprint(row["contrasts"]) == fingerprint(score.contrasts(row))
        and all(
            type(row[k]) in (float, int) and row[k] >= 0
            for k in ("placement_ms", "placement_cpu_ms", "serial_ms", "serial_cpu_ms")
        ),
        "wrong_contrast",
    )


def measure_split(path, split, reference, locate, decode, pin):
    entries, expected, _, cases = reference
    hashes, gpu = [], []
    ordinal = 0
    with path.open("x", encoding="utf8") as out:
        for i, ((item, pcm), ref) in enumerate(zip(entries(), expected, strict=True)):
            require(fingerprint(item) == fingerprint(ref), "input_changed")
            row = evaluate(split, i, ordinal, item, pcm, locate, decode, pin)
            ordinal += row["boundary"]["reason"] == "insert"
            hashes.append(fingerprint(row))
            row["row_sha256"] = hashes[-1]
            out.write(json.dumps(row, allow_nan=False, ensure_ascii=False) + "\n")
            if i % 10 == 0 and (sample := recognize.gpu_mib()) is not None:
                gpu.append(sample)
            if (i + 1) % 50 == 0:
                print(split, i + 1, len(expected), flush=True)
    digest = exp.digest(path)
    rows = []
    treated = 0
    with path.open(encoding="utf8") as f:
        for i, (line, (item, pcm), ref, sha) in enumerate(
            zip(f, entries(), expected, hashes, strict=True)
        ):
            row = inventory.parse(line)
            require(
                row.pop("row_sha256") == sha == fingerprint(row)
                and fingerprint(item) == fingerprint(ref),
                "row_changed",
            )
            verify(row, split, i, treated, ref, pcm, pin)
            treated += row["boundary"]["reason"] == "insert"
            rows.append(row)
    require(
        ordinal == treated
        and len(rows) == inventory.COUNTS[split]
        and not path.is_symlink()
        and exp.digest(path) == digest,
        "incomplete_split",
    )
    print(split, len(rows), len(expected), flush=True)
    return dict(
        views_sha256=digest,
        decodes=len(rows) + 2 * treated,
        gpu_sample_max_mib=max(gpu, default=None),
        **score.summarize(rows, cases),
    )


def execute(args, work, run):
    references, opts, ipa, metadata, stamps = inputs.catalog(args, run)
    old = fingerprint(metadata)
    run["stage"] = "load_ipa"
    info = {}
    locate, ipa_load, _ = audio.timed(audio.Engine, ipa, info)
    run["stage"] = "load_turbo"
    decode, turbo_load, _ = audio.timed(plain.decoder, opts)
    run["stage"] = "warmup"
    _, warmup_ms, _ = audio.timed(phase.warmup, decode)
    protocol = dict(metadata, recipe=RECIPE, ipa=info)
    pin = fingerprint(protocol)
    splits = {}
    for split, reference in references.items():
        run["stage"] = split
        splits[split] = measure_split(
            work / (split + ".jsonl"), split, reference, locate, decode, pin
        )
    _, _, _, verified, final_stamps = inputs.catalog(args, run)
    run["stage"] = "verification"
    require(
        stamps == final_stamps
        and old == fingerprint(verified)
        and pin == fingerprint(protocol)
        and {p.name for p in work.iterdir()} == {s + ".jsonl" for s in splits},
        "changed_during_run",
    )
    for s, v in splits.items():
        p = work / (s + ".jsonl")
        require(
            not p.is_symlink() and exp.digest(p) == v["views_sha256"], "changed_split"
        )
    return dict(
        protocol=protocol,
        protocol_sha256=pin,
        ipa_load_ms=ipa_load,
        turbo_load_ms=turbo_load,
        warmup_ms=warmup_ms,
        splits=splits,
        eligibility=score.eligibility(splits),
        peak_rss_mib=round(
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            / (1024**2 if sys.platform == "darwin" else 1024),
            2,
        ),
    )


def produce(args, output, stage):
    reservation = output.lstat()
    run = dict(
        schema=SCHEMA,
        scope="synthetic_recognition_only",
        production_authorized_by_report=False,
        actions_measured=False,
        stage="environment",
        started_utc=datetime.now(UTC).isoformat(),
    )
    try:
        work = stage / "results"
        work.mkdir(mode=0o700)
        require(os.environ.get("CUDA_VISIBLE_DEVICES") == "0", "gpu_0_required")
        env = exp.environment()
        os.environ.clear()
        os.environ.update(env, CUDA_VISIBLE_DEVICES="0")
        result = execute(args, work, run)
        run["stage"] = "publication"
        phase.publish(
            work,
            output,
            reservation,
            run
            | result
            | dict(
                state="complete",
                stage="done",
                finished_utc=datetime.now(UTC).isoformat(),
            ),
        )
        return 0
    except (Exception, KeyboardInterrupt):
        failure = stage / "failure"
        failure.mkdir(mode=0o700)
        phase.publish(failure, output, reservation, run | dict(state="error"))
        return 2


def arguments(description):
    parser = exp.Parser(description=description, allow_abbrev=False)
    parser.add_argument("--assets", required=True, type=Path)
    parser.add_argument("--repeat", required=True, type=Path)
    for key in inventory.COUNTS:
        parser.add_argument(
            "--" + key, required=True, nargs=3, metavar=("BANK", "RUN_JSON", "SHA256")
        )
    return parser


def main(argv=None):
    parser = arguments(__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args(argv)
    original, mask = os.environ.copy(), os.umask(0o077)
    try:
        out = inputs.prepare(args)
        with tempfile.TemporaryDirectory(dir=out.parent, prefix=".word-gap-") as tmp:
            code = produce(args, out, Path(tmp))
        print("error" if code else "complete")
        return code
    except (exp.Invalid, ValueError, TypeError, OSError):
        print(
            "Se requieren los bancos y lecturas fijados y un destino nuevo fuera de Git.",
            file=sys.stderr,
        )
        return 2
    finally:
        os.environ.clear()
        os.environ.update(original)
        os.umask(mask)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, exp.terminate)
    sys.exit(main())
