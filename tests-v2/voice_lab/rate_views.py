"""Dos velocidades fijas de reconocimiento sobre el mismo recorte sintético."""

from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import re
import resource
import signal
import sys
import time
from collections import Counter
from datetime import UTC, datetime
from functools import lru_cache
from importlib.metadata import version
from pathlib import Path

import contrast_names as plain
import ctc_crops
import experiment as exp
import measure
import name_controls as controls
import nbest
import recognize
from experiment import Invalid, require

SCHEMA = "nexa-synthetic-rate-views-v1"
RATES = {"slow": 47, "fast": 53}
UP = 50
LOBES = 48
BETA = 10.0
VIEWS = ("neutral", *RATES)
VOTES = (*VIEWS, "two_of_three")
H90_GIT = "a332f34e6bc10e2c68614b93e45db02371a44e59"
H90 = {"threshold": 0.4, "probe_min": 0.90, "custom_wake": False, "primary_only": False}
# experiment.fingerprint of the classifier plus both common frontend weights.
H90_MODELS = {
    "wake": "7207d94eac265eb6974df07e9d26e7d2cead4d918b5df36e25b785e3afbae454",
    "probe": "02da3e9934037161b9c4b8404f1acacf1e4ea1913f625314ed468e3f8e0c3cbf",
}
NEGATIONS = {"no", "ni", "nunca", "jamas", "nadie", "nada", "tampoco", "sin"}
ON = {
    "prende",
    "prendeme",
    "prenda",
    "prendas",
    "prender",
    "encende",
    "encendeme",
    "enciende",
    "encienda",
    "enciendas",
    "encender",
}
OFF = {"apaga", "apagame", "apague", "apagues", "apagar"}


def source():
    current = plain.source()
    for name in ("rate_views.py", "nbest.py", "ctc_crops.py", "RATE_VIEWS.md"):
        current["runners"]["tests-v2/voice_lab/" + name] = exp.digest(exp.LAB / name)
    return current


@lru_cache(maxsize=2)
def kernel(down):
    """Symmetric, unity-DC low-pass at the lower Nyquist, split into 50 phases."""
    import numpy as np

    require(down in RATES.values(), "unknown_rate")
    scale = max(UP, down)
    radius = LOBES * scale
    h = np.sinc(np.arange(-radius, radius + 1, dtype=np.float64) / scale)
    h *= np.kaiser(len(h), BETA)
    h *= UP / h.sum()
    span = math.ceil(radius / UP)
    indices = radius + np.arange(UP)[:, None] - UP * np.arange(-span, span + 1)
    weights = np.zeros(indices.shape, dtype=np.float64)
    inside = (indices >= 0) & (indices < len(h))
    weights[inside] = h[indices[inside]]
    weights.setflags(write=False)
    return weights


def transform(pcm, down):
    """Evaluate convolution at output coordinates n*down/50 without a high-rate buffer."""
    import numpy as np

    require(
        pcm.ndim == 1
        and pcm.size
        and pcm.dtype == np.float32
        and np.isfinite(pcm).all()
        and np.max(np.abs(pcm)) <= 1,
        "invalid_input_pcm",
    )
    weights = kernel(down)
    width = weights.shape[1]
    padded = np.pad(pcm.astype(np.float64), width // 2)
    view = np.lib.stride_tricks.sliding_window_view(padded, width)
    out = np.empty((len(pcm) * UP + down - 1) // down, dtype=np.float64)
    for offset in range(min(UP, len(out))):
        first, phase = divmod(offset * down, UP)
        out[offset::UP] = np.einsum("ij,j->i", view[first::down], weights[phase])
    require(np.isfinite(out).all(), "invalid_resampling")
    clipped = int(np.count_nonzero(np.abs(out) > 1))
    return np.clip(out, -1, 1).astype(np.float32), clipped


def check_read(row):
    read = row["read"]
    require(
        isinstance(read["text"], str)
        and read["model_id"] == nbest.MODEL
        and all(
            type(read[k]) in (int, float) and math.isfinite(read[k])
            for k in ("avg_logprob", "compression_ratio", "no_speech_prob")
        )
        and 0 <= read["no_speech_prob"] <= 1
        and all(
            type(row[k]) in (int, float) and math.isfinite(row[k]) and row[k] >= 0
            for k in ("latency_ms", "cpu_ms")
        ),
        "invalid_read",
    )
    return {k: row[k] for k in ("read", "latency_ms", "cpu_ms")}


def h90_reference(bank, index, pin, src):
    require(bank.name in ctc_crops.BANKS, "unsupported_bank")
    prior = exp.read_json(index)
    require(
        prior["source"]["git"] == H90_GIT
        and prior["capture"] == H90
        and prior["bank"]["manifest_sha256"] == ctc_crops.BANKS[bank.name]
        and all(
            prior["models"][k] == {"files": 3, "sha256": v}
            for k, v in H90_MODELS.items()
        ),
        "not_h90",
    )
    ctc_crops.runner_pin(prior)
    cases, events, originals, info = nbest.reference(bank, index, pin, src)
    require(info["native_decoder"]["cpu_threads"] == 2, "thread_count")
    capture = index.with_name("capture.jsonl")
    crops = nbest.checked_crops(bank, capture, cases, events, originals)
    neutral = {k: check_read(dict(v, read=v["reads"][0])) for k, v in originals.items()}

    def entries():
        for case, i, view, pcm in recognize.bank(bank, capture):
            key = case["id"], i
            identity = nbest.identity(case, i, view, pcm)
            require(identity == crops[key] and cases[key[0]] == case, "crop_changed")
            labels = {
                "text": case["text"],
                "request": case["request"],
                "named": case["named"],
                "leading_speech_cut": view.get("leading_speech_cut", False),
            }
            yield (
                dict(
                    identity,
                    reference=labels,
                    neutral=neutral[key],
                    original_row_sha256=nbest.fingerprint(originals[key]),
                ),
                pcm,
            )

    metadata = {
        "mode": "h90",
        "native": info["native"],
        "capture": info["capture"],
        "bank": info["bank"],
        "model": info["model"],
        "rows": len(crops),
    }
    return entries, metadata, cases


def control_labels(row):
    """A partial or removed prefix is not an intact transcript target."""
    group, view = row["group"], row["view"]
    ending = controls.ENDINGS[row["ending"]]
    prefix = group
    if group not in controls.NAMES:
        tag, lead = controls.CONTEXT[int(row["id"].split("-")[-2])]
        require(group == tag, "control_label")
        prefix = lead + " Nexa"
    intact = view in ("whole", "pause")
    return {
        "text": f"{prefix}, {ending}" if intact else None,
        "request": False,
        "named": (group == "Nexa") if intact else None,
        "group": group,
        "view": view,
        "ending": row["ending"],
    }


def plain_reference(bank, index, pin, src, options):
    require(bank.name not in (*ctc_crops.BANKS, "blind"), "unsupported_bank")
    prior = exp.read_json(index)
    path = index.with_name("reads.jsonl")
    runners = (
        *nbest.RUNNERS,
        "tests-v2/voice_lab/contrast_names.py",
        "tests-v2/voice_lab/name_controls.py",
        "tests-v2/voice_lab/initial_ctc.py",
    )
    require(
        prior["schema"] == "nexa-context-controls-v1"
        and prior["profile"] == "plain"
        and prior["scope"] == "synthetic_recognition_only"
        and prior["state"] == "complete"
        and prior["stage"] == "done"
        and prior["production_authorized_by_report"] is False
        and prior["options"] == options
        and prior["source"]["dirty"] is False
        and re.fullmatch("[0-9a-f]{40}", prior["source"]["git"])
        and all(prior["source"]["runners"][k] == src["runners"][k] for k in runners)
        and prior["versions"]
        == {k: version(k) for k in (*nbest.PINS, "numpy", "psutil")}
        and not path.is_symlink()
        and exp.digest(path) == prior["reads_sha256"],
        "not_plain_controls",
    )
    manifest = prior["manifest_sha256"]
    with path.open(encoding="utf8") as source_file:
        records = [json.loads(line) for line in source_file]
    require(
        len(records) == prior["rows"] == len({r["id"] for r in records})
        and {nbest.MODEL} == prior["models"].keys()
        and plain.summary(records) == prior["result"],
        "inconsistent_controls",
    )

    def entries():
        import numpy as np

        for record, (info, raw) in zip(
            records, plain.inventory(bank, manifest), strict=True
        ):
            neutral = check_read(record)
            require(record == info | neutral, "mispaired_control")
            pcm = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
            yield (
                {
                    "id": info["id"],
                    "clip": 0,
                    "sha256": info["sha256"],
                    "samples": len(pcm),
                    "pcm_f32le_sha256": recognize.pcm_digest(pcm),
                    "reference": control_labels(info),
                    "neutral": neutral,
                    "original_row_sha256": nbest.fingerprint(record),
                },
                pcm,
            )

    return (
        entries,
        {
            "mode": "controls",
            "run_sha256": pin,
            "git": prior["source"]["git"],
            "reads_sha256": prior["reads_sha256"],
            "manifest_sha256": manifest,
            "model": prior["models"][nbest.MODEL],
            "rows": len(records),
        },
        None,
    )


def reference(args, src, options):
    native = args.native is not None
    raw_path, pin = args.native if native else args.plain
    index = Path(raw_path)
    require(not args.bank.is_symlink() and not index.is_symlink(), "invalid_path")
    bank, index = exp.outside(args.bank), exp.outside(index)
    require(
        index.name == "run.json" and index.is_file() and exp.digest(index) == pin,
        "invalid_reference",
    )
    if native:
        entries, info, cases = h90_reference(bank, index, pin, src)
    else:
        entries, info, cases = plain_reference(bank, index, pin, src, options)
    expected = [identity for identity, _ in entries()]
    require(
        len(expected) == info["rows"] == len({(v["id"], v["clip"]) for v in expected})
        and exp.digest(index) == pin,
        "incomplete_reference",
    )
    info["inputs_sha256"] = nbest.fingerprint(expected)
    return entries, expected, info, cases


def polarity(words):
    on, off = bool(ON.intersection(words)), bool(OFF.intersection(words))
    if on and off:
        return "both"
    return "on" if on else "off" if off else "none"


def markers(words):
    return [word for word in words if word in NEGATIONS]


def observations(ref, text):
    """Literal lexical probes only. No routing or inference of intended meaning."""
    hyp = measure.words(text)
    name = hyp[:1] == ["nexa"]
    verb = polarity(hyp)
    neg = markers(hyp)
    result = {
        "name": name,
        "has_negative": bool(neg),
        "name_and_unnegated_switch": name and not neg and verb in ("on", "off"),
    }
    if ref["text"] is not None:
        expected = measure.words(ref["text"])
        result["exact_text"] = expected == hyp
        if prior := markers(expected):
            result.update(
                negative_sequence=neg == prior,
                lost_all_negatives=not neg,
                named_after_losing_negatives=name and not neg,
            )
            if "nexa" in expected and markers(expected[: expected.index("nexa")]):
                result["negative_before_name"] = "nexa" in hyp and bool(
                    markers(hyp[: hyp.index("nexa")])
                )
        else:
            result["added_negative"] = bool(neg)
    else:
        # The control's ending is intact even when its lead is partly or wholly lost.
        expected = measure.words(controls.ENDINGS[ref["ending"]])
    if (direction := polarity(expected)) in ("on", "off"):
        result.update(
            same_polarity=verb == direction,
            opposite_polarity=verb in ("on", "off") and verb != direction,
            mixed_polarity=verb == "both",
            missing_switch=verb == "none",
        )
    elif direction == "both":
        result["collapsed_switch_choice"] = verb in ("on", "off")
    if ref.get("ending") in (0, 1):
        i = ref["ending"]
        body = measure.words(controls.ENDINGS[i])
        other = measure.words(controls.ENDINGS[1 - i])[0]
        result.update(
            exact_addressed_switch=hyp == ["nexa", *body],
            opposite_addressed_switch=hyp == ["nexa", other, *body[1:]],
        )
    return result


def ballot(ref, views):
    """Vote each complete condition separately. Do not assemble a new transcript."""
    require(set(views) == set(VIEWS), "incomplete_views")
    flags = {k: observations(ref, views[k]["read"]["text"]) for k in VIEWS}
    votes = {check: sum(flags[k][check] for k in VIEWS) for check in flags["neutral"]}
    flags["two_of_three"] = {check: n >= 2 for check, n in votes.items()}
    words = Counter(tuple(measure.words(views[k]["read"]["text"])) for k in VIEWS)
    return {
        "flags": flags,
        "name_votes": votes["name"],
        "nonempty_text_agreement": any(
            tokens and count >= 2 for tokens, count in words.items()
        ),
    }


def paired(rows):
    flags = [row["ballot"]["flags"] for row in rows]
    keys = sorted({check for f in flags for check in f["neutral"]})
    result = {
        "cases": len(rows),
        "text_agreement": sum(r["ballot"]["nonempty_text_agreement"] for r in rows),
    }
    for check in keys:
        eligible = [f for f in flags if check in f["neutral"]]
        base = {i for i, f in enumerate(eligible) if f["neutral"][check]}
        counts = result[check] = {
            "n": len(eligible),
            "neutral": len(base),
            "any_view": sum(any(f[k][check] for k in VIEWS) for f in eligible),
        }
        for label in (*RATES, "two_of_three"):
            hits = {i for i, f in enumerate(eligible) if f[label][check]}
            counts[label] = {
                "hits": len(hits),
                "gained": len(hits - base),
                "lost": len(base - hits),
            }
    return result


def native_metrics(rows, cases):
    first = [r for r in rows if r["clip"] == 0]
    requests = [r for r in first if r["reference"]["request"]]
    negatives = [r for r in first if not r["reference"]["request"]]
    by_view = {}
    for view in VIEWS:
        reads = {
            (r["id"], r["clip"]): {
                "sha256": r["sha256"],
                "reads": [r["views"][view]["read"]],
                "latency_ms": r["views"][view]["latency_ms"],
                "cpu_ms": r["views"][view]["cpu_ms"],
            }
            for r in rows
        }
        by_view[view] = measure.transcripts(cases, reads)
    total = sum(c["request"] for c in cases.values())
    return {
        "asr": by_view,
        "requests": paired(requests),
        "requests_not_delivered": total - len(requests),
        "two_of_three_all": {
            key: measure.rate(
                sum(r["ballot"]["flags"]["two_of_three"][key] for r in requests), total
            )
            for key in ("name", "exact_text")
        },
        "named_nonorders": paired([r for r in negatives if r["reference"]["named"]]),
        "unnamed": paired([r for r in negatives if not r["reference"]["named"]]),
        "leading_cut": paired(
            [r for r in first if r["reference"]["leading_speech_cut"]]
        ),
        "extra_clips": paired([r for r in rows if r["clip"]]),
    }


def control_metrics(rows):
    groups = {}
    nominal = [
        (r["reference"]["group"], r["reference"]["view"], r["ballot"]["flags"])
        for r in rows
    ]
    for row, (group, view, _) in zip(rows, nominal, strict=True):
        tag = "rival" if group in controls.NAMES[1:] else group
        groups.setdefault(tag + "_" + view, []).append(row)
    return {
        "names": {
            k: controls.summarize(nominal, lambda f: f[k]["name"]) for k in VOTES
        },
        "groups": {group: paired(items) for group, items in groups.items()},
        "intact_noninitial": paired(
            [r for r in rows if r["reference"]["named"] is False]
        ),
    }


def timing(rows):
    def stats(view, key):
        return measure.percentiles([r["views"][view][key] for r in rows])

    pair = [sum(r["views"][k]["latency_ms"] for k in RATES) for r in rows]
    return {
        "archived_neutral_ms": stats("neutral", "latency_ms"),
        "archived_neutral_cpu_ms": stats("neutral", "cpu_ms"),
        **{
            k: {
                field: stats(k, field)
                for field in ("resample_ms", "decode_ms", "latency_ms", "cpu_ms")
            }
            for k in RATES
        },
        "additional_serial_ms": measure.percentiles(pair),
        "estimated_serial_with_archive_ms": measure.percentiles(
            [
                extra + row["views"]["neutral"]["latency_ms"]
                for extra, row in zip(pair, rows, strict=True)
            ]
        ),
    }


def infer(pcm, down, decode):
    start, cpu = time.perf_counter(), time.process_time()
    changed, clipped = transform(pcm, down)
    resample = time.perf_counter() - start
    cost = time.process_time() - cpu
    fingerprint = recognize.pcm_digest(changed)
    start, cpu = time.perf_counter(), time.process_time()
    read = decode(changed)
    elapsed = time.perf_counter() - start
    cost += time.process_time() - cpu
    data = {
        "read": read,
        "samples": len(changed),
        "clipped_samples": clipped,
        "pcm_f32le_sha256": fingerprint,
        "resample_ms": round(1000 * resample, 3),
        "decode_ms": round(1000 * elapsed, 3),
        "latency_ms": round(1000 * (resample + elapsed), 3),
        "cpu_ms": round(1000 * cost, 3),
    }
    check_read(data)
    return data


def verify_row(row, expected, protocol, i):
    base = {k: v for k, v in expected.items() if k != "neutral"}
    require(
        row["schema"] == SCHEMA
        and row["protocol_sha256"] == protocol
        and row["order"] == (["fast", "slow"] if i % 2 else ["slow", "fast"])
        and row["input"] == base
        and row["views"]["neutral"] == expected["neutral"]
        and row["ballot"] == ballot(base["reference"], row["views"]),
        "unpaired_output",
    )
    for k, down in RATES.items():
        view = row["views"][k]
        check_read(view)
        require(
            view["samples"] == (base["samples"] * UP + down - 1) // down
            and 0 <= view["clipped_samples"] <= view["samples"]
            and len(bytes.fromhex(view["pcm_f32le_sha256"])) == 32,
            "transformed_pcm",
        )


def run_views(args, entries, expected, decode, run):
    gpu = []
    path = args.output / "views.jsonl"
    checks = []
    with path.open("x", encoding="utf8") as out:
        for i, ((data, pcm), ref) in enumerate(zip(entries(), expected, strict=True)):
            require(
                data == ref and recognize.pcm_digest(pcm) == ref["pcm_f32le_sha256"],
                "input_changed",
            )
            base = {k: v for k, v in data.items() if k != "neutral"}
            order = list(reversed(RATES) if i % 2 else RATES)
            views = {"neutral": data["neutral"]}
            for k in order:
                views[k] = infer(pcm, RATES[k], decode)
            row = {
                "schema": SCHEMA,
                "protocol_sha256": run["protocol_sha256"],
                "input": base,
                "order": order,
                "views": views,
                "ballot": ballot(base["reference"], views),
            }
            row["row_sha256"] = nbest.fingerprint(row)
            checks.append(row["row_sha256"])
            out.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
            if i % 10 == 0 and (allocated := recognize.gpu_mib()) is not None:
                gpu.append(allocated)
    run.update(
        stage="verify", gpu_sample_max_mib=max(gpu, default=None), rows=len(checks)
    )
    sha = exp.digest(path)
    rows = []
    with path.open(encoding="utf8") as saved:
        for i, (line, item, check) in enumerate(
            zip(saved, expected, checks, strict=True)
        ):
            row = json.loads(line)
            require(
                row.pop("row_sha256") == check == nbest.fingerprint(row),
                "output_changed",
            )
            verify_row(row, item, run["protocol_sha256"], i)
            rows.append(
                {**row["input"], "views": row["views"], "ballot": row["ballot"]}
            )
    require(exp.digest(path) == sha, "output_changed")
    run["views_sha256"] = sha
    return rows


def execute(args, run):
    run["stage"] = "reference"
    src = source()
    opts = plain.decoder_options(exp.outside(args.assets), "plain")
    settings = {k: v for k, v in vars(opts).items() if k != "assets"}
    versions = {name: version(name) for name in (*nbest.PINS, "numpy", "psutil")}
    require(all(versions[k] == v for k, v in nbest.PINS.items()), "package_mismatch")
    entries, expected, info, cases = reference(args, src, settings)
    run["stage"] = "weights"
    files = exp.artifact_files(opts, {})
    for path in files.values():
        exp.outside(path)
    stamps = exp.stamps(files)
    require(exp.fingerprint(files) == {nbest.MODEL: info["model"]}, "model_mismatch")
    run["protocol"] = {
        "source": src,
        "reference": info,
        "options": settings,
        "runtime": {
            "python": platform.python_version(),
            "arch": platform.machine(),
            "packages": versions,
        },
        "neutral": "archived_unpadded_first_read",
        "resampler": {
            "window": "kaiser",
            "beta": BETA,
            "lobes": LOBES,
            "views": {
                k: {
                    "up": UP,
                    "down": d,
                    "speed": d / UP,
                    "kernel_f64le_sha256": hashlib.sha256(
                        kernel(d).astype("<f8", copy=False)
                    ).hexdigest(),
                }
                for k, d in RATES.items()
            },
        },
    }
    run.update(stage="load", protocol_sha256=nbest.fingerprint(run["protocol"]))
    started = time.perf_counter()
    decode = plain.decoder(opts) if expected else None
    run.update(
        stage="decode",
        load_ms=round(1000 * (time.perf_counter() - started), 2) if expected else None,
    )
    rows = run_views(args, entries, expected, decode, run)
    require(
        src == source()
        and reference(args, src, settings)[2] == info
        and exp.stamps(exp.artifact_files(opts, {})) == stamps
        and exp.digest(args.output / "views.jsonl") == run["views_sha256"],
        "changed_during_run",
    )
    report = control_metrics(rows) if cases is None else native_metrics(rows, cases)
    run.update(
        state="complete",
        stage="done",
        result=report,
        timing=timing(rows),
        clipped_samples={
            k: sum(r["views"][k]["clipped_samples"] for r in rows) for k in RATES
        },
    )


def main(argv=None):
    parser = exp.Parser(description=__doc__, allow_abbrev=False)
    for name in ("bank", "assets", "output"):
        parser.add_argument(name, type=Path)
    prior = parser.add_mutually_exclusive_group(required=True)
    for mode in ("native", "plain"):
        prior.add_argument("--" + mode, nargs=2, metavar=("RUN_JSON", "SHA256"))
    args = parser.parse_args(argv)
    old, env = os.umask(0o077), os.environ.copy()
    try:
        try:
            require(not args.output.is_symlink(), "existing_output")
            args.output = exp.outside(args.output)
            require(
                all(
                    not args.output.is_relative_to(root.resolve())
                    for root in (
                        args.bank,
                        args.assets,
                        Path((args.native or args.plain)[0]).parent,
                    )
                ),
                "output_overlaps_input",
            )
            args.output.mkdir(mode=0o700)
        except (Invalid, OSError):
            print(
                "Se requiere una carpeta nueva fuera de Git y de las entradas.",
                file=sys.stderr,
            )
            return 2
        run = {
            "schema": SCHEMA,
            "state": "error",
            "stage": "environment",
            "scope": "synthetic_recognition_only",
            "production_authorized_by_report": False,
            "started_utc": datetime.now(UTC).isoformat(),
        }
        try:
            require(env.get("CUDA_VISIBLE_DEVICES") == "0", "gpu_0_required")
            clean = exp.environment()
            os.environ.clear()
            os.environ.update(clean, CUDA_VISIBLE_DEVICES="0")
            execute(args, run)
        except (Exception, KeyboardInterrupt) as error:
            run["error"] = (
                error.args[0]
                if isinstance(error, Invalid)
                else "invalid_or_missing_evidence"
            )
            where = error.__traceback__
            while where:
                if where.tb_frame.f_code.co_filename == __file__:
                    run["line"] = where.tb_lineno
                where = where.tb_next
        run.update(
            finished_utc=datetime.now(UTC).isoformat(),
            peak_rss_mib=round(
                resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                / (1024**2 if sys.platform == "darwin" else 1024),
                2,
            ),
        )
        controls.dump(args.output / "run.json", run)
        print(run["state"], run["stage"], run.get("error", run.get("rows", "")))
        return 0 if run["state"] == "complete" else 2
    finally:
        os.environ.clear()
        os.environ.update(env)
        os.umask(old)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, exp.terminate)
    sys.exit(main())
