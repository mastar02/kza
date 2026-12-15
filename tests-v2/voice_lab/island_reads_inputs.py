"""Verify five frozen ASR streams and regenerate their synthetic geometry."""

import json
import math
import re
import tempfile
from pathlib import Path

import experiment as exp
import flow_pairs
import flow_pairs_bank as bank
import flow_pairs_inputs as inputs
import measure
import rebind_reads as binder
import recognize
import speech_islands as islands
from bridge_proof_inputs import check_pins
from experiment import require
from speech_islands_report import ALL, CANDIDATES

ORIGIN = "cf3eaf1ec88ecd3bb10e363d9faa4918ba91a86e"
OPTIONS = dict(
    engine="turbo",
    device="cuda",
    precision="float16",
    beam=5,
    cpu_threads=2,
    frozen=True,
    hints=False,
    pad=0,
    vad=False,
)
PACKAGES = {"numpy", "soundfile", "psutil", "faster-whisper", "ctranslate2"}
META = set(
    "git runner manifest capture packages options mode device load_ms rows "
    "rss_sample_max_mib gpu_sample_max_mib".split()
)
ROW = set(
    "schema id clip sha256 samples latency_ms cpu_ms reads start end pcm_f32le_sha256".split()
)


def external(args):
    root, sha = args.islands
    yield Path(root) / "run.json", sha
    for name in ALL:
        path, rows, meta = getattr(args, "reads_" + name)
        yield Path(path), rows
        yield Path(path).with_suffix(".meta.json"), meta


def prepare(args):
    output = exp.outside(args.output)
    extra = [Path(args.islands[0]), *(path for path, _ in external(args))]
    require(
        len({p.resolve() for p in extra}) == len(extra)
        and all(
            not p.is_symlink()
            and not output.is_relative_to(p.resolve())
            and not p.resolve().is_relative_to(output)
            for p in extra
        ),
        "overlap",
    )
    return flow_pairs.prepare(args)


def merge_pins(pins, extra):
    """Aliased evidence must never overwrite a previously accepted pin."""
    incoming = list(extra)
    total = len(pins) + len(incoming)
    pins.update(incoming)
    require(len({p.resolve() for p in pins}) == total, "overlap")


def unique(pairs):
    data = dict(pairs)
    require(len(data) == len(pairs), "duplicate_field")
    return data


def read_object(path):
    with path.open(encoding="utf8") as handle:
        return json.load(handle, object_pairs_hook=unique)


def regenerate(args, work, pins):
    """Recheck the signed islands report against the unmodified original runner."""
    root = Path(args.islands[0])
    run = read_object(root / "run.json")
    require(
        run["schema"] == islands.SCHEMA
        and run["scope"] == "synthetic_pairs_only"
        and run["state"] == "complete"
        and run["source"]["git"] == ORIGIN
        and all(
            run[key] is False
            for key in (
                "actions_measured",
                "asr_measured",
                "native_candidate_publication",
                "production_authorized_by_report",
                "service_latency_measured",
            )
        ),
        "wrong_islands_origin",
    )
    merge_pins(
        pins,
        [
            (root / "cases.jsonl", run["cases_sha256"]),
            *(
                (root / (name + ".jsonl"), run["crops_sha256"][name])
                for name in CANDIDATES
            ),
        ],
    )
    check_pins(pins)
    with tempfile.TemporaryDirectory(dir=work) as temp:
        rebuilt = islands.execute(args, Path(temp))
        # This new postprocessor has its own commit. All dependencies of the
        # previous runner must still be identical, including its worker source.
        source = rebuilt.pop("source")
        require(
            run["source"]["dirty"] is False
            and binder.same(run["source"]["runners"], source["runners"])
            and all(binder.same(run[key], value) for key, value in rebuilt.items()),
            "changed_islands",
        )
        cases = recognize.indexed(Path(temp) / "cases.jsonl")
    return cases, run


def metadata(meta, count, capture, options):
    packages = meta["packages"]
    require(
        set(meta) == META
        and meta["git"] == ORIGIN
        and meta["runner"] == exp.digest(exp.LAB / "recognize.py")
        and meta["manifest"] == inputs.MANIFEST
        and meta["capture"] == capture
        and meta["mode"] == "frozen"
        and meta["device"] == "cuda"
        and binder.same(meta["options"], options)
        and type(meta["rows"]) is int
        and meta["rows"] == count
        and binder.timing(meta["load_ms"])
        and binder.timing(meta["rss_sample_max_mib"])
        and (
            meta["gpu_sample_max_mib"] is None
            or binder.timing(meta["gpu_sample_max_mib"])
        )
        and set(packages) == PACKAGES
        and all(
            re.fullmatch(r"[0-9][A-Za-z0-9.!_+-]{0,63}", x) for x in packages.values()
        ),
        "bad_asr_metadata",
    )
    return packages


def validate(row):
    require(
        set(row) == ROW
        and row["schema"] == "nexa-synthetic-v1"
        and type(row["clip"]) is int
        and row["clip"] >= 0
        and binder.timing(row["cpu_ms"])
        and binder.timing(row["latency_ms"])
        and type(row["reads"]) is list
        and len(row["reads"]) == 1,
        "bad_asr_row",
    )
    read = row["reads"][0]
    require(
        set(read) == binder.READ_KEYS
        and read["model_id"] == exp.WHISPER["turbo"]
        and isinstance(read["text"], str)
        and binder.timing(read["latency_ms"])
        and binder.timing(read["compression_ratio"])
        and type(read["avg_logprob"]) in (int, float)
        and math.isfinite(read["avg_logprob"])
        and binder.timing(read["no_speech_prob"])
        and read["no_speech_prob"] <= 1,
        "bad_turbo_read",
    )


def read_slots(path):
    rows = {}
    with path.open(encoding="utf8") as handle:
        for line in handle:
            row = json.loads(line, object_pairs_hook=unique)
            validate(row)
            key = row["id"], row["clip"]
            require(key not in rows, "duplicate_slot")
            rows[key] = row
    return rows


def load(args, work):
    root, _, paths, pins = inputs.locate(args)
    merge_pins(pins, external(args))
    check_pins(pins)
    cases, run = regenerate(args, work, pins)
    sources, _ = bank.sources(args.tune, args.guard)
    manifest = recognize.indexed(root / "manifest.jsonl")
    require(list(cases) == list(manifest), "wrong_pair_order")
    merge_pins(
        pins,
        ((root / (key + ".wav"), case["sha256"]) for key, case in manifest.items()),
    )
    for name in CANDIDATES:
        paths[name] = Path(args.islands[0]) / (name + ".jsonl")
    options = OPTIONS | {"hints": args.hints}
    streams, origins = {}, {}
    versions = None
    for name in ALL:
        path = Path(getattr(args, "reads_" + name)[0])
        meta_path = path.with_suffix(".meta.json")
        rows = read_slots(path)
        capture = pins[paths[name]]
        packages = metadata(read_object(meta_path), len(rows), capture, options)
        if versions is None:
            versions = packages
        require(packages == versions, "different_packages")
        # Geometry here is regenerated, never taken from the ASR results.
        views = {key: case["methods"][name] for key, case in cases.items()}
        exp.verify_crops(root, manifest, views, rows)
        streams[name] = {
            key: measure.words(r["reads"][0]["text"]) for key, r in rows.items()
        }
        origins[name] = dict(
            capture_sha256=capture,
            reads_sha256=pins[path],
            meta_sha256=pins[meta_path],
            slots=len(rows),
        )
    check_pins(pins)
    protocol = dict(
        source_git=ORIGIN,
        runner_sha256=exp.digest(exp.LAB / "recognize.py"),
        options=options,
        packages=versions,
        manifest_sha256=inputs.MANIFEST,
        zones_sha256=inputs.ZONES,
        bank_run_sha256=args.bank[1],
        cache_sha256=args.cache[1],
        islands_run_sha256=args.islands[1],
        islands_cases_sha256=run["cases_sha256"],
        islands_protocol_sha256=run["protocol_sha256"],
        methods=origins,
        weights_verified_by_postanalysis=False,
        loaded_worker_verified_by_postanalysis=False,
    )
    if args.hints:
        protocol.update(
            secondary_exploratory=True,
            hints_utf8_sha256=bank.digest(recognize.HINTS.encode("utf8")),
        )
    return cases, sources, streams, protocol
