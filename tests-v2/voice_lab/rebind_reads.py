"""Vincular lecturas de Turbo a los mismos recortes sintéticos con vetos nuevos."""

from __future__ import annotations

import json
import math
import os
import re
import sys
import tempfile
from pathlib import Path

import ablate_transcript as native
import experiment as exp
import measure
import recognize
from ctc_crops import BANKS
from experiment import Invalid, require
from nbest import DECODER, MODEL, WORKER
from rate_views import H90_MODELS

# Both sources published the onset flag and predate the tail observation.
SOURCES = {
    "a332f34e6bc10e2c68614b93e45db02371a44e59": "433bd632c39d80255dbe9bc15746db165bdadb87cbe21a3461512fc6bbfaf89a",
    "2f4df9add9274bfdc285048e6eb583266039695c": "ba45740f96b7bab6af3623eec25e8e15eeebb50b5c0f6d670992d476f17c86f4",
}
CACHE = "nexa-synthetic-inference-v1"
ADAPTERS = [
    "crates/nexa-audiod/src/" + name
    for name in ("hw/onnx/mod.rs", "hw/onnx/wake.rs", "wake_bank.rs")
]
FRONT = [
    "ba2b0e0f8b7b875369a2c89cb13360ff53bac436f2895cced9f479fa65eb176f",
    "70d164290c1d095d1d4ee149bc5e00543250a7316b59f31d056cff7bd3075c1f",
]
PRIMARY = ["9d72210e285f2b6b940b7ebd686154552fa02d70d8084b72289674d5421fac11", *FRONT]
PROBE = ["9085e274c6232e4c0467ff44ed3675bd0319f0cb3460a482388ab2048d2e2184", *FRONT]
# Native rust JSON stores the f32 values promoted to f64.
THRESHOLD = 0.4000000059604645
PROBE_MIN = 0.8999999761581421
UPDATES = {"leading_speech_cut", "command_tail", "shadow_ms"}
ROW_KEYS = set(
    "schema id clip sha256 samples reads latency_ms cpu_ms reread_ms reread_padding_ms".split()
)
READ_KEYS = set(
    "text compression_ratio avg_logprob no_speech_prob latency_ms model_id".split()
)


def source():
    data = native.source()
    for name in [
        *ADAPTERS,
        "crates/nexa-audiod/tests/voice_lab/inference_cache.rs",
        "tests-v2/voice_lab/rebind_reads.py",
        "tests-v2/voice_lab/ctc_crops.py",
        "tests-v2/voice_lab/initial_ctc.py",
        "tests-v2/voice_lab/nbest.py",
        "tests-v2/voice_lab/rate_views.py",
    ]:
        data["runners"][name] = exp.digest(exp.ROOT / name)
    return data


def same(a, b):
    # Ordinary nested equality treats true, 1 and 1.0 as the same evidence.
    return native.fingerprint(a) == native.fingerprint(b)


def timing(n):
    return type(n) in (float, int) and math.isfinite(n) and n >= 0


def check_cache(info, prior, current, events, capture_sha):
    """Bind the selected channels, not the cost of a possible recorded superset."""
    options = prior["capture"]
    minimum = options["probe_min"]
    require(
        minimum in (None, 0.9)
        and same(
            options,
            dict(
                threshold=0.4, primary_only=False, custom_wake=False, probe_min=minimum
            ),
        ),
        "capture_recipe",
    )
    models = prior["models"]
    request = dict(
        format=CACHE,
        manifest=prior["bank"]["manifest_sha256"],
        adapter=[current["runners"][p] for p in ADAPTERS],
        arch=prior["dependencies"]["arch"],
        ort=models["onnxruntime"]["sha256"],
        rate=16000,
        frame=1280,
        vad=models["vad"]["sha256"],
        primary=PRIMARY,
        bank=True,
        probe=PROBE if minimum else None,
    )
    require(
        info["schema"] == CACHE
        and info["mode"] == "read"
        and info["parakeet"] == "live"
        and info["capture_sha256"] == capture_sha
        and re.fullmatch("[0-9a-f]{64}", info["cache_sha256"])
        and same(info["requested"], request)
        and (
            same(info["stored"], request)
            or same(info["stored"], request | {"probe": PROBE})
        )
        and same(
            info["policy"],
            dict(
                threshold=THRESHOLD,
                settle_ms=0,
                probe_min=PROBE_MIN if minimum else None,
                probe_delay_ms=0,
            ),
        )
        and same(info["cases"], len(events))
        and same(info["frames"], sum(ev["frames"] for ev in events.values())),
        "cache_mismatch",
    )
    recorded = math.fsum(t[2] for ev in events.values() for t in ev["trace"])
    require(
        info["trace_wake_timing"] == "recorded_native_ms"
        and all(
            timing(info[k])
            for k in (
                "recorded_wake_sum_ms",
                "replay_lookup_sum_ms",
                "pipeline_wall_sum_ms",
            )
        )
        and math.isclose(recorded, info["recorded_wake_sum_ms"], rel_tol=1e-9),
        "cache_timing",
    )


def check_recipe(prior, meta, current):
    models = prior["models"]
    require(
        prior["source"]["git"] in SOURCES
        and meta["runner"] == SOURCES[prior["source"]["git"]]
        and prior["source"]["runners"][WORKER] == current["runners"][WORKER]
        and same(prior["decoder"], DECODER | {"cpu_threads": 2})
        and same(meta["options"], prior["decoder"])
        and meta["device"] == "cuda"
        and same(meta["packages"], prior["dependencies"]["packages"])
        and type(meta["rows"]) is int
        and same(meta["rows"], prior["read_clips"])
        and ("probe" in models) == (prior["capture"]["probe_min"] is not None)
        and all(
            same(models[k], {"files": 3, "sha256": H90_MODELS[k]})
            for k in ("wake", "probe")
            if k != "probe" or k in models
        )
        and all(
            re.fullmatch("[0-9a-f]{64}", models[k]["sha256"])
            for k in ("vad", "onnxruntime", MODEL, exp.PARAKEET)
        ),
        "native_recipe",
    )


def stable_capture(events):
    """Keep every decision and probability, including WAVs with no publications."""
    for event in events.values():
        trace = event["trace"]
        require(
            event["threshold"] == THRESHOLD
            and all(len(t) == 3 and all(timing(v) for v in t) for t in trace)
            and all(
                timing(event[key]) and event[key] == max(t[i] for t in trace)
                for i, key in enumerate(("peak", "secondary", "max_wake_ms"))
            ),
            "invalid_trace",
        )
    stripped = {
        k: e
        | {
            "clips": [
                {f: v for f, v in c.items() if f not in UPDATES} for c in e["clips"]
            ]
        }
        for k, e in events.items()
    }
    return measure.capture_keys(stripped)


def rebind(ref, events):
    require(list(events) == list(ref.events), "case_order")
    require(stable_capture(events) == stable_capture(ref.events), "changed_capture")
    rows = {}
    for (k, i), row in ref.reads.items():
        old, new = ref.events[k]["clips"][i], events[k]["clips"][i]
        metadata = {f: v for f, v in old.items() if f not in ("start", "end")}
        require(
            "command_tail" not in old
            and row.keys() == ROW_KEYS | metadata.keys()
            and type(old["leading_speech_cut"]) is bool
            and type(new["leading_speech_cut"]) is bool
            and new["command_tail"] in measure.TAIL_STATES
            and all(
                type(c["shadow_ms"]) is int and 0 <= c["shadow_ms"] < 2**32
                for c in (old, new)
            )
            and same({f: row[f] for f in metadata}, metadata)
            and all(timing(row[f]) for f in ("cpu_ms", "latency_ms", "reread_ms"))
            and all(
                r.keys() == READ_KEYS and timing(r["latency_ms"]) for r in row["reads"]
            ),
            "clip_evidence",
        )
        rows[k, i] = row | {field: new[field] for field in sorted(UPDATES)}
    measure.score(ref.cases, events, rows, None)
    return rows


def execute(args, work):
    paths = [args.bank, Path(args.native[0]), Path(args.capture[0])]
    require(not any(p.is_symlink() for p in paths), "symlink_input")
    bank, path, capture = map(exp.outside, paths)
    report = Path(str(capture) + ".cache.json")
    require(
        bank.name in BANKS
        and not (bank / "manifest.jsonl").is_symlink()
        and exp.digest(bank / "manifest.jsonl") == BANKS[bank.name],
        "unregistered_bank",
    )
    current = source()
    ref = native.reference(bank, path, args.native[1])
    prior = exp.read_json(path)
    check_recipe(prior, exp.read_json(path.with_name("reads.meta.json")), current)
    pins = {capture: args.capture[1], report: args.report_sha256}
    require(
        all(
            not p.is_symlink() and p.is_file() and exp.digest(p) == sha
            for p, sha in pins.items()
        ),
        "new_sha256",
    )
    events, info = recognize.indexed(capture), exp.read_json(report)
    check_cache(info, prior, current, events, args.capture[1])
    rows = rebind(ref, events)
    output = work / "reads.jsonl"
    native.write_rows(output, rows.values())
    require(
        same(list(measure.rows_by_clip(output).values()), list(rows.values()))
        and source() == current
        and native.reference(bank, path, args.native[1]).protocol == ref.protocol
        and all(not p.is_symlink() and exp.digest(p) == sha for p, sha in pins.items()),
        "changed_during_run",
    )
    return {
        "source": current,
        "reference": ref.protocol,
        "models": prior["models"],
        "decoder_packages": prior["dependencies"]["packages"],
        "capture_keys": measure.capture_keys(events),
        "capture_sha256": args.capture[1],
        "cache_report_sha256": args.report_sha256,
        "cache_sha256": info["cache_sha256"],
        "policy": info["policy"],
        "reads_sha256": exp.digest(output),
        "clips": len(rows),
        "changed_onset_flags": sum(
            v["leading_speech_cut"] != ref.reads[k]["leading_speech_cut"]
            for k, v in rows.items()
        ),
        "command_tail": {
            s: sum(r["command_tail"] == s for r in rows.values())
            for s in measure.TAIL_STATES
        },
    }


def main(argv=None):
    parser = exp.Parser(description=__doc__, allow_abbrev=False)
    parser.add_argument("bank", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--native", nargs=2, required=True, metavar=("RUN_JSON", "SHA256")
    )
    parser.add_argument(
        "--capture", nargs=2, required=True, metavar=("JSONL", "SHA256")
    )
    parser.add_argument("--report-sha256", required=True)
    args = parser.parse_args(argv)
    mask = os.umask(0o077)
    try:
        try:
            output = exp.outside(args.output)
            require(
                not args.output.is_symlink()
                and not output.is_relative_to(args.bank.resolve())
                and not output.is_relative_to(Path(args.native[0]).resolve().parent),
                "output_overlaps_inputs",
            )
            output.mkdir(mode=0o700)
        except (Invalid, OSError):
            print("Se requiere una carpeta nueva y separada fuera de Git.")
            return 2
        run = dict(
            schema="nexa-synthetic-rebind-v1",
            scope="synthetic_mock_inputs_only",
            state="error",
            asr_measured=False,
            timings_measured=False,
            production_authorized_by_report=False,
            asr_timing="historical",
            shadow_ms="new_capture",
        )
        try:
            with tempfile.TemporaryDirectory(dir=output) as temp:
                data = execute(args, Path(temp))
                (Path(temp) / "reads.jsonl").rename(output / "reads.jsonl")
            run.update(data, state="complete")
        except (Exception, KeyboardInterrupt) as error:
            run["error"] = (
                error.args[0]
                if isinstance(error, Invalid)
                else "invalid_or_missing_evidence"
            )
        with (output / "rebind.json").open("x", encoding="utf8") as handle:
            json.dump(run, handle, sort_keys=True, indent=2, allow_nan=False)
        print(run["state"], run.get("error", ""))
        return 0 if run["state"] == "complete" else 2
    finally:
        os.umask(mask)


if __name__ == "__main__":
    sys.exit(main())
