"""Contrastar GP1 con las capturas originales, sin invocar ASR ni la casa."""

import json
import os
import re
import struct
import subprocess
import sys
import wave
from pathlib import Path

import bridge_proof_inputs as inputs
import experiment as exp
import measure
import rebind_reads as binder
import recognize
from ablate_transcript import fingerprint, write_rows
from experiment import Invalid, require
from guard_pressure_score import ARMS, compare, summarize

SCHEMA = "nexa-synthetic-guard-pressure-v1"
ORIGINAL = {
    "tune": (
        "54d96bcf901c7fb59f15e797af38c334582506c1f073d2aedb7c114487be5d47",
        "64cd2c37d4fa665eee0c838d19899fb74886cdb541a9a6c5cda989cbc5dbe006",
    ),
    "guard": (
        "703d589103e3c66d9e92fdd569ade45451f068a1eb23b5c2e692ad216f5c41af",
        "8040a6a500994bb4fb27379b4deb7f4e1a87f3b1125f81374e9960ee399fe769",
    ),
    "holdout": (
        "de5e9415c7dec91e186e638bdd1591a86791908a3e05f5d481dc622ed789af1e",
        "27db57d63cb3f1fb89b20c308dbfe194bcbaa5d17e5eaf9c10adc830ecd91976",
    ),
}
CACHES = {
    "tune": "bf04c1b58835283fb2e5898f8bc898c0ccdd9272b1a77201f1fec11ed5126246",
    "guard": "dc7d95751a90c2ec4ee28b3bcbff9c751c9d19cb7e176b9dd4019f89a15d5dde",
    "holdout": "567af3f06d781237a154c8f6a3d89c8718750ca1711eb3655fa6dffa7cff55ae",
}
SIDECAR = set(
    "schema mode cases frames capture_sha256 cache_sha256 requested stored policy "
    "trace_wake_timing recorded_wake_sum_ms replay_lookup_sum_ms "
    "pipeline_wall_sum_ms parakeet".split()
)
# Rust thresholds are f32, including the strict floor just below 0.45.
F32 = struct.Struct("<f")
FLOOR = {n: F32.unpack(F32.pack(x))[0] for n, x in [(0, 0.40), (3, 0.45), (9, 0.85)]}


def source():
    src = inputs.source()
    for key in (
        "tests-v2/voice_lab/GUARD_PRESSURE.md",
        "tests-v2/voice_lab/guard_pressure.py",
        "tests-v2/voice_lab/guard_pressure_score.py",
        "crates/nexa-audiod/src/ambient_guard.rs",
        "crates/nexa-audiod/src/endpoint.rs",
        "crates/nexa-audiod/tests/voice_lab/cadence.rs",
    ):
        src["runners"][key] = exp.digest(exp.ROOT / key)
    return src


def sidecar(path):
    return Path(str(path) + ".cache.json")


def locate(args):
    captures, pins = {}, {}
    for name in ARMS:
        path, capture_sha, side_sha = getattr(args, name)
        captures[name] = path = Path(path)
        pins[path] = capture_sha
        pins[sidecar(path)] = side_sha
    output = exp.outside(args.output)
    require(
        len({p.resolve() for p in pins}) == 2 * len(ARMS)
        and args.output.is_absolute()
        and not args.output.is_symlink()
        and all(
            p.is_absolute()
            and not p.resolve().is_relative_to(output)
            and not output.is_relative_to(p.resolve())
            for p in (*pins, args.bank)
        ),
        "overlap_or_relative",
    )
    return output, captures, pins


def verify(pins):
    inputs.check_pins(pins)
    # An identical A may have exactly the historical digest, but still needs
    # its own independently created capture and report.
    stats = [p.stat() for p in pins]
    require(len({(s.st_dev, s.st_ino) for s in stats}) == len(stats), "hardlink")


def unique(pairs):
    obj = dict(pairs)
    require(len(obj) == len(pairs), "duplicate_json_field")
    return obj


def read_events(path, cases, count):
    events = {}
    with path.open(encoding="utf8") as f:
        for key, line in zip(cases, f, strict=True):
            row = json.loads(line, object_pairs_hook=unique)
            require(row["id"] == key, "case_order")
            events[key] = row
    inputs.validate_events(events, cases)
    # Unpaced trials time out after 12 s, before cooldown or strict can
    # expire. Further rejections may tighten these lower bounds.
    minimum = FLOOR[count]
    secondary = max(minimum, 0.55)
    for e in events.values():
        # GuardBlockedFrame is counted only on the primary path. A secondary
        # refused by permits_secondary need not produce such a counter.
        require(
            e["guard"] <= sum(FLOOR[0] <= t[0] < FLOOR[9] for t in e["trace"])
            and e["detected"]
            <= sum(t[0] >= minimum or t[1] >= secondary for t in e["trace"])
            and e["selected"] <= len(e["clips"]) + e["dropped"]
            and e["selected"] + e["no_speech"] + e["incomplete"] <= e["detected"],
            "impossible_counts",
        )
        for c in e["clips"]:
            column = 0 if c["kind"] == 1 else 1
            require(
                c["end"] % (inputs.FRAME // 2) == 0
                and c["score"] >= (minimum if column == 0 else secondary)
                and any(t[column] == c["score"] for t in e["trace"]),
                "impossible_clip",
            )
    return events


def load(cases, info, src, captures, pins):
    reports = {}
    for name, path in captures.items():
        with sidecar(path).open(encoding="utf8") as f:
            reports[name] = json.load(f, object_pairs_hook=unique)
    first = reports["original"]
    key = first["requested"]
    require(
        all(re.fullmatch("[0-9a-f]{64}", key[k]) for k in ("ort", "vad"))
        and isinstance(key["arch"], str)
        and bool(key["arch"]),
        "model_identity",
    )
    recipe = {
        "bank": info,
        "dependencies": {"arch": key["arch"]},
        "capture": {
            "threshold": 0.4,
            "primary_only": False,
            "custom_wake": False,
            "probe_min": None,
        },
        "models": {
            "onnxruntime": {"sha256": key["ort"]},
            "vad": {"sha256": key["vad"]},
        },
    }
    streams, protocol = {}, {}
    for name, count in ARMS.items():
        path, side = captures[name], reports[name]
        require(
            side.keys() == SIDECAR
            and side["cache_sha256"] == CACHES[info["split"]]
            and binder.same(side["stored"], first["stored"]),
            "cache_identity",
        )
        policy = side["policy"].copy()
        if count:
            require(
                binder.same(policy.pop("guard_rejections", None), count),
                "pressure_marker",
            )
        events = read_events(path, cases, count)
        # Only the validated numeric trial marker is removed for the common
        # checker. It rejects any extra field, including a zero marker on A.
        binder.check_cache(side | {"policy": policy}, recipe, src, events, pins[path])
        if name != "original":
            require(
                all(
                    binder.same(e["trace"], streams["original"][k]["trace"])
                    for k, e in events.items()
                ),
                "trace_drift",
            )
        streams[name] = events
        protocol[name] = {
            "capture_sha256": pins[path],
            "sidecar_sha256": pins[sidecar(path)],
            "policy": side["policy"],
            **measure.capture_keys(events),
        }
    return streams, {
        "reader": src,
        "original_git": "7810e9b24e9b790b1ad163e628e3e95975b4a3a1",
        "bank": info,
        "cache_sha256": first["cache_sha256"],
        "requested": key,
        "stored": first["stored"],
        "arms": protocol,
    }


def execute(bank, output, captures, pins):
    original = captures["original"]
    require(
        bank.name in ORIGINAL
        and (pins[original], pins[sidecar(original)]) == ORIGINAL[bank.name],
        "unregistered_original",
    )
    src = source()
    cases, info = inputs.bank(bank)
    verify(pins)
    streams, protocol = load(cases, info, src, captures, pins)
    rows = [
        compare(case, {arm: streams[arm][k] for arm in ARMS})
        for k, case in cases.items()
    ]
    result = summarize(rows)
    require(src == source() and inputs.bank(bank)[1] == info, "changed_inputs")
    verify(pins)
    path = output / "cases.jsonl"
    write_rows(path, rows)
    require(binder.same(rows, list(recognize.indexed(path).values())), "changed_output")
    return {
        "state": "blocked" if result["control_drift_ids"] else "complete",
        "protocol": protocol,
        "protocol_sha256": fingerprint(protocol),
        "cases_sha256": exp.digest(path),
        "result": result,
    }


def main(argv=None):
    parser = exp.Parser(description=__doc__, allow_abbrev=False)
    parser.add_argument("bank", type=Path)
    parser.add_argument("output", type=Path)
    for name in ARMS:
        parser.add_argument(
            "--" + name,
            nargs=3,
            required=True,
            metavar=("CAPTURE", "SHA256", "SIDECAR_SHA256"),
        )
    args = parser.parse_args(argv)
    mask = os.umask(0o077)
    try:
        try:
            output, captures, pins = locate(args)
            output.mkdir(mode=0o700)
        except (Invalid, OSError, ValueError):
            print(
                "Se requieren rutas separadas y un destino nuevo fuera de Git.",
                file=sys.stderr,
            )
            return 2
        run = {
            "schema": SCHEMA,
            "state": "error",
            "scope": "synthetic_capture_only",
            "production_authorized_by_report": False,
            "actions_measured": False,
            "asr_measured": False,
            "timings_measured": False,
            "parakeet_weights_verified": False,
        }
        try:
            run.update(execute(args.bank, output, captures, pins))
        except Invalid as exc:
            run["error"] = exc.args[0]
        except (
            ValueError,
            OSError,
            TypeError,
            KeyError,
            IndexError,
            AttributeError,
            OverflowError,
            RecursionError,
            EOFError,
            wave.Error,
            subprocess.SubprocessError,
        ) as exc:
            run.update(error="invalid_or_missing_evidence", category=type(exc).__name__)
        with (output / "run.json").open("x", encoding="utf8") as f:
            json.dump(run, f, indent=2, sort_keys=True, allow_nan=False)
        print(run["state"], run.get("error", ""))
        return {"complete": 0, "blocked": 3, "error": 2}[run["state"]]
    finally:
        os.umask(mask)


if __name__ == "__main__":
    sys.exit(main())
