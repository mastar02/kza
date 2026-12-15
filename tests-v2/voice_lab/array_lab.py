"""Ensayo sintético de selección de sala. Sólo admite el banco tune congelado."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import tempfile
import wave
from collections import Counter
from pathlib import Path

import corpus
import experiment as exp
from experiment import require

ROOMS = ("escritorio", "living", "cocina", "hall")
SEED = 20261215
FRAME = corpus.FRAME
RUST = exp.ROOT / "crates/nexa-audiod/tests/array_lab.rs"
CARGO = [
    "cargo",
    "test",
    "--locked",
    "--offline",
    "-j1",
    "-p",
    "nexa-audiod",
    "--test",
    "array_lab",
    "--",
    "--ignored",
    "--exact",
    "synthetic_array_election",
    "--test-threads",
    "1",
]


def profile(**changes):
    """Parameters are in role order, never hard-coded for one room."""
    return {
        "signal": [1000, 470, 270, 150],
        "gain": [1000] * 4,
        "delay": [0, 1, 2, 1],
        "wake": [5] * 4,
        "score": [740] * 4,
        "hit": None,
        "loss": None,
        "shared_noise": False,
        **changes,
    }


PROFILES = {
    "clear": profile(),
    "early_far": profile(wake=[7, 2, 5, 5], score=[680, 960, 720, 740]),
    "gain": profile(gain=[550, 1950, 1100, 1000]),
    "impact": profile(hit=1),
    "disconnected": profile(loss=0),
    "invalid_far": profile(signal=[1000, 0, 270, 150], hit=1),
    "tie": profile(signal=[1000] * 4, delay=[0] * 4, shared_noise=True),
    "quiet": profile(signal=[0] * 4),
}
# Expectations stay outside the native runner. A fallback cannot establish
# where a speaker was standing and must never count as correct localization.
TARGETS = {
    "clear": ("source", 0),
    "early_far": ("source", 0),
    "gain": ("source", 0),
    "impact": ("source", 0),
    "invalid_far": ("source", 0),
    "disconnected": ("fallback", 1),
    "tie": ("tie", None),
    "quiet": ("quiet", None),
}
COUNTERS = {
    "detected",
    "no_speech",
    "incomplete",
    "selected",
    "yielded",
    "published",
    "dropped",
    "recovered",
}
SIGNALS = {
    "frames",
    "trigger",
    "voice_frames",
    "voice_rms_ppm",
    "peak_rms_ppm",
    "background_rms_ppm",
}


def fixed(key):
    return int.from_bytes(
        hashlib.sha256(f"{SEED}/{key}".encode()).digest()[:4], "little"
    )


def make_plan(cases, full):
    keys = []
    for voice in range(len(corpus.VOICES["tune"])):
        available = sorted(
            (
                k
                for k, c in cases.items()
                if k.startswith(f"tune-{voice}-")
                and c["request"]
                and c["named"]
                and c["profile"] == "near"
            ),
            key=lambda k: (fixed(k), k),
        )
        require(available, "missing_tune_voice")
        keys.extend(available if full else available[:1])

    samples, trials = [], []
    for i, key in enumerate(keys):
        sample = {k: cases[key][k] for k in ("id", "sha256", "onset", "end", "samples")}
        require(
            sample["onset"] >= 16 * FRAME
            and sample["end"] + 66 * FRAME <= sample["samples"],
            "insufficient_context",
        )
        samples.append(sample)
        order = sorted(range(4), key=lambda role: fixed(f"{key}/{role}"))
        for name in PROFILES:
            for rotation in range(4):
                for release in [order, order[::-1]]:
                    trials.append(
                        {
                            "sample": i,
                            "profile": name,
                            "rotation": rotation,
                            "order": release,
                            "seed": fixed(key),
                        }
                    )
    return {"samples": samples, "profiles": PROFILES, "trials": trials}


def validate_publications(counts, events):
    require(set(counts) == set(ROOMS), "missing_channel")
    require(isinstance(events, list), "invalid_events")
    for event in events:
        require(
            set(event) == {"room", "recovered", "solo", "ambiguous"}
            and event["room"] in ROOMS
            and type(event["recovered"])
            is type(event["solo"])
            is type(event["ambiguous"])
            is bool
            and not (event["solo"] and (event["ambiguous"] or event["recovered"])),
            "invalid_event",
        )
    for room, w in counts.items():
        require(
            set(w) == COUNTERS and all(type(n) is int and n >= 0 for n in w.values()),
            "invalid_counter",
        )
        local = [e for e in events if e["room"] == room]
        require(
            w["published"] == len(local)
            and w["recovered"] == sum(e["recovered"] for e in local),
            "publication_mismatch",
        )


def validate(observation, trial, sample):
    """Never copy arbitrary native fields, names, transcripts or samples to the report."""
    require(
        set(observation) == {"counts", "publications", "signals"}, "invalid_observation"
    )
    counts, signals = observation["counts"], observation["signals"]
    require(set(counts) == set(signals) == set(ROOMS), "missing_channel")
    validate_publications(counts, observation["publications"])
    p = PROFILES[trial["profile"]]
    for i, room in enumerate(ROOMS):
        role = (i - trial["rotation"]) % 4
        s = signals[room]
        require(
            set(s) == SIGNALS and all(type(n) is int and n >= 0 for n in s.values()),
            "invalid_counter",
        )
        trigger = sample["onset"] // FRAME + p["delay"][role] + p["wake"][role]
        frames = trigger + 5 if p["loss"] == role else sample["samples"] // FRAME
        require(
            s["trigger"] == trigger
            and s["frames"] == frames
            and s["voice_frames"] <= frames
            and 0 < s["background_rms_ppm"] <= s["peak_rms_ppm"] <= 1_000_000
            and s["voice_rms_ppm"] <= s["peak_rms_ppm"],
            "invalid_signal",
        )
        require(bool(p["signal"][role]) == bool(s["voice_frames"]), "missing_stimulus")
    if p["shared_noise"]:
        require(all(s == signals[ROOMS[0]] for s in signals.values()), "unequal_tie")


def classify(trial, observed):
    kind, role = TARGETS[trial["profile"]]
    source = ROOMS[trial["rotation"]]
    target = None if role is None else ROOMS[(trial["rotation"] + role) % 4]
    winners = sorted(e["room"] for e in observed["publications"])
    if len(winners) > 1:
        result = "duplicate"
    elif kind == "quiet":
        result = "unexpected" if winners else "rejected"
    elif not winners:
        result = "lost"
    elif kind == "tie":
        result = "single"
    else:
        result = "correct" if winners == [target] else "wrong"
    return {
        "kind": kind,
        "origin": source if role is not None else None,
        "target": target,
        "result": result,
        "winners": winners,
        "observed": observed,
    }


def summarize(rows):
    """All eligible trials count in accuracy, including losses and duplicates."""
    categories = Counter(r["result"] for r in rows)
    n = sum(r["target"] is not None for r in rows)
    outcomes = [r["winners"] for r in rows]
    pairs = list(zip(outcomes[::2], outcomes[1::2], strict=True))
    return {
        "trials": len(rows),
        "selection": {
            "n": n,
            "hits": categories["correct"],
            "pct": round(100 * categories["correct"] / n, 2) if n else None,
        },
        "lost": categories["lost"],
        "wrong": categories["wrong"],
        "duplicate_trials": categories["duplicate"],
        "excess_publications": sum(max(0, len(w) - 1) for w in outcomes),
        "quiet_with_publication": sum(
            bool(r["winners"]) and r["kind"] == "quiet" for r in rows
        ),
        "tie_with_one_publication": categories["single"],
        "ambiguous_publications": sum(
            e["ambiguous"] for r in rows for e in r["observed"]["publications"]
        ),
        "tie_without_room_veto": sum(
            r["kind"] == "tie"
            and any(
                not (e["ambiguous"] or e["recovered"])
                for e in r["observed"]["publications"]
            )
            for r in rows
        ),
        "order_pairs": len(pairs),
        "order_changed": sum(a != b for a, b in pairs),
        "published_by_room": dict(Counter(room for w in outcomes for room in w)),
        "endpoints": {
            k: sum(w[k] for r in rows for w in r["observed"]["counts"].values())
            for k in sorted(COUNTERS)
        },
    }


def score(plan, native):
    results = []
    by_profile = {name: [] for name in PROFILES}
    by_kind = {kind: [] for kind, _ in TARGETS.values()}
    by_source = {name: [] for name in ROOMS}
    for i, (trial, record) in enumerate(zip(plan["trials"], native, strict=True)):
        require(
            set(record) == {"index", "observed"}
            and type(record["index"]) is int
            and record["index"] == i,
            "mispaired_results",
        )
        observed = record["observed"]
        validate(observed, trial, plan["samples"][trial["sample"]])
        if i % 2:
            require(
                observed["signals"] == results[-1]["observed"]["signals"],
                "perturbation_changed",
            )
        row = classify(trial, observed)
        results.append(row)
        by_profile[trial["profile"]].append(row)
        by_kind[row["kind"]].append(row)
        if row["kind"] == "source":
            by_source[row["origin"]].append(row)
    return {
        "by_profile": {k: summarize(rows) for k, rows in by_profile.items()},
        "by_kind": {k: summarize(rows) for k, rows in by_kind.items()},
        "by_source": {k: summarize(rows) for k, rows in by_source.items()},
        "results": results,
    }


def run(bank, output, full, group=False):
    require(not output.is_symlink() and not output.exists(), "existing_output")
    bank, output = exp.outside(bank), exp.outside(output)
    require(not output.is_relative_to(bank), "output_inside_bank")
    version = exp.source()["git"]
    cases, identity = exp.validate_bank(bank)
    require(identity["split"] == "tune", "tune_only")
    plan = make_plan(cases, full)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        config = Path(tmp) / "plan.json"
        result = Path(tmp) / "observed.jsonl"
        config.write_text(
            json.dumps(plan, sort_keys=True, allow_nan=False), encoding="utf8"
        )
        fingerprint = corpus.digest(config)
        env = exp.environment()
        env.update(
            NEXA_ARRAY_BANK=str(bank),
            NEXA_ARRAY_PLAN=str(config),
            NEXA_ARRAY_RESULTS=str(result),
            NEXA_ARRAY_RECOVERY="group" if group else "pair",
        )
        command = CARGO.copy()
        if group:
            pos = command.index("--test")
            command[pos:pos] = ["--features", "voice-lab"]
        require(exp.invoke(command, env) == 0, "array_runner_failed")
        require(
            corpus.digest(config) == fingerprint
            and result.is_file()
            and not result.is_symlink(),
            "invalid_run",
        )
        with result.open(encoding="utf8") as f:
            metrics = score(plan, (json.loads(line) for line in f))
    require(
        exp.validate_bank(bank)[1] == identity and exp.source()["git"] == version,
        "changed_inputs",
    )
    report = {
        "schema": "nexa-synthetic-array-v2",
        "production_authorized_by_report": False,
        "bank": identity,
        "git": version,
        "runner_sha256": {
            "rust": corpus.digest(RUST),
            "python": corpus.digest(Path(__file__)),
        },
        "plan_sha256": fingerprint,
        "seed": SEED,
        "rooms": ROOMS,
        "frame_ms": 80,
        "full": full,
        "recovery": "experimental_group" if group else "pair",
        "wake": "forced",
        "vad": "synthetic_source_energy",
        "plan": plan,
        **metrics,
    }
    with output.open("x", encoding="utf8") as f:
        json.dump(report, f, sort_keys=True, allow_nan=False, separators=(",", ":"))
        f.write("\n")
    return metrics["by_kind"]


def main(argv=None):
    parser = exp.Parser(description=__doc__, allow_abbrev=False)
    parser.add_argument("bank", type=Path)
    parser.add_argument("report", type=Path)
    parser.add_argument(
        "--full", action="store_true", help="Incluir las 51 órdenes near de tune."
    )
    parser.add_argument(
        "--group-recovery",
        action="store_true",
        help="Simular recuperación experimental entre tres o cuatro salas.",
    )
    parser.add_argument(
        "--onnx",
        nargs=4,
        metavar=("MODELS", "ORT", "VAD_SHA256", "ORT_SHA256"),
        help="Comparar cuatro salas con VAD Silero y detector primario en CPU.",
    )
    parser.add_argument(
        "--p12",
        type=Path,
        metavar="PROBE_ONNX",
        help="Simular competencia P12 a .90 con prioridad primaria en el mismo cuadro.",
    )
    parser.add_argument(
        "--reference",
        nargs=2,
        metavar=("REPORT_3E69", "SHA256"),
        help="Informe de referencia fijado, obligatorio sólo con --p12.",
    )
    args = parser.parse_args(argv)
    if bool(args.p12) != bool(args.reference) or (args.p12 and not args.onnx):
        parser.error("P12 requires --onnx and a paired reference")
    previous = os.umask(0o077)
    try:
        if args.onnx:
            import array_onnx

            data = array_onnx.run(
                args.bank,
                args.report,
                args.full,
                args.group_recovery,
                args.onnx,
                args.p12,
                args.reference,
            )
        else:
            data = run(args.bank, args.report, args.full, args.group_recovery)
    except (
        exp.Invalid,
        KeyboardInterrupt,
        OSError,
        ValueError,
        TypeError,
        LookupError,
        RuntimeError,
        EOFError,
        wave.Error,
        subprocess.SubprocessError,
    ) as exc:
        reason = (
            exc.args[0]
            if isinstance(exc, exp.Invalid)
            else "invalid_or_missing_evidence"
        )
        print(json.dumps({"status": "error", "reason": reason}), file=sys.stderr)
        return 2
    finally:
        os.umask(previous)
    message = {"status": "measured", "by_kind": data}
    if args.p12:
        message.update(
            simulation="hypothetical_competition_local_primary_priority_on_same_frame",
            rollout_eligible=False,
            production_authorized_by_report=False,
        )
    print(json.dumps(message, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
