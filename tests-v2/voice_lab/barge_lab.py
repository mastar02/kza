"""Interrupción de voz con ONNX local, respuesta sintética y micrófono simulado."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import wave
from collections import defaultdict
from pathlib import Path

import corpus
import experiment as exp
import measure
from experiment import require

FRAME = corpus.FRAME
PER_MS = corpus.HZ // 1000
LEADS = (4, 16)
MIXES = ((0, 0), (200, 80), (200, 200), (700, 80), (700, 200))
SHORT = (6, 14, 9)
RUST = exp.ROOT / "crates/nexa-audiod/tests"
RUNNERS = [
    Path(__file__),
    RUST / "barge_lab.rs",
    RUST / "barge_lab/signal.rs",
    RUST / "barge_lab/playback.rs",
]
CARGO = [
    "cargo",
    "test",
    "--locked",
    "--offline",
    "-j1",
    "-p",
    "nexa-audiod",
    "--features",
    "hardware",
    "--test",
    "barge_lab",
    "--",
    "--ignored",
    "--exact",
    "synthetic_playback_interruption",
    "--test-threads",
    "1",
]


def make_plan(cases, full):
    """Pair the same answer and timing with a voice and a noise-only microphone."""
    phrase = corpus.phrases("tune").index(
        ("Y continuamos el programa después de la pausa", "none")
    )
    samples = []
    trials = []
    ids = {}

    def register(key):
        if key not in ids:
            row = cases[key]
            require(
                row["id"] == key
                and row["split"] == "tune"
                and row["onset"] // FRAME > max(LEADS)
                and row["end"] + 66 * FRAME <= row["samples"],
                "invalid_tune_context",
            )
            ids[key] = len(samples)
            samples.append(
                {k: row[k] for k in ("id", "sha256", "onset", "end", "samples")}
            )
        return ids[key]

    for voice, pick in enumerate(SHORT):
        answer = f"tune-{(voice + 1) % len(SHORT)}-{phrase:03}-0"
        require(
            not cases[answer]["request"] and not cases[answer]["named"],
            "invalid_playback_source",
        )
        reply = register(answer)
        for phrase_id in range(len(corpus.REQUESTS)) if full else [pick]:
            for distance in range(2):
                key = f"tune-{voice}-{phrase_id:03}-{distance}"
                require(
                    cases[key]["request"] and cases[key]["named"], "invalid_user_source"
                )
                source = register(key)
                for lead in LEADS:
                    for gain, delay in MIXES:
                        for user in (True, False):
                            trials.append(
                                {
                                    "source": source,
                                    "reply": reply,
                                    "lead": lead,
                                    "gain": gain,
                                    "delay_ms": delay,
                                    "user": user,
                                }
                            )
    return {"samples": samples, "trials": trials}


COUNTS = {"detected", "published", "dropped", "no_speech", "blocked"}
COVERAGE = {
    "samples",
    "retained",
    "leading_lost",
    "prefix_kept",
    "speech",
    "speech_kept",
    "unmatched_chunks",
}


def nat(value):
    return type(value) is int and value >= 0


def verify(sample, trial, r):
    """Reject mismatched, incomplete or unexpectedly verbose native results."""
    require(
        set(r)
        == COUNTS
        | {"stop_sample", "burst_us", "onnx_us", "leading_speech_cut", "coverage"}
        and all(nat(r[k]) for k in COUNTS)
        and type(r["leading_speech_cut"]) is bool,
        "invalid_result",
    )
    onset = sample["onset"]
    stop = r["stop_sample"]
    last = ((sample["end"] + FRAME - 1) // FRAME + 8) * FRAME
    start = (onset // FRAME - trial["lead"]) * FRAME
    require(
        stop is None or (nat(stop) and start < stop <= last and stop % FRAME == 0),
        "invalid_stop",
    )
    if stop is not None and stop > onset:
        require(
            nat(r["burst_us"]) and nat(r["onnx_us"]) and r["onnx_us"] <= r["burst_us"],
            "invalid_cost",
        )
    else:
        require(r["burst_us"] is None and r["onnx_us"] is None, "spurious_cost")
    c = r["coverage"]
    if not trial["user"]:
        require(c is None, "spurious_coverage")
        return
    span = sample["end"] - onset
    require(
        set(c) == COVERAGE
        and all(nat(n) for n in c.values())
        and c["samples"] == span
        and c["retained"] + c["leading_lost"] <= span
        and c["speech"] <= span
        and c["speech_kept"] <= min(c["speech"], c["retained"])
        and c["prefix_kept"] <= min(c["retained"], 4 * FRAME)
        and (r["published"] or (not c["retained"] and c["leading_lost"] == span)),
        "invalid_coverage",
    )


def rate(hits, n):
    return {"hits": hits, "n": n, "pct": round(100 * hits / n, 2) if n else None}


def describe(sample, r):
    at = r["stop_sample"]
    if at is None:
        state = "missed"
    elif at <= sample["onset"]:
        state = "early"
    elif at <= sample["end"]:
        state = "during"
    else:
        state = "late"
    return {
        "state": state,
        "audio_ms": (at - sample["onset"]) / PER_MS
        if state in ("during", "late")
        else None,
        **r,
    }


def publication_counts(rows):
    return {
        "trials": len(rows),
        "detected": sum(r["detected"] for r in rows),
        "published_once": sum(r["published"] == 1 for r in rows),
        "unpublished": sum(r["published"] == 0 for r in rows),
        "duplicate_trials": sum(r["published"] > 1 for r in rows),
        "excess_publications": sum(max(0, r["published"] - 1) for r in rows),
        "guarded_prefix": sum(r["leading_speech_cut"] for r in rows),
        "no_speech": sum(r["no_speech"] for r in rows),
        "dropped": sum(r["dropped"] for r in rows),
        "playback_blocked_frames": sum(r["blocked"] for r in rows),
    }


def summarize(pairs):
    users = [u for u, _ in pairs]
    negatives = [n for _, n in pairs]
    windows = [u["coverage"] for u in users]
    timed = [u for u in users if u["audio_ms"] is not None]
    controlled = sum(
        u["state"] == "during"
        and n["stop_sample"] is None
        and u["published"] == 1
        and n["published"] == 0
        for u, n in pairs
    )
    return {
        "user": publication_counts(users),
        "control": publication_counts(negatives),
        "stop": {
            k: sum(r["state"] == k for r in users)
            for k in ("early", "during", "late", "missed")
        },
        "control_interruptions": rate(
            sum(n["stop_sample"] is not None for n in negatives), len(pairs)
        ),
        "control_publications": sum(n["published"] for n in negatives),
        "during_with_single_publication_and_clean_control": rate(
            controlled, len(pairs)
        ),
        "audio_ms": measure.percentiles([r["audio_ms"] for r in timed]),
        "burst_to_receipt_ms": measure.percentiles(
            [r["burst_us"] / 1000 for r in timed]
        ),
        "onnx_ms": measure.percentiles([r["onnx_us"] / 1000 for r in timed]),
        "interval_retained": rate(
            sum(c["retained"] for c in windows), sum(c["samples"] for c in windows)
        ),
        "speech_retained": rate(
            sum(c["speech_kept"] for c in windows), sum(c["speech"] for c in windows)
        ),
        "prefix_320ms_retained": rate(
            sum(c["prefix_kept"] for c in windows),
            sum(min(4 * FRAME, c["samples"]) for c in windows),
        ),
        "leading_lost_ms": measure.percentiles(
            [c["leading_lost"] / PER_MS for c in windows]
        ),
        "unmatched_chunks": sum(c["unmatched_chunks"] for c in windows),
        "no_dry_vad": sum(c["speech"] == 0 for c in windows),
    }


def score(plan, native):
    groups = defaultdict(list)
    dry = {}
    reference = {}
    changed = defaultdict(list)
    pending = None
    for i, (trial, row) in enumerate(zip(plan["trials"], native, strict=True)):
        require(
            set(row) == {"index", "observed"}
            and nat(row["index"])
            and row["index"] == i,
            "mispaired_results",
        )
        sample = plan["samples"][trial["source"]]
        r = row["observed"]
        verify(sample, trial, r)
        if trial["user"]:
            require(pending is None, "missing_control")
            amount = r["coverage"]["speech"]
            require(
                dry.setdefault(trial["source"], amount) == amount,
                "changed_vad_denominator",
            )
            pending = describe(sample, r)
            continue
        require(
            pending is not None and trial == {**plan["trials"][i - 1], "user": False},
            "invalid_pair",
        )
        pair = (pending, r)
        pending = None
        distance = "near" if sample["id"].endswith("-0") else "far"
        echo = f"g{trial['gain']}_d{trial['delay_ms']}"
        lead = f"lead_{trial['lead'] * 80}"
        for key in ("all", echo, distance, lead, f"{distance}_{lead}_{echo}"):
            groups[key].append(pair)
        base = (trial["source"], trial["lead"])
        if trial["gain"] == 0:
            reference[base] = pair
        else:
            changed[echo].append((reference[base], pair))
    require(pending is None and groups, "incomplete_run")
    return {
        "groups": {key: summarize(pairs) for key, pairs in groups.items()},
        "vs_no_echo": {
            key: {
                "pairs": len(rows),
                "lost_timely_stops": sum(
                    a["state"] == "during" and b["state"] != "during"
                    for (a, _), (b, _) in rows
                ),
                "new_timely_stops": sum(
                    a["state"] != "during" and b["state"] == "during"
                    for (a, _), (b, _) in rows
                ),
                "lost_publications": sum(
                    a["published"] == 1 and b["published"] == 0
                    for (a, _), (b, _) in rows
                ),
                "new_control_interruptions": sum(
                    a["stop_sample"] is None and b["stop_sample"] is not None
                    for (_, a), (_, b) in rows
                ),
            }
            for key, rows in changed.items()
        },
    }


def run(a):
    require(not a.report.is_symlink() and not a.report.exists(), "existing_output")
    require(0.01 <= a.threshold <= 1.0, "invalid_threshold")
    bank, output = exp.outside(a.bank), exp.outside(a.report)
    require(not output.is_relative_to(bank), "output_inside_bank")
    version = exp.source()["git"]
    cases, identity = exp.validate_bank(bank)
    require(identity["split"] == "tune", "tune_only")
    plan = make_plan(cases, a.full)
    wake = (a.wake or a.models / "wakeword/nexa.onnx").absolute()
    files = {
        "wake": wake,
        "wake/mel": wake.with_name("melspectrogram.onnx"),
        "wake/embedding": wake.with_name("embedding_model.onnx"),
        "vad": (a.models / "vad/silero_vad.onnx").absolute(),
        "ort": a.ort.absolute(),
    }
    require(all(f.is_file() for f in files.values()), "missing_onnx_asset")
    stamps = exp.stamps(files)
    assets = exp.fingerprint(files)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        config = Path(tmp) / "plan.json"
        native = Path(tmp) / "results.jsonl"
        config.write_text(
            json.dumps(plan, sort_keys=True, allow_nan=False), encoding="utf8"
        )
        fingerprint = corpus.digest(config)
        env = exp.environment()
        env.update(
            NEXA_BARGE_BANK=str(bank),
            NEXA_BARGE_PLAN=str(config),
            NEXA_BARGE_RESULTS=str(native),
            NEXA_BARGE_THRESHOLD=str(a.threshold),
            NEXA_BARGE_VAD=str(files["vad"]),
            NEXA_BARGE_WAKE=str(wake),
            ORT_DYLIB_PATH=str(files["ort"]),
        )
        require(exp.invoke(CARGO, env) == 0, "barge_runner_failed")
        require(
            native.is_file()
            and not native.is_symlink()
            and corpus.digest(config) == fingerprint,
            "invalid_run",
        )
        with native.open(encoding="utf8") as f:
            metrics = score(plan, (json.loads(line) for line in f))
    require(
        exp.stamps(files) == stamps
        and exp.validate_bank(bank)[1] == identity
        and exp.source()["git"] == version,
        "changed_inputs",
    )
    report = {
        "schema": "nexa-synthetic-barge-v1",
        "production_authorized_by_report": False,
        "git": version,
        "bank": identity,
        "assets": assets,
        "threshold": a.threshold,
        "runner_sha256": {p.name: corpus.digest(p) for p in RUNNERS},
        "plan_sha256": fingerprint,
        "full": a.full,
        "models": "silero_oww_primary_cpu",
        "frame_ms": 80,
        "plan": plan,
        **metrics,
    }
    with output.open("x", encoding="utf8") as f:
        json.dump(report, f, sort_keys=True, allow_nan=False, separators=(",", ":"))
        f.write("\n")
    return metrics["groups"]["all"]


def main(argv=None):
    parser = exp.Parser(description=__doc__, allow_abbrev=False)
    parser.add_argument("bank", type=Path)
    parser.add_argument("models", type=Path)
    parser.add_argument("report", type=Path)
    parser.add_argument("--ort", type=Path, required=True)
    parser.add_argument("--wake", type=Path)
    parser.add_argument("--threshold", type=float, default=0.4)
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args(argv)
    previous = os.umask(0o077)
    try:
        data = run(args)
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
    print(json.dumps({"status": "measured", "all": data}, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
