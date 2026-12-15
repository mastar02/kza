"""Controles acústicos en cuatro salas sintéticas con dos orígenes independientes."""

import json
import os
import subprocess
import sys
import tempfile
import wave
from pathlib import Path

import array_controls_plan as grid
import array_controls_score as score
import array_lab as lab
import array_onnx as core
import array_onnx_p12 as probe
import experiment as exp
import rebind_reads as binder
from experiment import require

PROTOCOL = "a831e31936f5eeedad9fefff9e3315149efbfb79"


def source():
    state = core.source()
    files = [
        lab.RUST.with_suffix("") / "controls.rs",
        *(
            exp.LAB / p
            for p in (
                "array_controls.py",
                "array_controls_score.py",
                "array_controls_plan.py",
                "array_controls.md",
            )
        ),
    ]
    for path in files:
        state["runners"][path.relative_to(exp.ROOT).as_posix()] = exp.digest(path)
    return state


def verify(bank, guard, models, ort, vad_sha, ort_sha, head):
    tune, first, pins = core.verify(bank, models, ort, vad_sha, ort_sha)
    require(
        exp.digest(guard / "manifest.jsonl") == binder.BANKS["guard"],
        "unregistered_guard",
    )
    negatives, second = exp.validate_bank(guard)
    require(
        second["split"] == "guard"
        and second["manifest_sha256"] == binder.BANKS["guard"]
        and tune.keys().isdisjoint(negatives),
        "guard_only",
    )
    pins["probe"] = probe.pins(head)
    require(pins["probe"] == binder.PROBE, "unregistered_probe")
    return tune | negatives, dict(tune=first, guard=second), pins


def levels(row, label, role, seen):
    require(
        set(row) == {"a", "b", "noise", "mixed", "preclip_peak_ppm"},
        "control_signal_keys",
    )
    group = label["group"]
    for kind, key in (
        ("a", label["control"]),
        ("b", label["media"]),
        ("noise", group),
        ("mixed", None),
    ):
        stats = row[kind]
        if key is None and kind != "mixed":
            require(stats is None, "unexpected_origin")
            continue
        require(
            type(stats) is dict
            and set(stats) == {"sha256", "rms_ppm", "peak_ppm", "saturated"}
            and core.SHA.fullmatch(stats["sha256"])
            and all(type(stats[k]) is int for k in ("rms_ppm", "peak_ppm", "saturated"))
            and 0 < stats["rms_ppm"] <= stats["peak_ppm"] <= 1_000_000
            and 0 <= stats["saturated"] <= label["frames"] * lab.FRAME
            and (not stats["saturated"] or stats["peak_ppm"] == 1_000_000),
            "control_signal_stats",
        )
        if kind == "noise":
            require(stats["rms_ppm"] == stats["peak_ppm"] == 2000, "wrong_noise_floor")
        if kind in ("a", "b"):
            relative = role if kind == "a" else (role + 2) % 4
            limit = grid.PROFILE["signal"][relative] * (1000 if kind == "a" else 750)
            require(stats["peak_ppm"] <= limit, "invalid_source_gain")
        if kind != "mixed":
            # Every pair must share the same origin contributions at each mic.
            identity = (group, role, kind, key)
            require(seen.setdefault(identity, stats) == stats, "changed_contribution")
    peak = row["preclip_peak_ppm"]
    require(
        type(peak) is int
        and 0 < peak <= 1_752_000
        and row["mixed"]["peak_ppm"] == min(peak, 1_000_000)
        and (peak <= 1_000_000 or row["mixed"]["saturated"] > 0),
        "inconsistent_saturation",
    )
    return row["mixed"]["sha256"]


def analyze(plan, labels, observed, cache):
    rows = []
    seen = {}
    used = set()
    for i, (scene, label, row) in enumerate(
        zip(plan["scenes"], labels, observed, strict=True)
    ):
        require(
            set(row) == {"scene", "levels", "trials"}
            and type(row["scene"]) is int
            and row["scene"] == i
            and len(row["levels"]) == 4
            and len(row["trials"]) == 8,
            "invalid_control_scene",
        )
        pcm = [
            levels(channel, label, role, seen)
            for role, channel in enumerate(row["levels"])
        ]
        require(len(set(pcm)) == 4 and set(pcm) <= cache.keys(), "unbound_control_pcm")
        used.update(pcm)
        per_role = [cache[key] for key in pcm]
        raw_p12 = any(t["p12"]["head"]["first_frame"] is not None for t in per_role)
        trials = []
        for t, v in zip(scene["trials"], row["trials"], strict=True):
            require(
                set(v) == {"rotation", "order", "pcm", "arms"}
                and v["pcm"] == pcm
                and set(v["arms"]) == set(probe.ARMS)
                and type(v["rotation"]) is int
                and v["rotation"] == t["rotation"]
                and v["order"] == t["order"]
                and all(type(x) is int for x in v["order"]),
                "unpaired_control_trial",
            )
            arms = {
                name: score.arm(
                    scene, plan["samples"], t, name, v["arms"][name], per_role
                )
                for name in probe.ARMS
            }
            trials.append(
                dict(
                    rotation=t["rotation"], order=t["order"], raw_p12=raw_p12, arms=arms
                )
            )
        rows.append(dict(scene=i, label=label, levels=row["levels"], trials=trials))
    require(used == cache.keys(), "unused_control_trace")
    return dict(
        summary=score.summarize(rows),
        results=rows,
        trace_summary=dict(
            distinct_mixtures=len(cache),
            frames_inferred=sum(s["frames"] for s in cache.values()),
            observations=cache,
        ),
    )


def invoke(plan, labels, bank, guard, models, ort, head, group, tmp):
    config = tmp / "plan.json"
    output = tmp / "observed.jsonl"
    traces = tmp / "trace.jsonl"
    config.write_text(
        json.dumps(plan, sort_keys=True, allow_nan=False), encoding="utf8"
    )
    fingerprint = exp.digest(config)
    env = exp.environment()
    env.update(
        NEXA_ARRAY_BANK=str(bank),
        NEXA_ARRAY_GUARD=str(guard),
        NEXA_ARRAY_PLAN=str(config),
        NEXA_ARRAY_RESULTS=str(output),
        NEXA_ARRAY_TRACES=str(traces),
        NEXA_ARRAY_MODELS=str(models),
        NEXA_ARRAY_PROBE=str(head),
        NEXA_ARRAY_RECOVERY="group" if group else "pair",
        ORT_DYLIB_PATH=str(ort),
    )
    command = lab.CARGO.copy()
    pos = command.index("--test")
    command[pos:pos] = ["--features", "hardware,voice-lab" if group else "hardware"]
    command[command.index("synthetic_array_election")] = "synthetic_array_controls"
    require(exp.invoke(command, env) == 0, "array_controls_runner_failed")
    require(
        exp.digest(config) == fingerprint
        and all(p.is_file() and not p.is_symlink() for p in (output, traces)),
        "invalid_control_run",
    )
    with traces.open(encoding="utf8") as f:
        cache = core.traces((json.loads(line) for line in f), True)
    with output.open(encoding="utf8") as f:
        result = analyze(plan, labels, (json.loads(line) for line in f), cache)
    return dict(
        plan_sha256=fingerprint,
        trace_sha256=exp.digest(traces),
        observations_sha256=exp.digest(output),
        **result,
    )


def run(bank, guard, output, full, group, onnx, p12):
    models, ort, vad_sha, ort_sha = onnx
    require(not output.is_symlink() and not output.exists(), "existing_output")
    bank, guard, output, models, ort = (
        exp.outside(Path(p)) for p in (bank, guard, output, models, ort)
    )
    head = exp.outside(p12.parent) / p12.name
    require(
        not any(
            output.is_relative_to(p) for p in (bank, guard, models, ort, head.parent)
        ),
        "output_inside_inputs",
    )
    src = source()
    inputs = bank, guard, models, ort, vad_sha, ort_sha, head
    cases, identities, pins = verify(*inputs)
    plan, labels = grid.make(cases, full)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        result = invoke(plan, labels, bank, guard, models, ort, head, group, Path(tmp))
    require(
        verify(*inputs)[1:] == (identities, pins) and source() == src, "changed_inputs"
    )
    report = dict(
        schema="nexa-synthetic-array-controls-v1",
        production_authorized_by_report=False,
        rollout_eligible=False,
        service_secondary_policy=False,
        actions_measured=False,
        asr_measured=False,
        service_latency_measured=False,
        domestic_rate=False,
        simulation="hypothetical_competition_local_simultaneous_primary_priority",
        preregistration=PROTOCOL,
        source=src,
        banks=identities,
        models=pins,
        provider="cpu",
        threshold_f32=binder.THRESHOLD,
        p12_threshold_f32=binder.PROBE_MIN,
        seed=lab.SEED,
        rooms=lab.ROOMS,
        frame_ms=80,
        full=full,
        recovery="experimental_group" if group else "pair",
        plan=plan,
        **result,
    )
    with output.open("x", encoding="utf8") as f:
        json.dump(report, f, sort_keys=True, allow_nan=False, separators=(",", ":"))
        f.write("\n")
    return dict(
        scenes=result["summary"]["scenes"],
        replays=result["summary"]["four_room_replays"],
        mixtures=result["trace_summary"]["distinct_mixtures"],
        report_sha256=exp.digest(output),
    )


def main(argv=None):
    parser = exp.Parser(description=__doc__, allow_abbrev=False)
    parser.add_argument("bank", type=Path, metavar="TUNE")
    parser.add_argument("guard", type=Path, metavar="GUARD")
    parser.add_argument("report", type=Path)
    parser.add_argument(
        "--onnx",
        nargs=4,
        required=True,
        metavar=("MODELS", "ORT", "VAD_SHA256", "ORT_SHA256"),
    )
    parser.add_argument("--p12", type=Path, required=True, metavar="PROBE_ONNX")
    parser.add_argument(
        "--full", action="store_true", help="Incluir las 89 frases de control."
    )
    parser.add_argument(
        "--group-recovery",
        action="store_true",
        help="Simular recuperación experimental entre tres o cuatro salas.",
    )
    args = parser.parse_args(argv)
    previous = os.umask(0o077)
    try:
        stats = run(
            args.bank,
            args.guard,
            args.report,
            args.full,
            args.group_recovery,
            args.onnx,
            args.p12,
        )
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
        print(json.dumps(dict(status="error", reason=reason)), file=sys.stderr)
        return 2
    finally:
        os.umask(previous)
    print(json.dumps(dict(status="measured", **stats)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
