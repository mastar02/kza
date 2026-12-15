"""One native ONNX trace per distinct synthetic mixture. No ASR or home services."""

import hashlib
import json
import re
import struct
import tempfile
from pathlib import Path

import array_lab as lab
import array_onnx_score as metrics
import array_onnx_p12 as probe
import experiment as exp
import rebind_reads as binder
from experiment import require

PREREGISTRATION = "ffd8da7cb4be067b2236f15135c4ab8d80ac7730"
WAKE = ("nexa.onnx", "melspectrogram.onnx", "embedding_model.onnx")
VAD = "vad/silero_vad.onnx"
SHA = re.compile("[0-9a-f]{64}")


def source():
    state = exp.source()
    crate = lab.RUST.parents[1]
    files = [
        lab.RUST,
        lab.RUST.with_suffix("") / "measured.rs",
        lab.RUST.with_suffix("") / "measured" / "witness.rs",
        crate / "Cargo.toml",
        *(crate / "src").rglob("*.rs"),
        *(
            exp.LAB / name
            for name in (
                "array_lab.py",
                "array_onnx.py",
                "array_onnx_score.py",
                "array_onnx_p12.py",
                "array_onnx.md",
                "rebind_reads.py",
                "ctc_crops.py",
                "initial_ctc.py",
            )
        ),
    ]
    for path in files:
        state["runners"][path.relative_to(exp.ROOT).as_posix()] = exp.digest(path)
    return state


def verify(bank, models, ort, vad_sha, ort_sha):
    require(
        exp.digest(bank / "manifest.jsonl") == binder.BANKS["tune"], "unregistered_tune"
    )
    cases, identity = exp.validate_bank(bank)
    require(
        identity["split"] == "tune"
        and identity["manifest_sha256"] == binder.BANKS["tune"],
        "tune_only",
    )
    files = {str(Path("wakeword") / p): models / "wakeword" / p for p in WAKE}
    files.update(vad=models / VAD, onnxruntime=ort)
    pins = {key: exp.digest(exp.outside(path)) for key, path in files.items()}
    require(
        [pins["wakeword/" + p] for p in WAKE] == binder.PRIMARY
        and pins["vad"] == vad_sha
        and pins["onnxruntime"] == ort_sha,
        "model_mismatch",
    )
    return cases, identity, pins


def probability(bits):
    require(type(bits) is int and 0 <= bits < 2**32, "invalid_bits")
    value = struct.unpack("<f", struct.pack("<I", bits))[0]
    require(0 <= value <= 1, "invalid_probability")
    return value


def timing(vad, scores, high):
    above = [i for i, x in enumerate(high) if x]
    return dict(
        frames=len(vad),
        primary_frames=len(above),
        crossings=sum(i == 0 or not high[i - 1] for i in above),
        first_frame=above[0] if above else None,
        scores_sha256=hashlib.sha256(
            b"".join(struct.pack("<II", v, p) for v, p in zip(vad, scores, strict=True))
        ).hexdigest(),
    )


def traces(records, p12=False):
    cache = {}
    for row in records:
        key = row["pcm_sha256"]
        vad, primary = row["vad"], row["primary"]
        require(
            set(row)
            == ({"pcm_sha256", "vad", "primary"} | ({"probe"} if p12 else set()))
            and SHA.fullmatch(key)
            and key not in cache
            and type(vad) is type(primary) is list
            and 0 < len(vad) == len(primary),
            "invalid_trace",
        )
        high = [probability(value) >= binder.THRESHOLD for value in primary]
        cache[key] = timing(vad, primary, high) | dict(
            vad_frames=sum(probability(x) >= 0.5 for x in vad),
        )
        if p12:
            extra = row["probe"]
            require(type(extra) is list and len(extra) == len(vad), "probe_length")
            active = [probability(value) >= binder.PROBE_MIN for value in extra]
            combined = [
                q if h and not p else v
                for q, h, p, v in zip(extra, active, high, primary, strict=True)
            ]
            cache[key]["p12"] = probe.acoustic(
                high,
                active,
                timing(vad, extra, active),
                timing(
                    vad, combined, [p or h for p, h in zip(high, active, strict=True)]
                ),
            )
    return cache


def identity(t, role, frames):
    """The mix does not depend on programmed detector time, except for a hit or loss."""
    p = lab.PROFILES[t["profile"]]
    noise = (t["seed"] + (0 if p["shared_noise"] else role)) % 2**32
    return (
        t["sample"],
        frames,
        max(1, noise),
        p["signal"][role],
        p["gain"][role],
        p["delay"][role] if p["signal"][role] else 0,
        p["wake"][role] + p["delay"][role] if p["hit"] == role else None,
    )


def analyze(plan, native, cache, reference=None):
    names = probe.ARMS if reference else metrics.ARMS
    rows, mixtures = [], {}
    for i, (t, row) in enumerate(zip(plan["trials"], native, strict=True)):
        raw = row["observed"]
        require(
            set(row) == {"index", "observed"}
            and type(row["index"]) is int
            and row["index"] == i
            and set(raw) == {"arms", "pcm"}
            and set(raw["arms"]) == set(names)
            and type(raw["pcm"]) is list
            and len(raw["pcm"]) == 4,
            "wrong_observation",
        )
        keys = raw["pcm"]
        require(all(k in cache for k in keys), "missing_trace")
        per_role = [cache[k] for k in keys]
        for role, (key, trace) in enumerate(zip(keys, per_role, strict=True)):
            slot = identity(t, role, trace["frames"])
            require(mixtures.setdefault(slot, key) == key, "mixture_changed")
        sample = plan["samples"][t["sample"]]
        common = raw["arms"][names[0]]["signals"]
        arms = {}
        for name in names:
            observation = raw["arms"][name].copy()
            measured = (
                probe.applied(t, name, per_role, observation) if reference else per_role
            )
            lab.validate(observation, t, sample)
            require(observation["signals"] == common, "arm_changed_mixture")
            arms[name] = metrics.annotate(t, sample, name, observation, measured)
        if i % 2:
            require(rows[-1]["reference_levels"] == common, "order_changed_mixture")
        rows.append(dict(index=i, pcm_sha256=keys, arms=arms, reference_levels=common))
    require(set(mixtures.values()) == set(cache), "unused_trace")
    if reference:
        probe.check_primary(reference, rows, cache)
        summary = probe.summarize(plan, rows, cache)
    else:
        summary = metrics.summarize(plan, rows)
    return dict(
        **summary,
        results=rows,
        trace_summary=dict(
            distinct_mixtures=len(cache),
            frames_inferred=sum(s["frames"] for s in cache.values()),
            room_replays=len(rows) * len(names) * 4,
            observations=cache,
        ),
    )


def invoke(plan, models, ort, bank, group, tmp, extra=None, *, witness=None):
    config = tmp / "plan.json"
    output = tmp / "observed.jsonl"
    trace_path = tmp / "trace.jsonl"
    config.write_text(
        json.dumps(plan, sort_keys=True, allow_nan=False), encoding="utf8"
    )
    fingerprint = exp.digest(config)
    env = exp.environment()
    env.update(
        NEXA_ARRAY_BANK=str(bank),
        NEXA_ARRAY_PLAN=str(config),
        NEXA_ARRAY_RESULTS=str(output),
        NEXA_ARRAY_TRACES=str(trace_path),
        NEXA_ARRAY_MODELS=str(models),
        NEXA_ARRAY_RECOVERY="group" if group else "pair",
        ORT_DYLIB_PATH=str(ort),
    )
    if extra:
        env["NEXA_ARRAY_PROBE"] = str(extra["head"])
    if witness is not None:
        require(extra and not group, "witness_needs_paired_probe")
        env["NEXA_ARRAY_WITNESS"] = "sustained-v1"
    command = lab.CARGO.copy()
    pos = command.index("--test")
    command[pos:pos] = ["--features", "hardware,voice-lab" if group else "hardware"]
    command[command.index("synthetic_array_election")] = "synthetic_array_onnx"
    require(exp.invoke(command, env) == 0, "array_onnx_runner_failed")
    require(
        exp.digest(config) == fingerprint
        and all(p.is_file() and not p.is_symlink() for p in (output, trace_path)),
        "invalid_run",
    )
    with trace_path.open(encoding="utf8") as f:
        cache = traces((json.loads(line) for line in f), bool(extra))
    with output.open(encoding="utf8") as f:
        rows = (json.loads(line) for line in f)
        result = analyze(
            plan,
            rows if witness is None else map(witness, rows),
            cache,
            extra["reference"] if extra else None,
        )
    return dict(
        plan_sha256=fingerprint,
        trace_sha256=exp.digest(trace_path),
        observations_sha256=exp.digest(output),
        **result,
    )


def run(bank, output, full, group, onnx, p12=None, reference=None):
    models, ort, vad_sha, ort_sha = onnx
    require(not output.is_symlink() and not output.exists(), "existing_output")
    bank, output, models, ort = (
        exp.outside(Path(p)) for p in (bank, output, models, ort)
    )
    require(
        not any(output.is_relative_to(p) for p in (bank, models, ort)),
        "output_inside_inputs",
    )
    src = source()
    cases, identity, pins = verify(bank, models, ort, vad_sha, ort_sha)
    plan = lab.make_plan(cases, full)
    require(bool(p12) == bool(reference), "probe_reference_required")
    extra = (
        probe.configure(p12, reference, plan, identity, pins, group, full)
        if p12
        else None
    )
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        result = invoke(plan, models, ort, bank, group, Path(tmp), extra)
    require(
        verify(bank, models, ort, vad_sha, ort_sha)[1:] == (identity, pins)
        and source() == src,
        "changed_inputs",
    )
    run = dict(
        schema="nexa-synthetic-array-onnx-v1",
        production_authorized_by_report=False,
        actions_measured=False,
        service_latency_measured=False,
        asr_measured=False,
        preregistration=PREREGISTRATION,
        source=src,
        bank=identity,
        models=pins,
        provider="cpu",
        threshold_f32=binder.THRESHOLD,
        seed=lab.SEED,
        rooms=lab.ROOMS,
        frame_ms=80,
        full=full,
        recovery="experimental_group" if group else "pair",
        plan=plan,
        **result,
    )
    if extra:
        run.update(probe.metadata(extra))
    with output.open("x", encoding="utf8") as out:
        json.dump(run, out, sort_keys=True, allow_nan=False, separators=(",", ":"))
        out.write("\n")
    return {
        group: {
            arm: values["selection"]
            | dict(
                no_mic_crossed=values["no_mic_crossed"],
                lost=values["lost"],
                wrong=values["wrong"],
                duplicates=values["duplicate_trials"],
                ambiguous=values["ambiguous_publications"],
                quiet=values["quiet_with_publication"],
                tie_without_veto=values["tie_without_room_veto"],
            )
            for arm, values in data["arms"].items()
        }
        for group, data in result["by_kind"].items()
    }
