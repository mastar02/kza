"""Verify three synthetic capture streams without opening any ASR or mock files."""

from __future__ import annotations

import re
from pathlib import Path

import experiment as exp
import measure
import rebind_reads as binder
import recognize
from ablate_transcript import fingerprint
from experiment import require

METHODS = ("current", "h90", "subordinate")
COUNTERS = ("detected", "selected", "dropped", "guard", "no_speech", "incomplete")
FRAME = 1280
RESOLUTIONS = set(
    "primary_crossing bank_crossing no_prior_vad overlap unanchored_probe "
    "needs_terminal_certificate continued digital_blank final_voice quiet_prefix "
    "no_endpoint_in_window insufficient_tail no_endpoint no_probe".split()
)
EVENT = set(COUNTERS) | set(
    "id sha256 frames trace threshold clips peak secondary max_wake_ms".split()
)
CLIP = set(
    "start end kind score rms solo shadow shadow_ms leading_speech_cut command_tail".split()
)


def source():
    src = binder.source()
    for key in (
        "tests-v2/voice_lab/bridge_proof.py",
        "tests-v2/voice_lab/bridge_proof_inputs.py",
        "tests-v2/voice_lab/BRIDGE_PROOF.md",
        "crates/nexa-audiod/tests/voice_lab/probe_input.rs",
        "crates/nexa-audiod/src/runtime.rs",
        "crates/nexa-audiod/src/runtime/lab_probe.rs",
        "crates/nexa-audiod/src/command_tail.rs",
    ):
        src["runners"][key] = exp.digest(exp.ROOT / key)
    return src


def locate(args):
    pins = {}
    captures = {}
    for name in METHODS:
        path, digest, sidecar = getattr(args, name)
        p = Path(path)
        captures[name] = p
        pins[p] = digest
        pins[Path(path + ".cache.json")] = sidecar
    if args.causal:
        pins[Path(args.causal[0])] = args.causal[1]
    require(
        len(set(p.resolve() for p in pins)) == 6 + int(bool(args.causal)),
        "overlapping_files",
    )
    return captures, pins


def check_pins(pins):
    for path, pin in pins.items():
        require(
            not path.is_symlink()
            and exp.outside(path).is_file()
            and exp.digest(path) == pin,
            "invalid_pin",
        )


def bank(path):
    require(
        not path.is_symlink()
        and path.name in ("tune", "guard", "holdout")
        and not (path / "manifest.jsonl").is_symlink()
        and exp.digest(exp.outside(path) / "manifest.jsonl") == binder.BANKS[path.name],
        "unregistered_bank",
    )
    cases, info = exp.validate_bank(path)
    require(
        info["split"] == path.name
        and info["manifest_sha256"] == binder.BANKS[path.name],
        "changed_bank",
    )
    return cases, info


def validate_events(events, cases):
    require(list(events) == list(cases), "case_order")
    for key, e in events.items():
        frames = e["frames"]
        require(
            e.keys() == EVENT
            and type(frames) is int
            and frames > 0
            and frames * FRAME == cases[key]["samples"]
            and e["sha256"] == cases[key]["sha256"]
            and all(type(e[k]) is int and 0 <= e[k] <= frames for k in COUNTERS)
            and type(e["clips"]) is list
            and len(e["clips"]) <= e["selected"] <= e["detected"]
            and type(e["trace"]) is list
            and len(e["trace"]) == frames
            and all(
                type(t) is list
                and len(t) == 3
                and all(binder.timing(x) and x <= 1 for x in t[:2])
                for t in e["trace"]
            ),
            "bad_capture",
        )
        for c in e["clips"]:
            require(
                c.keys() == CLIP
                and all(
                    type(c[k]) is int for k in ("start", "end", "kind", "shadow_ms")
                )
                and 0 <= c["start"] < c["end"] <= frames * FRAME
                and c["start"] % FRAME == 0
                and c["kind"] in (1, 5)
                and 0 <= c["shadow_ms"] < 2**32
                and isinstance(c["shadow"], str)
                and c["command_tail"] in measure.TAIL_STATES
                and all(type(c[k]) is bool for k in ("solo", "leading_speech_cut"))
                and all(binder.timing(c[k]) and c[k] <= 1 for k in ("score", "rms")),
                "bad_clip",
            )
    # Check maxima and trace timings. Do not use this helper's content
    # projection for the comparison: it deliberately omits the new guards.
    binder.stable_capture(events)


def load(captures, pins, src, cases, info):
    reports = {
        k: exp.read_json(Path(str(p) + ".cache.json")) for k, p in captures.items()
    }
    # The pinned current sidecar is the hardware/model anchor. All other
    # requests must match it exactly except for requesting the recorded P12.
    key = reports["current"]["requested"]
    require(
        all(re.fullmatch("[0-9a-f]{64}", key[f]) for f in ("ort", "vad"))
        and isinstance(key["arch"], str)
        and bool(key["arch"]),
        "model_identity",
    )
    reference = {
        "bank": info,
        "dependencies": {"arch": key["arch"]},
        "models": {
            "onnxruntime": {"sha256": key["ort"]},
            "vad": {"sha256": key["vad"]},
        },
    }
    result = {}
    protocol = {}
    for name, path in captures.items():
        side = reports[name]
        require(
            side["cache_sha256"] == reports["current"]["cache_sha256"]
            and binder.same(side["stored"], key | {"probe": binder.PROBE}),
            "different_cache",
        )
        if name == "subordinate":
            # Only this exact opt-in marker is removed for the common validator.
            policy = side["policy"].copy()
            require(policy.pop("probe_subordinate", None) is True, "not_subordinate")
            side = side | {"policy": policy}
        events = recognize.indexed(path)
        validate_events(events, cases)
        recipe = reference | {
            "capture": dict(
                threshold=0.4,
                primary_only=False,
                custom_wake=False,
                probe_min=None if name == "current" else 0.90,
            )
        }
        binder.check_cache(side, recipe, src, events, pins[path])
        result[name] = events
        protocol[name] = {
            "capture_sha256": pins[path],
            "sidecar_sha256": pins[Path(str(path) + ".cache.json")],
            "policy": reports[name]["policy"],
            **measure.capture_keys(events),
        }
    protocol["cache_sha256"] = reports["current"]["cache_sha256"]
    protocol["stored"] = reports["current"]["stored"]
    return result, protocol


def first_probe(ordinary, h90):
    return next(
        (
            i
            for i, ((_, b, _), (_, m, _)) in enumerate(
                zip(ordinary["trace"], h90["trace"], strict=True)
            )
            if m > b and m >= binder.PROBE_MIN
        ),
        None,
    )


def predictions(args, cases, streams):
    if not args.causal:
        return {}
    proof = recognize.indexed(Path(args.causal[0]))
    require(list(proof) == list(cases), "causal_grid")
    result = {}
    for k, p in proof.items():
        require(
            p["sha256"] == cases[k]["sha256"]
            and p["request"] is cases[k]["request"]
            and p["action"] is cases[k]["action"]
            and all(
                p[name]["event_sha256"] == fingerprint(streams[name][k])
                and binder.same(p[name]["publications"], len(streams[name][k]["clips"]))
                for name in ("current", "h90")
            ),
            "causal_pair",
        )
        # Both archived report revisions have this field. Ignore the scoring
        # of the receipt, including whether a simulated action succeeded.
        audit = p["audit"]
        d = p["resolution"]
        require(
            d["reason"] in RESOLUTIONS
            and type(d["frame"]) is int
            and 0 <= d["frame"] < streams["h90"][k]["frames"],
            "causal_resolution",
        )
        ready = d["reason"] in ("quiet_prefix", "needs_terminal_certificate")
        clips = streams["h90"][k]["clips"]
        if ready:
            require(
                clips
                and clips[0]["kind"] == 5
                and type(d["endpoint"]) is int
                and type(d["first_probe"]) is int
                and d["first_probe"]
                == first_probe(streams["current"][k], streams["h90"][k])
                and (d["endpoint"] + 1) * FRAME == clips[0]["end"]
                and d["frame"] == d["endpoint"] + 24 < streams["h90"][k]["frames"]
                and audit["terminal_tail"] == clips[0]["command_tail"],
                "causal_close",
            )
        offered = ready and clips[0]["solo"] and clips[0]["command_tail"] == "quiet"
        require(audit["conditional"] is offered, "causal_terminal")
        result[k] = offered
    return result
