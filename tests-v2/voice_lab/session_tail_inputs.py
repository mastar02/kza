"""Pair a complete native WAV with one authenticated ASR script or leave it out."""

from pathlib import Path

import experiment as exp
import flow_pairs_score as geometry
import island_reads_inputs as files
import measure
import paced_brain_inputs as old
import paced_tail as tail
import paired_brain_io as proof
import session_inputs as sessions
from ablate_transcript import fingerprint
from bridge_proof_inputs import CLIP, COUNTERS, METHODS, check_pins
from experiment import require
from rebind_reads import same

BRAIN = "42de9000d7226b76097ccf8d4ddc6bc1fd0236809a69ccbdbd87e0d9350de04a"
ORIGIN = "c90f63b74703cb3840de2bd47424aa4ee0ba1b39"
ARMS = {"late": -1, "250": 1}


def prepare(brain, args):
    root = exp.outside(brain)
    dest = exp.outside(args.output)
    require(
        not brain.is_symlink()
        and not root.is_relative_to(dest)
        and not dest.is_relative_to(root),
        "overlap",
    )
    return tail.prepare(args)


def archive(brain, p, pins):
    path = brain / "run.json"
    archive_pins = {path: BRAIN}
    check_pins(archive_pins)
    run = files.read_object(path)
    orig = run["protocol"]
    require(
        run["schema"] == "nexa-synthetic-paced-brain-v1"
        and run["scope"] == "synthetic_pairs_only"
        and run["state"] == "complete"
        and run["production_authorized_by_report"] is False
        and run["source"]["git"] == ORIGIN
        and run["source"]["dirty"] is False
        and run["protocol_sha256"] == fingerprint(orig)
        and orig["source_git"] == p["prior_git"]
        and orig["flow_run_sha256"] == p["prior_run_sha256"]
        and orig["flow_cases_sha256"] == p["prior_cases_sha256"]
        and fingerprint(orig["flow"]) == p["prior_protocol_sha256"]
        and orig["runner_sha256"] == old.RUNNER
        and same(orig["options"], files.OPTIONS)
        and set(orig["methods"]) == set(METHODS),
        "wrong_asr_archive",
    )
    for m, binding in orig["methods"].items():
        require(
            all(
                binding[k] == orig["flow"][m][k]
                for k in ("capture_sha256", "sidecar_sha256")
            ),
            "unbound_asr",
        )
        name = f"{m}.decisions.jsonl"
        archive_pins[brain / name] = run["artifacts"][name]
    files.merge_pins(pins, archive_pins.items())
    check_pins(archive_pins)
    return dict(
        run_sha256=BRAIN,
        git=ORIGIN,
        protocol_sha256=run["protocol_sha256"],
        methods=orig["methods"],
        decisions_sha256={m: pins[brain / f"{m}.decisions.jsonl"] for m in METHODS},
    )


def exclusion(earlier, current):
    """Require the full ordered sequence, including native multiplicity."""
    if len(earlier) != len(current):
        return "count"
    for reason, fields in (
        ("geometry", tail.score.BOUNDS),
        ("evidence", CLIP - {"command_tail", "shadow_ms"}),
    ):
        if any(
            not same(a[k], b[k])
            for a, b in zip(earlier, current, strict=True)
            for k in fields
        ):
            return reason
    return None


def bind(method, paths, archive_rows, history, zones, source):
    prior, frozen = archive_rows
    capture, _, _, moments, _ = paths
    observations = {}
    eligible = {}
    for key, new, row, old_wave in zip(
        zones,
        proof.lines(Path(capture)),
        proof.lines(Path(moments)),
        history,
        strict=True,
    ):
        zone = zones[key]
        require(
            new["id"] == old_wave["id"] == key
            and new["sha256"] == old_wave["sha256"] == zone["sha256"],
            "wrong_wave",
        )
        samples = tail.observations(row, new)
        earlier = prior[key]["clips"]
        require(
            same(
                [geometry.locate(c, zone["zones"]) for c in earlier],
                old_wave["methods"][method]["clips"],
            ),
            "different_asr_source",
        )
        reason = exclusion(earlier, new["clips"])
        positions = geometry.score(new, zone["zones"])["positions"]
        for name, z in zip(geometry.POSITIONS, zone["zones"], strict=True):
            positions[name].update(
                action=z["action"],
                prior_status=old_wave["methods"][method]["positions"][name]["status"],
            )
        observations[key] = dict(
            id=key,
            sha256=zone["sha256"],
            gap_frames=zone["gap_frames"],
            kind=zone["kind"],
            pair=zone["pair"],
            method=method,
            exclusion=reason,
            prior_clips=len(earlier),
            current_clips=len(new["clips"]),
            positions=positions,
            samples=samples,
        )
        if reason is None:
            eligible[key] = new
    arms = {}
    slots = sum(len(e["clips"]) for e in eligible.values())
    for arm, index in ARMS.items():
        events, rows = {}, {}
        for key, event in eligible.items():
            samples = observations[key]["samples"]
            clips = []
            for i, c in enumerate(event["clips"]):
                clip = c | {"command_tail": samples[i][index]["state"]}
                clips.append(clip)
                # The original binding is kept as ASR provenance. The extra
                # tag is outside AudioUtterance and prevents an arm swap even
                # when all answers happen to be identical.
                origin = frozen[key, i]
                rows[key, i] = (
                    origin
                    | clip
                    | {
                        "paired_source": dict(
                            source,
                            method=method,
                            slots=slots,
                            arm=arm,
                            archive=origin["paired_source"],
                        )
                    }
                )
            events[key] = {"clips": clips} | {k: event[k] for k in COUNTERS}
        measure.command_tail(events, rows, None)
        arms[arm] = events, rows
    return arms, observations


def load(brain, args, native, extra):
    # Reuse all the signed clock, contour, mask, late-response and reference
    # checks. Reject both directions, even on an otherwise excluded waveform.
    study = tail.evaluate(args, native, extra)
    p = study["protocol"]
    require(
        not any(
            m["published"]["conflicting_determined"]
            for m in study["result"]["overall"]["methods"].values()
        ),
        "conflicting_tail",
    )
    root, _, _, pins = tail.pairs.locate(native)
    files.merge_pins(pins, extra.items())
    manifest, zones = sessions.grid(root, pins)
    for d in (args.tune, args.guard):
        src = d / "manifest.jsonl"
        files.merge_pins(pins, [(src, p["bank"]["inputs"][d.name]["manifest_sha256"])])
        check_pins({src: pins[src]})
        files.merge_pins(
            pins, ((d / (r["id"] + ".wav"), r["sha256"]) for r in proof.lines(src))
        )
    previous = archive(brain, p, pins)
    history = list(proof.lines(args.prior / "cases.jsonl"))
    methods, coverage = {}, {}
    for m in METHODS:
        archive_rows = sessions.inputs(
            brain / f"{m}.decisions.jsonl", m, previous["methods"][m], root, manifest
        )
        binding = {
            k: p[m][k] for k in ("capture_sha256", "sidecar_sha256", "tail_sha256")
        }
        methods[m], coverage[m] = bind(
            m, getattr(args, m), archive_rows, history, zones, binding
        )
    check_pins(pins)
    return (
        zones,
        methods,
        coverage,
        pins,
        dict(
            archive=previous,
            acquisition=p,
            acquisition_protocol_sha256=study["protocol_sha256"],
            acquisition_result_sha256=fingerprint(study["result"]),
        ),
    )
