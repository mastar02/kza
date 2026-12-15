"""Medir Brain aislado, en sesión y con reentrega sobre pares nativos a 80 ms."""

import os
import signal
import sys
import tempfile
from pathlib import Path

import experiment as exp
import flow_pairs_bank as bank
import paced_brain_inputs as inputs
import paired_brain as prior
import paired_brain_score as paired
import session_brain as session
import session_score as score
from ablate_transcript import fingerprint, write_rows
from bridge_proof_inputs import METHODS, check_pins
from experiment import require
from paired_brain_io import CONCURRENCY

PREREGISTRATION = "34ad20df532390a470b140e18fbf83834a749cda"
ARMS = ("isolated", "single", "repeat")


def source():
    state = session.source()
    for name in ("paced_brain.py", "paced_brain_inputs.py", "PACED_BRAIN.md"):
        state["runners"]["tests-v2/voice_lab/" + name] = exp.digest(exp.LAB / name)
    return state


def changes(alerts, label, deltas):
    for name, d in deltas.items():
        if d["total"]["requests"]["lost"] or d["both_requests"]["lost"]:
            alerts.append([label, name, "lost_requests"])
        if any(v["gained"] for v in d["total"]["controls"].values()):
            alerts.append([label, name, "new_control_exposure"])


def report(data):
    # session_score.report requires a fourth historical arm. There is no
    # historical Brain run for these paced clips, so use its primitives only.
    ids = [r["id"] for r in data["isolated"]]
    require(
        ids and all([r["id"] for r in data[k]] == ids for k in ARMS),
        "different_wave_grid",
    )
    arms, comparisons, alerts = {}, {}, []
    for arm, rows in data.items():
        arms[arm] = paired.report(rows)
        changes(alerts, arm + "_versus_current", arms[arm]["versus_current"])
        for name, result in arms[arm]["methods"].items():
            groups = [r["methods"][name]["clips"] for r in rows]
            clips = [c for group in groups for c in group]
            result["deliveries"] = dict(
                populated_wavs=sum(bool(g) for g in groups),
                multiple_publications=sum(len(g) > 1 for g in groups),
                **{k: sum(c[k] for c in clips) for k in score.COUNTERS},
            )
            counts = result["clips"]
            if counts["control_admissions"] or any(
                counts["effect_" + k] for k in paired.EFFECT_FLAGS
            ):
                alerts.append([arm, name, "control_or_uncertain_effect"])
            if result["deliveries"]["replay_violation"]:
                alerts.append([arm, name, "replay_violation"])
            if result["deliveries"]["post_state_mismatch"]:
                alerts.append([arm, name, "post_state_mismatch"])
    for a, b in (("isolated", "single"), ("single", "repeat")):
        label = a + "_to_" + b
        comparisons[label] = {k: score.difference(data[a], data[b], k) for k in METHODS}
        changes(alerts, label, comparisons[label])
    return dict(arms=arms, comparisons=comparisons, alerts=alerts)


def execute(args, work):
    before = source()
    zones, methods, pins, protocol, lexical = inputs.load(args)
    protocol.update(
        preregistration=PREREGISTRATION,
        native_only=list(METHODS),
        mock_profiles=prior.PROFILES,
        treatments=list(ARMS),
        concurrency=CONCURRENCY,
        serial_per_wave=True,
        clock="maximum_native_crop_end_ceil_ms",
        invocation_bound_ms=2000,
        follow_up_links=False,
        stt_reads_per_delivery=1,
        pcm_transport="zeros_of_verified_crop_length",
    )
    run = dict(steps=[], artifacts={})

    def save(file, rows):
        write_rows(work / file, rows)
        run["artifacts"][file] = exp.digest(work / file)

    for name, (_, decisions) in methods.items():
        save(f"{name}.decisions.jsonl", decisions.values())
    profiles, records = {}, []
    for profile in prior.PROFILES:
        data = {}
        for arm in ARMS:
            result = {
                k: session.simulate(run, work, k, profile, arm, *methods[k])
                for k in METHODS
            }
            data[arm] = list(score.cases(zones, methods, result, profile))
            records.extend(r | {"treatment": arm} for r in data[arm])
        profiles[profile] = dict(
            overall=report(data),
            by_gap={
                str(g): report(
                    {k: [r for r in v if r["gap_frames"] == g] for k, v in data.items()}
                )
                for g in bank.GAPS
            },
        )
    save("cases.jsonl", records)
    require(before == source(), "changed_source")
    check_pins(pins)
    require(
        {p.name for p in work.iterdir()} == set(run["artifacts"]),
        "unexpected_artifacts",
    )
    check_pins({work / k: sha for k, sha in run["artifacts"].items()})
    return dict(
        source=before,
        protocol=protocol,
        protocol_sha256=fingerprint(protocol),
        lexical=lexical,
        profiles=profiles,
        steps=run["steps"],
        artifacts=run["artifacts"],
    )


def produce(args, output, staging):
    reservation = output.lstat()
    base = dict(
        schema="nexa-synthetic-paced-brain-v1",
        scope="synthetic_pairs_only",
        production_authorized_by_report=False,
        physical_actions_measured=False,
        service_latency_measured=False,
        asr_measured=False,
        continuous_playback_measured=False,
    )
    phase = "evaluation"
    try:
        work = staging / "results"
        work.mkdir(mode=0o700)
        result = execute(args, work)
        phase = "publication"
        prior.publish(work, output, reservation, base | result | {"state": "complete"})
        return 0
    except Exception:
        failure = staging / "failure"
        failure.mkdir(mode=0o700)
        prior.publish(
            failure,
            output,
            reservation,
            base | {"state": "error", "error_stage": phase},
        )
        return 2


def main(argv=None):
    parser = exp.Parser(description=__doc__, allow_abbrev=False)
    parser.add_argument("output", type=Path)
    for name in ("flow", "bank", "cache", "tune", "guard"):
        parser.add_argument("--" + name, required=True, type=Path)
    for name in METHODS:
        parser.add_argument(
            "--" + name,
            nargs=4,
            required=True,
            metavar=("CAPTURE", "READS", "READS_SHA256", "META_SHA256"),
        )
    args = parser.parse_args(argv)
    mask = os.umask(0o077)
    try:
        output = inputs.prepare(args)
        with tempfile.TemporaryDirectory(dir=output.parent, prefix=".paced-") as temp:
            code = produce(args, output, Path(temp))
        print("error" if code else "complete")
        return code
    except (exp.Invalid, OSError, ValueError, TypeError):
        print("No se pudo reservar o publicar el informe.", file=sys.stderr)
        return 2
    finally:
        os.umask(mask)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, exp.terminate)
    raise SystemExit(main())
