"""Authenticate archived single-delivery sessions without invoking a runner."""

from __future__ import annotations

import re
from pathlib import Path

import experiment as exp
import flow_pairs_inputs as bank
import flow_pairs_score as geometry
import island_reads_inputs as files
import measure
import paced_brain
import paced_brain_inputs as prior
import paced_tail
import paired_brain_io as proof
import session_inputs as sessions
import session_receipts
import session_tail
import session_tail_inputs as tail
import session_tail_score as scoring
from ablate_transcript import fingerprint
from bridge_proof_inputs import CLIP, METHODS, check_pins
from experiment import require
from paired_brain import PROFILES
from rebind_reads import same

TAIL_GIT = "ebce4c76a28d1dc3b360cee439f4d94e1ab867d2"
SHA = re.compile("[0-9a-f]{64}")


def source():
    state = session_tail.source()
    for path in (
        exp.LAB / "paced_brain.py",
        exp.LAB / "island_reads_score.py",
        exp.LAB / "rate_views.py",
        exp.LAB / "PAIR_FAILURE.md",
        *exp.LAB.glob("pair_failure*.py"),
    ):
        require(path.is_file() and not path.is_symlink(), "missing_reader")
        state["runners"][path.relative_to(exp.ROOT).as_posix()] = exp.digest(path)
    return state


def _report(root, pin, schema, git, registration, pins):
    path = root / "run.json"
    require(SHA.fullmatch(pin), "invalid_sha")
    check_pins({path: pin})
    report = files.read_object(path)
    protocol = report["protocol"]
    require(
        report["schema"] == "nexa-synthetic-" + schema + "-v1"
        and report["scope"] == "synthetic_pairs_only"
        and report["state"] == "complete"
        and all(
            report[k] is False
            for k in (
                "production_authorized_by_report",
                "physical_actions_measured",
                "service_latency_measured",
                "asr_measured",
                "continuous_playback_measured",
            )
        )
        and report["source"]["git"] == git
        and report["source"]["dirty"] is False
        and report["protocol_sha256"] == fingerprint(protocol)
        and protocol["preregistration"] == registration
        and same(protocol["native_only"], METHODS)
        and same(protocol["mock_profiles"], PROFILES)
        and same(protocol["concurrency"], proof.CONCURRENCY)
        and protocol["serial_per_wave"] is True
        and protocol["follow_up_links"] is False
        and same(protocol["stt_reads_per_delivery"], 1)
        and protocol["pcm_transport"] == "zeros_of_verified_crop_length"
        and protocol["clock"] == "maximum_native_crop_end_ceil_ms"
        and same(protocol["invocation_bound_ms"], 2000),
        "different_session",
    )
    pins[path] = pin
    return report


def _files(root, report, expected, pins):
    artifacts = report["artifacts"]
    require(
        set(artifacts) == expected
        and all(SHA.fullmatch(v) for v in artifacts.values())
        and not any((root / name).parent.is_symlink() for name in expected),
        "wrong_artifacts",
    )
    bound = {root / name: sha for name, sha in artifacts.items()}
    check_pins(bound)
    pins.update(bound)


def load_paced(root: Path, waves: Path, pins: dict):
    """Read pinned decisions and reconstruct their decoder hashes from PCM16."""
    report = _report(
        root, tail.BRAIN, "paced-brain", tail.ORIGIN, paced_brain.PREREGISTRATION, pins
    )
    p = report["protocol"]
    flow = p["flow"]
    require(
        same(p["treatments"], paced_brain.ARMS)
        and flow["clock"] == "paced"
        and flow["bank_run_sha256"] == prior.BANK
        and flow["cache_sha256"] == prior.CACHE
        and flow["includes_followups"] is False
        and flow["bank"]["manifest_sha256"] == bank.MANIFEST
        and flow["bank"]["zones_sha256"] == bank.ZONES,
        "unexpected_paced_bank",
    )
    names = {"cases.jsonl"}
    for m in METHODS:
        names.add(m + ".decisions.jsonl")
        for profile in PROFILES:
            names.update(
                f"{m}.{profile}{suffix}.receipts.jsonl"
                for suffix in ("", ".single", ".repeat")
            )
    _files(root, report, names, pins)
    origin = dict(
        prior_git=prior.ORIGIN,
        prior_run_sha256=prior.FLOW,
        prior_cases_sha256=prior.CASES,
        prior_protocol_sha256=fingerprint(flow),
    )
    # The archived session loader expects a fresh dictionary of its own.
    verified = {}
    archive = tail.archive(root, origin, verified)
    require(all(pins[k] == v for k, v in verified.items()), "unbound_archive")
    bank_pins = {
        waves / "run.json": prior.BANK,
        waves / "manifest.jsonl": bank.MANIFEST,
        waves / "zones.jsonl": bank.ZONES,
    }
    check_pins(bank_pins)
    manifest, zones = sessions.grid(waves, bank_pins)
    files.merge_pins(pins, bank_pins.items())
    methods = {
        m: sessions.inputs(
            root / (m + ".decisions.jsonl"), m, archive["methods"][m], waves, manifest
        )
        for m in METHODS
    }
    return zones, methods, archive, origin


def _eligible(method, zones, events, rows):
    selected = {}
    for (key, zone), row in zip(zones.items(), rows, strict=True):
        before = events[key]
        geo = geometry.score(before, zone["zones"])["positions"]
        exclusion = row["exclusion"]
        require(
            row["id"] == key
            and row["method"] == method
            and all(
                same(zone[k], row[k]) for k in ("sha256", "kind", "gap_frames", "pair")
            )
            and same(row["prior_clips"], len(before["clips"]))
            and same(row["current_clips"], len(row["samples"]))
            and exclusion in (None, "count", "geometry", "evidence")
            and (exclusion == "count") == (row["prior_clips"] != row["current_clips"])
            and all(
                row["positions"][name]["prior_status"] == geo[name]["status"]
                for name in geometry.POSITIONS
            )
            and not any(
                {"quiet", "continued"} <= {r["state"] for r in sample}
                for sample in row["samples"]
            ),
            "invalid_coverage",
        )
        if exclusion is None:
            # The new late answer may legitimately change unflagged_whole.
            # Geometry and all the inputs except shadow cost and tail are frozen.
            clips = [
                c | dict(command_tail=sample[-1]["state"])
                for c, sample in zip(before["clips"], row["samples"], strict=True)
            ]
            query = dict(
                id=key,
                sha256=zone["sha256"],
                clips=[
                    {k: c[k] for k in paced_tail.score.BOUNDS} | dict(reads=sample)
                    for c, sample in zip(clips, row["samples"], strict=True)
                ],
            )
            paced_tail.observations(
                query, dict(id=key, sha256=zone["sha256"], clips=clips)
            )
            geo = geometry.score(before | dict(clips=clips), zone["zones"])["positions"]
            for name, z in zip(geometry.POSITIONS, zone["zones"], strict=True):
                geo[name].update(action=z["action"], prior_status=geo[name]["status"])
            require(same(geo, row["positions"]), "changed_geometry")
            selected[key] = row["samples"]
    return selected


def _arm(path, method, arm, acquisition, paced, eligible):
    """Whole-WAV binding. No insertion, reordering, alternate ASR or borrowed slot."""
    original, archived = paced
    events = {k: original[k] | dict(clips=[]) for k in eligible}
    slots = [(k, i) for k in eligible for i in range(len(original[k]["clips"]))]
    binding = {
        k: acquisition[method][k]
        for k in ("capture_sha256", "sidecar_sha256", "tail_sha256")
    }
    decisions = {}
    for slot, row in zip(slots, proof.lines(path), strict=True):
        key, i = slot
        prior_row = archived[slot]
        expected = prior_row | dict(
            shadow_ms=row["shadow_ms"],
            command_tail=eligible[key][i][tail.ARMS[arm]]["state"],
            paired_source=dict(
                binding,
                method=method,
                slots=len(slots),
                arm=arm,
                archive=prior_row["paired_source"],
            ),
        )
        require(
            type(row["shadow_ms"]) is int
            and row["shadow_ms"] >= 0
            and same(row, expected),
            "changed_script_or_turn",
        )
        decisions[slot] = row
        events[key]["clips"].append({k: row[k] for k in CLIP})
    measure.command_tail(events, decisions, None)
    return events, decisions


def load_tail(root, pin, zones, paced, archive, origin, pins):
    report = _report(
        root, pin, "session-tail", TAIL_GIT, session_tail.PREREGISTRATION, pins
    )
    p = report["protocol"]
    acquisition = p["acquisition"]
    for name in (
        "session_tail.py",
        "session_tail_inputs.py",
        "session_tail_score.py",
        "session_score.py",
        "session_receipts.py",
        "paired_brain_score.py",
        "flow_pairs_score.py",
        "measure.py",
    ):
        require(
            report["source"]["runners"]["tests-v2/voice_lab/" + name]
            == exp.digest(exp.LAB / name),
            "changed_session_reader",
        )
    require(
        same(p["archive"], archive)
        and p["treatment"] == "single"
        and same(p["arms"], list(tail.ARMS))
        and same(p["not_compared"], ["shadow_ms", "command_tail"])
        and p["acquisition_protocol_sha256"] == fingerprint(acquisition)
        and all(same(acquisition[k], v) for k, v in origin.items())
        and acquisition["clock"] == "paced"
        and acquisition["bank_run_sha256"] == prior.BANK
        and acquisition["cache_sha256"] == prior.CACHE
        and same(acquisition["acquisition"], paced_tail.ACQUISITION)
        and acquisition["preregistration"] == paced_tail.PREREGISTRATION
        and same(acquisition["delay_ms"], paced_tail.score.DELAYS)
        and same(acquisition["primary_delay_ms"], 250)
        and same(acquisition["retain_us"], paced_tail.score.RETAIN_US)
        and acquisition["acquisition_git_embedded"] is False
        and acquisition["includes_followups"] is False,
        "wrong_tail_session",
    )
    # Bind the already exported population first. A method with no paired
    # publications has empty decisions and no receipt files.
    cover_path = root / "coverage.jsonl"
    check_pins({cover_path: report["artifacts"][cover_path.name]})
    rows = iter(proof.lines(cover_path))
    coverage, selected, names = {}, {}, {"cases.jsonl", "coverage.jsonl"}
    for m in METHODS:
        group = [next(rows) for _ in zones]
        selected[m] = _eligible(m, zones, paced[m][0], group)
        coverage[m] = group
        require(
            same(scoring.by_gap(scoring.coverage, group), report["coverage"][m]),
            "coverage_mismatch",
        )
        for arm in tail.ARMS:
            names.add(f"{arm}/{m}.decisions.jsonl")
            if any(selected[m].values()):
                names.update(f"{arm}/{m}.{s}.single.receipts.jsonl" for s in PROFILES)
    require(not list(rows), "extra_coverage")
    _files(root, report, names, pins)
    methods = {}
    for m in METHODS:
        methods[m] = {
            arm: _arm(
                root / arm / (m + ".decisions.jsonl"),
                m,
                arm,
                acquisition,
                paced[m],
                selected[m],
            )
            for arm in tail.ARMS
        }
        late, fast = (methods[m][arm][1] for arm in tail.ARMS)
        require(
            all(
                same(row["shadow_ms"], fast[k]["shadow_ms"]) for k, row in late.items()
            ),
            "changed_shadow_cost",
        )
    return methods, coverage, report


def receipts(directory, method, profile, pair, pins):
    events, decisions = pair
    if not decisions:
        return {}
    rows, replays = session_receipts.load(
        directory / f"{method}.{profile}.single.receipts.jsonl",
        decisions,
        pins[directory / f"{method}.decisions.jsonl"],
        PROFILES[profile],
        method,
        "single",
    )
    require(not replays and list(rows) == list(decisions), "unbound_deliveries")
    measure.command_tail(events, decisions, rows)
    return rows
