"""Cruzar picos de dos pedidos sintéticos con sus publicaciones archivadas."""

import sys
from pathlib import Path

import bridge_proof_inputs as capture
import causal_cover_cache as cache
import experiment as exp
import pair_failure as cli
import pair_failure_acoustics as acoustics
import pair_failure_inputs as inputs
from ablate_transcript import fingerprint, write_rows
from bridge_proof_inputs import METHODS, check_pins
from experiment import require
from paired_brain_io import lines
from rebind_reads import same

DESIGN = "b9d9215d0b7bee7bb370aa10354dfac187df7da4"
AUDIT_GIT = "a1d59864294904dd18876236808cde207b5249a5"
AUDIT = "ee9c7bd1086baa7b9d4bfc61335c8457078c09f9691089027ecd86b8ede06dc6"
PROFILE = "silent"
ARM = "paced"


def _bind(args, pins):
    run = args.audit / "run.json"
    pins[run] = AUDIT
    check_pins(pins)
    report = inputs.files.read_object(run)
    protocol = report["protocol"]
    archive = protocol["archive"]
    require(
        report["schema"] == "nexa-synthetic-pair-failure-v1"
        and report["scope"] == "synthetic_pairs_only"
        and report["state"] == "complete"
        and report["source"]["git"] == AUDIT_GIT
        and report["source"]["dirty"] is False
        and all(
            report[k] is False
            for k in (
                "production_authorized_by_report",
                "physical_actions_measured",
                "asr_measured",
                "service_latency_measured",
                "rollout_eligible",
            )
        )
        and report["protocol_sha256"] == fingerprint(protocol)
        and protocol["design"] == cli.DESIGN
        and archive["run_sha256"] == inputs.tail.BRAIN
        and archive["git"] == inputs.tail.ORIGIN
        and protocol["bank_sha256"] == inputs.prior.BANK
        and protocol["manifest_sha256"] == inputs.bank.MANIFEST
        and protocol["zones_sha256"] == inputs.bank.ZONES
        and protocol["treatment"] == "single"
        and same(protocol["methods"], METHODS),
        "wrong_audit",
    )
    sources = archive["methods"]
    inputs.files.merge_pins(
        pins,
        [
            (args.audit / "cases.jsonl", report["cases_sha256"]),
            (args.bank / "run.json", inputs.prior.BANK),
            (args.bank / "manifest.jsonl", inputs.bank.MANIFEST),
            (args.bank / "zones.jsonl", inputs.bank.ZONES),
            (args.cache, inputs.prior.CACHE),
            (Path(str(args.h90) + ".cache.json"), sources["h90"]["sidecar_sha256"]),
            *((getattr(args, m), sources[m]["capture_sha256"]) for m in METHODS),
        ],
    )
    check_pins(pins)
    return report


def _load(args, pins):
    report = _bind(args, pins)
    manifest, labels = inputs.sessions.grid(args.bank, pins)
    selected = (
        row
        for row in lines(args.audit / "cases.jsonl")
        if row["arm"] == ARM and row["profile"] == PROFILE
    )
    cases, streams = {}, {}
    for m in METHODS:
        events = dict(zip(manifest, lines(getattr(args, m)), strict=True))
        capture.validate_events(events, manifest)
        rows = {}
        crops = {}
        for key, event in events.items():
            row = next(selected)
            require(
                event["id"] == key
                and row["method"] == m
                and all(
                    same(row[k], labels[key][k])
                    for k in ("id", "pair", "kind", "gap_frames")
                ),
                "different_wave",
            )
            rows[key] = row
            for clip in row["clips"]:
                crops[key, clip["ordinal"]] = dict(
                    start=clip["start"],
                    end=clip["end"],
                    samples=clip["end"] - clip["start"],
                    sha256=event["sha256"],
                    pcm_f32le_sha256=clip["pcm_sha256"],
                )
        exp.verify_crops(args.bank, manifest, events, crops)
        require(
            same(
                cli.session.by_gap(cli.score.summarize, list(rows.values())),
                report["profiles"][PROFILE][m][ARM],
            ),
            "different_paced_results",
        )
        streams[m], cases[m] = events, rows
    require(next(selected, None) is None, "extra_audit_wave")
    side = inputs.bank.read_side(args.h90, pins)
    require(
        side["capture_sha256"] == pins[args.h90]
        and side["cache_sha256"] == pins[args.cache]
        and inputs.bank.source_clock(side, streams["h90"]) is not None,
        "not_paced",
    )
    return labels, streams, cases, cache.envelope(args.cache, side)


def _rows(args, pins):
    labels, streams, cases, records = _load(args, pins)
    for (key, case), record in zip(labels.items(), records, strict=True):
        inputs.bank.check_wave(args.bank / (key + ".wav"), record, streams, key)
        yield dict(
            id=key,
            pair=case["pair"],
            kind=case["kind"],
            gap_frames=case["gap_frames"],
            signals=acoustics.signals(record["scores"], case["zones"]),
            methods={
                m: acoustics.delivery(streams[m][key], case["zones"], cases[m][key])
                for m in METHODS
            },
        )


def _evaluate(args, work):
    source = inputs.source()
    pins = {}
    rows = list(_rows(args, pins))
    groups = {
        kind: cli.session.by_gap(
            acoustics.summarize, [r for r in rows if r["kind"] == kind]
        )
        for kind in ("requests", "control_first", "control_last")
    }
    require(
        sum(g["overall"]["waves"] for g in groups.values()) == len(rows), "unknown_wave"
    )
    path = work / "cases.jsonl"
    write_rows(path, rows)
    protocol = dict(
        design=DESIGN,
        audit_sha256=AUDIT,
        audit_git=AUDIT_GIT,
        audit_cases_sha256=pins[args.audit / "cases.jsonl"],
        bank_sha256=inputs.prior.BANK,
        manifest_sha256=inputs.bank.MANIFEST,
        zones_sha256=inputs.bank.ZONES,
        cache_sha256=inputs.prior.CACHE,
        captures_sha256={m: pins[getattr(args, m)] for m in METHODS},
        h90_sidecar_sha256=pins[Path(str(args.h90) + ".cache.json")],
        profile=PROFILE,
        arm=ARM,
        limits=acoustics.LIMITS,
        frame_samples=capture.FRAME,
        post_frames=acoustics.TAIL,
    )
    check_pins(pins)
    require(same(source, inputs.source()), "changed_sources")
    return dict(
        schema="nexa-synthetic-pair-failure-peaks-v1",
        scope="synthetic_pairs_only",
        state="complete",
        production_authorized_by_report=False,
        physical_actions_measured=False,
        asr_measured=False,
        service_latency_measured=False,
        rollout_eligible=False,
        triggers_localized=False,
        source=source,
        protocol=protocol,
        protocol_sha256=fingerprint(protocol),
        cases_sha256=exp.digest(path),
        groups=groups,
    )


def run(args):
    paths = [
        args.output,
        args.audit,
        args.bank,
        args.cache,
        Path(str(args.h90) + ".cache.json"),
        *(getattr(args, m) for m in METHODS),
    ]
    return cli.publish(paths, lambda work: _evaluate(args, work))


def main(argv=None):
    parser = exp.Parser(description=__doc__, allow_abbrev=False)
    for name in ("audit", "bank", "cache", "output"):
        parser.add_argument(name, type=Path)
    for name in METHODS:
        parser.add_argument("--" + name, required=True, type=Path)
    return cli.execute_cli(run, parser.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
