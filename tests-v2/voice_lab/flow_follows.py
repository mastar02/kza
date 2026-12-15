"""Medir contactos acústicos de seguimientos en una sola captura sintética de pares.

Usar NEXA_LAB_FOLLOW_REPORT=1 durante la lectura de la caché. Los índices de
padre empiezan en cero y apuntan a una primaria anterior en clips. Un contacto
íntegro de seguimiento sólo indica cobertura en muestras. La comparación
excluye ondas con posiciones desconocidas o publicaciones normales tardías.
Los contadores de selección pertenecen a la onda completa en el corte original.
"""

import json
import os
import struct
import sys
import tempfile
import wave
from pathlib import Path

import experiment as exp
import flow_follows_inputs as inputs
import flow_pairs_bank as bank
from ablate_transcript import fingerprint, write_rows
from bridge_proof_inputs import COUNTERS, METHODS, check_pins
from experiment import Invalid, require
from flow_pairs_score import POSITIONS, SHAPES, score


def locate(follow, zones):
    """A follow-up has no wake score, verification text or command-tail verdict."""
    if follow["matches"] != 1:
        return follow | dict(shape=None, overlap=None)
    overlap = [
        max(0, min(follow["end"], z["end"]) - max(follow["start"], z["onset"]))
        for z in zones
    ]
    shape = "outside"
    if all(overlap):
        shape = "mixed"
    elif any(overlap):
        i = 0 if overlap[0] else 1
        shape = (
            "whole" if overlap[i] == zones[i]["end"] - zones[i]["onset"] else "partial"
        )
    return follow | dict(shape=shape, overlap=overlap)


def positions(ordinary, known):
    result = {}
    for i, key in enumerate(POSITIONS):
        baseline = ordinary["positions"][key]
        hits = [f for f in known if f["overlap"][i]]
        n = baseline["contacts"] + len(hits)
        status = baseline["status"]
        if hits:
            status = "duplicate" if n > 1 else hits[0]["shape"]
        result[key] = dict(
            request=baseline["request"],
            contacts=n,
            status=status,
            whole=status == "whole",
            exposed=not baseline["request"] and n > 0,
            follow_contacts=len(hits),
            linked_contacts=sum(f["parent"] is not None for f in hits),
        )
    return result


def evaluate(event, log, label):
    zones = label["zones"]
    ordinary = score(event, zones)
    follows = [locate(f, zones) for f in log["followups"]]
    known = [f for f in follows if f["shape"] is not None]
    # Count contacts even for orphaned observations. They cannot establish a
    # parent. Unknown spans could hide overlaps, so exclude the entire WAV
    # from BOTH sides of the strict paired contrast.
    comparable = len(known) == len(follows) and not log["late_normal"]
    observed = positions(ordinary, known)
    return dict(
        id=event["id"],
        sha256=event["sha256"],
        pair=label["pair"],
        kind=label["kind"],
        gap_frames=label["gap_frames"],
        separation_samples=label["separation_samples"],
        sources=[z["source"] for z in zones],
        ordinary=ordinary,
        followups=follows,
        diagnostics={
            k: log[k]
            for k in ("late_normal", "missing_parent", "ambiguous", "unmatched")
        },
        selection_gap=event["selected"] - len(event["clips"]),
        comparable=comparable,
        with_followups=observed if comparable else None,
        known_control_contacts=sum(
            not s["request"] and s["follow_contacts"] > 0 for s in observed.values()
        ),
        known_duplicate_positions=sum(s["contacts"] > 1 for s in observed.values()),
    )


def coverage(rows):
    def aggregate(items):
        requests = [s for s in items if s["request"]]
        return dict(
            requests=len(requests),
            whole=sum(s["whole"] for s in requests),
            missed=sum(not s["whole"] for s in requests),
            controls=len(items) - len(requests),
            exposed=sum(s["exposed"] for s in items),
            duplicates=sum(s["contacts"] > 1 for s in items),
            duplicate_requests=sum(s["contacts"] > 1 for s in requests),
        )

    pairs = [r for r in rows if all(s["request"] for s in r.values())]
    return dict(
        wavs=len(rows),
        two_requests=len(pairs),
        both_whole=sum(all(s["whole"] for s in r.values()) for r in pairs),
        total=aggregate([s for r in rows for s in r.values()]),
        **{key: aggregate([r[key] for r in rows]) for key in POSITIONS},
    )


def differences(items):
    return dict(
        gained=sum(b["request"] and b["whole"] and not a["whole"] for a, b in items),
        gained_with_parent=sum(
            b["request"] and b["whole"] and b["linked_contacts"] == 1 for a, b in items
        ),
        lost=sum(a["request"] and a["whole"] and not b["whole"] for a, b in items),
        new_exposure=sum(b["exposed"] and not a["exposed"] for a, b in items),
        new_duplicate=sum(
            b["contacts"] > 1 and b["contacts"] > a["contacts"] for a, b in items
        ),
    )


def summarize(rows):
    valid = [r for r in rows if r["comparable"]]
    observations = [f for r in rows for f in r["followups"]]
    ordinary = [r["ordinary"] for r in rows]
    changes = {
        k: [(r["ordinary"]["positions"][k], r["with_followups"][k]) for r in valid]
        for k in POSITIONS
    }
    return dict(
        wavs=len(rows),
        baseline=coverage([r["positions"] for r in ordinary]),
        selection=dict(
            counts={k: sum(s["counts"][k] for s in ordinary) for k in COUNTERS},
            published=sum(len(s["clips"]) for s in ordinary),
            selected_without_publication=sum(r["selection_gap"] for r in rows),
            unresolved_selection_wavs=sum(s["unresolved_selection"] for s in ordinary),
            unlocated_outcome_wavs=sum(s["unlocated_outcome"] for s in ordinary),
            unresolved_with_observed_follow_wavs=sum(
                bool(r["selection_gap"] and r["followups"]) for r in rows
            ),
        ),
        observed=dict(
            followups=len(observations),
            wavs=sum(bool(r["followups"]) for r in rows),
            after_snapshot=sum(f["after_snapshot"] for f in observations),
            leading_speech_cut=sum(f["leading_speech_cut"] for f in observations),
            shapes={k: sum(f["shape"] == k for f in observations) for k in SHAPES},
            **{
                k: sum(r["diagnostics"][k] for r in rows)
                for k in ("late_normal", "missing_parent", "unmatched", "ambiguous")
            },
            known_control_contacts=sum(r["known_control_contacts"] for r in rows),
            known_duplicate_positions=sum(r["known_duplicate_positions"] for r in rows),
        ),
        paired=dict(
            excluded_wavs=len(rows) - len(valid),
            without_followups=coverage([r["ordinary"]["positions"] for r in valid]),
            with_followups=coverage([r["with_followups"] for r in valid]),
            delta=dict(
                total=differences(
                    [item for items in changes.values() for item in items]
                ),
                **{k: differences(items) for k, items in changes.items()},
            ),
        ),
    )


def analyze(args, work):
    source = inputs.source()
    events, logs, labels, pins, protocol = inputs.load(args, source)
    rows = [
        evaluate(event, log, labels[event["id"]])
        for event, log in zip(events.values(), logs, strict=True)
    ]
    require(
        len(rows) == bank.TOTAL
        and {(r["pair"], r["gap_frames"]) for r in rows}
        == {(p, g) for p in range(bank.PAIRS) for g in bank.GAPS},
        "pair_grid",
    )
    result = dict(
        overall=summarize(rows),
        by_gap={
            str(g): summarize([r for r in rows if r["gap_frames"] == g])
            for g in bank.GAPS
        },
    )
    path = work / "cases.jsonl"
    write_rows(path, rows)
    check_pins(pins)
    require(source == inputs.source(), "changed_source")
    return dict(
        protocol=protocol,
        protocol_sha256=fingerprint(protocol),
        cases_sha256=exp.digest(path),
        result=result,
    )


def arguments(argv):
    parser = exp.Parser(description=__doc__, allow_abbrev=False)
    parser.add_argument("output", type=Path)
    for split in ("tune", "guard"):
        parser.add_argument("--" + split, type=Path, required=True)
    parser.add_argument(
        "--bank", nargs=2, metavar=("BANK", "RUN_SHA256"), required=True
    )
    parser.add_argument("--cache", nargs=2, metavar=("CACHE", "SHA256"), required=True)
    methods = parser.add_mutually_exclusive_group(required=True)
    for name in METHODS:
        methods.add_argument(
            "--" + name, nargs=3, metavar=("CAPTURE", "SHA256", "SIDECAR_SHA256")
        )
    args = parser.parse_args(argv)
    args.method = next(m for m in METHODS if getattr(args, m))
    args.capture = getattr(args, args.method)
    return args


def prepare(args):
    output = exp.outside(args.output)
    paths = [
        args.tune,
        args.guard,
        Path(args.bank[0]),
        Path(args.cache[0]),
        Path(args.capture[0]),
        Path(args.capture[0] + ".cache.json"),
    ]
    require(
        not args.output.is_symlink()
        and len({p.resolve() for p in paths}) == len(paths)
        and all(
            not p.is_symlink()
            and not output.is_relative_to(p.resolve())
            and not p.resolve().is_relative_to(output)
            for p in paths
        ),
        "overlap",
    )
    output.mkdir(mode=0o700)
    return output


def main(argv=None):
    args = arguments(argv)
    mask = os.umask(0o077)
    try:
        try:
            output = prepare(args)
        except (Invalid, OSError, ValueError):
            print(
                "Se requieren insumos separados y un destino nuevo fuera de Git.",
                file=sys.stderr,
            )
            return 2
        run = dict(
            schema="nexa-synthetic-flow-follow-analysis-v1",
            scope="synthetic_pairs_only",
            state="error",
            production_authorized_by_report=False,
            actions_measured=False,
            service_latency_measured=False,
        )
        try:
            with tempfile.TemporaryDirectory(dir=output) as temp:
                work = Path(temp)
                result = analyze(args, work)
                (work / "cases.jsonl").rename(output / "cases.jsonl")
                run.update(state="complete", **result)
        except Invalid as err:
            run["error"] = err.args[0]
        except (
            ValueError,
            OSError,
            TypeError,
            KeyError,
            IndexError,
            AttributeError,
            OverflowError,
            EOFError,
            wave.Error,
            struct.error,
        ):
            run["error"] = "invalid_or_missing_evidence"
        with (output / "run.json").open("x", encoding="utf8") as handle:
            json.dump(run, handle, indent=2, sort_keys=True, allow_nan=False)
        print(run["state"], run.get("error", ""))
        return 0 if run["state"] == "complete" else 2
    finally:
        os.umask(mask)


if __name__ == "__main__":
    sys.exit(main())
