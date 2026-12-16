"""Contraste opcional de reloj contra rc30ert2, separado de rise_compare.

Recibe el informe principal, rc30ert2, rc32tail1, un destino nuevo y el
banco original de pares. El SHA256 de run.json del informe principal es externo.
Las huellas del histórico proceden del run.json fijo de rc32tail1.

Solo se alinean ondas completas por ordinal, sin elegir lecturas por tiempo.
early corresponde a 250 ms y late al final del archivo. Una discrepancia
anterior puede explicar inestabilidad del reloj. Una diferencia nueva tampoco
demuestra causalidad con una sola ejecución por configuración. La clasificación
no altera los bloqueos del informe principal ni autoriza una versión.

El grupo triples cuenta publicaciones en ondas compatibles con los dos
contrastes. stable indica tres etiquetas iguales. historical_difference_only
indica que las dos nuevas coinciden entre ellas y difieren del histórico.
variant_only indica que la base repite el histórico y cambia la variante.
return_to_history indica que la variante repite el histórico tras un cambio
en la base. three_states registra tres estados distintos. unknown es un
estado observado, nunca una imputación de silencio.
"""

import sys
from collections import Counter
from pathlib import Path

import experiment as exp
import pair_failure as output
import rise_compare as main_study
import rise_compare_inputs as inputs
import rise_compare_score as score
from ablate_transcript import fingerprint, write_rows
from bridge_proof_inputs import check_pins, validate_events
from experiment import require
from paired_brain_io import lines
from rebind_reads import same
from session_tail_score import by_gap

SESSION = "82ea5bf4c776a59bea625da3c5ad48ef6202fe23d35a8e79020af4308334bd9d"
ARMS = ("history", "base", "variant")


def _primary(args, source, pins):
    root = args.primary
    path = root / "run.json"
    require(inputs.audit.SHA.fullmatch(args.report_sha256), "invalid_sha")
    pins[path] = args.report_sha256
    check_pins(pins)
    result = inputs.files.read_object(path)
    p = result["protocol"]
    require(
        result["schema"] == "nexa-synthetic-rise-compare-v1"
        and result["scope"] == "synthetic_only"
        and result["state"] == "complete"
        and result["source"]["dirty"] is False
        and same(source["runners"], result["source"]["runners"])
        and all(
            result[k] is False
            for k in (
                "production_authorized_by_report",
                "physical_actions_measured",
                "rollout_eligible",
                "asr_measured",
                "service_latency_measured",
            )
        )
        and result["protocol_sha256"] == fingerprint(p)
        and p["design_sha256"] == inputs.DESIGN
        and all(
            p["acquisition"][arm]["git"] == git for arm, git in inputs.REVISIONS.items()
        )
        and p["pair_bank_sha256"] == inputs.tail.BANK
        and p["zones_sha256"] == inputs.pairs.ZONES
        and same(p["cache_sha256"], inputs.CACHE)
        and result["splits"]["pairs"]["manifest_sha256"] == inputs.pairs.MANIFEST,
        "different_study",
    )
    for name in ("cases", "changes"):
        pins[root / (name + ".jsonl")] = result[name + "_sha256"]
    check_pins(pins)
    rows = [r for r in lines(root / "cases.jsonl") if r["split"] == "pairs"]
    require(
        same(score.summarize(rows), result["splits"]["pairs"]["overall"]),
        "different_summary",
    )
    return rows


def _history(args, pins, manifest):
    audit = inputs.audit
    report = audit._report(
        args.session,
        SESSION,
        "session-tail",
        audit.TAIL_GIT,
        audit.session_tail.PREREGISTRATION,
        pins,
    )
    p = report["protocol"]
    a = p["acquisition"]
    origin = inputs.tail
    require(
        p["acquisition_protocol_sha256"] == fingerprint(a)
        and a["clock"] == "paced"
        and a["bank_run_sha256"] == origin.BANK
        and a["cache_sha256"] == origin.CACHE
        and a["prior_run_sha256"] == origin.PRIOR
        and a["prior_cases_sha256"] == origin.CASES
        and same(a["delay_ms"], origin.score.DELAYS)
        and same(a["primary_delay_ms"], 250)
        and same(a["retain_us"], origin.score.RETAIN_US)
        and a["includes_followups"] is False
        and same(a["acquisition"], origin.ACQUISITION)
        and a["preregistration"] == origin.PREREGISTRATION,
        "different_history",
    )
    path = args.history / "cur.jsonl"
    query = args.history / "cur.jsonl.tails.jsonl"
    inputs.files.merge_pins(
        pins,
        [(path, a["current"]["capture_sha256"]), (query, a["current"]["tail_sha256"])],
    )
    check_pins(pins)
    events = dict(zip(manifest, lines(path), strict=True))
    require(all(k == e["id"] for k, e in events.items()), "wrong_order")
    validate_events(events, manifest)
    samples = {
        key: origin.observations(row, event)
        for (key, event), row in zip(events.items(), lines(query), strict=True)
    }
    return events, samples


def _exclusion(prior, current):
    if len(prior["clips"]) != len(current["clips"]):
        return "count"
    if not same(prior["counts"], current["counts"]):
        return "counters"
    for a, b in zip(prior["clips"], current["clips"], strict=True):
        if not all(same(a[k], b[k]) for k in score.CROP):
            return "geometry"
        if not all(
            same(a[k], b[k]) for k in ("publication_sha256", "pcm_f32le_sha256")
        ):
            return "evidence"
        if a["unique"] is not True or b["unique"] is not True:
            return "ambiguous_location"
    return None


def _view(clip):
    for k in score.CLOCK:
        require(clip[k] in score.tails.TAIL_STATES, "wrong_state")
        at, elapsed = clip["times_us"][k]
        require(
            type(at) is type(elapsed) is int
            and at >= (250000 if k == "early" else 0)
            and elapsed >= 0
            and at + elapsed < 2**64,
            "wrong_clock",
        )
    return dict(
        early=clip["early"],
        late=clip["late"],
        times_us={k: clip["times_us"][k] for k in score.CLOCK},
    )


def _row(key, label, previous, main):
    require(
        all(
            same(label[k], main[k])
            for k in ("id", "pair", "kind", "sha256", "gap_frames")
        ),
        "wave_identity",
    )
    arms = {
        "history": previous,
        "base": main["arms"]["base"],
        "variant": main["arms"]["variant"],
    }
    require(len({a["signal_sha256"] for a in arms.values()}) == 1, "different_signal")
    omission = _exclusion(previous, arms["base"])
    aligned = main["comparison"]["aligned"]
    require(type(aligned) is bool, "alignment_type")
    delta = []
    if aligned:
        for a, b in zip(arms["base"]["clips"], arms["variant"]["clips"], strict=True):
            change = b["start"] - a["start"]
            require(
                change in (0, -score.FRAME)
                and a["end"] == b["end"]
                and a["publication_sha256"] == b["publication_sha256"]
                and (not change or a["kind"] == b["kind"] == 1),
                "unpaired_clip",
            )
            delta.append(change)
    return dict(
        id=key,
        pair=label["pair"],
        kind=label["kind"],
        gap_frames=label["gap_frames"],
        prior_exclusion=omission,
        variant_aligned=aligned,
        start_delta=delta,
        arms={m: [_view(c) for c in arm["clips"]] for m, arm in arms.items()},
    )


def _trajectory(a, b, c):
    if a == b:
        return "stable" if b == c else "variant_only"
    if b == c:
        return "historical_difference_only"
    return "return_to_history" if a == c else "three_states"


def _contrast(pairs):
    return dict(
        clips=len(pairs),
        **{
            key: dict(
                transitions=score.tails.matrix((a[key], b[key]) for a, b in pairs),
                changed=sum(a[key] != b[key] for a, b in pairs),
                start_shift_us=score.tails.distribution(
                    [b["times_us"][key][0] - a["times_us"][key][0] for a, b in pairs],
                    signed=True,
                ),
                duration_shift_us=score.tails.distribution(
                    [b["times_us"][key][1] - a["times_us"][key][1] for a, b in pairs],
                    signed=True,
                ),
            )
            for key in score.CLOCK
        },
    )


def summarize(rows):
    earlier = []
    current = []
    triples = {"extended": [], "unchanged": []}
    for r in rows:
        a, b, c = (r["arms"][m] for m in ARMS)
        if not r["prior_exclusion"]:
            earlier.extend(zip(a, b, strict=True))
        if r["variant_aligned"]:
            current.extend(zip(b, c, strict=True))
            if not r["prior_exclusion"]:
                for x, y, z, d in zip(a, b, c, r["start_delta"], strict=True):
                    triples["extended" if d else "unchanged"].append((x, y, z))
    return dict(
        waves=len(rows),
        prior_exclusions=dict(
            Counter(r["prior_exclusion"] for r in rows if r["prior_exclusion"])
        ),
        variant_exclusions=sum(not r["variant_aligned"] for r in rows),
        history_to_base=_contrast(earlier),
        base_to_variant=_contrast(current),
        triple_waves=sum(
            not r["prior_exclusion"] and r["variant_aligned"] for r in rows
        ),
        triples={
            name: dict(
                clips=len(group),
                **{
                    k: dict(Counter(_trajectory(a[k], b[k], c[k]) for a, b, c in group))
                    for k in score.CLOCK
                },
            )
            for name, group in triples.items()
        },
    )


def _evaluate(args, work):
    pins = {}
    source = inputs.source()
    reader = exp.LAB / "rise_compare_clock.py"
    script_sha = exp.digest(reader)
    main = _primary(args, source, pins)
    manifest, zones = inputs.bank(args.pairs, "pairs", pins)
    events, samples = _history(args, pins, manifest)
    rows = []
    for (key, case), row in zip(manifest.items(), main, strict=True):
        label = zones[key]
        previous = score.observe(
            events[key],
            label["zones"],
            samples[key],
            main_study._pcm(args.pairs, key, case),
        )
        rows.append(_row(key, label, previous, row))
    write_rows(work / "cases.jsonl", rows)
    groups = by_gap(summarize, rows)
    groups["by_kind"] = {
        kind: by_gap(summarize, [r for r in rows if r["kind"] == kind])
        for kind in ("requests", "control_first", "control_last")
    }
    protocol = dict(
        primary_sha256=args.report_sha256,
        primary_cases_sha256=pins[args.primary / "cases.jsonl"],
        session_sha256=SESSION,
        capture_sha256=pins[args.history / "cur.jsonl"],
        tail_sha256=pins[args.history / "cur.jsonl.tails.jsonl"],
        bank_sha256=inputs.tail.BANK,
        clock_reader_sha256=script_sha,
        history_sidecar_reopened=False,
    )
    check_pins(pins)
    require(
        same(source, inputs.source()) and exp.digest(reader) == script_sha,
        "changed_sources",
    )
    return dict(
        schema="nexa-synthetic-rise-clock-v1",
        scope="synthetic_pairs_only",
        state="complete",
        source=source,
        protocol=protocol,
        protocol_sha256=fingerprint(protocol),
        production_authorized_by_report=False,
        physical_actions_measured=False,
        asr_measured=False,
        service_latency_measured=False,
        rollout_eligible=False,
        cases_sha256=exp.digest(work / "cases.jsonl"),
        **groups,
    )


def run(args):
    roots = [args.output, args.primary, args.history, args.session, args.pairs]
    return output.publish(roots, lambda work: _evaluate(args, work))


def main(argv=None):
    parser = exp.Parser(description=__doc__, allow_abbrev=False)
    for name in ("primary", "history", "session", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--pairs", type=Path, required=True)
    parser.add_argument("--report-sha256", required=True)
    return output.execute_cli(run, parser.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
