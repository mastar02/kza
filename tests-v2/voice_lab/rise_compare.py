"""Comparar geometría sintética de dos capturas fijas. Nunca autoriza despliegue.

Cada lista de cuatro SHA256 identifica los archivos administrativos .pins,
en orden tune, guard, holdout y pairs. Las huellas y el archivo commit son
declaraciones de adquisición. No certifican un binario ni sustituyen los
archivos de inferencia originales. El contraste verifica los auxiliares de
lectura, los puntajes publicados, las ondas y sus recortes. No ejecuta ASR.

Salida 0 indica un informe completo incluso si hay bloqueos. Salida 2
indica evidencia inválida. Consultar waves_with_blockers y los contadores
por split antes de interpretar cambios. cases.jsonl conserva todos los WAV.
changes.jsonl enumera ordinales con inicio, final, tipo o presencia distintos.
attributable exige que no haya bloqueos en esa onda. No constituye un acierto.

Los bordes y la duración están en muestras de 16 kHz. Los tiempos en times_us
son pares [inicio, duración] de cada consulta respecto de la recepción.
early designa 250 ms y late el fin del archivo. Fuera del banco de pares no
hay consulta temprana. Las matrices de cierre usan solo listas ordenadas
comparables. Una contradicción entre respuestas determinadas se conserva
como bloqueo aunque la geometría sea comparable. El contraste histórico
se presenta aparte en splits.pairs.reference_to_base.
"""

import sys
import wave
from pathlib import Path

import experiment as exp
import pair_failure as output
import rise_compare_inputs as inputs
import rise_compare_score as score
from ablate_transcript import fingerprint, write_rows
from bridge_proof_inputs import check_pins
from experiment import require
from rebind_reads import same
from session_tail_score import by_gap


def _pcm(root, key, case):
    with wave.open(str(root / (key + ".wav")), "rb") as f:
        require(
            (f.getframerate(), f.getnchannels(), f.getsampwidth(), f.getnframes())
            == (16000, 1, 2, case["samples"]),
            "invalid_wave",
        )
        pcm = f.readframes(f.getnframes())
        require(len(pcm) == 2 * case["samples"], "incomplete_wave")
    return pcm


def _compare(args, split, pins, src):
    root = getattr(args, split)
    cases, labels = inputs.bank(root, split, pins)
    records = {
        arm: inputs.stream(
            getattr(args, arm) / (split + ".jsonl"), split, cases, pins, src
        )
        for arm in inputs.REVISIONS
    }
    prior = split == "pairs" and args.reference is not None
    if prior:
        records["reference"] = inputs.stream(
            args.reference / "cur.jsonl", split, cases, pins, src, reference=True
        )
    require(
        len({data[2]["key_sha256"] for data in records.values()}) == 1,
        "different_archive",
    )
    rows = []
    for key, case in cases.items():
        label = labels[key]
        pcm = _pcm(root, key, case)
        arms = {
            arm: score.observe(events[key], label["zones"], samples.get(key), pcm)
            for arm, (events, samples, _) in records.items()
        }

        def compare(a, b, allow):
            return score.compare(
                records[a][0][key],
                records[b][0][key],
                arms[a],
                arms[b],
                allow_extension=allow,
            )

        row = dict(
            split=split,
            id=key,
            sha256=case["sha256"],
            kind=label["kind"],
            arms=arms,
            comparison=compare("base", "variant", True),
        )
        if split == "pairs":
            row.update(pair=label["pair"], gap_frames=label["gap_frames"])
        if prior:
            row["prior_comparison"] = compare("reference", "base", False)
        rows.append(row)
    result = dict(
        arms={name: r[2] for name, r in records.items()},
        manifest_sha256=pins[root / "manifest.jsonl"],
        overall=score.summarize(rows),
    )
    if split == "pairs":
        result["by_kind"] = {
            k: by_gap(score.summarize, [r for r in rows if r["kind"] == k])
            for k in ("requests", "control_first", "control_last")
        }
    if prior:
        result["reference_to_base"] = score.summarize(rows, reference=True)
    return rows, result


def _evaluate(args, work):
    src = inputs.source()
    pins = {}
    protocol = dict(
        design_sha256=inputs.DESIGN,
        acquisition=inputs.acquire(args, pins),
        pins_order=list(inputs.SPLITS),
        cache_sha256=inputs.CACHE,
        pair_bank_sha256=inputs.tail.BANK,
        zones_sha256=inputs.pairs.ZONES,
        models=inputs.MODELS,
        arch=inputs.ARCH,
        frame_samples=score.FRAME,
        rate=16000,
        original_cache_bytes_rehashed=False,
        compiled_binary_attested=False,
        publication_identity_excludes=[
            "shadow_ms",
            "command_tail",
            "query_times",
            "trace_native_ms",
        ],
    )
    groups = {}
    rows = []
    for split in inputs.SPLITS:
        results, groups[split] = _compare(args, split, pins, src)
        rows.extend(results)
    changes = list(score.changes(rows))
    require(
        len(changes) == sum(r["overall"]["changed"] for r in groups.values()),
        "unbound_change",
    )
    write_rows(work / "cases.jsonl", rows)
    write_rows(work / "changes.jsonl", changes)
    check_pins(pins)
    require(same(src, inputs.source()), "changed_sources")
    return dict(
        schema="nexa-synthetic-rise-compare-v1",
        scope="synthetic_only",
        state="complete",
        source=src,
        protocol=protocol,
        protocol_sha256=fingerprint(protocol),
        cases_sha256=exp.digest(work / "cases.jsonl"),
        changes_sha256=exp.digest(work / "changes.jsonl"),
        asr_measured=False,
        physical_actions_measured=False,
        production_authorized_by_report=False,
        service_latency_measured=False,
        rollout_eligible=False,
        changes=len(changes),
        waves_with_blockers=sum(
            g["overall"]["waves_with_blockers"] for g in groups.values()
        ),
        splits=groups,
    )


def run(args):
    roots = [
        args.output,
        args.base,
        args.variant,
        *(getattr(args, k) for k in inputs.SPLITS),
    ]
    if args.reference:
        roots.append(args.reference)
    result = output.publish(roots, lambda work: _evaluate(args, work))
    return result | dict(changes_sha256=exp.digest(args.output / "changes.jsonl"))


def main(argv=None):
    p = exp.Parser(description=__doc__, allow_abbrev=False)
    for name in ("base", "variant", "output"):
        p.add_argument(name, type=Path)
    for name in inputs.SPLITS:
        p.add_argument("--" + name, type=Path, required=True)
    for name in ("base", "var"):
        p.add_argument(
            "--" + name + "-pins",
            metavar=tuple(inputs.SPLITS),
            nargs=4,
            required=True,
            dest=("variant" if name == "var" else name) + "_pins",
        )
    p.add_argument(
        "--reference",
        type=Path,
        help="Captura histórica rc27pace2, con cur.jsonl y su auxiliar.",
    )
    return output.execute_cli(run, p.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
