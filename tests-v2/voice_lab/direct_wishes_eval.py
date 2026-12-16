"""Contraste pareado de Brain por partición y método en la casa sintética.

Requiere la huella externa del run.json del banco y cinco SHA256 en cada
brazo para capture.jsonl, reads.jsonl, silent.receipts.jsonl,
turn_on.receipts.jsonl y turn_off.receipts.jsonl en ese orden. Los dos
auxiliares de BASE son capture.jsonl.cache.json y reads.meta.json.
H90 escribe la caché nativa incluyendo P12. cur la lee sin solicitar P12.
Los commits de Brain son declaraciones del operador, sin firma del binario.

El código 0 indica evidencia íntegra. Leer veto y profiles.<perfil>.ids.
local exige una operación confirmada sin consulta al modelo. Una segunda
lectura automática no cuenta como otro intento del usuario. Cada perfil
conserva su propio denominador. Nunca sumar las tres simulaciones.
"""

import sys
from pathlib import Path

import direct_wishes as bank
import direct_wishes_evidence as evidence
import direct_wishes_score as score
import experiment as exp
from ablate_transcript import fingerprint, write_rows
from bridge_proof_inputs import check_pins
from experiment import require
from rebind_reads import same


def _evaluate(args, work):
    source = evidence.source()
    pins = {}
    manifest = bank.load(args.bank, args.sha256, pins)[args.split]
    records = evidence.bind(args, pins)
    events, reads, native = evidence.scripts(args, pins, source, manifest)
    rows, profiles, observations = score.evaluate(args, manifest, events, reads)
    protocol = dict(
        design=bank.DESIGN,
        bank_sha256=args.sha256,
        manifest_sha256=pins[args.bank / args.split / "manifest.jsonl"],
        split=args.split,
        mode=args.mode,
        files=records,
        acquisition=native,
        original_inference_bytes_rehashed=False,
        compiled_binary_attested=False,
    )
    path = work / "cases.jsonl"
    write_rows(path, rows)
    check_pins(pins)
    require(same(source, evidence.source()), "changed_sources")
    return dict(
        schema="nexa-synthetic-direct-wishes-eval-v1",
        state="complete",
        synthetic_only=True,
        production_authorized_by_report=False,
        rollout_eligible=False,
        physical_actions_measured=False,
        service_latency_measured=False,
        source=source,
        protocol=protocol,
        protocol_sha256=fingerprint(protocol),
        cases_sha256=exp.digest(path),
        profiles=profiles,
        observations=observations,
        veto=any(x["ids"]["vetoes"] for x in profiles.values()),
    )


def run(args):
    result = bank.publish(
        [args.output, args.bank, args.base, args.variant],
        lambda work: _evaluate(args, work),
    )
    return dict(
        state="complete",
        run_sha256=exp.digest(args.output / "run.json"),
        cases_sha256=result["cases_sha256"],
        veto=result["veto"],
    )


def main(argv=None):
    parser = exp.Parser(description=__doc__, allow_abbrev=False)
    for name in ("bank", "base", "variant", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--split", choices=bank.bank.SPLITS, required=True)
    parser.add_argument("--mode", choices=("cur", "h90"), required=True)
    for name in evidence.ARMS:
        parser.add_argument("--" + name + "-git", required=True)
        parser.add_argument(
            "--" + name + "-pins",
            nargs=5,
            metavar=("C", "R", "S", "ON", "OFF"),
            required=True,
        )
    parser.add_argument(
        "--aux-pins", nargs=2, metavar=("CACHE_META", "READS_META"), required=True
    )
    return bank.execute(run, parser.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
