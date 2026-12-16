"""BA6-D. Audit lost P12 hits against an unchanged BA5-P projection."""

import json
import re
from pathlib import Path

import bridge_admission as ba
import bridge_attrition_score as diagnostics
import bridge_formulas as formulas
import bridge_front as front
import bridge_proof as proof
import experiment as exp
import p12_increment_inputs as src
from experiment import require
from hybrid_run import encode, sha
from rebind_reads import BANKS

PROTOCOL = "b4a0cc8d005f1b47b11eab1e8adc96bb46d192bf6887b2a20f3096a05eabdd01"
BA5_COMMIT = "53b7cedfdf592a444ff1ec13a9a1c7c92c0221c8"
BA5 = (
    "ba5p-rc43ba5p1.json",
    "946fb40e0e9d66fb68b7038091fdf158ed5c19e17e0d891480861fe3a78a8885",
)


def _projection(root):
    # Finalize both screens before opening labels, receipts or prior outcomes.
    screens = formulas.screen(root)
    _, rows, evidence, samples = src.load(root)
    result = formulas.compare(rows, evidence, [s.key for s in samples], *screens)
    sealed = src.read(root, *BA5)
    source = json.loads(sealed, object_pairs_hook=src.unique)["source"]
    metadata = source["preflight"]["validation"]
    require(
        source["frozen"] == formulas.FROZEN
        and metadata["git"] == BA5_COMMIT
        and metadata["dirty"] is False
        and metadata["lab"]["bridge_formulas.py"]
        == exp.digest(exp.LAB / "bridge_formulas.py")
        and encode(dict(source=source, **result)) == sealed,
        "stale_projection",
    )
    return rows, result


def _facts(root, split, bank, projection, pins):
    # BA3-R validated these exact inputs, including manifest identity, WAVs,
    # Turbo metadata and both reads. Reopen only the pinned diagnostic fields.
    manifest = src.mapping(src.read(root, f"{split}/manifest.jsonl", BANKS[split]))
    events = f"rc26br2-{split}/capture.jsonl"
    turbo = f"rc26asr2-{split}/reads.jsonl"
    captures = src.mapping(src.read(root, events, pins[events]))
    reads = src.mapping(src.read(root, turbo, pins[turbo]), True)
    require(
        list(manifest) == list(captures) == [r["id"] for r in bank]
        and list(reads) == [(r["id"], 0) for r in bank if r["origin"] != "unpublished"],
        "alignment",
    )
    records = []
    for row in bank:
        if row["origin"] != "new":
            continue
        key = row["id"]
        clips = captures[key]["clips"]
        read = reads[key, 0]
        case = manifest[key]
        require(
            re.fullmatch(split + r"-[0-9]+-[0-9]{3}-[0-9]+", key)
            and case["split"] == split
            and case["profile"] in ("near", "far", "pause", "overlap")
            and len(clips) == 1
            and proof.signature(clips[0]) == row["clip_sha256"]
            and clips[0]["kind"] == 5
            and clips[0]["shadow"] == read["shadow"]
            and len(read["reads"]) == 2,
            "extra",
        )
        records.append(
            diagnostics.fact(
                row,
                case,
                read,
                projection["ba4"]["choices"][key],
                projection["ba5"]["choices"][key],
            )
        )
    return records


def report(root):
    rows, projection = _projection(root)
    pins = json.loads(
        src.read(root, "rc34ba1/summary.json", front.SUMMARY),
        object_pairs_hook=src.unique,
    )["inputs"]
    banks = {s: _facts(root, s, rows[s], projection, pins) for s in ba.GRID}
    items = [record for bank in banks.values() for record in bank]
    other = projection["ba5"]
    delta = projection["delta"]
    require(
        len(items) == 117 and [i["id"] for i in items] == list(other["choices"]),
        "inventory",
    )
    return dict(
        schema="nexa-synthetic-bridge-attrition-v1",
        synthetic_only=True,
        production_authorized_by_report=False,
        scope=other["scope"],
        ba5_blockers=other["blockers"],
        zero_new_internal_control_checks=other["zero_new_internal_control_checks"],
        zero_new_control_publications=other["zero_new_control_publications"],
        by_bank={
            s: diagnostics.group(banks[s], other["by_bank"][s], delta["by_bank"][s])
            for s in ba.GRID
        },
        pooled=diagnostics.group(items, other["pooled"], delta["pooled"]),
        records=items,
    )


def provenance():
    require(exp.digest(exp.LAB / "BRIDGE_ATTRITION.md") == PROTOCOL, "protocol")
    return dict(
        specification=PROTOCOL,
        sealed_ba5=BA5[1],
        sealed_commit=BA5_COMMIT,
        validation=formulas.provenance(),
    )


def run(root, label, verify=None):
    require(
        root == exp.outside(root)
        and root.is_dir()
        and re.fullmatch("ba6d-[a-z0-9]{1,16}", label),
        "destination",
    )
    path = root / (label + ".json")
    if verify is None:
        require(not path.exists() and not path.is_symlink(), "file")
    else:
        require(re.fullmatch("[0-9a-f]{64}", verify), "pin")
        src.read(root, path.name, verify)
    source = provenance()
    data = encode(dict(source=source, **report(root)))
    require(
        encode(dict(source=source, **report(root))) == data and source == provenance(),
        "changed",
    )
    digest = sha(data)
    if verify is None:
        front._publish(path, data)
    require(
        src.read(root, path.name, digest) == data
        and (verify is None or verify == digest),
        "mismatch",
    )
    return digest


def main(argv=None):
    parser = exp.Parser(description=__doc__, allow_abbrev=False)
    parser.add_argument("root", type=Path)
    parser.add_argument("label")
    parser.add_argument("--verify")
    try:
        args = parser.parse_args(argv)
        print(run(args.root, args.label, args.verify))
        return 0
    except (exp.Invalid, OSError, ValueError, TypeError, KeyError, IndexError):
        print("BA6-D rejected")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
