"""Verify the paired native, neutral ASR and mock-house EA2 chain, offline."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

import boundary_audit as audit
import boundary_decisions as dec
import boundary_reads as br
import experiment as exp
from experiment import Invalid, require
from fresh_bank import publish
from hybrid_run import encode, sha

MODES = {"silent": None, "turn_on": "turn_on", "turn_off": "turn_off"}
MAX = 32 * 2**20


def exact(pairs):
    obj = dict(pairs)
    require(len(obj) == len(pairs), "ea2_duplicate")
    return obj


def records(body, canonical):
    raw = body.split(b"\n")
    require(raw[-1] == b"" and 1 <= len(raw) - 1 <= 1296, "ea2_records")
    items = [json.loads(line, object_pairs_hook=exact) for line in raw[:-1]]
    for line, row in zip(raw, items):
        require(
            type(row) is dict and (not canonical or encode(row) == line + b"\n"),
            "ea2_record",
        )
    return items


def matrix(root, cases, native, groups):
    """Verify the ASR bindings without loading any model or trusting run-time RMS."""
    indexes = {k: iter(v) for k, v in groups.items()}
    count = 0
    for i, case in enumerate(cases):
        data = audit.read(root / "ea2-bank-a" / (case["id"] + ".wav"), 2**20)
        distinct = {}
        for k, deliveries in native.items():
            event = deliveries[i]
            if event["clip"] is None:
                continue
            row = next(indexes[k], None)
            require(
                row is not None and row["id"] == case["id"] and row["clip"] == 0,
                "ea2_missing",
            )
            spec, _ = br.crop(data, case, event)
            br.turbo._read(row, case, spec)
            key = event["clip"]["pcm"], spec["start"], spec["end"]
            value = encode(
                {f: row[f] for f in ("reads", "cpu_ms", "latency_ms", "reread_ms")}
            )
            require(distinct.setdefault(key, value) == value, "ea2_changed_reads")
        count += len(distinct)
    require(all(next(it, None) is None for it in indexes.values()), "ea2_unused")
    return count


def bind_receipts(body, rows, suggestion):
    expected = list(bytes.fromhex(sha(body)))
    require(
        all(
            "suggestion" in r
            and r["suggestion"] == suggestion
            and type(r.get("concurrency")) is int
            and r["concurrency"] == 4
            and encode(r.get("input_sha256")) == encode(expected)
            for r in rows
        ),
        "ea2_receipt_pin",
    )


def latencies(rows, field):
    values = sorted(row[field] for row in rows)
    return dict(
        n=len(values),
        **{f"p{q}": values[math.ceil(q * len(values) / 100) - 1] for q in (50, 95, 99)},
    )


def transitions(cases, reference, candidate):
    result = {}
    for label, group, fields in (
        (
            "requests",
            [i for i, r in enumerate(cases) if r["request"]],
            ("success", "success_complete_local", "effect_incomplete"),
        ),
        (
            "off_here",
            [i for i, r in enumerate(cases) if r["item"] == 0],
            ("success", "success_complete_local"),
        ),
        (
            "controls",
            [i for i, r in enumerate(cases) if not r["request"]],
            ("admitted", "response", "model_called", "effect"),
        ),
    ):
        section = {"n": len(group)}
        for field in fields:
            counts = dict(neither=0, gained=0, lost=0, both=0)
            for i in group:
                a = bool(reference[i].get(field))
                b = bool(candidate[i].get(field))
                counts[("neither", "gained", "lost", "both")[2 * int(a) + int(b)]] += 1
            section[field] = counts
        result[label] = section
    return result


def check_original(audit_result, reader, pin):
    """Reproduce the hash at the ASR checkout; verify every other byte.

    The proof runner may live at a later commit. Rebind only the Git ID.
    A change in a runner, dependency, trial or score must not be excused
    by the later checkout, even with the very same native trial inputs.
    """
    source = audit_result["source"]
    checkout = dict(source["checkout"], git=reader)
    original = dict(audit_result, source=dict(source, checkout=checkout))
    require(sha(encode(original)) == pin, "ea2_original_audit")


def checked_inputs(root, reader, seal, source):
    path = root / ("ea2-reads-" + reader)
    raw = audit.read(path / "report.json", 2**20)
    require(sha(raw) == seal, "ea2_meta")
    meta = json.loads(raw, object_pairs_hook=exact)
    require(
        encode(meta) == raw
        and meta["manifest_sha256"] == audit.MANIFEST
        and meta["schema"] == "nexa-ea2-reads-v1"
        and meta["source"]["git"] == source
        and meta["synthetic_only"] is True
        and meta["production_authorized_by_report"] is False
        and meta["weights"] == br.si.TURBO
        and meta["env"] == br.fa.ENV
        and meta["packages"]["versions"] == br.fa.VERSIONS
        and (
            meta["mode"],
            meta["device"],
            meta["precision"],
            meta["reread_padding_ms"],
            meta["beam"],
            meta["model"],
            meta["language"],
        )
        == ("000", "cuda:0", "float16", 320, 5, br.fa.nbest.MODEL, "es")
        and meta["trials"].keys() == meta["files"].keys(),
        "ea2_reader",
    )
    args = [
        (k, t["label"], t["commit"], t["sha256"]) for k, t in meta["trials"].items()
    ]
    evaluation = audit.evaluate(root, args)
    require(evaluation["trials"] == meta["trials"], "ea2_inputs")
    check_original(evaluation, source, meta.get("audit_sha256"))
    cases, native = br.cases(root, args)
    payloads = {k: audit.read(path / (k + ".jsonl"), 16 * 2**20) for k in native}
    require({k: sha(v) for k, v in payloads.items()} == meta["files"], "ea2_read_pins")
    groups = {k: records(v, True) for k, v in payloads.items()}
    count = matrix(root, cases, native, groups)
    require(count == meta["unique_pairs"], "ea2_count")
    return (
        cases,
        native,
        payloads,
        groups,
        dict(
            report=seal,
            producer=source,
            crops=count,
            files=meta["files"],
            detector_pulse_only=True,
            manifest=audit.MANIFEST,
            trials=meta["trials"],
            original_audit=meta["audit_sha256"],
            recomputed_audit=sha(encode(evaluation)),
        ),
    )


def receipt_files(path, arms, seal, producer, reader):
    raw = audit.read(path / "output.pins", 16384)
    require(sha(raw) == seal, "ea2_receipts")
    bodies = {}
    text = b""
    for name in [
        "commit",
        "input",
        *sorted(f"{k}-{m}.jsonl" for k in arms for m in MODES),
    ]:
        body = audit.read(path / name, 16 * 2**20)
        text += f"{sha(body)}  {name}\n".encode()
        bodies[name] = body
    require(
        raw == text
        and bodies.pop("commit") == f"{producer}\n".encode()
        and bodies.pop("input") == f"{reader}\n".encode(),
        "ea2_output_pins",
    )
    return bodies


def adjudicate(root, inputs, outputs):
    reader, seal, source = inputs
    label, pin, brain = outputs
    cases, native, payloads, groups, context = checked_inputs(
        root, reader, seal, source
    )
    bodies = receipt_files(root / label, groups, pin, brain, seal)
    summary = {}
    for mode, suggestion in MODES.items():
        outcomes = {}
        slices = {}
        for k, raw in payloads.items():
            rows = records(bodies[f"{k}-{mode}.jsonl"], False)
            bind_receipts(raw, rows, suggestion)
            reads = groups[k]
            slices[k] = dec.summarize(cases, native[k], reads, rows, suggestion)
            events, bound, _ = dec._bind(cases, native[k], reads, rows, suggestion)
            outcomes[k] = [dec._wave(event, bound).outcome for event in events]
        for k in groups:
            if k != "a":
                slices[k]["vs_a"] = transitions(cases, outcomes["a"], outcomes[k])
        summary[mode] = slices
    return dict(
        schema="nexa-ea2-proof-v1",
        synthetic_only=True,
        production_authorized_by_report=False,
        source=exp.source(),
        asr=context,
        brain=brain,
        receipts_sha256=pin,
        decisions=summary,
        decoding_ms={
            k: {t: latencies(rows, t) for t in ("latency_ms", "reread_ms", "cpu_ms")}
            for k, rows in groups.items()
        },
    )


def run(root, inputs, outputs, out, pin):
    require(
        root == exp.outside(root)
        and root.is_dir()
        and out.parent == root
        and out == exp.outside(out)
        and not out.is_symlink()
        and re.fullmatch(r"ea2-proof-[a-z0-9-]+\.json", out.name),
        "ea2_paths",
    )
    for label, seal, ref in (inputs, outputs):
        require(
            re.fullmatch(r"rc[0-9]{2,3}ea2[a-z0-9]{1,16}", label)
            and re.fullmatch("[a-f0-9]{64}", seal)
            and re.fullmatch("[a-f0-9]{40}", ref),
            "ea2_args",
        )
    if pin is not None:
        require(sha(audit.read(out, MAX)) == pin, "ea2_seal")
    else:
        require(not out.exists(), "ea2_exists")
    start = exp.source()
    data = encode(adjudicate(root, inputs, outputs))
    require(len(data) <= MAX and start == exp.source(), "ea2_source")
    if pin is None:
        publish(out, data)
    require(
        data == audit.read(out, MAX) and (pin is None or sha(data) == pin),
        "ea2_changed_proof",
    )
    return sha(data)


def main(argv=None):
    p = exp.Parser(description=__doc__, allow_abbrev=False)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--reads", nargs=3, required=True)
    p.add_argument("--house", nargs=3, required=True)
    p.add_argument("--verify")
    a = p.parse_args(argv)
    try:
        print(run(a.root, a.reads, a.house, a.out, a.verify))
    except Invalid as exc:
        code = exc.args[0] if len(exc.args) == 1 else None
        print(
            code
            if type(code) is str and re.fullmatch("ea2d?_[a-z_]{1,45}", code)
            else "invalid"
        )
        return 2
    except Exception:
        print("ea2_proof_failed")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
