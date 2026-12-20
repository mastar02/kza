"""HF32-G. Authenticate the synthetic supplements from the scoring checkout.

The external HF32-X pin commits the acquisition environment. Rebuild its
static recipe and replay both columns on the sealed WAVs. No producer
checkout, live model, credentials, recognition or device access here.
"""

from pathlib import Path

import after_cut_effects as g
import after_cut_extended as x
import after_cut_further as f
import experiment as exp
from experiment import require
from hybrid_run import encode, sha
import profile_stage as stage

PROOF = "d338574da71890076e04606406a687628bab216db1e34d1d166ba2610b2d3273"
QUARANTINE = [178]
INTERMEDIATE = dict(
    clip=1,
    kind=3,
    parent=True,
    start_ms=2800,
    captured_ms=3200,
    delivery_ms=4160,
    samples=11520,
    skip="expired_followups",
    turn=False,
    reads_requested=0,
    other_reads=0,
    tail_queries=0,
    tts=0,
    frames=0,
    cancel_calls=0,
    llm_calls=0,
    posts=0,
    receipts=0,
    changed=False,
)


def _scripts(*modules):
    return {Path(m.__file__).name: exp.digest(Path(m.__file__)) for m in modules}


def _recipe(proof_pin):
    ep = x.ep
    br = ep.br
    fa = br.fa
    return dict(
        schema="nexa-hf32x-v1",
        hf32t=proof_pin,
        manifest=x.ba.MANIFEST,
        independent_validation=False,
        physical_actions_measured=False,
        synthetic_only=True,
        production_authorized_by_report=False,
        scripts=_scripts(x, x.engine, f, x.old),
        source=dict(
            git=g.bind.gr.PRODUCER,
            readers=fa.READERS,
            producer=exp.digest(Path(fa.__file__)),
            protocol=fa.PROTOCOL,
            plan=fa.PLAN,
        ),
        dependencies=_scripts(ep, br, ep.trace, br.turbo)
        | {"ENDPOINT_READS.md": exp.digest(exp.LAB / "ENDPOINT_READS.md")},
        packages=dict(versions=fa.VERSIONS, vad_sha256=fa.VAD),
        weights=br.si.TURBO,
        env=fa.ENV,
        engine=fa.nbest.MODEL,
        cell="000",
        padding_ms=320,
        beam=5,
        precision="float16",
        device="cuda:0",
        threads=2,
        language="es",
        split="hf32x",
    )


def supplements(root, proof, proof_pin, extended, extended_pin, original, inputs):
    require(proof_pin == PROOF and x._pin(extended_pin), "hf32g_pins")
    t, bodies, _ = x._sealed(proof, proof_pin, x.INPUTS)
    audit = t["drain_audit"]
    x._drain(audit)
    require(
        t["schema"] == "nexa-hf32t-v1"
        and t["synthetic_only"] is True
        and t["production_authorized_by_report"]
        is t["independent_validation"]
        is t["physical_actions_measured"]
        is False
        and t["reference"] == f.PREVIOUS
        and t["projection"] == original["comparison"] == f.ORIGINAL
        and t["reads"] == original["reads"] == g.bind.gr.SUMMARY
        and encode(t["source"]) == encode(original["source"])
        and t["scripts"] == _scripts(f, f.stamps, f.old)
        and audit["quarantined_waves"] == QUARANTINE
        and t["distinct_missing"] == 8,
        "hf32g_proof",
    )
    gaps = stage.record(bodies["extended.json"], "hf32g_gaps")
    require(
        encode(gaps) == bodies["extended.json"]
        and gaps.keys() == f.GAPS.keys()
        and all(
            encode([r["index"] for r in gaps[a]]) == encode(f.GAPS[a]) for a in "ab"
        )
        and f._distinct(gaps) == 8,
        "hf32g_gaps",
    )
    later = bodies["later.jsonl"]
    for arm in "ab":
        meta = original["arms"][arm]
        counts = t["arms"][arm]["counts"]
        items = (
            list(zip(f.LATER, later.splitlines(), strict=True)) if arm == "a" else []
        )
        raw = stage.locked(inputs / (arm + ".jsonl"), meta["input_sha256"])
        f._reconcile(arm, (raw, items, gaps[arm], counts), meta)
        require(
            t["arms"][arm]["reference"] == meta["input_sha256"]
            and counts["paired"] == len(raw.splitlines())
            and counts["gaps"] == len(gaps[arm])
            and counts["later"] == len(items),
            "hf32g_census",
        )

    saved = x._sealed(extended, extended_pin, x.OUTPUTS)
    index, files, _ = saved
    cases, runs = x._schedule(root, gaps)
    passes = {}
    for direction in x.PASSES:
        rows, columns, passes[direction] = x._pass(
            root, cases, runs, gaps, direction, saved
        )
        require(
            all(files[k] == v for k, v in columns.items())
            and all(files[a + ".jsonl"] == rows[a] for a in "ab"),
            "hf32g_decode",
        )
    expected = dict(
        **_recipe(proof_pin),
        passes=passes,
        deliveries={"a": 3, "b": 8},
        distinct_pcm=8,
        files={k: sha(v) for k, v in files.items()},
    )
    require(encode(expected) == encode(index), "hf32g_recipe")
    evidence = dict(
        proof=proof_pin,
        proof_files=t["files"],
        comparison=t["comparison"],
        extended=extended_pin,
        extended_files=index["files"],
        turbo=sha(encode(_recipe(proof_pin))),
        capture_revisions=[f.stamps.A, f.stamps.B],
        proof_runs=t["proof_runs"],
    )
    return later, {a: files[a + ".jsonl"] for a in "ab"}, audit, evidence, t["arms"]


def _second(i, clip, event, row):
    require(
        clip["id"] == f"blind-40-{i//4:03}-2"
        and type(clip["clip"]) is int
        and clip["clip"] == 2
        and clip["kind"] == 1
        and clip["parent"] is False
        and clip["shadow"] == ""
        and clip["start"] in (37120, 38400)
        and clip["start"] + clip["samples"] >= 56320,
        "hf32g_later",
    )
    # The ordinal above is checked against HF32-S. Reuse HF31-G's checks
    # for the waveform, wake trace and reads on a temporary input view.
    # Both the scored clip and its output echo keep their actual ordinal 2.
    g._clip(dict(clip, clip=1), event)
    require(
        row.keys() == g.OUTPUT | {"intermediate"}
        and row["schema"] == "nexa-hf32s-v1"
        and encode(row["intermediate"]) == encode(INTERMEDIATE),
        "hf32g_intermediate",
    )
    final = dict(row, schema=g.SCHEMA)
    del final["intermediate"]
    return final


def series(raw, folder, arm, cases, events):
    later = arm == "later"
    indices = f.LATER if later else f.GAPS[arm]
    n = 3 if later else 2
    copies = [stage.locked(folder / f"{arm}{j+1}.jsonl") for j in range(n)]
    body = copies[0]
    require(
        all(v == body for v in copies)
        and body.endswith(b"\n")
        and raw.endswith(b"\n")
        and len(body.splitlines()) == len(raw.splitlines()) == len(indices),
        "hf32g_replicas",
    )
    trials = {}
    keys = list(cases)
    pin = sha(raw)
    for i, line, result in zip(
        indices, raw.splitlines(keepends=True), body.splitlines(), strict=True
    ):
        clip = stage.record(line, "hf32g_input")
        key = keys[i]
        require(line == encode(clip) and clip["id"] == key, "hf32g_order")
        row = stage.record(result, "hf32g_output")
        if later:
            row = _second(i, clip, events[key], row)
        else:
            g._clip(clip, events[key])
        outcome = g._outcome(cases[key], clip, row, pin)
        evidence = {
            k: v
            for k, v in row.items()
            if k not in g.ECHO and not k.startswith("input_sha256")
        }
        trials[i] = g.Trial(clip, outcome, evidence)
    return trials, dict(input_sha256=pin, output_sha256=list(map(sha, copies)))
