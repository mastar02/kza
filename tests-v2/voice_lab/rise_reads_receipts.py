"""Verify the signed ASR artifacts and the six isolated synthetic Brain runs."""

from collections import Counter
from types import SimpleNamespace

import corpus
import direct_wishes_evidence as wire
import experiment as exp
import measure
import recognize
import rise_reads as producer
import rise_reads_inputs as inputs
from ablate_transcript import fingerprint
from bridge_proof_inputs import check_pins
from experiment import require
from paired_brain_io import lines
from rebind_reads import same, timing
from rise_reads_inputs import ARMS, SPLITS

PROFILES = wire.RECEIPTS
CONCURRENCY = 4
SHA = inputs.native.audit.SHA


def source():
    state = inputs.source()
    for name in (
        "rise_reads_score.py",
        "rise_reads_receipts.py",
        "paired_brain_score.py",
        "island_reads_score.py",
    ):
        path = exp.LAB / name
        require(path.is_file() and not path.is_symlink(), "missing_reader")
        state["runners"][path.relative_to(exp.ROOT).as_posix()] = exp.digest(path)
    return state


def _report(args, pins):
    root = args.reads
    path = root / "run.json"
    require(SHA.fullmatch(args.sha256), "invalid_read_pin")
    pins[path] = args.sha256
    check_pins(pins)
    run = inputs.native.files.read_object(path)
    p = run["protocol"]
    recipe = SimpleNamespace(
        sha256=p["geometry_sha256"], changes_sha256=p["changes_sha256"]
    )
    files = run["artifacts"]
    require(
        run["schema"] == producer.SCHEMA
        and run["scope"] == "synthetic_only"
        and run["state"] == "complete"
        and run["source"]["dirty"] is False
        and wire.GIT.fullmatch(run["source"]["git"])
        and same(run["source"]["runners"], inputs.source()["runners"])
        and all(
            run[k] is False
            for k in (
                "production_authorized_by_report",
                "rollout_eligible",
                "physical_actions_measured",
                "service_latency_measured",
                "redeliveries_measured",
                "effects_measured",
            )
        )
        and run["isolated_clips"] is True
        and same(p, producer.recipe(recipe))
        and SHA.fullmatch(recipe.sha256)
        and SHA.fullmatch(recipe.changes_sha256)
        and run["protocol_sha256"] == fingerprint(p)
        and set(files) == {"cases.jsonl", "skipped.jsonl", *producer.DECISIONS.values()}
        and all(SHA.fullmatch(x) for x in files.values())
        and run["cases_sha256"] == files["cases.jsonl"],
        "different_asr_producer",
    )
    inputs.native.files.merge_pins(
        pins, ((root / name, h) for name, h in files.items())
    )
    check_pins(pins)
    return run


def _identity(row):
    split, key, i = row["split"], row["id"], row["ordinal"]
    require(
        split in SPLITS
        and recognize.ID.fullmatch(key)
        and key.startswith("tune-90-" if split == "pairs" else split + "-")
        and type(i) is int
        and i >= 0
        and SHA.fullmatch(row["sha256"])
        and SHA.fullmatch(row["change_sha256"]),
        "bad_slot",
    )
    return key, i


def _reference(row):
    labels = row["labels"]
    names = ("first", "second") if row["split"] == "pairs" else ("only",)
    require(
        type(labels) is list
        and len({v["position"] for v in labels}) == len(labels)
        and all(v["position"] in names for v in labels),
        "wrong_zone",
    )
    words = None
    for z in labels:
        key = z["source"]
        require(
            recognize.ID.fullmatch(key)
            and key.split("-")[0] in SPLITS[:3]
            and SHA.fullmatch(z["sha256"])
            and bool(z["matches"])
            and set(z["matches"]) <= set(ARMS),
            "wrong_body",
        )
        split, _, index, _ = key.split("-")
        text, expected = corpus.phrases(split)[int(index)]
        require(
            z["expected"] == expected
            and z["request"] is (expected != "none")
            and z["action"] is bool(measure.expected_posts(expected))
            and (
                split in ("tune", "guard")
                if row["split"] == "pairs"
                else (key == row["id"] and z["sha256"] == row["sha256"])
            ),
            "different_body",
        )
        for a, m in z["matches"].items():
            edge = m["edge"]
            require(
                type(m["contacts"]) is int
                and m["contacts"] > 0
                and type(m["whole"]) is bool
                and same(edge["ordinal"], row["ordinal"])
                and edge["overlap_samples"] > 0
                and m["whole"]
                is (m["contacts"] == 1 and row["arms"][a]["shape"] == "whole"),
                "different_contact",
            )
        words = measure.words(text)
    for arm in ARMS:
        contacts = sum(arm in z["matches"] for z in labels)
        require(
            row["arms"][arm]["shape"]
            in (("outside",), ("whole", "partial"), ("mixed",))[contacts],
            "different_shape",
        )
    return words if len(labels) == 1 else None


def _decision(row, a, decision, ref):
    key, i = _identity(row)
    c = row["arms"][a]
    record = row["readings"][a]
    clip = {k: decision[k] for k in wire.native.CLIP - {"start", "end"}} | dict(
        start=c["start"], end=c["end"]
    )
    wire._read(
        decision, key, i, dict(schema="nexa-synthetic-v1", sha256=row["sha256"]), clip
    )
    require(
        same(decision["kind"], 1)
        and type(decision["solo"]) is bool
        and decision["leading_speech_cut"] is False
        and isinstance(decision["shadow"], str)
        and type(decision["shadow_ms"]) is int
        and 0 <= decision["shadow_ms"] < 2**32
        and all(type(c[k]) is int for k in ("start", "end", "kind", "samples"))
        and 0 <= c["start"] < c["end"]
        and c["start"] % inputs.geometry.score.FRAME == 0
        and all(timing(decision[k]) and decision[k] <= 1 for k in ("score", "rms"))
        and c["conflict"] is False
        and c["unique"] is True
        and same(c["samples"], decision["samples"])
        and c["samples"] > 0
        and c["publication_sha256"]
        == inputs.geometry.score.publication_signature(decision)
        and c[row["clock"]] == decision["command_tail"] == record["command_tail"]
        and decision["command_tail"] in measure.TAIL_STATES
        and SHA.fullmatch(record["padded_pcm_f32le_sha256"])
        and SHA.fullmatch(record["pcm_f32le_sha256"])
        and record["pcm_f32le_sha256"] == c["pcm_f32le_sha256"]
        and record["decision_sha256"] == fingerprint(decision),
        "changed_decision",
    )
    for h, stats in zip(decision["reads"], record["readings"], strict=True):
        words = measure.words(h["text"])
        require(
            same(
                stats,
                dict(
                    sha256=fingerprint(h),
                    words=len(words),
                    reference_words=len(ref) if ref else None,
                    errors=measure.edits(ref, words) if ref else None,
                ),
            ),
            "changed_hypothesis",
        )


def _extension(row):
    # Reconstruct the exact change document chosen by rise_compare, including
    # its *positive* attribution and empty wave-level blocker list. An entry in
    # skipped.jsonl cannot be promoted merely by moving its ID into a script.
    change = {k: row[k] for k in ("split", "id", "ordinal", "sha256")}
    change.update(attributable=True, blockers=[])
    for a in ARMS:
        change[a] = {k: row["arms"][a][k] for k in inputs.geometry.score.EXPORT}
    paired = row["split"] == "pairs"
    require(
        set(row)
        == set(
            "split id ordinal sha256 kind change_sha256 clock labels arms order readings".split()
        )
        | ({"pair", "gap_frames"} if paired else set())
        and set(row["arms"]) == set(row["readings"]) == set(ARMS)
        and row["change_sha256"] == fingerprint(change)
        and row["kind"]
        in (
            ("requests", "control_first", "control_last")
            if paired
            else ("request", "control")
        )
        and not (
            row["arms"]["variant"]["shape"] == "mixed"
            and row["arms"]["base"]["shape"] != "mixed"
        )
        and all(
            (c["early"] in measure.TAIL_STATES if paired else c["early"] is None)
            and c["late"] in measure.TAIL_STATES
            for c in row["arms"].values()
        ),
        "blocked_or_changed_selection",
    )


def reads(args, pins):
    run = _report(args, pins)
    rows = list(lines(args.reads / "cases.jsonl"))
    skips = list(lines(args.reads / "skipped.jsonl"))
    blocked = run["waves_with_blockers"]
    require(
        same(run["eligible"], len(rows))
        and same(run["excluded"], len(skips))
        and same(run["changes"], len(rows) + len(skips))
        and len({_identity(r) for r in rows + skips}) == run["changes"]
        and run["asr_measured"] is bool(rows)
        and type(blocked) is int
        and blocked >= 0
        and run["geometry_veto"] is bool(blocked or skips)
        and all(r["reasons"] for r in skips)
        and same(
            run["exclusions"], dict(Counter(k for r in skips for k in r["reasons"]))
        )
        and same(
            run["by_split"],
            {
                s: dict(
                    eligible=sum(r["split"] == s for r in rows),
                    excluded=sum(r["split"] == s for r in skips),
                )
                for s in SPLITS
            },
        ),
        "wrong_coverage",
    )
    scripts = {
        a: list(lines(args.reads / name)) for a, name in producer.DECISIONS.items()
    }
    require(all(len(v) == len(rows) for v in scripts.values()), "missing_decisions")
    for n, row in enumerate(rows):
        _extension(row)
        c, d = (row["arms"][a] for a in ARMS)
        require(
            row["order"] == list(ARMS if n % 2 == 0 else ARMS[::-1])
            and c["kind"] == d["kind"] == 1
            and c["start"] - d["start"] == inputs.geometry.score.FRAME
            and c["end"] == d["end"]
            and c["publication_sha256"] == d["publication_sha256"]
            and row["clock"] == ("early" if row["split"] == "pairs" else "late")
            and c[row["clock"]] == d[row["clock"]],
            "wrong_pair",
        )
        ref = _reference(row)
        for arm in ARMS:
            _decision(row, arm, scripts[arm][n], ref)
    return run, rows, scripts


def receipts(args, run, scripts, pins):
    files = {}
    if not run["eligible"] and args.base_pins is None and args.variant_pins is None:
        return {}, {}, {}, False
    require(wire.GIT.fullmatch(args.brain_git), "missing_brain_commit")
    for arm in ARMS:
        for profile, digest in zip(PROFILES, getattr(args, arm + "_pins"), strict=True):
            require(SHA.fullmatch(digest), "invalid_receipt_pin")
            files[f"{arm}.{profile}.receipts.jsonl"] = digest
    inputs.native.files.merge_pins(
        pins, ((args.receipts / name, pin) for name, pin in files.items())
    )
    check_pins(pins)
    receipts, loads = {}, {}
    for profile in PROFILES:
        receipts[profile], loads[profile] = {}, {}
        for arm in ARMS:
            path = args.receipts / f"{arm}.{profile}.receipts.jsonl"
            expected = list(bytes.fromhex(run["artifacts"][producer.DECISIONS[arm]]))
            observed = list(lines(path))
            for script, r in zip(scripts[arm], observed, strict=True):
                wire._receipt(r, script, expected)
            loads[profile][arm] = measure.mock_load(
                dict(enumerate(observed)),
                (CONCURRENCY, wire.PROFILES[profile]),
                require_peak=True,
            )
            receipts[profile][arm] = observed
    return files, receipts, loads, True
