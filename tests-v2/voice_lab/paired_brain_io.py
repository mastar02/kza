"""Bind native clips, original frozen Whisper responses and Rust receipts."""

import json
from collections import Counter
from pathlib import Path

import bridge_proof_inputs as native
import experiment as exp
import flow_pairs_bank as bank
import flow_pairs_inputs as pairs
import island_reads_inputs as frozen
import measure
import recognize
from experiment import require
from rebind_reads import same

CONCURRENCY = 4
RECEIPT = set(
    "id clip admitted reason path multi_rate_gate failure reply command_tail tail_checked "
    "reads_used reads_requested missing_read receipts playback decision_ms observation_ms "
    "confirmed posts llm_calls suggestion input_sha256 concurrency max_in_flight".split()
)
EFFECT = {"entity_id", "operation", "status"}


def lines(path):
    with path.open(encoding="utf8") as handle:
        for line in handle:
            yield json.loads(line, object_pairs_hook=frozen.unique)


def bind(name, events, rows, words, source):
    require(name in native.METHODS, "not_native")
    expected = [(key, i) for key, e in events.items() for i in range(len(e["clips"]))]
    require(list(rows) == list(words) == expected, "not_in_capture_order")
    decisions = {}
    for key, i in expected:
        event = events[key]
        c = event["clips"][i]
        r = rows[key, i]
        require(
            c.keys() == native.CLIP
            and r["id"] == key
            and same(r["clip"], i)
            and r["sha256"] == event["sha256"]
            and r["start"] == c["start"]
            and r["end"] == c["end"]
            and r["samples"] == c["end"] - c["start"]
            and measure.words(r["reads"][0]["text"]) == words[key, i],
            "different_clip",
        )
        # Keep all original fields including the frozen PCM hash. Rust only
        # deserializes Clip. The extra binding separates identical policies.
        decisions[key, i] = r | c | {"paired_source": {"method": name, **source}}
    return decisions


def load(args, work):
    require(args.hints is False, "hints_forbidden")
    root, _, paths, pins = pairs.locate(args)
    frozen.merge_pins(pins, frozen.external(args))
    native.check_pins(pins)
    cases, _, streams, protocol = frozen.load(args, work)
    manifest = recognize.indexed(root / "manifest.jsonl")
    zones = recognize.indexed(root / "zones.jsonl")
    grid = [
        f"tune-90-{n:03}-{i}" for n in range(bank.PAIRS) for i in range(len(bank.GAPS))
    ]
    require(list(cases) == list(manifest) == list(zones) == grid, "pair_order")
    for key in grid:
        require(
            cases[key]["sha256"] == manifest[key]["sha256"] == zones[key]["sha256"]
            and cases[key]["sources"] == [z["source"] for z in zones[key]["zones"]],
            "different_sources",
        )
    frozen.merge_pins(
        pins, ((root / (key + ".wav"), m["sha256"]) for key, m in manifest.items())
    )
    methods = {}
    for name in native.METHODS:
        events = dict(zip(grid, lines(paths[name]), strict=True))
        require(all(e["id"] == key for key, e in events.items()), "capture_id")
        native.validate_events(events, manifest)
        rows = frozen.read_slots(Path(getattr(args, "reads_" + name)[0]))
        exp.verify_crops(root, manifest, events, rows)
        binding = protocol["methods"][name]
        binding["sidecar_sha256"] = pins[Path(str(paths[name]) + ".cache.json")]
        decisions = bind(name, events, rows, streams[name], binding)
        methods[name] = (events, decisions)
    native.check_pins(pins)
    return zones, methods, protocol, pins


def effect_fields(entry, *, history=False):
    require(
        set(entry) == (EFFECT | {"effects"} if history else EFFECT)
        and all(type(entry[k]) is str for k in EFFECT),
        "bad_effect",
    )


def validated(row, decision, expected_hash):
    require(
        set(row) == RECEIPT
        and same(row["input_sha256"], expected_hash)
        and type(row["clip"]) is int
        and all(
            type(row[k]) is bool
            for k in ("admitted", "tail_checked", "missing_read", "confirmed")
        )
        and all(
            type(row[k]) is int and row[k] >= 0
            for k in (
                "decision_ms",
                "observation_ms",
                "reads_requested",
                "reads_used",
                "llm_calls",
            )
        )
        and row["decision_ms"] <= row["observation_ms"]
        and row["command_tail"] == decision["command_tail"]
        and row["reads_used"] == min(1, row["reads_requested"])
        and row["missing_read"] is (row["reads_requested"] > 1)
        and all(
            row[k] is None or type(row[k]) is str
            for k in ("path", "reason", "multi_rate_gate", "failure")
        )
        and all(type(row[k]) is str for k in ("playback", "reply"))
        and all(type(row[k]) is list for k in ("posts", "receipts")),
        "bad_receipt",
    )
    for post in row["posts"]:
        require(
            set(post) == {"path", "body"}
            and type(post["path"]) is str
            and type(post["body"]) is dict,
            "bad_post",
        )
    for entry in row["receipts"]:
        effect_fields(entry, history=True)
        require(type(entry["effects"]) is list, "bad_effects")
        for effect in entry["effects"]:
            effect_fields(effect)
    # Independently reconstruct the Rust harness's confirmation bit. Invalid
    # evidence is distinct from a valid but unconfirmed or misdirected effect.
    observed = [e for r in row["receipts"] for e in r["effects"]]
    targets = [p["body"].get("entity_id") for p in row["posts"]]
    confirmed = (
        row["admitted"]
        and bool(targets)
        and bool(row["receipts"])
        and all(r["status"] == "confirmed" and r["effects"] for r in row["receipts"])
        and all(e["status"] == "confirmed" for e in observed)
        and all(type(t) is str for t in targets)
        and Counter(targets) == Counter(e["entity_id"] for e in observed)
    )
    require(row["confirmed"] is confirmed, "inconsistent_confirmation")


def receipts(path, decisions, sha, suggestion):
    expected = list(bytes.fromhex(sha))
    require(len(expected) == 32, "decision_hash")
    result = {}
    for key, row in zip(decisions, lines(path), strict=True):
        require((row["id"], row["clip"]) == key, "receipt_order")
        validated(row, decisions[key], expected)
        result[key] = row
    measure.mock_load(result, (CONCURRENCY, suggestion), require_peak=True)
    return result
