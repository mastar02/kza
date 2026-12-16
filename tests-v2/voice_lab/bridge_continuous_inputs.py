"""BA8-C. Authenticate six historical synthetic files without opening any WAV."""

import json
import re

import bridge_proof_inputs as proof
import corpus
import experiment as exp
import flow_pairs_bank as bank
import flow_pairs_inputs as grid
import p12_increment_inputs as src
import rearm_proof_inputs as archived
import rebind_reads as binder
from experiment import require

ACQUISITION = "e56e44830c5c9fa2b0d69f2ca782732cedfdd3db"
ADAPTERS = [
    "a2737f3e74ccdc50e12c4a61a3991f0c65490fb2f978baaabeb928955598deec",
    "ffa6f763da5f63ad0b01094123ce37a246d31307b3827d2a2badb5a21aa1f756",
    "4c3ec578fbd1bbbccdf49fc24dc1460d292d98b761adc2d268868a029ba25515",
]
MANIFEST = "rc27pairs1/manifest.jsonl"
ZONES = "rc27pairs1/zones.jsonl"
PINS = {
    MANIFEST: grid.MANIFEST,
    ZONES: grid.ZONES,
    "rc27flow1/cur.jsonl": "b28dc532bb95172618a0bd1a7aabcbc93ee8c52ebc0bc0a2ae0b7fef03293963",
    "rc27flow1/sub.jsonl": "1d43dc1018d09755f0d235f204b87c41bb27c93375dabcee3d2174fd1c58ad46",
    "rc27flow1/cur.jsonl.cache.json": "81efdcab8d7fadadb66da2d0b722e56ebb730c734f638ddd16c70e4cc9334ced",
    "rc27flow1/sub.jsonl.cache.json": "c88e5da46dd62b0a8fd8c1304312c881a25636c5d0e44dd1147ef96de8c08881",
}
FROZEN = {
    "BRIDGE_CONTINUOUS.md": "1ba2a3000a3d4295edef03a73ed4d31928227aa0ec0d551d8b2304bfe970f909",
    "bridge_preflight.py": "8abf9dd9d6ee1f19e345ac1a3a31508ceedd7e051aff31b7361a43d6b19326bc",
    "bridge_formulas.py": "6bb091d3359834ded4dbdf10cdb651160734ff0f0840a662557b86d30c4dc24e",
    "bridge_courtesy.py": "4e46a7267694da9784a252c2e41178a9541019762a8cb8e9d0de4e3c9f4ba359",
    "flow_pairs_score.py": "079be418831f06a1c64becd47fdfee8d55088339c454f8fea9967a59a20e082b",
}
HEX = re.compile("[0-9a-f]{64}")
FRAME = bank.FRAME


def provenance():
    require(
        all(exp.digest(exp.LAB / name) == pin for name, pin in FROZEN.items()),
        "frozen",
    )
    return dict(
        acquisition=dict(git=ACQUISITION, adapters=ADAPTERS, inputs=PINS),
        analysis=exp.source(),
        frozen=FROZEN,
    )


def _read(root, name):
    return src.read(root, name, PINS[name])


def load(root):
    cases = src.mapping(_read(root, MANIFEST))
    require(len(cases) == bank.TOTAL, "manifest")
    streams = {}
    for method, arm in (("cur", "current"), ("sub", "subordinate")):
        name = f"rc27flow1/{method}.jsonl"
        events = src.mapping(_read(root, name))
        proof.validate_events(events, cases)
        side = json.loads(
            _read(root, name + ".cache.json"), object_pairs_hook=src.unique
        )
        if method == "cur":
            key = side["stored"]
            require(
                key["adapter"] == ADAPTERS
                and key["probe"] == binder.PROBE
                and type(key["arch"]) is str
                and key["arch"]
                and all(HEX.fullmatch(key[f]) for f in ("ort", "vad")),
                "historical_adapter",
            )
        require(
            side["capture_sha256"] == PINS[name]
            and archived.sidecar(archived.PAIRS, arm, side, events, key, False) is None,
            "unbound_capture",
        )
        streams[method] = events
    require(
        all(
            binder.same(streams["cur"][k]["trace"], streams["sub"][k]["trace"])
            for k in cases
        ),
        "different_trace",
    )
    return cases, streams


def _zone(z, samples, expected_source):
    source = z["source"]
    split, _, index, profile = source.split("-")
    require(source == expected_source and split in ("tune", "guard"), "zone_source")
    expected = corpus.phrases(split)[int(index)][1]
    require(
        HEX.fullmatch(z["source_sha256"])
        and HEX.fullmatch(z["body_sha256"])
        and z["expected"] == expected
        and z["request"] is (expected != "none")
        and z["action"] is (expected in corpus.EFFECTS)
        and z["profile"] == ("near", "far", "pause")[int(profile)]
        and all(type(z[f]) is int for f in ("onset", "end", "pause_ms"))
        and 0 <= z["onset"] < z["end"] <= samples
        and z["pause_ms"] >= 0,
        "zone",
    )
    return z["source_sha256"], z["body_sha256"], z["end"] - z["onset"], z["pause_ms"]


def labels(root, cases):
    # Only open the positional references once the shadow choices are fixed.
    rows = src.mapping(_read(root, ZONES))
    require(list(rows) == list(cases), "zone_order")
    sources = {z["source"]: z for r in rows.values() for z in r["zones"]}
    require(len(sources) == 2 * bank.PAIRS, "sources")
    plan = bank.plan(sources)
    seen = {}
    for i, (key, row) in enumerate(rows.items()):
        pair, variant = divmod(i, len(bank.GAPS))
        gap = bank.GAPS[variant]
        kind, left, right = plan[pair]
        case = cases[key]
        require(
            key == f"tune-90-{pair:03}-{variant}"
            and case["schema"] == "nexa-synthetic-v1"
            and case["split"] == "tune"
            and type(case["samples"]) is int
            and HEX.fullmatch(case["sha256"])
            and row["sha256"] == case["sha256"]
            and row["split"] == bank.SPLIT
            and row["kind"] == kind
            and type(row["pair"]) is int
            and row["pair"] == pair
            and type(row["gap_frames"]) is int
            and row["gap_frames"] == gap,
            "pair_identity",
        )
        a, b = row["zones"]
        for zone, source in ((a, left), (b, right)):
            identity = _zone(zone, case["samples"], source)
            require(seen.setdefault(source, identity) == identity, "different_source")
        require(
            a["body_sha256"] != b["body_sha256"]
            and type(row["separation_samples"]) is int
            and row["separation_samples"] == b["onset"] - a["end"]
            and b["onset"] // FRAME - (a["end"] + FRAME - 1) // FRAME == gap,
            "wrong_gap",
        )
    return rows
