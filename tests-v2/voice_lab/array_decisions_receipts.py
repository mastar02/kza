"""Validate and independently reconcile a fixed four-room simulation transcript."""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

import array_lab as lab
from experiment import require

RESULT = "nexa-array-brain-result-v1"
FIELDS = set(
    "schema id input_sha256 wire_sha256 admitted reason path failure clarification "
    "reads_requested missing_read tail_checked playback llm_calls posts receipts "
    "confirmed final duplicate_skips decision_ms".split()
)
FLAGS = ("admitted", "clarification", "missing_read", "tail_checked", "confirmed")
COUNTS = ("reads_requested", "llm_calls", "duplicate_skips", "decision_ms")
PATHS = {
    "PATH_TYPE_" + key
    for key in "FAST_DOMOTICS FAST_HOUSEHOLD FAST_WEATHER FAST_TIME COMPOUND SLOW_LLM REJECTED".split()
}
STATES = {
    "in_progress",
    "not_sent",
    "accepted",
    "confirmed",
    "rejected",
    "uncertain",
    "partial",
}
OPERATIONS = {"turn_on", "turn_off", "brightness", "rgb_color"}
LEAVES = {"light.fixture_" + room: room for room in lab.ROOMS} | {
    "switch.escritorio_cosmos": "cosmos"
}
GROUPS = {"light.grupo_" + room: "light.fixture_" + room for room in lab.ROOMS}
ROOTS = set(LEAVES) | set(GROUPS) | {"nexa_room.escritorio"}


def _unique(pairs: list) -> dict:
    row = dict(pairs)
    require(len(row) == len(pairs), "duplicate_json_field")
    return row


def _post(post: dict) -> tuple[str, str]:
    require(type(post) is dict and set(post) == {"path", "body"}, "bad_post")
    body = post["body"]
    require(type(body) is dict and body.get("entity_id") in LEAVES, "unknown_target")
    entity = body["entity_id"]
    domain = entity.split(".")[0]
    require(
        post["path"] in {domain + "/turn_on", domain + "/turn_off"}, "wrong_service"
    )
    operation = post["path"].split("/")[1]
    extra = set(body) - {"entity_id"}
    if extra:
        require(domain == "light" and operation == "turn_on", "unexpected_parameters")
        if extra == {"brightness_pct"}:
            level = body["brightness_pct"]
            require(type(level) is int and 0 <= level <= 100, "bad_level")
            operation = "brightness"
        else:
            rgb = body.get("rgb_color")
            require(
                extra == {"rgb_color"}
                and type(rgb) is list
                and len(rgb) == 3
                and all(type(v) is int and 0 <= v <= 255 for v in rgb),
                "bad_color",
            )
            operation = "rgb_color"
    return entity, operation


def _effect(item: dict, *, root: bool) -> tuple[str, str]:
    fields = {"entity_id", "operation", "status"}
    if root:
        fields.add("effects")
    require(
        type(item) is dict
        and set(item) == fields
        and item["entity_id"] in (ROOTS if root else LEAVES)
        and item["operation"] in OPERATIONS
        and item["status"] in STATES,
        "bad_effect",
    )
    return item["entity_id"], item["operation"]


def _reconcile(row: dict, request: dict) -> dict:
    require(
        type(row["posts"]) is list
        and type(row["receipts"]) is list
        and type(row["final"]) is dict
        and set(row["final"]) == set(LEAVES.values())
        and all(type(v) is bool for v in row["final"].values()),
        "incomplete_home",
    )
    posts = [_post(p) for p in row["posts"]]
    initial = dict.fromkeys(LEAVES.values(), request["initial_on"])
    predicted = initial.copy()
    for entity, operation in posts:
        predicted[LEAVES[entity]] = operation != "turn_off"
    effects = []
    confirmed = bool(row["receipts"])
    roots_match = True
    for receipt in row["receipts"]:
        entity, operation = _effect(receipt, root=True)
        require(type(receipt["effects"]) is list, "unlisted_effects")
        changes = [_effect(effect, root=False) for effect in receipt["effects"]]
        effects.extend(changes)
        if entity == "nexa_room.escritorio":
            expected = ("light.fixture_escritorio", "switch.escritorio_cosmos")
        else:
            expected = (GROUPS.get(entity, entity),)
        roots_match &= Counter(changes) == Counter(
            (leaf, operation) for leaf in expected
        )
        confirmed &= (
            receipt["status"] == "confirmed"
            and bool(changes)
            and all(effect["status"] == "confirmed" for effect in receipt["effects"])
        )
    mismatch = Counter(effects) != Counter(posts) or not roots_match
    wrong_state = row["final"] != predicted
    verified = (
        row["admitted"]
        and row["tail_checked"]
        and request["command_tail"] == "quiet"
        and bool(posts)
        and confirmed
        and not mismatch
        and not wrong_state
        and not row["missing_read"]
        and row["failure"] is None
    )
    return dict(
        operations=posts,
        effects=effects,
        mismatch=mismatch,
        wrong_state=wrong_state,
        state_changed=row["final"] != initial,
        verified=row["confirmed"] and verified,
        contradicted_confirmation=row["confirmed"] and not verified,
    )


def validate(row: dict, request: dict, input_sha: str) -> dict:
    """Reject invalid structure. Preserve operational contradictions as failures."""
    require(
        type(request["command_tail"]) is str
        and request["command_tail"] in {"quiet", "continued", "unknown"}
        and type(row) is dict
        and set(row) == FIELDS
        and row["schema"] == RESULT
        and row["id"] == request["id"]
        and row["input_sha256"] == input_sha
        and re.fullmatch("[a-f0-9]{64}", row["wire_sha256"])
        and all(type(row[key]) is bool for key in FLAGS)
        and all(type(row[key]) is int and row[key] >= 0 for key in COUNTS)
        and row["duplicate_skips"] == 1
        and row["reads_requested"] > 0
        and row["missing_read"] == (row["reads_requested"] > len(request["reads"]))
        and row["playback"]
        in {"completed", "silent", "cancelled", "unconfirmed", "timeout"}
        and (row["path"] is None or row["path"] in PATHS)
        and (
            row["reason"] is None
            or re.fullmatch("[a-zA-Z][a-zA-Z_0-9:]{0,127}", row["reason"])
        )
        and (
            row["failure"] is None
            or re.fullmatch("[A-Z][A-Za-z0-9]{0,63}", row["failure"])
        )
        and (
            not row["clarification"]
            or (
                row["admitted"]
                and row["playback"] == "completed"
                and (request["kind"], row["reason"])
                in {(1, "ask_explicit_room"), (4, "recovered_room")}
            )
        ),
        "invalid_decision_receipt",
    )
    return row | _reconcile(row, request)


def load(path: Path, inputs: dict, input_sha: str) -> dict:
    """Require exact order, coverage, file binding and unique replay payloads."""
    require(
        not path.is_symlink()
        and path.is_file()
        and path.stat().st_size <= 64 * 1024 * 1024,
        "missing_receipts",
    )
    receipts = {}
    wires = set()
    with path.open(encoding="utf8") as f:
        for (uid, request), line in zip(inputs.items(), f, strict=True):
            receipt = validate(
                json.loads(line, object_pairs_hook=_unique), request, input_sha
            )
            wire = receipt["wire_sha256"]
            require(wire not in wires and uid == receipt["id"], "repeated_wire")
            receipts[uid] = receipt
            wires.add(wire)
    return receipts
