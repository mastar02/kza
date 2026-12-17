"""WT6-I. Frozen synthetic first deliveries and one diagnostic tail ablation."""

from dataclasses import dataclass
from pathlib import Path
import wave

import numpy as np

import addressed_inputs as ai
import addressed_reads as ba
import addressed_run as acquisition
import bridge_reserves as bridge
import endpoint_reads as ep
import experiment as exp
import ma1_report as ma
import profile_stage as stage
import transition_report as tr
from experiment import Invalid, require
from granite_inputs import READS
from hybrid_run import encode, sha

PROTOCOL = "d27b1051ca72f721af1628d471602f0a464b50ec3fb2b321ef0fa0d77a4df606"
TAIL = 5120
# Fields added by addressed_reads._proof to the preflight identity.
PASS_FIELDS = {
    "direction",
    "files",
    "signals",
    "deliveries",
    "unique_pairs",
    "load",
    "samples",
}


@dataclass(frozen=True, repr=False, eq=False)
class Item:
    meta: dict
    a: np.ndarray | None
    b: np.ndarray | None
    original: dict | None


def _ba15(root):
    data = ai.load(root, acquisition.NATIVE, acquisition._spec(READS["replay"]))
    cases, runs, capture = data
    capture_pin = sha(encode(capture))
    tables, columns = {}, {}
    # Authenticate the original preflight instead of generating an identity
    # with this checkout's Git, packages or device. No ASR or GPU inspection.
    for direction in ("forward", "reverse"):
        cols, raw = ba._read(ba._target(root, direction), READS[direction])
        record = stage.record(raw, "wt6_report")
        identity = {k: v for k, v in record.items() if k not in PASS_FIELDS}
        require(
            sha(encode(identity)) == READS["identity"]
            and identity["capture_sha256"] == capture_pin
            and encode(identity["seals"]) == encode(capture["seals"]),
            "wt6_origin",
        )
        # Checks the external interval map as well as crop lengths, source
        # metadata, telemetry, file hashes and read sharing across arms.
        rows, _ = ba._check(root, data, identity, direction, cols, raw)
        tables[direction] = rows["current"]
        columns[direction] = sha(cols["current"])
    forward, reverse = tables["forward"], tables["reverse"]
    require(
        len(forward) == len(reverse)
        and all(
            ba._semantic(x) == ba._semantic(y)
            for x, y in zip(forward, reverse, strict=True)
        ),
        "wt6_parity",
    )
    reads = {(row["id"], row["clip"]): row for row in forward}
    seals = dict(
        capture=capture_pin,
        manifest=ai.MANIFEST,
        reads=dict(READS),
        current=columns,
    )
    return cases, runs["current"], reads, seals


def _ma1(root):
    fixture = ma._fixture()
    cases, streams, columns = tr._frozen(root, fixture)
    events, reads = bridge.bind(cases, streams, columns)
    seals = dict(
        manifest=fixture.manifest,
        capture=list(fixture.capture),
        producer=fixture.producer,
        reader=fixture.seal,
        cur=sha(columns["cur"]),
    )
    return cases, events["cur"], reads["cur"], seals


def _window(case, start, end):
    if case["suite"] == "ba15":
        left, right, echo = case["onset"], case["end"], 1760
    else:
        left, right = case["source_start"], case["source_end"]
        echo = 2192 if case["profile"] in ("far", "brisk") else 0
    require(
        all(type(n) is int for n in (left, right, start, end))
        and 0 <= start < end <= case["samples"]
        and 0 <= left < right <= case["samples"],
        "wt6_geometry",
    )
    if start > left or end < right:
        return "partial"
    if end - right < echo + TAIL:
        return "short"
    return None


def _item(bank, case, event, original):
    clips = event["clips"]
    suite = case["suite"]
    category = case["category"]
    if suite == "ma1" and not case["request"]:
        category = "rival"
    meta = dict(
        suite=suite,
        id=case["id"],
        voice=case["voice_index"],
        profile=case["profile"],
        pair=case["pair"],
        category=category,
        text=case["text"],
        clips=len(clips),
        shadow="",
        kind=None,
        start=None,
        end=None,
        abstain="absent",
        identical=False,
    )
    if not clips:
        require(original is None, "wt6_absent")
        return Item(meta, None, None, None)

    first = clips[0]
    start, end = first["start"], first["end"]
    abstain = _window(case, start, end)
    require(
        type(original) is dict
        and original["id"] == case["id"]
        and type(original["clip"]) is int
        and original["clip"] == 0
        and type(first["kind"]) is int
        and first["kind"] in (1, 5)
        and type(first["shadow"]) is str,
        "wt6_first",
    )
    ba.binding._read(original, event, first)
    raw = stage.locked(bank / (case["id"] + ".wav"), case["sha256"])
    # Bytes-backed views cannot be made writeable and retain no surrounding
    # samples. The two signals have independent immutable storage.
    pcm = ep.pcm(raw, case)[start:end].astype("<f4", copy=False).tobytes()
    a = np.frombuffer(pcm, dtype="<f4")
    b = None
    if abstain is None:
        size = TAIL * a.itemsize
        changed = pcm[:-size] + bytes(size)
        b = np.frombuffer(changed, dtype="<f4")
        meta["identical"] = changed == pcm
    meta.update(
        shadow=first["shadow"],
        kind=first["kind"],
        start=start,
        end=end,
        abstain=abstain,
    )
    return Item(meta, a, b, original)


def _select(bank, grid, cases, events, reads, pairs):
    # The path component comes only from the closed, ordered recipe.
    labels = tuple(grid())
    require(list(cases) == list(events) == [r["id"] for r in labels], "wt6_order")
    require(
        list(reads)
        == [(k, i) for k, e in events.items() for i in range(len(e["clips"]))],
        "wt6_slots",
    )
    items = []
    for label in labels:
        key = label["id"]
        case, event = cases[key], events[key]
        require(
            event["id"] == key
            and event["sha256"] == case["sha256"]
            and all(
                type(case[k]) is type(v) and case[k] == v for k, v in label.items()
            ),
            "wt6_label",
        )
        if label["pair"] in pairs:
            items.append(_item(bank, case, event, reads.get((key, 0))))
    return items


def load(root: Path) -> tuple[list[Item], dict]:
    """Return BA15 current (0,4), then MA1 cur (0), always in manifest order."""
    try:
        require(exp.digest(exp.LAB / "TAIL_ABLATION.md") == PROTOCOL, "wt6_plan")
        stage.private(root, folder=True)
        cases, events, reads, ba_seals = _ba15(root)
        items = _select(root / ai.BANK, ai.bank.grid, cases, events, reads, (0, 4))
        require(len(items) == 192, "wt6_ba15")
        cases, events, reads, ma_seals = _ma1(root)
        items.extend(
            _select(
                root / "ma1-bank-a", ma.ma1_reserve.grid, cases, events, reads, (0,)
            )
        )
        require(len(items) == 224, "wt6_ma1")
    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        AttributeError,
        IndexError,
        OverflowError,
        RecursionError,
        StopIteration,
        EOFError,
        wave.Error,
    ):
        raise Invalid("wt6_inputs") from None
    return items, dict(protocol=PROTOCOL, ba15=ba_seals, ma1=ma_seals)
