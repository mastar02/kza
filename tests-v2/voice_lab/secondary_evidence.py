"""WK366-V. Join synthetic H90 publications and fixed SV1 witnesses by BA1 slot."""

import json
from pathlib import Path

from experiment import Invalid, require
import live_choices as live
import lost_archive
from rebind_reads import timing
import shadow_inputs as sv

WITNESSES = ("parakeet", "cohere", "nano")


def _witnesses(clip, columns, archived):
    require(
        type(columns) is dict
        and columns.keys() == {"base", *sv.ENGINES}
        and all(columns[name]["text"] == archived[name] for name in sv.ENGINES),
        "wk366_columns",
    )
    # VP2's base is the fixed 320/320 Parakeet read. Its own measured time
    # can be zero and is independent of the volatile H90 shadow_ms.
    base = columns["base"]
    require(
        base["name"] == "base"
        and type(base["left_ms"]) is type(base["right_ms"]) is int
        and base["left_ms"] == base["right_ms"] == 320
        and base["text"] == clip["shadow"],
        "wk366_base",
    )
    out = {}
    for name in WITNESSES:
        read = base if name == "parakeet" else columns[name]
        text, ms = read["text"], read["latency_ms"]
        require(
            type(text) is str
            and len(text.encode()) <= 16384
            and timing(ms)
            and (name == "parakeet" or ms > 0),
            "wk366_read",
        )
        out[name] = dict(text=text, latency_ms=ms)
    return out


def _bank(root, split, rows, prior, archived):
    cases, events, _, columns = sv.load(root, split)
    require(
        len(cases) == len(events) == len(rows)
        and list(cases) == [e["id"] for e in events]
        and list(columns)
        == [e["id"] for e in events if e["clips"] and e["clips"][0]["kind"] == 5],
        "wk366_order",
    )
    live.native.validate_events({e["id"]: e for e in events}, cases)
    out = {}
    for row, (key, case), old, event in zip(
        rows, cases.items(), prior, events, strict=True
    ):
        require(
            row["key"] == key == case["id"] == old["id"]
            and row["split"] == split == case["split"] == old["bank"]
            and row["wave"] == case["sha256"] == old["sha256"]
            and row["reference"] == case["text"]
            and row["origin"] == old["origin"],
            "wk366_position",
        )
        # H90 can have other type-5 events. Never fill a cancelled WK300
        # closure, or a publication already on the ordinary path, from them.
        if row["origin"] != "new":
            continue
        require(
            row["outcome"] in ("timely", "missing_start", "missing_end", "late")
            and len(event["clips"]) == event["selected"] == event["detected"] == 1
            and not any(event[k] for k in live.native.COUNTERS[2:]),
            "wk366_dispatch",
        )
        clip = event["clips"][0]
        require(
            clip["kind"] == 5
            and clip["solo"]
            and not clip["leading_speech_cut"]
            and clip["command_tail"] == "quiet"
            and clip["shadow"].strip()
            and (clip["start"], clip["end"]) == (row["start"], row["end"])
            and live.proof.signature(clip) == old["clip_sha256"],
            "wk366_clip",
        )
        out[key] = dict(
            clip=clip.copy(),
            witnesses=_witnesses(clip, columns[key], archived[key]),
        )
    return out


def load(root: Path, entries: list, pcm: dict) -> dict:
    """Return the 117 verified extra publications in WK314 inventory order.

    WK314 authenticates the crops and BA1 proof. Reopen SV1 for its latencies
    and H90 metadata, binding each signature again to the sealed BA1 record.
    Empty alternate texts and slow witnesses remain observations.
    """
    try:
        archived = lost_archive.load(root, entries, pcm)
        prior = json.loads(
            live.src.read(root, live.SUMMARY, live.front.SUMMARY),
            object_pairs_hook=live.src.unique,
        )["result"]["rows"]
        out, offset = {}, 0
        for split, (count, *_) in live.ba1.GRID.items():
            rows = entries[offset : offset + count]
            out.update(_bank(root, split, rows, prior[split], archived))
            offset += count
        require(
            len(out) == 117
            and list(out)
            == list(archived)
            == [r["key"] for r in entries if r["origin"] == "new"],
            "wk366_inventory",
        )
        return out
    except Invalid:
        raise
    except Exception:
        raise Invalid("wk366_evidence") from None
