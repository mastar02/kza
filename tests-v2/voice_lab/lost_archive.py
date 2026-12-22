"""WK314-A. Literal historical reads on the extra BA1 publications only."""

import json
from pathlib import Path

import numpy as np

import closing_inputs as wk
import live_choices as live
import shadow_inputs as sv
from experiment import Invalid, require
from hybrid_run import sha
from rebind_reads import same

FIELDS = {
    "key",
    "split",
    "cohort",
    "origin",
    "goal",
    "missed",
    "eligible",
    "outcome",
    "reference",
    "wave",
    "start",
    "end",
    "clip",
}


def _crop(root, case, row, pcm):
    start, end, pin = row["start"], row["end"], row["clip"]
    if pin is None:
        require(start is end is None and row["origin"] != "new", "wk314_missing")
        return
    require(
        type(pin) is str
        and pin in pcm
        and type(start) is type(end) is int
        and 0 <= start < end <= case["samples"]
        and start % wk.ceiling.STEP == end % wk.ceiling.STEP == 0,
        "wk314_interval",
    )
    wave = pcm[pin]
    require(
        type(wave) is np.ndarray
        and wave.dtype == np.dtype("<f4")
        and wave.dtype.metadata is None
        and wave.shape == (end - start,)
        and wave.flags.c_contiguous
        and not wave.flags.writeable
        and sha(wave) == pin,
        "wk314_float",
    )
    raw = wk.pcm(root, case["split"], case["id"], case["sha256"])
    require(len(raw) == 2 * case["samples"], "wk314_wave")
    if row["origin"] == "new":
        wk.unique(raw, start, end)
    units = np.frombuffer(raw, dtype="<i2")[start:end]
    require((units.astype("<f4") / 32768).tobytes() == wave.tobytes(), "wk314_samples")


def _texts(row, sub, event, variants):
    key = row["key"]
    (clip,) = sub["capture"][key]["clips"]
    (first,) = event["clips"]
    require(
        first["kind"] == 5
        and live.proof.signature(first) == live.proof.signature(clip)
        and (first["start"], first["end"]) == (row["start"], row["end"]),
        "wk314_delivery",
    )
    # _reference checks the slot, clip metadata, model and both reads.
    # Only reads[0] of rc26asr2 is the unpadded BA1 Turbo measurement.
    read = sub["reads"][key, 0]
    require(
        read["id"] == key
        and read["sha256"] == row["wave"]
        and read["samples"] == row["end"] - row["start"]
        and read["kind"] == 5
        and type(read["clip"]) is int
        and read["clip"] == 0,
        "wk314_turbo",
    )
    # SV1's base is the VP2 verifier. Its adapted column is a Cohere control.
    require(
        variants.keys() == {"base", *sv.ENGINES}
        and variants["base"]["text"] == first["shadow"],
        "wk314_columns",
    )
    texts = {"turbo": read["reads"][0]["text"]}
    texts.update({engine: variants[engine]["text"] for engine in sv.ENGINES})
    require(all(type(t) is str for t in texts.values()), "wk314_text")
    return texts


def _bank(root, split, summary, pins, rows, pcm):
    bank = live._reference(root, split, summary["inputs"], pins)
    corpus, events, _, variants = sv.load(root, split)
    require(
        list(corpus) == list(bank["manifest"]) and same(corpus, bank["manifest"]),
        "wk314_manifest",
    )
    sub = bank["subordinate"]
    out = {}
    for row, (key, case), old, event in zip(
        rows, corpus.items(), summary["result"]["rows"][split], events, strict=True
    ):
        wk._identity(case, old, None)
        require(same(event, bank["h90"][key]), "wk314_h90")
        clips = sub["capture"][key]["clips"]
        added = bank["cases"][key]["verified_extra"]
        origin = "new" if added else "ordinary" if clips else "unpublished"
        require(
            type(row) is dict
            and row.keys() == FIELDS
            and row["key"] == key
            and row["split"] == split
            and row["wave"] == case["sha256"]
            and row["reference"] == case["text"]
            and row["origin"] == old["origin"] == origin
            and row["cohort"] == old["cohort"]
            and old["clip_sha256"]
            == (live.proof.signature(clips[0]) if clips else None)
            and (row["goal"] is None or row["goal"] in wk.ceiling.GOALS)
            and type(row["eligible"]) is type(row["missed"]) is bool
            and type(row["outcome"]) is str,
            "wk314_position",
        )
        _crop(root, case, row, pcm)
        if added:
            require(key in variants, "wk314_columns")
            out[key] = _texts(row, sub, event, variants[key])
    require(len(out) == sum(live.ba1.GRID[split][2:]), "wk314_extras")
    return out


def load(root: Path, entries: list, pcm: dict) -> dict:
    """Join verified WK300 positions with BA1 and SV1, preserving empty strings.

    The caller authenticates the WK300 clocks and labels. Neither eligibility
    nor the text of any engine selects a row. SV1 validates its own historical
    H90 reads but those Turbo rereads are never returned or compared here.
    """
    try:
        require(root == live.exp.outside(root) and root.is_dir(), "wk314_root")
        grid = live.ba1.GRID
        require(
            type(entries) is list
            and len(entries) == sum(v[0] for v in grid.values())
            and type(pcm) is dict,
            "wk314_grid",
        )
        pins = {live.SUMMARY: live.front.SUMMARY}
        summary = json.loads(
            live.src.read(root, live.SUMMARY, live.front.SUMMARY),
            object_pairs_hook=live.src.unique,
        )
        result = summary["result"]
        require(
            result["schema"] == "nexa-synthetic-bridge-admission-v1"
            and result["production_authorized_by_report"] is False
            and result["rows"].keys() == grid.keys(),
            "wk314_source",
        )
        texts, offset = {}, 0
        for split, (count, *_) in grid.items():
            rows = entries[offset : offset + count]
            texts.update(_bank(root, split, summary, pins, rows, pcm))
            offset += count
        require(
            list(texts) == [r["key"] for r in entries if r["origin"] == "new"]
            and pcm.keys() == {r["clip"] for r in entries if r["clip"] is not None},
            "wk314_inventory",
        )
        for name, pin in pins.items():
            live.src.read(root, name, pin)
        return texts
    except Invalid:
        raise
    except Exception:
        raise Invalid("wk314_archive") from None
