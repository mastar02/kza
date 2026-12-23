"""HP1038. Three identity-bound views of the 65 FT64 secondary deliveries.

Pin the small derived export, generated in the historical checkout by
paired_verifier_source.freeze(). The export fixes all indices, primary
readings, reference texts and digests before starting the CPU jobs.
"""

from pathlib import Path
import re

import numpy as np

import delivery_signal_words as words
import endpoint_reads as audio
from experiment import require
from hybrid_run import encode, sha
import paired_verifier_source as src
import profile_stage as stage
import signal_views

PIN = "9b2514e5872a427f985f77ae8418406e609c6bb2c091c85a2fa713115a6f69f5"
_KEY = re.compile(r"(tune|guard|holdout)-[0-9]+-[0-9]{3}-[0-9]+")


def _decode(raw):
    require(type(raw) is bytes and sha(raw) == PIN, "hp1038_seal")
    doc = stage.record(raw, "hp1038_decode")
    require(type(doc) is dict and encode(doc) == raw, "hp1038_format")
    rows = doc.pop("rows", None)
    require(
        encode(doc)
        == encode(
            dict(
                schema="nexa-synthetic-paired-verifier-v1",
                source=src.SOURCE,
                protocol=src.PROTOCOL,
                readings=src.READINGS,
                effects=src.EFFECTS,
                passes=src.PASSES,
                inventory=src.INVENTORY,
            )
        )
        and type(rows) is list
        and len(rows) == 65,
        "hp1038_origin",
    )
    return rows


def _views(root, row):
    case, entry, item = row["case"], row["entry"], row["item"]
    key, split = case["id"], case["split"]
    match = _KEY.fullmatch(key) if type(key) is str else None
    require(match and match[1] == split, "hp1038_id")
    start, end = entry["begin"], entry["end"]
    require(
        type(start) is type(end) is type(item["samples"]) is int
        and 0 <= start < end <= case["samples"]
        and start % 1280 == end % 1280 == 0
        and 0 < end - start == item["samples"] <= 112000,
        "hp1038_window",
    )
    path = root / split / (key + ".wav")
    require(
        path.resolve() == path and path.is_file() and path.stat().st_size <= 2**20,
        "hp1038_wav",
    )
    native = audio.pcm(path.read_bytes(), case)[start:end]
    signals = (
        native,
        *(signal_views.transform(native, k)[0] for k in ("peak", "hp100")),
    )
    frozen = tuple(np.frombuffer(x.tobytes(), dtype="<f4") for x in signals)
    seals = dict(zip(src.VIEWS, map(sha, frozen), strict=True))
    require(
        seals == row["fingerprints"] and seals["native"] == entry["key"], "hp1038_pcm"
    )
    return frozen


def _id(row, i):
    return f"{row['case']['split']}-hp{row['position']:04d}-{i}"


def _jobs(root, rows, reverse):
    require(type(reverse) is bool, "hp1038_order")
    seen = set()
    last = -1
    jobs = []
    for ordinal, row in enumerate(rows):
        idx = row["position"]
        case = row["case"]
        require(
            type(idx) is int
            and last < idx < 1204
            and type(case["id"]) is str
            and case["id"] not in seen,
            "hp1038_sequence",
        )
        seen.add(case["id"])
        last = idx
        parts = _views(root, row)
        for step in range(len(parts)):
            n = (step + ordinal) % len(parts)
            jobs.append((_id(row, n), parts[n]))
    return tuple(reversed(jobs)) if reverse else tuple(jobs)


def prepare(root: Path, raw: bytes, order: str):
    """Bind payload semantics as well as file and PCM identities."""
    require(type(order) is str and order in src.ORDERS, "hp1038_direction")
    require(
        sha(Path(__file__).with_name("PAIRED_VERIFIER.md").read_bytes())
        == src.PROTOCOL,
        "hp1038_plan",
    )
    stage.private(root, folder=True)
    rows = _decode(raw)
    for r in rows:
        item = r["item"]
        words._item(r["case"], r["entry"], r["baseline"], item)
        require(
            type(item["kind"]) is int
            and item["kind"] == 5
            and not item["trace"]["unrepresentable"]
            and len(item["reads"]) == 1
            and item["shadow"].strip()
            and set(r["primary"]) == set(src.ORDERS),
            "hp1038_item",
        )
        for arm in r["primary"].values():
            require(set(arm) == set(src.VIEWS), "hp1038_grid")
            for read in arm.values():
                words._read(read)
    jobs = _jobs(root, rows, order == "reverse")
    require(len(jobs) == 195, "hp1038_count")
    return rows, jobs
