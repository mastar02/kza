"""HF31-F. Pair synthetic capture receipts with the sealed BA15-T readings.

Only the first subsequent publication can follow the clipped parent without
another intervening turn. Missing passports do not become negative results.
"""

from collections import Counter
from pathlib import Path
import re

import experiment as exp
from experiment import require
import granite_inputs as gr
from hybrid_run import encode, sha
import profile_stage as stage

ANALYSIS = "851ce79a082b3d44c1ff298d71a9d1311a9e8c25"
REVISIONS = [
    "c05fb96a33de010d9fbf9c8ff45ced850ebdb735",
    "fc695bb2afcbfca007b898c784b25200dc306a51",
]
MANIFEST = "44f21b682cc3f2bfa4d59a0a6354276092737caab9b622905e32c32f369e5dcf"
CACHE = "ff3e79cdf014ed208e81896783df4c7ebf6ea6348c5d4f80a8b106b095084167"
KINDS = {"Command": 1, "MultiRateWake": 5}
COLUMNS = ("text", "avg_logprob", "compression_ratio", "no_speech_prob")


def _receipt(report, pin, folders):
    require(type(pin) is str and re.fullmatch("[0-9a-f]{64}", pin), "hf31f_pin")
    raw = stage.locked(report, pin)
    doc = stage.record(raw, "hf31f_report")
    require(
        raw == encode(doc)
        and doc["schema"] == "nexa-hf31d-v1"
        and doc["mode"] in ("cut", "cut-pilot")
        and doc["manifest_sha256"] == MANIFEST
        and doc["cache_sha256"] == CACHE
        and doc["verified_waves"] == 1152
        and doc["revisions"] == REVISIONS
        and len(doc["evidence"]) in (2, 4)
        and len(folders) == len(set(folders)) == 2,
        "hf31f_receipt",
    )
    captures = []
    for folder, revision, record in zip(
        folders, REVISIONS, doc["evidence"][:2], strict=True
    ):
        stage.private(folder, folder=True)
        require(
            record["revision"] == revision
            and stage.locked(folder / "revision") == (revision + "\n").encode(),
            "hf31f_revision",
        )
        path = folder / (doc["mode"] + ".jsonl")
        data = stage.locked(path, record["capture_sha256"])
        side = stage.record(
            stage.locked(
                folder / (path.name + ".cache.json"), record["sidecar_sha256"]
            ),
            "hf31f_sidecar",
        )
        require(
            side["cache_sha256"] == CACHE and side["capture_sha256"] == sha(data),
            "hf31f_receipt_changed",
        )
        rows = [stage.record(line, "hf31f_capture") for line in data.splitlines()]
        require(
            len(rows) == 1152
            and sum(r["observation"] is not None for r in rows) == doc["waves"],
            "hf31f_wave_count",
        )
        captures.append(rows)
    return doc, captures


def _binding(clip, source, slot):
    """Bind only an observed identical interval, never a nearby capture."""
    actual = [
        clip["start"],
        clip["end"],
        KINDS[clip["kind"]],
        clip["wake_score"],
        clip["uncontested_wake"],
        clip["leading_speech_cut"],
        clip["shadow_nonempty"],
    ]
    prior = [
        source[k]
        for k in ("start", "end", "kind", "score", "solo", "leading_speech_cut")
    ]
    return clip["pcm_sha256"] == slot and encode(actual) == encode(
        prior + [bool(source["shadow"])]
    )


def _make(key, clip, old, interval):
    require(
        old["id"] == key
        and old["schema"] == "nexa-synthetic-v1"
        and old["samples"] == clip["end"] - clip["start"] == clip["samples"]
        and old["kind"] == interval["kind"]
        and old["shadow"] == interval["shadow"]
        and old["command_tail"] == interval["command_tail"]
        and len(old["reads"]) == 2,
        "hf31f_reads",
    )
    out = {
        k: old[k]
        for k in (
            "schema",
            "id",
            "kind",
            "score",
            "solo",
            "rms",
            "samples",
            "shadow",
            "leading_speech_cut",
            "command_tail",
        )
    }
    out.update(
        parent=clip["has_parent"],
        clip=clip["ordinal"],
        start=clip["start"],
        reads=[{k: r[k] for k in COLUMNS} for r in old["reads"]],
    )
    return encode(out)


def _find(bank, columns, key, clip):
    if clip["kind"] not in KINDS:
        return "not_a_wake", None
    if clip["ordinal"] != 1:
        return "later_turn", None
    if (
        clip["ambiguous_source"]
        or clip["continues_segment"]
        or clip["parent"] not in (0, None)
    ):
        return "unrepresented_flags", None
    if clip["start"] is None:
        return "cross_boundary", None
    rows = set()
    for arm, events in bank.batch[1].items():
        for old in events[key]["clips"]:
            if _binding(clip, old, bank.keys[bank.slots[arm][key]]):
                rows.add(_make(key, clip, columns[arm][key], old))
    if not rows:
        return "no_frozen_match", None
    require(len(rows) == 1, "hf31f_arms_disagree")
    return "paired", rows.pop()


def _build(bank, columns, rows, mode):
    records, unresolved, counts = [], [], Counter()
    for i, (key, case) in enumerate(bank.batch[0].items()):
        event = rows[i]
        require(
            event["id"] == key
            and event["index"] == i
            and event["sha256"] == case["sha256"]
            and event["mode"] == mode
            and event["schema"] == "nexa-hf31c-v1",
            "hf31f_order",
        )
        obs = event["observation"]
        if obs is None:
            counts["not_run"] += 1
            continue
        require(obs["first"]["leading_speech_cut"] is True, "hf31f_first")
        counts["observed"] += 1
        if not obs["clips"]:
            counts["no_publication"] += 1
        for clip in obs["clips"]:
            reason, record = _find(bank, columns, key, clip)
            counts[reason] += 1
            if record is None:
                if reason != "not_a_wake":
                    unresolved.append([i, clip["ordinal"], reason])
                continue
            counts["paired_" + case["category"]] += 1
            records.append(record)
    return b"".join(records), dict(counts=counts, unresolved=unresolved)


def bind(root, report, pin, a, b, out, *, verify=None):
    require(
        verify is None
        or (type(verify) is str and re.fullmatch("[a-f0-9]{64}", verify)),
        "hf31f_seal",
    )
    stage.private(root, folder=True)
    stage.private(out.parent, folder=True)
    source = gr.source()
    require(source["analysis"] == ANALYSIS, "hf31f_analysis")
    doc, captures = _receipt(report, pin, (a, b))
    bank = gr.inventory(root)
    _, columns = gr.score._prepare(*bank.batch)
    files, arms = {}, {}
    for name, rows in zip(("a", "b"), captures, strict=True):
        body, detail = _build(bank, columns, rows, doc["mode"])
        files[name + ".jsonl"] = body
        arms[name] = dict(**detail, input_sha256=sha(body))
    index = encode(
        dict(
            schema="nexa-hf31f-v1",
            synthetic_only=True,
            physical_actions_measured=False,
            production_authorized_by_report=False,
            mode=doc["mode"],
            source=source,
            script=exp.digest(Path(__file__)),
            comparison=pin,
            reads=gr.SUMMARY,
            arms=arms,
        )
    )
    files["index.json"] = index
    require(
        gr.source() == source and sha(stage.locked(report, pin)) == pin, "hf31f_changed"
    )
    if verify is None:
        stage.store_new(root, out, files)
    else:
        require(verify == sha(index), "hf31f_verification")
    stage.private(out, folder=True)
    require(
        {p.name for p in out.iterdir()} == set(files)
        and all(stage.locked(out / name) == data for name, data in files.items()),
        "hf31f_stored",
    )
    return sha(index)
