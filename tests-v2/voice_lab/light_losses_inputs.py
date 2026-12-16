"""Verify only the preregistered LL1 evidence. No path comes from an input file."""

from __future__ import annotations

import math
import re
from pathlib import PurePosixPath
from types import SimpleNamespace

import experiment as exp
import measure
import name_cover
import paired_brain_io as proof
import paired_brain_score as plans
import phase_repeat_inputs as strict
import rate_views
import rebind_reads as binder
import recognize
import third_vote_inputs as history
from ablate_transcript import fingerprint
from experiment import require
from paired_brain import PROFILES
from rebind_reads import same
from word_context_inputs import BANKS

BRAIN = "6a24039335163fe177252a2bceba6771190d0641"
BATCH = "rc33repair1"
MODES = ("cur", "h90")
OUTPUT = "4c9f5578652eaf6f25da6c464cecbe08f3b582d4b1d871c4a6af9fab0e5e8e4c"
INPUT = {
    "cur-guard": "aa59a921670b3787ebfc66e9c29a285372a5f05a6cef82d97aa4fab27c89ebd8",
    "cur-holdout": "fbe6fc2909c515e980f29a5022b2119ce1b5d1d3e40e59980f39753c0ab99186",
    "cur-tune": "d59f93156fd00006be044b4a8357a1fa88f2cca192893550dd8b14214e195040",
    "h90-guard": "3ef2f1131ad383196c876208cf167ba4b475e637045c1d66691cb52384ee20fc",
    "h90-holdout": "67af9d428ac23c74987382cf3c033f9d786f0a8b8e15896cf28a4b27fa0ca265",
    "h90-tune": "76fb2f9c38504b2b24621e88277aac4dfc3e8976b28b1bf9606d66154aa47045",
}
HELPERS = (
    "experiment corpus recognize measure rebind_reads ablate_transcript ctc_crops "
    "initial_ctc nbest rate_views third_vote_inputs third_vote_report phase_repeat_inputs "
    "word_context_score word_context_inputs paired_brain paired_brain_io "
    "paired_brain_score pair_failure name_cover"
).split()
HELPERS_SHA = "d3063941c02e37b01cf22ecdee752642f94b89465f1fe3adc09685ba1618e94a"
SWITCHES = ("on", "off", "room_on", "room_off")


def source():
    helpers = {f"{k}.py": exp.digest(exp.LAB / f"{k}.py") for k in HELPERS}
    require(fingerprint(helpers) == HELPERS_SHA, "wrong_helpers")
    files = (
        "light_losses.py",
        "light_losses_inputs.py",
        "light_losses_score.py",
        "LIGHT_LOSSES.md",
    )
    return helpers | {k: exp.digest(exp.LAB / k) for k in files}


def inputs(slot):
    return [
        f"rc26rb1/{slot}/reads.jsonl",
        f"rc25pre2-{slot}/capture.jsonl",
        f"rc26rb1/{slot}/rebind.json",
    ]


def outputs():
    return ["commit"] + [
        f"{slot}/{profile}{extension}"
        for extension in (".json", ".receipts.jsonl")
        for slot in sorted(INPUT)
        for profile in sorted(PROFILES)
    ]


def checked_file(path, sha):
    require(
        path.resolve() == path and path.is_file() and exp.digest(path) == sha,
        "pin_mismatch",
    )


def listing(path, names, *, absolute=False):
    """Compare names as data. A relocated archive may have a different root."""
    data = path.read_bytes().decode("utf8")
    lines = data.split("\n")
    require(lines.pop() == "" and len(names) == len(lines), "wrong_pin_count")
    pins = {}
    bases = set()
    for name, line in zip(names, lines, strict=True):
        match = re.fullmatch(r"([0-9a-f]{64})  ([^\r\n]+)", line)
        require(match, "bad_pin")
        sha, printed = match.groups()
        if absolute:
            raw = PurePosixPath(printed)
            suffix = "/" + name
            require(
                raw.is_absolute()
                and str(raw) == printed
                and ".." not in raw.parts
                and printed.endswith(suffix),
                "wrong_input_name",
            )
            bases.add(printed.removesuffix(suffix))
        else:
            require(printed == name, "wrong_output_name")
        pins[name] = sha
    require(len(bases) <= 1 and len(pins) == len(names), "mixed_pin_paths")
    return pins, bases


def inventory(root):
    require(set(INPUT) == {f"{m}-{s}" for m in MODES for s in BANKS}, "bad_inventory")
    batch = root / BATCH
    pins = {batch / "output.pins": OUTPUT}
    pins.update({batch / slot / "input.pins": sha for slot, sha in INPUT.items()})
    for path, sha in pins.items():
        checked_file(path, sha)
    names, _ = listing(batch / "output.pins", outputs())
    pins.update({batch / name: sha for name, sha in names.items()})
    bases = set()
    for slot in INPUT:
        names, prefixes = listing(
            batch / slot / "input.pins", inputs(slot), absolute=True
        )
        bases.update(prefixes)
        pins.update({root / name: sha for name, sha in names.items()})
    require(len(bases) == 1, "mixed_input_roots")
    for split in BANKS:
        pins[root / split / "manifest.jsonl"] = binder.BANKS[split]
    identities = set()
    for path, sha in pins.items():
        checked_file(path, sha)
        stat = path.stat()
        identities.add((stat.st_dev, stat.st_ino))
        if path.suffix == ".jsonl":
            with path.open(encoding="utf8") as f:
                for line in f:
                    strict.parse(line)
    require(len(identities) == len(pins), "aliased_evidence")
    require((batch / "commit").read_bytes() == (BRAIN + "\n").encode(), "wrong_commit")
    return pins


def check_rebind(link, info, mode, events, reads, hashes):
    ref = link["reference"]
    native = ref["native"]
    probe = mode == "h90"
    policy = dict(
        threshold=binder.THRESHOLD,
        settle_ms=0,
        probe_min=binder.PROBE_MIN if probe else None,
        probe_delay_ms=0,
    )
    require(
        link["schema"] == "nexa-synthetic-rebind-v1"
        and link["scope"] == "synthetic_mock_inputs_only"
        and link["state"] == "complete"
        and link["asr_measured"] is link["timings_measured"] is False
        and link["production_authorized_by_report"] is False
        and link["asr_timing"] == "historical"
        and link["shadow_ms"] == "new_capture"
        and link["source"]["git"] == history.REBIND_GIT
        and link["source"]["dirty"] is False
        and fingerprint(link["source"]["runners"]) == history.REBIND_RUNNERS
        and same(ref["bank"], info)
        and same(ref["decoder"], binder.DECODER | {"cpu_threads": 2})
        and same(ref["capture"], rate_views.H90 | {"probe_min": 0.9 if probe else None})
        and same(link["policy"], policy)
        and native["git"] in binder.SOURCES
        and native["engine"] == "turbo"
        and native["state"] in ("complete", "blocked")
        and all(
            re.fullmatch("[0-9a-f]{64}", x)
            for x in (
                native["run_sha256"],
                link["cache_sha256"],
                link["cache_report_sha256"],
            )
        )
        and ("probe" in link["models"]) == probe
        and all(
            same(link["models"][k], dict(files=3, sha256=v))
            for k, v in rate_views.H90_MODELS.items()
            if probe or k != "probe"
        ),
        "wrong_rebind",
    )
    keys = measure.capture_keys(events)
    require(
        same(link["capture_keys"], keys)
        and keys["asr_input_sha256"]
        == ref["capture_keys"]["asr_input_sha256"]
        == native["asr_input_sha256"]
        and same(link["clips"], len(reads))
        and same(
            link["command_tail"],
            {
                state: sum(r["command_tail"] == state for r in reads.values())
                for state in measure.TAIL_STATES
            },
        )
        and all(link[k] == v for k, v in hashes.items()),
        "unbound_rebind",
    )
    binder.stable_capture(events)


def check_read(case, clip, row):
    meta = {k: v for k, v in clip.items() if k not in ("start", "end")}
    require(
        row.keys() == binder.ROW_KEYS | meta.keys()
        and row["schema"] == "nexa-synthetic-v1"
        and row["sha256"] == case["sha256"]
        and same(meta, {k: row[k] for k in meta})
        and all(type(clip[k]) is int for k in ("start", "end", "kind", "shadow_ms"))
        and clip["kind"] in (1, 5)
        and 0 <= clip["shadow_ms"] < 2**32
        and type(clip["shadow"]) is str
        and type(clip["leading_speech_cut"]) is type(clip["solo"]) is bool
        and all(binder.timing(clip[k]) and clip[k] <= 1 for k in ("score", "rms"))
        and type(row["samples"]) is int
        and row["samples"] == clip["end"] - clip["start"]
        and same(row["reread_padding_ms"], binder.DECODER["reread"])
        and all(binder.timing(row[k]) for k in ("latency_ms", "cpu_ms", "reread_ms"))
        and type(row["reads"]) is list
        and len(row["reads"]) == 2,
        "invalid_clip",
    )
    for obs in row["reads"]:
        require(
            obs.keys() == binder.READ_KEYS
            and obs["model_id"] == binder.MODEL
            and type(obs["text"]) is str
            and binder.timing(obs["latency_ms"])
            and all(
                type(obs[k]) in (int, float) and math.isfinite(obs[k])
                for k in ("no_speech_prob", "avg_logprob", "compression_ratio")
            )
            and 0 <= obs["no_speech_prob"] <= 1,
            "invalid_read",
        )


def check_receipt(row, read, sha):
    # paired_brain_io's validator assumes a single scripted response. Validate
    # the original two-read counters here and with measure.diagnostics. Project
    # only these counters to its one-read contract for the remaining checks.
    n = row["reads_requested"]
    require(
        type(n) is int
        and 0 <= n <= len(read["reads"])
        and same(row["reads_used"], n)
        and row["missing_read"] is False,
        "incomplete_reads",
    )
    first = min(n, 1)
    proof.validated(
        row | dict(reads_requested=first, reads_used=first),
        read,
        list(bytes.fromhex(sha)),
    )
    require(
        row["playback"]
        in ("completed", "cancelled", "silent", "timeout", "unconfirmed")
        and row["multi_rate_gate"]
        in (
            None,
            "missing_verifier",
            "tokens_disagree",
            "missing_name",
            "insufficient_evidence",
            "outside_pattern",
            "matched",
        )
        and (row["multi_rate_gate"] is None or read["kind"] == 5),
        "invalid_gate",
    )


def profile_run(batch, profile, pins, cases, info, events, reads, hashes):
    path = batch / (profile + ".receipts.jsonl")
    rows = measure.rows_by_clip(path)
    require(list(rows) == list(reads), "receipt_order")
    settings = proof.CONCURRENCY, PROFILES[profile]
    measure.mock_load(rows, settings, require_peak=True)
    for key, row in rows.items():
        check_receipt(row, reads[key], hashes["reads_sha256"])
    report = measure.score(cases, events, reads, rows, profile=settings)
    report.update(
        **hashes, manifest=info["manifest_sha256"], receipts_sha256=pins[path]
    )
    require(
        not report["missing_read"]
        and same(
            report,
            strict.parse((batch / (profile + ".json")).read_text(encoding="utf8")),
        ),
        "score_mismatch",
    )
    for key, phase in report["cases"].items():
        label = cases[key]["expected"]
        if phase == "confirmed" and label in SWITCHES:
            receipt = rows[key, 0]
            require(
                plans.tail_ready(receipt)
                and plans.confirmed(measure.expected_posts(label), receipt),
                "bad_switch_confirmation",
            )
    return SimpleNamespace(receipts=rows, report=report)


def load(root, split, mode, cases, info, pins):
    slot = f"{mode}-{split}"
    data, capture, record = (root / name for name in inputs(slot))
    hashes = dict(reads_sha256=pins[data], capture_sha256=pins[capture])
    link = strict.parse(record.read_text(encoding="utf8"))
    events = recognize.indexed(capture)
    reads = measure.rows_by_clip(data)
    require(
        list(events) == list(cases)
        and list(reads)
        == [(k, i) for k, e in events.items() for i in range(len(e["clips"]))],
        "wrong_clip_order",
    )
    check_rebind(link, info, mode, events, reads, hashes)
    for k, event in events.items():
        name_cover.Acoustic.from_event(event)
        for i, clip in enumerate(event["clips"]):
            check_read(cases[k], clip, reads[k, i])
    profiles = {
        p: profile_run(root / BATCH / slot, p, pins, cases, info, events, reads, hashes)
        for p in PROFILES
    }
    return SimpleNamespace(events=events, reads=reads, profiles=profiles, link=link)


def paired(current, h90):
    a, b = current.link, h90.link
    require(
        same(a["models"], {k: v for k, v in b["models"].items() if k != "probe"})
        and same(a["decoder_packages"], b["decoder_packages"]),
        "model_mismatch",
    )
    for k, before in current.events.items():
        after = h90.events[k]
        require(
            before["sha256"] == after["sha256"]
            and all(
                x == y and (b == a or b > a and b >= binder.PROBE_MIN)
                for (x, a, _), (y, b, _) in zip(
                    before["trace"], after["trace"], strict=True
                )
            ),
            "unpaired_trace",
        )
    for profile in PROFILES:
        measure.paired(
            current.profiles[profile].report,
            h90.profiles[profile].report,
            capture_changes=("probe",),
        )
