"""KS826. Link synthetic KS824 alerts to the three GP789 publication histories.

The caller authenticates KS824 scores, feature hashes and P12. This module
binds them to the same BA1 PCM, then measures alerts, never authorizations.
"""

from dataclasses import dataclass
import json
import math
from pathlib import Path
import re

import experiment as exp
from experiment import Invalid, require
import function_journey as fj
import guard_pressure as gp
import guard_takeover as gt
from hybrid_run import encode, sha
import live_inputs as live
import ssl_panel
import template_prefix_run as banks

_DONE = "cd0f9045fc20a2184f81bb873f258a5c058b9910040e43f04087ca92f0ca8da2"
_FIELDS = {"pcm", "p12", "vad", "tick", "features", "score"}


@dataclass(frozen=True, slots=True, repr=False)
class _Prepared:
    # JSON snapshots retain the acquisition order, without mutable references
    # to the loaded events or the waveforms themselves.
    splits: tuple[tuple[str, bytes], ...]


def _files(root, split, lines):
    captures, pins = {}, {}
    for arm, count in gp.ARMS.items():
        original = arm == "original"
        path = captures[arm] = (
            root / "rc32base1" / f"{split}.jsonl"
            if original
            else root / "rc789gp1" / f"{split}-g{count}.jsonl"
        )
        for file in (path, gp.sidecar(path)):
            require(file == file.resolve() and file.is_file(), "ks826_file")
            pin = pins[file] = exp.digest(file)
            if not original:
                require(lines.count(f"{pin}  {file}".encode()) == 1, "ks826_receipt")
    return captures, pins


def prepare(root: Path) -> _Prepared:
    """Verify GP789 seals and BA14 parity once for both synthetic cuts."""
    try:
        require(isinstance(root, Path) and root == exp.outside(root), "ks826_root")
        done = root / "rc789gp1.done"
        require(done == done.resolve() and done.is_file(), "ks826_done")
        raw = done.read_bytes()
        require(sha(raw) == _DONE, "ks826_done")
        lines = raw.splitlines()
        parity = live.basis(root)[1]
        bank, waves = banks._waves(root, "ba1", False)
        require(list(bank) == list(waves), "ks826_bank")
        snapshots, seen, inventory = [], set(), {done: _DONE}
        for split in gp.ORIGINAL:
            captures, pins = _files(root, split, lines)
            inventory.update(pins)
            cases, run = gt.load(root, split, captures, pins, parity[split])
            check = gt.report(cases, run, run)
            require(
                check["historical_drift"] is False and check["veto"] == {},
                "ks826_history",
            )
            require(
                list(cases) == [k for k, c in bank.items() if c["split"] == split],
                "ks826_order",
            )
            pcm = {}
            for k, case in cases.items():
                require(
                    encode(case | fj._annotation(case)) == encode(bank[k])
                    and type(waves[k]) is bytes
                    and len(waves[k]) == 2 * case["samples"],
                    "ks826_case",
                )
                pcm[k] = sha(waves[k])
                seen.add(pcm[k])
            snapshot = json.dumps(
                (cases, run, pcm), allow_nan=False, separators=(",", ":")
            )
            snapshots.append((split, snapshot.encode()))
        require(len(seen) == len(bank), "ks826_population")
        gp.verify(inventory)
        return _Prepared(tuple(snapshots))
    except (OSError, ValueError, KeyError, TypeError, AttributeError, OverflowError):
        raise Invalid("ks826_input") from None


def _vote(row, pcm, frames, cut):
    require(
        type(row) is dict
        and row.keys() == _FIELDS
        and type(row["pcm"]) is str
        and row["pcm"] == pcm,
        "ks826_identity",
    )
    vad, tick, score, p12 = (row[k] for k in ("vad", "tick", "score", "p12"))
    require(
        (vad is None or type(vad) is int and 0 <= vad < frames)
        and (p12 is None or type(p12) is int and 12 <= p12 <= frames),
        "ks826_clock",
    )
    if vad is None or vad + ssl_panel.THROUGH > frames:
        require(tick is score is row["features"] is None, "ks826_short")
        return dict(vad=vad, alert=None)
    require(
        type(tick) is int
        and tick == vad + ssl_panel.THROUGH
        and type(score) is float
        and math.isfinite(score)
        and type(row["features"]) is str
        and re.fullmatch("[0-9a-f]{64}", row["features"]),
        "ks826_window",
    )
    return dict(vad=vad, alert=tick if score > cut else None)


def _total(values, key=None):
    if type(values[0]) is int:
        return max(values) if key == "max_missing_end_samples" else sum(values)
    return {k: _total([v[k] for v in values], k) for k in values[0]}


def report(prepared, trace_ba1, cut):
    """Score one revalidated KS824 pass. Vetoes apply to pooled BA1 counts.

    Each of Normal and Strict needs a timely alert on an absent request.
    Any alert on an absent unnamed control blocks that arm, even if late.
    Cooldown is descriptive. No alert changes the original publication.
    """
    require(type(cut) is float and math.isfinite(cut) and cut >= 0, "ks826_cut")
    require(
        type(prepared) is _Prepared
        and type(trace_ba1) is dict
        and all(type(k) is str for k in trace_ba1),
        "ks826_trace",
    )
    by_split = {}
    for split, snapshot in prepared.splits:
        cases, run, pcm = json.loads(snapshot)
        require(cases.keys() <= trace_ba1.keys(), "ks826_trace")
        votes = {
            k: _vote(trace_ba1[k], pcm[k], c["samples"] // gp.inputs.FRAME, cut)
            for k, c in cases.items()
        }
        by_split[split] = ssl_panel.report(cases, run, votes)
    total = _total(list(by_split.values()))
    require(len(trace_ba1) == total["normal"]["all"]["n"], "ks826_trace")
    veto = []
    for arm in ("normal", "strict"):
        if not total[arm]["requests"]["absent"]["timely"]:
            veto.append(f"{arm}_no_timely_request")
        if total[arm]["unnamed"]["absent"]["any"]:
            veto.append(f"{arm}_unnamed_alert")
    return dict(by_split=by_split, total=total, veto=veto)
