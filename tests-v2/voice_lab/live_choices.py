"""BA14-M. Bind individual BA1 Turbo rows, never Brain receipts or outcomes."""

import json
import wave
from copy import deepcopy
from pathlib import Path

import bridge_admission_inputs as ba1
import bridge_front as front
import bridge_proof as proof
import bridge_proof_inputs as native
import experiment as exp
import p12_increment_inputs as src
from experiment import require
from rebind_reads import same

SUMMARY = "rc34ba1/summary.json"
SOURCES = {"current": "current", "observe": "subordinate", "veto": "subordinate"}


def _reference(root, split, inventory, pins):
    """Recheck BA1's causal proof, both complete reading grids and their overlap."""

    def frozen(name, *, clips=False):
        pins[name] = inventory[name]
        return src.mapping(src.read(root, name, pins[name]), clips)

    cases, info = native.bank(root / split)
    pins[f"{split}/manifest.jsonl"] = info["manifest_sha256"]
    bank = dict(
        manifest=cases,
        cases=frozen(f"rc26proof1-{split}/cases.jsonl"),
        h90=frozen(f"rc25pre2-h90-{split}/capture.jsonl"),
        current=dict(
            capture=frozen(f"rc25pre2-cur-{split}/capture.jsonl"),
            reads=frozen(f"rc26rb1/cur-{split}/reads.jsonl", clips=True),
        ),
        subordinate=dict(
            capture=frozen(f"rc26br2-{split}/capture.jsonl"),
            reads=frozen(f"rc26asr2-{split}/reads.jsonl", clips=True),
        ),
    )
    ba1._proof(split, bank)
    for arm in ba1.ARMS:
        events, reads = bank[arm]["capture"], bank[arm]["reads"]
        order = [(k, i) for k, e in events.items() for i in range(len(e["clips"]))]
        ba1._slots(reads, order)
        for k, i in order:
            ba1._read(reads[k, i], events[k], events[k]["clips"][i])
    for slot, read in bank["current"]["reads"].items():
        require(
            same(ba1._content(read), ba1._content(bank["subordinate"]["reads"][slot])),
            "ordinary_read_changed",
        )
    return bank


def _select(cases, events, source):
    require(type(events) is dict, "live_choices_events")
    native.validate_events(events, cases)
    selected = []
    for key, event in events.items():
        require(event["id"] == key, "live_choices_id")
        clips = event["clips"]
        if not clips:
            continue
        previous = source["capture"][key]["clips"]
        # No search by text or duration. The signature binds start/end and
        # every clip field except shadow_ms, validated in both streams.
        require(
            len(clips) == len(previous) == 1
            and proof.signature(clips[0]) == proof.signature(previous[0]),
            "live_choices_clip",
        )
        # Keep original timings and independent rows for the caller's replays.
        selected.append(deepcopy(source["reads"][key, 0]))
    return selected


def load(root: Path, streams: dict) -> tuple[dict, dict, dict]:
    """Return cases[split][id], reads[split][arm] in delivery order, relative pins.

    The caller authenticates BA14 streams, acquisition clocks and P12 origin.
    Differences in counters or withheld deliveries do not transform a clip.
    An exact partial crop stays partial. Any unmatched publication rejects
    the entire batch, with no inference, replacement or per-arm fallback.
    """
    try:
        require(root == exp.outside(root) and root.is_dir(), "live_choices_root")
        require(
            type(streams) is dict
            and streams.keys() == ba1.GRID.keys()
            and all(
                type(v) is dict and v.keys() == SOURCES.keys() for v in streams.values()
            ),
            "live_choices_grid",
        )
        pins = {SUMMARY: front.SUMMARY}
        summary = json.loads(
            src.read(root, SUMMARY, front.SUMMARY), object_pairs_hook=src.unique
        )
        require(
            summary["result"]["schema"] == "nexa-synthetic-bridge-admission-v1"
            and summary["result"]["production_authorized_by_report"] is False,
            "live_choices_source",
        )
        cases, reads = {}, {}
        for split in ba1.GRID:
            bank = _reference(root, split, summary["inputs"], pins)
            cases[split] = bank["manifest"]
            reads[split] = {
                arm: _select(cases[split], streams[split][arm], bank[reference])
                for arm, reference in SOURCES.items()
            }
        return cases, reads, pins
    except (
        OSError,
        ValueError,
        KeyError,
        IndexError,
        TypeError,
        AttributeError,
        OverflowError,
        EOFError,
        wave.Error,
        StopIteration,
    ):
        raise exp.Invalid("live_choices_evidence") from None
