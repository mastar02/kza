"""WN3-A. Verify paired timing evidence without persisting a voice or a graph."""

from __future__ import annotations

from collections import defaultdict
import os
import re
import signal
import sys
from pathlib import Path

import experiment as exp
from experiment import require
from hybrid_run import encode, sha
import profile_stage as store
import wake_alignment as align
import wake_sequence_fit as fit

OUTPUTS = ("wn3-times1.json", "wn3-times2.json")
SCHEMA = "nexa-wn3-timing-v1"


# Freeze the complete seven-file source() of the original Linux pair. Only
# a read with this explicit revision and the caller's file pin can select it.
_ORIGINAL = "892e17c23135e1613eaf7e24185400c4f927f12b"
_ORIGINAL_CODE = {
    "wake_alignment": "4d8cf77483a31fd1c870554b720086d0a61986bc5ca99ad44f70ff7e9efaa5f3",
    "wake_alignment_map": "5e050c801cc50d292539552220a3c14e76a1bae335cb68ff0a361586510dc846",
    "wake_alignment_store": "84194f5767c119a0ed421e2e6000f96a1a40719ac197063e9e37d8d88ffbaba5",
    "followup_duration": "0bf063020ea27847979b75b7b3b91fde3c8390d0cb94ac2273ef7ce4b23255a5",
    "followup_phones_signal": "7e771e3ea4a168a75d5cb8ca668aed10581c97d3642e9b4a999933b44f4a54e5",
    "wake_sequence_decode": "7289e56398bcb8e7e5f26862976b9b396287cabc9dde648dc29fe7107c670b96",
    "polarity_corpus": "67eab9542ceecaafc3cb89e51800699a994d08941703836f176edab00f56c27a",
}


def source():
    return {k: exp.digest(exp.LAB / (k + ".py")) for k in _ORIGINAL_CODE}


def _same(value, expected):
    """Compare the producer's nested records without 1 == True == 1.0."""
    if type(value) is not type(expected):
        return False
    if type(expected) is not dict:
        return value == expected
    return value.keys() == expected.keys() and all(
        _same(value[k], v) for k, v in expected.items()
    )


def _validate(spans, report, bank):
    require(
        type(spans) is list
        and len(spans) == len(bank) == 3240
        and type(report) is dict
        and report.get("training_only") is True
        and report.get("production_authorized_by_report") is False
        and report.get("pilot") is False
        and report.get("protocol_sha256") == align.PLAN
        and exp.digest(exp.LAB / "WAKE_ALIGNMENT.md") == align.PLAN
        and report.get("wla2_sha256") == fit.pairs.WLA2
        and report.get("wn2_sha256") == fit.PCM,
        "wn3a_inventory",
    )
    unaligned = report.get("unaligned")
    require(
        type(unaligned) is list and len(unaligned) == sum(row is None for row in spans),
        "wn3a_missing",
    )
    missing = iter(unaligned)
    observations = []
    by_role, by_voice = defaultdict(list), defaultdict(list)
    evidence = []
    for i, ((e, pcm), row) in enumerate(zip(bank, spans, strict=True)):
        cause = None
        if row is None:
            # Consume in bank order. Indexing by the reported integer would
            # silently discard permutations and conflate booleans with indices.
            bad = next(missing)
            cause = bad.get("cause") if type(bad) is dict else None
            require(
                type(cause) is str
                and cause
                and _same(
                    bad, dict(index=i, role=e.line.role, voice=e.voice, cause=cause)
                ),
                "wn3a_cause",
            )
        else:
            expected = fit.model.dec.labels(e)
            require(type(row) is list and len(row) == len(expected), "wn3a_size")
            previous = align.vp.MARGIN
            for part, token in zip(row, expected, strict=True):
                previous = _bound(
                    part, token, previous, len(pcm) // 2 - align.vp.MARGIN
                )
        observation = (i, e, cause)
        observations.append(observation)
        by_role[e.line.role].append(observation)
        by_voice[str(e.voice)].append(observation)
        evidence.append([i, e.key, sha(pcm), row, cause])
    expected = dict(
        **align._totals(observations),
        by_role={k: align._totals(rows) for k, rows in by_role.items()},
        by_voice={k: align._totals(rows) for k, rows in by_voice.items()},
    )
    require(all(_same(report.get(k), v) for k, v in expected.items()), "wn3a_totals")
    require(
        sha(encode(evidence)) == report.get("evidence_sha256"),
        "wn3a_witness",
    )


def _bound(part, token, minimum, maximum):
    require(
        type(part) in (list, tuple)
        and len(part) == 3
        and all(type(v) is int for v in part)
        and part[0] == token
        and minimum <= part[1] < part[2] <= maximum,
        "wn3a_span",
    )
    return part[2]


def _encode(spans, report, *, producer=None):
    code = _ORIGINAL_CODE if producer == _ORIGINAL else source()
    return encode(dict(schema=SCHEMA, code=code, report=report, spans=spans))


def load(root, pin, producer):
    require(
        type(pin) is str
        and re.fullmatch("[a-f0-9]{64}", pin)
        and type(producer) is str
        and re.fullmatch("[a-f0-9]{40}", producer),
        "wn3a_pin",
    )
    store.private(root, folder=True)
    left, right = (store.locked(root / f, pin) for f in OUTPUTS)
    item = store.record(left, "wn3a_json")
    spans, r = item["spans"], item["report"]
    require(
        r["producer"]["git"] == producer
        and left == right == _encode(spans, r, producer=producer),
        "wn3a_repeat",
    )
    bank = fit.bank(root)
    _validate(spans, r, bank)
    require(all(store.locked(root / n, pin) == left for n in OUTPUTS), "wn3a_changed")
    return bank, spans, r


def make(root, idx):
    store.private(root, folder=True)
    require(type(idx) is int and idx in (1, 2), "wn3a_index")
    path = root / OUTPUTS[idx - 1]
    require(not os.path.lexists(path), "wn3a_exists")
    head = exp.source()
    codes = source()
    spans, r = align._run(root, pilot=False, progress=True)
    _validate(spans, r, fit.bank(root))
    raw = _encode(spans, r)
    require(
        codes == source()
        and head == exp.source()
        and r["producer"]["git"] == head["git"],
        "wn3a_source",
    )
    store.publish(path, raw)
    require(store.locked(path, sha(raw)) == raw, "wn3a_write")
    return sha(raw)


def main(argv=None):
    p = exp.Parser(description=__doc__, allow_abbrev=False)
    p.add_argument("root", type=Path)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--replica", type=int, choices=(1, 2))
    g.add_argument("--verify", nargs=2)
    args = p.parse_args(argv)
    os.umask(0o077)
    try:
        if args.verify:
            _, _, r = load(args.root, *args.verify)
            print("aligned", r["aligned"], "of", r["count"])
            print(args.verify[0])
        else:
            print(make(args.root, args.replica))
    except (Exception, KeyboardInterrupt) as exc:
        code = (
            str(exc)
            if isinstance(exc, exp.Invalid)
            and re.fullmatch("wn3a_[a-z0-9_]{1,32}", str(exc))
            else "wn3a_failure"
        )
        print(code, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, exp.terminate)
    sys.exit(main())
