"""WN3-A. Verify paired timing evidence without persisting a voice or a graph."""

from __future__ import annotations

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


def source():
    return {
        k: exp.digest(exp.LAB / (k + ".py"))
        for k in (
            "wake_alignment",
            "wake_alignment_map",
            "wake_alignment_store",
            "followup_duration",
            "followup_phones_signal",
            "wake_sequence_decode",
            "polarity_corpus",
        )
    }


def _validate(spans, report, bank):
    require(
        len(spans) == len(bank) == 3240
        and report["count"] == report["pcm_equal"] == len(spans)
        and report["training_only"] is True
        and report["production_authorized_by_report"] is False
        and report["pilot"] is False
        and report["protocol_sha256"] == align.PLAN
        and exp.digest(exp.LAB / "WAKE_ALIGNMENT.md") == align.PLAN
        and report["wla2_sha256"] == fit.pairs.WLA2
        and report["wn2_sha256"] == fit.PCM,
        "wn3a_inventory",
    )
    missing = {v["index"]: v for v in report["unaligned"]}
    require(
        len(missing) == len(report["unaligned"]) == len(spans) - report["aligned"],
        "wn3a_missing",
    )
    evidence = []
    for i, ((e, pcm), row) in enumerate(zip(bank, spans, strict=True)):
        cause = None
        if row is None:
            bad = missing.pop(i)
            cause = bad["cause"]
            require(
                type(cause) is str
                and cause
                and bad["role"] == e.line.role
                and bad["voice"] == e.voice,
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
        evidence.append([i, e.key, sha(pcm), row, cause])
    require(
        not missing and sha(encode(evidence)) == report["evidence_sha256"],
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


def _encode(spans, report):
    return encode(dict(schema=SCHEMA, code=source(), report=report, spans=spans))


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
        r["producer"]["git"] == producer and left == right == _encode(spans, r),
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
