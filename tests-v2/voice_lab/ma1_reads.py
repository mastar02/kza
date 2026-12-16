"""MA1-R. Read only the sealed synthetic Mac transfer bank and its matched captures."""

from __future__ import annotations

from pathlib import Path
import re
import sys

import endpoint_reads as ep
import experiment as exp
import ma1_reserve as ma
import rearm_proof_inputs as native
import speaker_reads as ks
from experiment import require
from hybrid_run import encode, sha
from phase_repeat_inputs import parse

MANIFEST = "657dc9b9ef2a62dfc8d090669558528c0953ca038d9953c8db49813754277e2b"
PINS = "d6b19aaf3e42ac686ef2ed4be46db12a66f8cc9b7fc353c4afea7e15ba92a784"
PRODUCER = "024652b7bbf7816c69f635626bcb8579c1374290"
INPUTS = "44fa430a1f83fe453e65848fd15c3dccdda70f5aaf36cda7fcd98e0e0a9d2ed8"
SCORES = "ma1.scores.json"
FILES = {"commit", "inputs.sha", SCORES} | {
    arm + "-ma1.jsonl" + ext for arm in ep.MODES for ext in ("", ".cache.json")
}
TIMERS = {arm + "-ma1.time" for arm in ep.MODES}


def _bank(root):
    bank = root / "ma1-bank-a"
    cases, pin = ma.verify(root, bank, MANIFEST)
    require(len(cases) == ma.COUNT and pin == PINS, "ma1_inventory")
    return bank, cases


def _capture(root, capture):
    return ks._bound_capture(
        root,
        capture,
        pattern=r"rc47ma1b[1-9][0-9]{0,3}",
        producer=PRODUCER,
        inputs=INPUTS,
        files=FILES,
        timers=TIMERS,
    )


def _inputs(root, capture):
    bank, cases = _bank(root)
    data, meta = _capture(root, capture)
    key = ks._cache_key(MANIFEST)
    try:
        body = parse(data[SCORES])
    except (ValueError, OverflowError, RecursionError):
        raise exp.Invalid("ma1_archive") from None
    archive = body.get("bank")
    require(
        body.keys() == {"sha256", "bank"}
        and type(archive) is dict
        and type(archive.get("waves")) is list
        and len(archive["waves"]) == len(cases),
        "ma1_archive",
    )
    require(
        archive.keys() == {"key", "waves"} and ks.binder.same(archive["key"], key),
        "ma1_adapter",
    )
    waves = archive["waves"]
    require(native.archive_sha(key, waves) == meta["files"][SCORES], "ma1_archive")
    events = ks._native_streams(cases, data, meta["files"], key, "ma1")
    ks._check_frames(bank, events, waves)
    return bank, cases, events, meta


def _context(meta):
    result = ep.context(
        "ma1",
        dict(
            manifest=MANIFEST, bank_pins=PINS, capture=meta, cache=meta["files"][SCORES]
        ),
    )
    result["schema"] = "nexa-ma1-reads-v1"
    result["dependencies"].update(
        {
            name: exp.digest(exp.LAB / name)
            for name in (
                "MAC_TRANSFER.md",
                "MA1_READS.md",
                "ma1_reads.py",
                "ma1_reserve.py",
                "fresh_wake.py",
                "measure.py",
                "experiment.py",
                "recognize.py",
                "speaker_reads.py",
                "speaker_reserve.py",
                "endpoint_reserve.py",
                "rearm_proof_inputs.py",
                "bridge_proof_inputs.py",
                "rebind_reads.py",
                "flow_pairs_inputs.py",
                "fresh_bank.py",
                "phase_repeat_inputs.py",
                "hybrid_run.py",
                "boundary_audit.py",
                "boundary_trace.py",
                "guard_pressure.py",
                "causal_cover_cache.py",
            )
        }
    )
    return result


def _recheck(root, bank, capture):
    require(_bank(root)[0] == bank, "ma1_drift")
    return _context(_capture(root, capture)[1])


def _run(root, out, capture, seal):
    with ks._destination(root, out, seal, r"ma1-rc47ma1r[1-9][0-9]{0,3}") as parent:
        return ks._paired_reads(
            root,
            out,
            capture,
            seal,
            parent,
            inputs=_inputs,
            context=_context,
            recheck=_recheck,
        )


def load_verified(
    root: Path, out: Path, capture_tuple: tuple[str, str], seal: str
) -> tuple[dict, dict, dict, dict]:
    """Rebuild one MA1 selection offline, without invoking the recognizer."""
    require(type(seal) is str and re.fullmatch(ep.DIGEST, seal), "ma1_seal")
    return _run(root, out, capture_tuple, seal)


def main(argv=None):
    p = exp.Parser(description=__doc__, allow_abbrev=False)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--capture", nargs=2, required=True)
    p.add_argument("--seal")
    a = p.parse_args(argv)
    try:
        run = _run if a.seal is None else load_verified
        report = run(a.root, a.out, tuple(a.capture), a.seal)[-1]
        print(sha(encode(report)))
        return 0
    except exp.Invalid:
        print("ma1_read_rejected", file=sys.stderr)
        return 2
    except Exception:
        print("ma1_read_failed", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
