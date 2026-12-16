"""LQ1-R. Read only the sealed synthetic modal bank and its matched captures."""

from __future__ import annotations

from pathlib import Path
import re

import endpoint_reads as ep
import experiment as exp
import modal_reserve as lq
import rearm_proof_inputs as native
import speaker_reads as ks
from experiment import require
from hybrid_run import encode, sha
from phase_repeat_inputs import parse

MANIFEST = "e22f12572b7aa76038f8fd2f869775a59bac76b396d27c0502c62994899bc85b"
PINS = "43a4e2915ae12cedf028b6707352f771ca57becfaade9c08092e4f3787a40b40"
PRODUCER = "2c8f452f485af675a5e0e1fa4213cc73727e6c75"
INPUTS = "ac64596ba7a1768720c85e2170c9cab4a6de81e003a46e89e513794f4fe4e8b7"
SCORES = "lq1.scores.json"
FILES = {"commit", "inputs.sha", SCORES} | {
    arm + "-lq1.jsonl" + ext for arm in ep.MODES for ext in ("", ".cache.json")
}
TIMERS = {arm + "-lq1.time" for arm in ep.MODES}
COUNT = 288


def _bank(root):
    require(root == exp.outside(root) and root.is_dir(), "lq1_root")
    bank = root / "lq1-bank-a"
    identity = lq._directory(bank)
    expected = list(lq.grid())
    names = [case["id"] + ".wav" for case in expected]
    require(
        len(names) == len(set(names)) == COUNT
        and all(lq.ID.fullmatch(c["id"]) for c in expected),
        "lq1_grid",
    )
    paths = {n: bank / n for n in ["manifest.jsonl", *sorted(names)]}

    def snapshot():
        require(
            lq._directory(bank) == identity
            and {p.name for p in bank.iterdir()} == paths.keys()
            and not any(p.is_symlink() for p in paths.values()),
            "lq1_inventory",
        )
        return exp.stamps(paths)

    before = snapshot()
    body = lq._private(paths["manifest.jsonl"])
    require(sha(body) == MANIFEST, "lq1_manifest")
    rows = [parse(line) for line in body.splitlines()]
    require(b"".join(map(encode, rows)) == body, "lq1_encoding")
    hashes = {"manifest.jsonl": MANIFEST}
    cases = {}
    for case, row, name in zip(expected, rows, names, strict=True):
        # File names always come from the fixed recipe, never from a record.
        lq._check(case, row, lq._private(paths[name]))
        hashes[name] = row["sha256"]
        cases[case["id"]] = row
    inventory = b"".join(f"{hashes[n]}  {n}\n".encode() for n in paths)
    require(
        len(set(hashes.values())) == 1 + COUNT
        and sha(inventory) == PINS
        and snapshot() == before,
        "lq1_bank",
    )
    return bank, cases


def _capture(root, capture):
    return ks._bound_capture(
        root,
        capture,
        pattern=r"rc40lq1b[1-9][0-9]{0,3}",
        producer=PRODUCER,
        inputs=INPUTS,
        files=FILES,
        timers=TIMERS,
    )


def _inputs(root, capture):
    bank, cases = _bank(root)
    data, meta = _capture(root, capture)
    key = ks._cache_key(MANIFEST)
    waves = parse(data[SCORES])["bank"]["waves"]
    require(native.archive_sha(key, waves) == meta["files"][SCORES], "lq1_archive")
    events = ks._native_streams(cases, data, meta["files"], key, "lq1")
    ks._check_frames(bank, events, waves)
    return bank, cases, events, meta


def _context(meta):
    result = ep.context(
        "lq1",
        dict(
            manifest=MANIFEST, bank_pins=PINS, capture=meta, cache=meta["files"][SCORES]
        ),
    )
    result["schema"] = "nexa-lq1-reads-v1"
    result["dependencies"].update(
        {
            name: exp.digest(exp.LAB / name)
            for name in (
                "MODAL_RESERVE.md",
                "MODAL_READS.md",
                "modal_reads.py",
                "modal_reserve.py",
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
    require(_bank(root)[0] == bank, "lq1_drift")
    return _context(_capture(root, capture)[1])


def _run(root, out, capture, seal):
    with ks._destination(root, out, seal, r"lq1-rc40lq1r[1-9][0-9]{0,3}") as parent:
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
    """Rebuild one LQ1 selection offline, without invoking the recognizer."""
    require(type(seal) is str and re.fullmatch(ep.DIGEST, seal), "lq1_seal")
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
    except Exception:
        print("LQ1 rejected")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
