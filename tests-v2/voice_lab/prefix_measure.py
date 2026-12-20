"""FT85-R. Bind ABBA to complete BA1 or VD54 schedules before scoring.

Pin streams in af bf br ar order. For BA1 the three files per pass are
always named in tune, holdout, guard order, even in the two passes in which
the launcher reversed the order of the three processes. Within each BA1
process Rust reads the same manifest in order. VD54 instead reverses the
whole schedule AND carries two identical synthesis replicas. Require both
replicas, then count each scheduled case/profile only once.
"""

import os
from pathlib import Path
import sys

import numpy as np

import experiment as exp
from experiment import Invalid, require
from hybrid_run import encode, sha
import journey_crops as audio
import journey_inputs as inputs
import measure
import prefix_geometry as geometry
import profile_stage as store
import voice_design_adapter as adapter
import voice_design_capture as capture
import voice_design_journey as vd
import voice_design_outcomes as house

TARGET = "f4da001f6a3fad5d007b6f35a23358988de10a86"
BINARY = "d0758cd8099f0f2e5a06d0b1e8c732160e2cd9797d22e22210823c45a8f1df3d"
BUILDS = f"a {TARGET} {BINARY} -\nb {TARGET} {BINARY} NEXA_LAB_FT85_A=1\n".encode()
FOLDERS = {"ba1": "rc85ba1", "vd54": "rc85vd1"}
RUNS = ("af", "bf", "br", "ar")
SPLITS = ("tune", "holdout", "guard")


def _paths(bank):
    require(type(bank) is str and bank in FOLDERS, "ft85r_bank")
    if bank == "ba1":
        return [f"{arm}-{s}.jsonl" for arm in RUNS for s in SPLITS]
    return [f"{arm[0]}-{'forward' if arm[1]=='f' else 'reverse'}.jsonl" for arm in RUNS]


def _schedule(bank, pins):
    paths = _paths(bank)
    require(type(pins) in (tuple, list) and len(pins) == len(paths), "ft85r_pins")
    return dict(zip(paths, map(adapter.bank._pin, pins), strict=True))


def _replicas(stream, pairs):
    for i in range(pairs):
        left, right = stream[i], stream[i + pairs]
        require(
            (left is None and right is None)
            or (
                left is not None
                and right is not None
                and geometry._key(left) == geometry._key(dict(right, id=left["id"]))
            ),
            "ft85r_duplicate",
        )
    return stream[:pairs]


def _vd(root, take):
    grid = adapter.load(root, *vd.PINS)
    require(len(house.cases(grid)) == 472 and len(grid) == 480, "ft85r_grid")
    slots, runs = [], {}
    for i, (case, _, profile, pcm, marks) in enumerate(grid[:240]):
        twin, _, view, samples, info = grid[i + 240]
        require(
            case == twin
            and profile == view
            and marks["status"] == info["status"]
            and (
                (pcm is samples is None)
                or (
                    pcm is not None
                    and samples is not None
                    and np.array_equal(pcm, samples)
                    and all(
                        marks[k] == info[k]
                        for k in (
                            "sha256",
                            "pcm_sha256",
                            "onset",
                            "end",
                            "active_onset",
                            "active_end",
                        )
                    )
                )
            ),
            "ft85r_twin",
        )
        slots.append((case, pcm, None if pcm is None else marks))
    for arm, path in zip(RUNS, _paths("vd54"), strict=True):
        stream, _ = capture._stream(grid, take(path), arm[1] == "r")
        runs[arm] = _replicas(stream, 240)
    return slots, runs


def _events(raw, group, pcm):
    lines = raw.splitlines()
    require(
        len(lines) == len(group) and b"\n".join(lines) + b"\n" == raw,
        "ft85r_lines",
    )
    rows = [store.record(line, "ft85r_json") for line in lines]
    capture.native._capture(group, rows)
    for row in rows:
        require(row["max_wake_ms"] <= float(np.finfo(np.float32).max), "ft85r_clock")
        for clip in row["clips"]:
            capture._clip_pcm(pcm[row["id"]], clip)
    return rows


def _ba(root, take):
    bank = inputs.bank(root)
    groups = {s: {k: c for k, c in bank.items() if c["split"] == s} for s in SPLITS}
    require(
        list(bank) == [k for group in groups.values() for k in group]
        and tuple(map(len, groups.values())) == (348, 280, 576),
        "ft85r_grid",
    )
    pcm = {k: audio._tracks(root, c, "solo")["escritorio"][0] for k, c in bank.items()}
    slots = [(c, pcm[k], c) for k, c in bank.items()]
    runs = {}
    for arm in RUNS:
        runs[arm] = []
        for s, group in groups.items():
            runs[arm].extend(_events(take(f"{arm}-{s}.jsonl"), group, pcm))
    return slots, runs


def _identity(bank, pins):
    names = (
        "prefix_measure",
        "prefix_geometry",
        "voice_design_capture",
        "dual_phase_events",
        "boundary_trace",
        "voice_design_outcomes",
        "journey_crops",
        "journey_inputs",
        "function_journey",
        "measure",
    )
    return dict(
        bank=bank,
        synthetic_only=True,
        production_authorized_by_report=False,
        schema="nexa-synthetic-ft85r-v1",
        executable_declared_by_launcher=dict(revision=TARGET, sha256=BINARY),
        inputs=inputs.MATRIX if bank == "ba1" else list(vd.PINS),
        streams=pins,
        source={
            n: exp.digest(exp.ROOT / "tests-v2" / "voice_lab" / (n + ".py"))
            for n in names
        },
    )


def _read(root, bank, pins):
    info = store.private(root, folder=True)
    hashes = _schedule(bank, pins)
    source = _identity(bank, hashes)
    folder = root / FOLDERS[bank]

    def snapshot():
        require(os.path.samestat(store.private(root, folder=True), info), "ft85r_root")
        require(store.locked(folder / "builds") == BUILDS, "ft85r_builds")
        state = adapter.bank._snapshot(folder)
        require(
            {p for p in state[1] if p.endswith(".jsonl")} == hashes.keys(),
            "ft85r_inventory",
        )
        return state

    before = snapshot()
    todo = hashes.copy()

    def take(name):
        raw = store.locked(folder / name, todo.pop(name))
        return raw

    slots, runs = (_ba if bank == "ba1" else _vd)(root, take)
    result = geometry.report(slots, runs)
    keys = {
        arm: measure.capture_keys({r["id"]: r for r in rows if r is not None})
        for arm, rows in runs.items()
    }
    require(
        not todo and before == snapshot() and source == _identity(bank, hashes),
        "ft85r_changed",
    )
    return slots, runs, dict(**source, keys=keys, result=result)


def evaluate(root: Path, bank: str, pins, verify=None):
    """Rebuild, optionally against an external pin. No inference, no network."""
    try:
        if verify is not None:
            adapter.bank._pin(verify)
        _, _, summary = _read(root, bank, pins)
        body = encode(summary)
        pin = sha(body)
        out = root / ("ft85r-" + bank)
        if verify is None:
            store.store_new(root, out, {"summary.json": body})
        require(
            (verify is None or pin == verify)
            and set(adapter.bank._snapshot(out)[1]) == {"summary.json"}
            and store.locked(out / "summary.json", pin) == body,
            "ft85r_report",
        )
        return pin
    except capture.BAD:
        raise Invalid("ft85r_input") from None


def main(argv=None):
    p = exp.Parser(description=__doc__, allow_abbrev=False)
    p.add_argument("root", type=Path)
    p.add_argument("bank", choices=list(FOLDERS))
    p.add_argument("pins", nargs="+")
    p.add_argument("--verify")
    a = p.parse_args(argv)
    try:
        pin = evaluate(a.root, a.bank, a.pins, a.verify)
    except (Invalid, OSError):
        print("FT85-R invalid", file=sys.stderr)
        return 2
    print(pin)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
