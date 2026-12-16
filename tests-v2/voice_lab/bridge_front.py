"""BA2. Acoustic evidence in frozen synthetic prefixes, before observing any text."""

import hashlib
import itertools
import json
import math
import os
import re
import tempfile
from collections import Counter
from pathlib import Path

import bridge_admission as ba
import bridge_proof as bp
import bridge_proof_inputs as source
import causal_cover_cache as cache
import causal_cover_stream as stream
import experiment as exp
import rebind_reads as binder
from experiment import require

SUMMARY = "b58cadba8f2b9ff6f7e7339cdb6d01c8b088af43b901cd7de73d61bdb9dd2246"
ARCHIVES = {
    "tune": "bf04c1b58835283fb2e5898f8bc898c0ccdd9272b1a77201f1fec11ed5126246",
    "guard": "dc7d95751a90c2ec4ee28b3bcbff9c751c9d19cb7e176b9dd4019f89a15d5dde",
    "holdout": "567af3f06d781237a154c8f6a3d89c8718750ca1711eb3655fa6dffa7cff55ae",
}
RECIPES = ("all", "voice", "sustained", "support", "strong")
RISK = (
    ba.INTEGRITY_FLAGS
    | ba.RISK_FLAGS
    | {
        "wrong_operation_or_parameters",
        "wrong_destination",
        "model_called",
    }
)


def _longest(flags):
    return max(
        (sum(group) for yes, group in itertools.groupby(flags) if yes), default=0
    )


def measure(prefix):
    """Only (primary, ordinary bank, P12, VAD, RMS) through the capture decision."""
    require(
        prefix
        and all(
            len(frame) == 5
            and all(
                type(v) is float
                and math.isfinite(v)
                and 0 <= v <= 1
                and v == bp.native(v)
                for v in frame
            )
            for frame in prefix
        ),
        "invalid_frame",
    )
    require(
        all(p < binder.THRESHOLD and b < bp.native(0.55) for p, b, *_ in prefix),
        "ordinary",
    )
    first = next((i for i, f in enumerate(prefix) if f[2] >= binder.PROBE_MIN), None)
    require(first is not None and 3 <= len(prefix) - 1 - first <= 10, "unanchored")
    speech = _longest(
        v >= stream.VAD and r >= stream.MIN_RMS
        for _, _, _, v, r in prefix[max(0, first - 10) : first + 3]
    )
    probes = _longest(p >= binder.PROBE_MIN for _, _, p, _, _ in prefix[first:])

    def supporting(fraction):
        return any(
            (p >= bp.native(0.40 * fraction) or b >= bp.native(0.55 * fraction))
            and h >= binder.PROBE_MIN
            for p, b, h, _, _ in prefix[first:]
        )

    accepted = (
        True,
        speech >= 2,
        speech >= 2 and probes >= 2,
        speech >= 2 and probes >= 2 and supporting(0.25),
        speech >= 2 and probes >= 3 and supporting(0.50),
    )
    require(all(a or not b for a, b in itertools.pairwise(accepted)), "recipe_order")
    return dict(
        first=first,
        through=len(prefix) - 1,
        speech=speech,
        probes=probes,
        keep=list(RECIPES[: sum(accepted)]),
    )


def _frozen(root):
    require(root == exp.outside(root) and root.is_dir(), "root")

    def checked(relative, sha):
        path = root / relative
        require(
            path.resolve() == path
            and path.is_relative_to(root)
            and path.is_file()
            and exp.digest(path) == sha,
            "pin",
        )
        return path

    path = checked("rc34ba1/summary.json", SUMMARY)
    data = path.read_bytes()
    require(hashlib.sha256(data).hexdigest() == SUMMARY, "summary")
    obj = json.loads(data)
    pins = obj["inputs"]
    require(
        len(pins) == 57
        and obj["result"]["schema"] == "nexa-synthetic-bridge-admission-v1"
        and obj["result"]["production_authorized_by_report"] is False,
        "baseline",
    )
    for path, sha in pins.items():
        checked(path, sha)
    for split, sha in ARCHIVES.items():
        checked(f"rc24b-cache-{split}/inference.json", sha)
    return obj


def _load(root, source_data, split):
    pins = source_data["inputs"]

    def read(rel):
        b = (root / rel).read_bytes()
        require(hashlib.sha256(b).hexdigest() == pins[rel], "input_changed")
        return b

    def lines(rel):
        return [json.loads(line) for line in read(rel).splitlines()]

    folder = root / split
    manifest, _ = source.bank(folder)
    events = {
        name: lines(path + "/capture.jsonl")
        for name, path in (
            ("current", f"rc25pre2-cur-{split}"),
            ("h90", f"rc25pre2-h90-{split}"),
            ("subordinate", f"rc26br2-{split}"),
        )
    }
    sidecar = json.loads(read(f"rc25pre2-cur-{split}/capture.jsonl.cache.json"))
    require(sidecar["cache_sha256"] == ARCHIVES[split], "cache_mismatch")
    frames = cache.envelope(root / f"rc24b-cache-{split}/inference.json", sidecar)
    cases = lines(f"rc26proof1-{split}/cases.jsonl")
    rows = source_data["result"]["rows"][split]
    require(len(rows) == ba.GRID[split][0], "rows")
    evidence = {}
    for (key, meta), row, case, cur, h90, sub, frame in zip(
        manifest.items(),
        rows,
        cases,
        events["current"],
        events["h90"],
        events["subordinate"],
        frames,
        strict=True,
    ):
        require(
            key == row["id"] == case["id"] == cur["id"] == h90["id"] == sub["id"]
            and meta["sha256"] == row["sha256"] == case["sha256"] == sub["sha256"]
            and row["bank"] == split
            and type(meta["named"]) is bool
            and (row["origin"] == "new") == case["verified_extra"]
            and not case["issues"],
            "row_provenance",
        )
        audio = cache.observe(folder / (key + ".wav"), frame, cur, h90)
        require(all(not pair["drift"] for pair in row["profiles"].values()), "drift")
        if row["origin"] != "new":
            continue
        issues = []
        bp.extra(cur, h90, sub, issues)
        clip = sub["clips"][0]
        require(not issues and bp.signature(clip) == row["clip_sha256"], "extra")
        trigger = clip["start"] // bp.FRAME + bp.PREROLL
        prefix = [
            (
                *(cache.probability(scores[k]) for k in ("primary", "bank", "probe")),
                v,
                r,
            )
            for scores, (v, r) in zip(
                frame["scores"][: trigger + 1], audio[: trigger + 1], strict=True
            )
        ]
        m = measure(prefix)
        require(
            m["first"] == source.first_probe(cur, h90) and m["through"] == trigger,
            "anchor",
        )
        evidence[key] = dict(measurement=m, named=meta["named"])

    def count(code):
        return sum(r["cohort"] == code for r in rows if r["origin"] == "new")

    require(
        (
            len(rows),
            sum(r["origin"] == "ordinary" for r in rows),
            *(count(name) for name in ba.COHORTS),
        )
        == ba.GRID[split],
        "population",
    )
    return evidence


def score(rows, evidence, recipe, profile):
    require(recipe in RECIPES and profile in ba.PROFILES, "scenario")
    # BA1 extra slots had no ordinary publication at all. Only for
    # those slots is projecting a strict subset by addition valid.
    require(
        all(
            r["profiles"][profile]["current"]
            == {
                "phase": "control" if r["cohort"] == "control" else "wake",
                "flags": [],
                "correct": False,
            }
            for r in rows
            if r["origin"] == "new"
        ),
        "unexpected_ordinary_result",
    )
    selected = [
        row
        for row in rows
        if row["origin"] == "new"
        and recipe in evidence[row["id"]]["measurement"]["keep"]
    ]
    new = {r["id"]: r["profiles"][profile]["subordinate"] for r in selected}
    baseline = sum(r["profiles"][profile]["current"]["correct"] for r in rows)
    gains = [
        r["id"]
        for r in selected
        if r["cohort"] != "control" and new[r["id"]]["correct"]
    ]
    lost = [
        r["id"]
        for r in rows
        if r["origin"] == "new"
        and r["cohort"] != "control"
        and r["profiles"][profile]["subordinate"]["correct"]
        and r["id"] not in new
    ]
    risks = {
        key: sorted(bad)
        for key, obs in new.items()
        if (bad := RISK.intersection(obs["flags"]))
    }
    controls = [r["id"] for r in selected if r["cohort"] == "control"]
    flags = Counter(k for key in controls for k in new[key]["flags"])
    actions = sum(r["cohort"] == "action" and r["id"] in gains for r in selected)
    return dict(
        n=len(rows),
        baseline=baseline,
        correct=baseline + len(gains),
        gained=gains,
        lost_vs_all=lost,
        new_actions=actions,
        new_answers=len(gains) - actions,
        kept=len(new),
        new_controls=len(controls),
        without_name=sum(not evidence[key]["named"] for key in controls),
        control_flags={
            k: flags[k]
            for k in (
                "read",
                "admitted",
                "reply",
                "model_called",
                "effect",
                "attempted",
            )
        },
        risk=risks,
    )


def assess(splits):
    blockers = []
    for split in ba.GRID:
        for profile in ba.PROFILES:
            group = splits[split][profile]
            if group["lost_vs_all"]:
                blockers.append("lost")
            if group["new_controls"]:
                blockers.append("extra_controls")
            if group["risk"]:
                blockers.append("risk")
            if split != "guard" and not group["gained"]:
                blockers.append("no_gain")
    return sorted(set(blockers))


def source_pins():
    return dict(
        exp.source(),
        lab={
            p.name: exp.digest(p)
            for p in (
                *exp.LAB.glob("*.py"),
                exp.LAB / "BRIDGE_FRONT.md",
            )
            if not p.name.startswith("test_")
        },
    )


def _publish(out, data):
    # Publish complete bytes without ever replacing an existing report.
    with tempfile.NamedTemporaryFile(dir=out.parent) as temporary:
        temporary.write(data)
        temporary.flush()
        os.fsync(temporary.fileno())
        os.link(temporary.name, out)


def run(root, label, verify):
    require(re.fullmatch(r"ba2-report-[a-z0-9]{1,12}", label), "label")
    out = root / (label + ".json")
    require(
        not out.is_symlink()
        and (
            not out.exists()
            if verify is None
            else re.fullmatch("[0-9a-f]{64}", verify)
            and out.is_file()
            and exp.digest(out) == verify
        ),
        "output",
    )
    pins = source_pins()
    base = _frozen(root)
    evidence = {split: _load(root, base, split) for split in ba.GRID}
    reports = {}
    for recipe in RECIPES:
        groups = {
            split: {
                p: score(base["result"]["rows"][split], evidence[split], recipe, p)
                for p in ba.PROFILES
            }
            for split in ba.GRID
        }
        reports[recipe] = dict(by_split=groups, blockers=assess(groups))
    require(_frozen(root) == base and source_pins() == pins, "stale")
    data = (
        json.dumps(
            dict(
                schema="nexa-bridge-front-v1",
                synthetic_only=True,
                production_authorized_by_report=False,
                projection_only=True,
                source=pins,
                baseline=SUMMARY,
                caches=ARCHIVES,
                evidence=evidence,
                recipes=reports,
            ),
            allow_nan=False,
            separators=(",", ":"),
            sort_keys=True,
        )
        + "\n"
    ).encode()
    if verify is None:
        _publish(out, data)
    require(
        out.read_bytes() == data and (verify is None or exp.digest(out) == verify),
        "different",
    )
    return hashlib.sha256(data).hexdigest()


def main(argv=None):
    parser = exp.Parser(description=__doc__, allow_abbrev=False)
    parser.add_argument("root", type=Path)
    parser.add_argument("label")
    parser.add_argument("--verify")
    try:
        args = parser.parse_args(argv)
        print(run(args.root, args.label, args.verify))
        return 0
    except (exp.Invalid, OSError, ValueError):
        print("BA2 rejected")
        return 2
    except (TypeError, IndexError, KeyError, OverflowError) as error:
        print("BA2 unexpected schema", type(error).__name__)
        return 4


if __name__ == "__main__":
    raise SystemExit(main())
