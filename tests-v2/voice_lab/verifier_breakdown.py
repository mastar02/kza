"""WT463. Reopen WT453 in its original checkout and report only aggregate strata.

Put the lab directory of the frozen replay first on PYTHONPATH, followed by
this directory. There is no live mode, synthesis, retiming or substitution.
"""

import os
from pathlib import Path
import re
import sys

import experiment as exp
from experiment import require
from hybrid_run import encode, sha
import profile_stage as stage
import verifier_groups as groups
import verifier_replay as replay

ORIGINAL = "a97d0e21b3c89acc4f221c4a97443b62263a09cd"
PIN = "c9509babcd28d486e380cc3c903f92372a60f9ee37be957005fa7e27a1605b93"
PLAN = "af880cade0dcef9575ee73b6ccb68e66574dd6b40bfb15e926b2675e4c3bd0a9"
NAMES = (
    "VERIFIER_BREAKDOWN.md",
    "verifier_groups.py",
    "verifier_breakdown.py",
    "test_verifier_groups.py",
    "test_verifier_breakdown.py",
)
STRATA = ("all", "time", "non_time", "action", "f02", "f04")
PARTS = ("all", "agree", "disagree", "other")


def _driver():
    lab = Path(__file__).parent
    checkout = lab.parent.parent
    require(
        lab.resolve() == lab == checkout / "tests-v2" / "voice_lab"
        and lab != exp.LAB
        and Path(groups.__file__) == lab / NAMES[1]
        and Path(__file__) == lab / NAMES[2]
        and exp.source()["git"] == ORIGINAL
        and all(
            Path(m.__file__).parent == exp.LAB
            for m in (replay, replay.wire, replay.wire.effects, stage, exp)
        )
        and all((lab / n).resolve(strict=True) == lab / n for n in NAMES)
        and exp.digest(lab / NAMES[0]) == PLAN,
        "wt463_paths",
    )

    def git(*args):
        return exp.version(["git", "-C", str(checkout), *args])

    revision = git("rev-parse", "--verify", "HEAD")
    require(
        re.fullmatch("[a-f0-9]{40}", revision)
        and not git("status", "--porcelain", "--untracked-files=all")
        and git("merge-base", ORIGINAL, revision) == ORIGINAL
        and sorted(
            git(
                "diff", "--no-renames", "--name-status", ORIGINAL, revision
            ).splitlines()
        )
        == sorted("A\ttests-v2/voice_lab/" + n for n in NAMES),
        "wt463_sources",
    )
    return dict(
        git=revision, original=ORIGINAL, modules={n: exp.digest(lab / n) for n in NAMES}
    )


def _counts(value, layout, n, key=""):
    if type(layout) is dict:
        require(type(value) is dict and value.keys() == layout.keys(), "wt463_fields")
        for name, child in layout.items():
            _counts(value[name], child, n, name)
        return
    require(
        type(value) is int
        and value >= 0
        and (key in ("verifier_total_us", "verifier_max_us") or value <= n),
        "wt463_counter",
    )


def _partition(full, parts, key=""):
    if type(full) is dict:
        for name, child in full.items():
            _partition(child, [p[name] for p in parts], name)
    else:
        combine = max if key == "verifier_max_us" else sum
        require(combine(parts) == full, "wt463_partition")


def _check(grouped, frozen):
    """Prove no original panel, parity or veto is dropped or reinterpreted."""
    w = replay.wire
    require(
        grouped.keys() == frozen.keys() == {"n", "parity", "arms"}
        and encode(grouped["parity"]) == encode(frozen["parity"])
        and encode(grouped["n"]) == encode(frozen["n"])
        and grouped["arms"].keys() == frozen["arms"].keys() == set(w.WITNESSES),
        "wt463_header",
    )
    for witness, arm in grouped["arms"].items():
        old = frozen["arms"][witness]
        require(
            arm.keys() == {"groups", "veto"}
            and encode(arm["veto"]) == encode(old["veto"])
            and arm["groups"].keys() == set(STRATA),
            "wt463_veto",
        )
        layout = dict(
            old["groups"]["all"],
            parity=frozen["parity"],
            cross={
                k: dict(both=0, neither=0, changed_any=0) for k in w.effects._PAIRED
            },
        )
        counts = {}
        for name, panels in arm["groups"].items():
            require(panels.keys() == set(PARTS), "wt463_parts")
            n = panels["all"]["n"]
            counts[name] = n
            require(
                all(type(p["n"]) is int and p["n"] >= 0 for p in panels.values())
                and sum(panels[k]["n"] for k in PARTS[1:]) == n,
                "wt463_denominator",
            )
            for panel in panels.values():
                _counts(panel, layout, panel["n"])
                for bit, cross in panel["cross"].items():
                    changes = panel["vs_parakeet"][bit]
                    require(
                        cross["both"] + cross["neither"] + sum(changes.values())
                        == panel["n"]
                        and cross["both"] + changes["gained"] == panel[bit]
                        and cross["changed_any"] >= sum(changes.values()),
                        "wt463_cross",
                    )
                if name == "time":
                    require(not panel["success"], "wt463_time")
            kept = panels["all"]
            _partition(kept, [panels[k] for k in PARTS[1:]])
            if name in ("all", "f02", "f04"):
                raw = {k: v for k, v in kept.items() if k not in ("parity", "cross")}
                require(encode(raw) == encode(old["groups"][name]), "wt463_changed")
            if name == "all":
                require(
                    encode(kept["parity"]) == encode(frozen["parity"]), "wt463_parity"
                )
        require(
            counts["time"] + counts["non_time"] == counts["all"] == grouped["n"],
            "wt463_groups",
        )
        _partition(
            arm["groups"]["all"], [arm["groups"][k] for k in ("time", "non_time")]
        )


def _summarize(grid, cache):
    w = replay.wire
    cases, _, _ = grid
    before = w._stamp(*grid)
    baseline, arms, batches = w._plan(*grid)
    require(len(batches) == 18 and set(batches) == set(replay.FILES), "wt463_batches")
    for name, (column, payloads, _) in batches.items():
        raw = cache[name]
        scores = w.echo.evaluate(raw, cases, payloads)
        for k, line in zip(payloads, raw[:-1].split(b"\n"), strict=True):
            row = stage.record(line, "wt463_receipt")
            column[k]["score"] = w._score81(cases[k], payloads[k], row, scores[k])
    saved = stage.record(cache[replay.REPORT], "wt463_summary")["comparisons"]
    require(saved.keys() == set(w.PRIMARY), "wt463_primary")
    control = sha(encode([baseline, arms]))
    reports = {}
    for primary in w.PRIMARY:
        report = groups.report(cases, baseline[primary], arms[primary])
        _check(report, saved[primary])
        reports[primary] = report
    require(
        control == sha(encode([baseline, arms])) and w._stamp(*grid) == before,
        "wt463_mutated",
    )
    return reports


def run(root):
    node = stage.private(root, folder=True)
    source = _driver()
    folder = root / replay.OUT
    before = replay._snapshot(root), replay.bank._snapshot(folder)
    require(replay.run(root, verify=PIN) == PIN, "wt463_replay")
    cache = replay._stored(folder, PIN)
    grid, counts, _ = replay._load(root)
    result = _summarize(grid, cache)
    require(
        replay.run(root, verify=PIN) == PIN
        and cache == replay._stored(folder, PIN)
        and before == (replay._snapshot(root), replay.bank._snapshot(folder))
        and source == _driver()
        and os.path.samestat(node, stage.private(root, folder=True)),
        "wt463_drift",
    )
    return dict(
        schema="wt463-synthetic-v1",
        **replay.FLAGS,
        driver=source,
        original_index=PIN,
        plan=PLAN,
        inventory=counts,
        comparisons=result,
    )


def main(argv=None):
    parser = exp.Parser(description=__doc__, allow_abbrev=False)
    parser.add_argument("root", type=Path)
    args = parser.parse_args(argv)
    try:
        body = encode(run(args.root))
        require(0 < len(body) <= stage.LIMIT, "wt463_size")
        print(body.decode().strip())
        return 0
    except KeyboardInterrupt:
        return 130
    except Exception:
        print("WT463 verification failed", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
