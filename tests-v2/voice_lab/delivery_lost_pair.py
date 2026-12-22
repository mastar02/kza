"""WK340. Contrast two already sealed, synthetic WK334 acquisitions.

The second scoring policy follows the exact binary pair registered in
design_release. Neither executable nor model is an input to this command.
"""

import os
from pathlib import Path
import subprocess
import sys

import delivery_lost_run as prior
import design_release
import experiment as exp
from experiment import require
from hybrid_run import encode, sha
import lost_prompt_cause as cause
import lost_prompt_wire as wire
import profile_stage as stage

DRIVER = "b345b9789efe0b69790f42c1540b2015468d28c7"
REGISTER = "84deb85669b467177404bce1924670cacf27c66a"
PLAN = "1a44904c4bb7b80cf69f60c1277c1f876d76026548554eaaf3334bd5e4c0ae73"
ACQUISITIONS = {
    60: "e1a04b4a43bf2e194645f9e4eb5a93c6df9bde88d5de3621fbbbbe7cb6b625af",
    81: "7c295ebc8f3c36d4c82b80d8009a456fc367118b90ffada94e108317c5a91b44",
}
POLICY = {"60": "FJ1", "81": "PJ87"}
DIRECTORY = "wk340-pair"
INDEX = "index.json"
EFFECTS, REPLIES = "effects.json", "replies.json"
OUTPUTS = (EFFECTS, REPLIES)
_COUNTS = dict(
    all=131,
    references=25,
    variants=32,
    controls=74,
    new_controls=60,
    cancelled=14,
    actions=35,
    queries=19,
    clarifications=3,
    f02=2,
    f12=3,
)
_STATUS = dict(**prior.STATUS, retrospective=True, audio_read_from_house=False)
# SHA-256 of the canonical all-zero panel from the sealed WK345 run.
_EMPTY_PANEL = "72f89fe246419d9c2f533fe20bd0936919dac16a756052c3c3eb1787c4518860"
_PRIMARY = _COUNTS.keys() | {
    "new",
    "f11",
    "tune_controls",
    "holdout_controls",
    "guard_controls",
}


def _unchanged(commit, *paths):
    # Compare tracked sources, including helpers imported indirectly.
    result = subprocess.run(
        [
            "git",
            "-C",
            str(exp.ROOT),
            "diff",
            "--quiet",
            "--no-ext-diff",
            commit,
            "HEAD",
            "--",
            *paths,
        ],
        stderr=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        check=False,
    )
    require(result.returncode == 0, "wk340_tree")


def _provenance():
    original = prior._source()
    changed = ("design_release.py", "prompt_pair.py")
    names = ("delivery_lost_pair.py", "lost_prompt_cause.py", "lost_prompt_wire.py")
    paths = [f"tests-v2/voice_lab/{f}" for f in changed]
    _unchanged(REGISTER, *paths)
    _unchanged(
        DRIVER,
        "tests-v2/voice_lab/*.py",
        ":(exclude)tests-v2/voice_lab/test_*.py",
        *(f":(exclude)tests-v2/voice_lab/{f}" for f in (*changed, *names)),
    )
    files = {}
    for module, name in zip(
        (
            sys.modules[__name__],
            cause,
            wire,
            design_release,
            design_release.prompt_reference,
        ),
        (*names, "design_release.py", "prompt_reference.py"),
        strict=True,
    ):
        path = exp.LAB / name
        require(
            Path(module.__file__) == path == path.resolve(strict=True), "wk340_module"
        )
        files[name] = exp.digest(path)
    require(
        exp.digest(exp.LAB / "LOST_PROMPTS.md") == PLAN
        and {str(v): design_release._ORACLES[str(v)] for v in ACQUISITIONS} == POLICY
        and all(
            design_release.TARGETS[str(v)] == dict(git=git, sha256=pin)
            for v, (git, pin) in prior.TARGETS.items()
        )
        and prior.TARGETS.keys() == ACQUISITIONS.keys(),
        "wk340_registry",
    )
    return dict(
        driver=original["driver"],
        register=REGISTER,
        plan=PLAN,
        modules=files,
        original=dict(driver=DRIVER, modules=original["modules"]),
    )


def _snapshot(root):
    return (
        prior.src.snapshot(root),
        *(prior.src.files._snapshot(root / f"wk334-house-{v}") for v in ACQUISITIONS),
    )


def _recover(root, version, provenance, grid, vetoes):
    folder = root / f"wk334-house-{version}"
    stored = prior._stored(folder, ACQUISITIONS[version])
    # Recompute the bytes of the historical summaries under FJ1, separately
    # from the later interpretation. Always pass a cache, never a target.
    expected = prior._materialize(
        root, version, provenance["original"], grid, vetoes, None, stored
    )
    require(expected == stored, "wk340_original")
    slots = stage.record(stored[INDEX], "wk340_index")["slots"]
    batches = {k: slots[k]["batch"] for k in prior.lab.RECEIPTS}
    summary = stage.record(stored[prior.TABLE], "wk340_table")["groups"]
    return batches, summary, {k: stored[k] for k in prior.lab.RECEIPTS}


def _eligible(cases, entries):
    return {
        name: sum(
            e["clip"] is not None
            and cases[e["key"]]["request"]
            and cases[e["key"]]["expected"] in ("ask_climate", "ask_scene")
            for e in group
        )
        for name, group in prior.score._groups(cases, entries)
    }


def _movement(a, b, n, paired):
    if paired:
        if (
            type(a) is not dict
            or type(b) is not dict
            or not (b.keys() == a.keys() == {"gained", "lost"})
        ):
            return False
        # Each changed position moves between gained, lost or tied.
        # A reversal may increase one and decrease the other in one move.
        changes = [b[k] - v for k, v in a.items()]
        return all(abs(d) <= n for d in (*changes, sum(changes)))
    return type(a) is type(b) is int and abs(a - b) <= n


def _effects(before, after, version, eligible):
    require(
        prior._metrics(after)
        and len(before) == 65
        and after.keys() == before.keys() == eligible.keys()
        and all(after[k]["closed"] == n for k, n in _COUNTS.items()),
        "wk340_population",
    )
    # Reinterpretation may change hits, completions and therefore paired
    # gains/losses, exclusively in groups containing a clarification.
    for label, reference in before.items():
        current = after[label]
        if current == reference:
            continue
        limit = eligible[label]
        require(
            version == 81
            and 0 < limit <= min(reference["closed"], _COUNTS["clarifications"]),
            "wk340_policy",
        )
        for section, arms in (
            ("arms", prior.lab.ARMS),
            ("vs_base", prior.lab.ARMS[1:]),
        ):
            require(
                current[section].keys() == reference[section].keys() == set(arms),
                "wk340_arms",
            )
            for arm in arms:
                old, new = reference[section][arm], current[section][arm]
                require(
                    new.keys() == old.keys()
                    and all(
                        new[k] == v
                        or k
                        in {
                            "stable_hit",
                            "stable_complete",
                            "timely_hit",
                            "timely_complete",
                            "forward_hit",
                            "reverse_hit",
                            "forward_complete",
                            "reverse_complete",
                        }
                        and _movement(v, new[k], limit, section == "vs_base")
                        for k, v in old.items()
                    ),
                    "wk340_change",
                )
        require(
            current
            == dict(reference, arms=current["arms"], vs_base=current["vs_base"]),
            "wk340_groups",
        )


def _shape(value, template):
    if type(template) is int:
        return type(value) is int and value >= 0
    return (
        type(value) is dict
        and value.keys() == template.keys()
        and all(_shape(value[k], v) for k, v in template.items())
    )


def _orders(left, right, across):
    """Can the two marginals yield this many same and opposite overlaps?"""
    lf, lr, lb = (left[k] for k in ("forward_only", "reverse_only", "both"))
    rf, rr, rb = (right[k] for k in ("forward_only", "reverse_only", "both"))
    opposite, same = across["opposite_only"], across["same_order"]
    # x is the number of forward-only (60) paired with reverse-only (81).
    # The remaining opposite pairs must have the inverse orientation.
    low = max(0, opposite - min(lr, rf))
    high = min(opposite, lf, rr)
    # After removing those pairs, all remaining matches must share a pass.
    # The two non-trivial cuts cover all possible same-pass edges. Total
    # demand on either side is already checked by the marginal equations.
    high = min(high, (lf + lb + rr + rb - same) // 2)
    low = max(low, opposite - (lr + lb + rf + rb - same) // 2)
    return low <= high


def _replies(groups, effects):
    wanted = {
        k
        for k in effects["60"]
        if k in _PRIMARY or k.startswith(("control_", "new_", "cancelled_"))
    }
    pattern = cause._panel([], dict.fromkeys(prior.lab.ARMS, {}))
    require(
        type(groups) is dict
        and sha(encode(pattern)) == _EMPTY_PANEL
        and set(cause._GROUPS) == _PRIMARY
        and _COUNTS.keys() <= groups.keys() == wanted
        and all(_shape(row, pattern) for row in groups.values()),
        "wk340_replies",
    )
    for key, row in groups.items():
        require(row["arms"].keys() == set(prior.lab.ARMS), "wk340_columns")
        n = row["closed"]
        for arm, column in row["arms"].items():
            require(all(v <= n for v in column["drift"].values()), "wk340_drift_count")
            for version in POLICY:
                base = effects[version][key]
                require(n == base["closed"] and row["n"] == base["n"], "wk340_size")
                for metric in (
                    "control_reply",
                    "control_effect",
                    "query_effect",
                    "attempted",
                    "changed",
                    "admitted",
                    "denied",
                    "false_confirmation",
                ):
                    require(
                        column["v" + version][metric]["any"]
                        == base["arms"][arm][metric],
                        "wk340_totals",
                    )
            for field in ("v60", "v81", "differences"):
                for d in column[field].values():
                    require(
                        d["any"]
                        == d["both"] + d["forward_only"] + d["reverse_only"]
                        <= n,
                        "wk340_overlap",
                    )
            for metric, d in column["across"].items():
                left = column["v60"][metric]
                right = column["v81"][metric]
                require(
                    d["only60"] + d["both"] == column["v60"][metric]["any"]
                    and d["only81"] + d["both"] == column["v81"][metric]["any"]
                    and d["both"] == d["same_order"] + d["opposite_only"]
                    and d["only60"] + d["both"] + d["only81"] <= n
                    and _orders(left, right, d),
                    "wk340_across",
                )


def _build(root, provenance):
    grid, vetoes = prior.src.load(root)
    trials = {str(v): _recover(root, v, provenance, grid, vetoes) for v in ACQUISITIONS}
    batches = trials["60"][0]
    require(batches == trials["81"][0] and len(batches) == 16, "wk340_batches")
    corrected, rows, scores = {}, {}, {}
    eligible = _eligible(*grid[:2])
    for v, (_, historical, stored) in trials.items():
        scores[v], rows[v] = wire.verify(*grid, stored, int(v))
        corrected[v] = prior.score.report(*grid[:2], scores[v])["groups"]
        _effects(historical, corrected[v], int(v), eligible)
    replies = cause.report(
        *grid[:2], rows["60"], rows["81"], scores["60"], scores["81"]
    )
    _replies(replies["groups"], corrected)
    files = {
        EFFECTS: encode(
            dict(
                **_STATUS,
                policy=POLICY,
                by_release=corrected,
                historical_fj1_81=trials["81"][1],
                original_vetoes=vetoes,
            )
        ),
        REPLIES: encode(dict(**_STATUS, groups=replies["groups"])),
    }
    files[INDEX] = encode(
        dict(
            schema="nexa-wk340-replies-v1",
            **_STATUS,
            source=provenance,
            policy=POLICY,
            original={
                k: dict(index=ACQUISITIONS[int(k)], target=prior._identity(int(k)))
                for k in trials
            },
            batches=batches,
            outputs={name: sha(value) for name, value in files.items()},
        )
    )
    require(all(0 < len(raw) <= stage.LIMIT for raw in files.values()), "wk340_limit")
    return files


def _stored(folder, pin):
    return prior.saved._stored(folder, pin, False, names=OUTPUTS)


def run(root: Path, verify=None):
    node = stage.private(root, folder=True)
    folder = root / DIRECTORY
    if verify is None:
        require(not os.path.lexists(folder), "wk340_new")
    else:
        prior.src.source.digest(verify)
        previous = prior.src.files._snapshot(folder)
        saved = _stored(folder, verify)
    source = _provenance()
    inputs = _snapshot(root)
    files = _build(root, source)
    require(
        inputs == _snapshot(root)
        and source == _provenance()
        and os.path.samestat(node, stage.private(root, folder=True)),
        "wk340_drift",
    )
    pin = sha(files[INDEX])
    if verify is None:
        stage.store_new(root, folder, files)
    else:
        require(
            verify == pin
            and saved == files
            and previous == prior.src.files._snapshot(folder),
            "wk340_replay",
        )
    require(_stored(folder, pin) == files, "wk340_storage")
    return pin


def main(argv=None):
    parser = exp.Parser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--verify")
    args = parser.parse_args(argv)
    try:
        receipt = run(args.root, args.verify)
    except (
        exp.Invalid,
        OSError,
        LookupError,
        TypeError,
        AttributeError,
        ValueError,
        ArithmeticError,
        RuntimeError,
        subprocess.SubprocessError,
    ):
        print("WK340 failed", file=sys.stderr)
        return 2
    print(receipt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
