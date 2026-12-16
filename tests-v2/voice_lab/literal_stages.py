"""BA10-L. Rebuild the two sealed literal contrasts locally without inference."""

import re
from collections import Counter
from dataclasses import replace
from functools import partial
from pathlib import Path

import bridge_reserves as base
import experiment as exp
import literal_stages_score as score
from boundary_audit import read
from experiment import require
from fresh_bank import publish
from hybrid_run import encode, sha

PROTOCOL = "69c2e43db2b4e136edb02c61673cc20009c70ad6"
REFERENCE = "ba9r-rc46ba9r1.json"
PIN = "4d79d8c7797e0171d9ee4a45339af535e717f487ab1d01228b89844ca2659b22"
INITIAL, MODE = "on_off", "silent"
DESIGNS = {"ks2": (3, ("normal", "brisk", "far")), "lq1": (4, ("near", "far", "pause"))}
ROLES = {"requests": "off_literal", "controls": "off_literal_controls"}
ARMS = base.sv.tr.ARMS
# Do not echo arbitrary exception strings, even if they look like codes.
ERRORS = frozenset(
    f"ba10_{name}"
    for name in (
        "absence balance binding count drift evidence exists first grid hit matrix "
        "origin output pairing pairs pause pin reference repeat strata target totals"
    ).split()
)


def source():
    return dict(
        base.source(),
        literal={
            f: exp.digest(exp.LAB / f)
            for f in (
                "literal_stages.py",
                "literal_stages_score.py",
                "LITERAL_STAGES.md",
                "word_context_score.py",
                "light_losses_score.py",
                "pair_safety_inputs.py",
                "pair_safety_observe.py",
                "endpoint_reserve_score.py",
                "boundary_trace_run.py",
                "rearm_proof_inputs.py",
                "phase_repeat_inputs.py",
                "guard_pressure.py",
                "flow_pairs_inputs.py",
            )
        },
    )


def reference(root, origin):
    body = read(root / REFERENCE, base.sv.tr.MAX)
    require(sha(body) == PIN, "ba10_reference")
    record = base.ks.parse(body)
    require(
        record["schema"] == "nexa-synthetic-bridge-reserves-v1"
        and record["protocol"] == base.PROTOCOL
        and record["synthetic_only"] is True
        and record["production_authorized_by_report"] is False
        and record["inference_executed"] is False
        and record["source"]["diagnostic"] == origin["diagnostic"]
        and record["banks"].keys() == set(base.SUITES),
        "ba10_origin",
    )
    return record["banks"]


def _focus(cases, suite):
    groups = base.score.groups(suite, cases)
    n, profiles = DESIGNS[suite]
    pairs = {}
    for role, label in ROLES.items():
        keys = groups[label]
        grid = {(cases[k]["voice_index"], cases[k]["profile"]): k for k in keys}
        require(
            grid.keys() == {(v, p) for v in range(n) for p in profiles}
            and len(grid) == len(keys)
            and all(
                (score.word.words(cases[k]["text"]) == score.LITERAL)
                == (role == "requests")
                for k in keys
            ),
            "ba10_grid",
        )
        if suite == "lq1":
            for v in range(n):
                a, b = (cases[grid[v, p]] for p in ("near", "pause"))
                require(
                    a["seed"] == b["seed"]
                    and a["onset"] == b["onset"]
                    and a["first_end"] == b["first_end"] == a["second_start"]
                    and b["second_start"] - a["second_start"]
                    == b["end"] - a["end"]
                    == 9600,
                    "ba10_pause",
                )
        pairs[role] = grid
    return pairs


def verified(root, suite, prior):
    """Authenticate one bank's 24 columns and reconcile its two literal groups."""
    sv = base.sv
    fixture = sv.tr._ks2() if suite == "ks2" else sv.modal.FIXTURE
    spec = replace(fixture, inputs=partial(base.historical_inputs, suite=suite))
    cases, streams, columns = sv.tr._frozen(root, spec)
    events, reads = base.bind(cases, streams, columns)
    grid = _focus(cases, suite)
    houses = sv._homes(root, sv.BASE[suite], spec.seal)
    require(
        prior["evidence"]["columns"] == sv._hashes(columns)
        and prior["evidence"]["reader_sha256"] == spec.seal
        and prior["evidence"]["house"] == list(sv.BASE[suite]),
        "ba10_binding",
    )
    seen, target = set(), None
    for initial, mode, arms, receipts in base.matrix(
        suite, cases, events, columns, reads, houses
    ):
        require((initial, mode) not in seen, "ba10_repeat")
        seen.add((initial, mode))
        for role, label in ROLES.items():
            cell = prior["states"][initial][mode][label]
            for arm in ARMS:
                measured = base.score._total(set(grid[role].values()), arms[arm])
                require(encode(measured) == encode(cell[arm]), "ba10_totals")
        if (initial, mode) == (INITIAL, MODE):
            target = arms, receipts
    require(
        target and seen == {(s, m) for s in sv.score.INITIALS for m in sv.proof.MODES},
        "ba10_matrix",
    )
    return grid, cases, events, reads, *target


def _section(rows):
    return {a: score.histogram(rows[a].values()) for a in ARMS} | {
        "h90_vs_cur": score.paired(rows["cur"], rows["h90"])
    }


def group(suite, grid, cases, events, reads, arms, receipts):
    n, profiles = DESIGNS[suite]
    results = {
        arm: {
            pos: score.observe(
                cases[k], events[arm][k], reads[arm], receipts[arm], arms[arm][k]
            )
            for pos, k in grid.items()
        }
        for arm in ARMS
    }
    witness = Counter()
    for k in grid.values():
        cur = score.wake.Acoustic.from_event(events["cur"][k])
        h90 = score.wake.Acoustic.from_event(events["h90"][k])
        # choose() checks every frame, regardless of the presence of a clip.
        score.wake.choose(cur, h90)
        ticks = sum(b > a for (_, a), (_, b) in zip(cur.trace, h90.trace, strict=True))
        witness["frames_increased"] += ticks
        witness["waves_increased"] += int(ticks > 0)
    out = _section(results) | dict(h90_capture=witness)
    for arm in ARMS:
        out[arm]["capture_totals"] = {
            field: sum(events[arm][k][field] for k in grid.values())
            for field in score.wake.COUNTERS
        }
    for dim, labels in enumerate((range(n), profiles)):
        groups = {}
        for value in labels:
            cells = {
                arm: {k: r for k, r in data.items() if k[dim] == value}
                for arm, data in results.items()
            }
            groups[str(value)] = _section(cells)
        require(
            all(
                sum(s[arm]["n"] for s in groups.values()) == out[arm]["n"] == len(grid)
                for arm in ARMS
            ),
            "ba10_strata",
        )
        out[("by_voice", "by_profile")[dim]] = groups
    if suite == "lq1":
        out["pause_vs_near"] = {
            arm: score.paired(
                *({v: data[v, p] for v in range(n)} for p in ("near", "pause"))
            )
            for arm, data in results.items()
        }
    return out, results


def payload(root, origin):
    original = reference(root, origin)
    banks = {}
    joined = {role: {arm: {} for arm in ARMS} for role in ROLES}
    for suite in base.SUITES:
        grids, *data = verified(root, suite, original[suite])
        banks[suite] = {}
        for role, grid in grids.items():
            banks[suite][role], rows = group(suite, grid, *data)
            for arm, cells in rows.items():
                joined[role][arm].update({(suite, k): v for k, v in cells.items()})
    require(
        all(
            len(rows) == 21
            for group_rows in joined.values()
            for rows in group_rows.values()
        ),
        "ba10_count",
    )
    return encode(
        dict(
            schema="nexa-synthetic-literal-stages-v1",
            synthetic_only=True,
            production_authorized_by_report=False,
            inference_executed=False,
            independent_validation=False,
            initial=INITIAL,
            profile=MODE,
            source=origin,
            protocol=PROTOCOL,
            reference_sha256=PIN,
            combined={role: _section(cells) for role, cells in joined.items()},
            banks=banks,
        )
    )


def run(root, out, verify=None):
    require(
        root.is_dir()
        and root == exp.outside(root)
        and out.parent == root
        and out == exp.outside(out)
        and not out.is_symlink()
        and re.fullmatch(r"ba10l-[a-z0-9]{1,24}\.json", out.name),
        "ba10_target",
    )
    if verify is None:
        require(not out.exists(), "ba10_exists")
    else:
        require(
            base.sv.tr.PIN.fullmatch(verify)
            and sha(read(out, base.sv.tr.MAX)) == verify,
            "ba10_pin",
        )
    origin = source()
    raw = payload(root, origin)
    require(len(raw) <= base.sv.tr.MAX and source() == origin, "ba10_drift")
    if verify is None:
        publish(out, raw)
    require(
        read(out, base.sv.tr.MAX) == raw and (verify is None or sha(raw) == verify),
        "ba10_output",
    )
    return sha(raw)


def main(argv=None):
    p = exp.Parser(description=__doc__, allow_abbrev=False)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--verify")
    args = p.parse_args(argv)
    try:
        print(run(args.root, args.out, args.verify))
        return 0
    except exp.Invalid as error:
        code = error.args[0] if len(error.args) == 1 else None
        if type(code) is str and code in ERRORS:
            print(code)
            return 2
    except Exception:
        pass
    print("ba10_failed")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
