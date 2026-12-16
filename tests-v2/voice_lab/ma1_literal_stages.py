"""BA12. Locate the first observed loss on MA1 pair zero in one sealed v4 house."""

import re
import stat
from collections import Counter
from pathlib import Path

import aux_states as sv
import bridge_reserves as bridge
import experiment as exp
import literal_stages as ba10
import literal_stages_score as stages
import ma1_report as ma1
import ma1_score as ma
import transition_report as tr
from boundary_audit import read
from experiment import require
from fresh_bank import publish
from hybrid_run import encode, sha

PLAN = "f99982ea677b669023d0c6892059092eb5c57392549fa1c51563de702da1b5fc"
DEPENDENCIES = "b5f8b2cedf81d2073358c4b1d99d7c26c2c979f32301d2210d4ea860df81f6b0"
HOUSE = "rc47ma1tr4"
BRAIN = "b2981ee91717c6afd752ca6050ae1a81e4e15675"
PIN = "108b1a8a85b6b9f25623599e75279c183325a702fcf99718bfce2d0468c176c7"
RIVAL = ("nexa", "paga", "la", "luz")
PLURAL = ("nexa", "apagad", "la", "luz")
ERRORS = frozenset(
    "ba12_" + x
    for x in "binding dependencies drift exists grid house matrix output pin plan private target".split()
)


def source():
    origin = ma1.source()
    helpers = {
        name + ".py": exp.digest(exp.LAB / (name + ".py"))
        for name in (
            "bridge_reserves bridge_reserves_score literal_stages literal_stages_score "
            "aux_states aux_states_pairs name_cover word_context_score light_losses_score "
            "third_vote_report rate_views rebind_reads fresh_bank hybrid_run bridge_proof "
            "phase_repeat_inputs boundary_trace_run guard_pressure flow_pairs_inputs "
            "rearm_proof_inputs ablate_transcript fresh_wake"
        ).split()
    }
    fixed = [origin[k] for k in ("ma1", "transitions", "speaker", "bridge")]
    require(sha(encode([*fixed, helpers])) == DEPENDENCIES, "ba12_dependencies")
    require(exp.digest(exp.LAB / "MA1_LITERAL_STAGES.md") == PLAN, "ba12_plan")
    return dict(
        origin, helpers=helpers, ba12=exp.digest(exp.LAB / "ma1_literal_stages.py")
    )


def _house(root, fixture):
    """Authenticate only v4. TR1's two-version loader would reopen a second house."""
    path = root / HOUSE
    require(
        path.resolve() == path
        and path.is_dir()
        and {p.name for p in path.iterdir()} == sv.INVENTORY,
        "ba12_house",
    )
    return sv.proof.receipt_files(path, sv.CONDITIONS, PIN, BRAIN, fixture.seal)


def _focus(cases, keys):
    groups = {"requests": {}, "controls": {}}
    expected = {(v, p) for v in range(4) for p in ma.PROFILES}
    for key in keys:
        c = cases[key]
        request = c["request"]
        group = groups["requests" if request else "controls"]
        cell = c["voice_index"], c["profile"]
        require(
            c["id"] == key
            and c["pair"] == 0
            and cell not in group
            and c["expected"] == ("off" if request else "none")
            and stages.word.words(c["text"]) == (stages.LITERAL if request else RIVAL),
            "ba12_grid",
        )
        group[cell] = key
    require(all(g.keys() == expected for g in groups.values()), "ba12_grid")
    return groups


def _matrix(cases, groups, events, columns, reads, bodies):
    """Validate every condition before returning the two registered columns."""
    require(
        bodies.keys() == sv.INVENTORY - {"commit", "input", "output.pins"},
        "ba12_matrix",
    )
    requests = {k for k, c in cases.items() if c["request"]}
    _, _, needed = sv.diff._targets(cases, groups, requests)
    seals, chosen, checked = {}, {}, set()
    for initial in sv.score.INITIALS:
        for mode, suggestion in sv.proof.MODES.items():
            for arm in tr.ARMS:
                name = f"{initial}-{arm}-{mode}.jsonl"
                receipts = sv.ep._slots(bodies[name], reads[arm])
                sv.proof.bind_receipts(columns[arm], receipts.values(), suggestion)
                packed = ma.summarize(
                    cases,
                    events[arm],
                    reads[arm],
                    receipts,
                    initial=initial,
                    profile=(4, suggestion),
                )
                report = ma._expand(packed, cases, groups, seals, arm)
                sv.diff._index(report, cases, needed[initial], initial, mode, "ma1")
                checked.add(name)
                if (initial, mode) == (ba10.INITIAL, ba10.MODE):
                    chosen[arm] = receipts, report["cases"]
    require(
        checked == bodies.keys()
        and len(checked) == 24
        and chosen.keys() == set(tr.ARMS),
        "ba12_matrix",
    )
    return chosen


def _surface(text):
    words = stages.word.words(text)
    if not words:
        return "empty"
    return {stages.LITERAL: "literal", RIVAL: "rival", PLURAL: "plural"}.get(
        words, "other"
    )


def _observe(case, event, reads, column):
    """Keep contact across every delivery and lexical evidence only at ordinal zero."""
    receipts, indexed = column
    key = case["id"]
    scored = bridge.score.observe(case, event, receipts, indexed[key])
    obs = stages.observe(case, event, reads, receipts, scored)
    if not event["clips"]:
        return obs
    read, receipt = reads[key, 0], receipts[key, 0]
    n = receipt["reads_used"]
    require(
        type(n) is int
        and 0 <= n <= len(read["reads"]) == 2
        and read["shadow"] == event["clips"][0]["shadow"],
        "ba12_binding",
    )
    detail = obs.details.copy()
    # Preserve the legacy verb categories. In particular an exact plural
    # can lack a recognized switch in BA10-L's narrower lexicon.
    for i, name in enumerate(("primary", "reread")):
        field = name + ("_used_form" if i < n else "_unused_form")
        detail[field] = _surface(read["reads"][i]["text"])
    shadow = read["shadow"]
    detail["shadow_form"] = _surface(shadow) if shadow.strip() else "absent"
    detail["shadow_delivery"] = detail["kind"] + (
        "_with_text" if shadow.strip() else "_without_text"
    )
    if receipt["reason"] == "local_light_courtesy":
        detail["reason"] = "local_light_courtesy"
    return obs._replace(details=detail)


def _section(results):
    """Cross the exact surface of the consumed read with stage and filter."""
    out = ba10._section(results)
    forms = {}
    for arm, items in results.items():
        table = out[arm]["by_first_form"] = {}
        forms[arm] = {}
        for key, row in items.items():
            if not row.details:
                forms[arm][key] = "unpublished"
                continue
            form = forms[arm][key] = row.details.get("primary_used_form", "unused")
            cell = table.setdefault(
                form, dict(stages=Counter(), gate=Counter(), reason=Counter())
            )
            cell["stages"][row.stage] += 1
            for field in ("gate", "reason"):
                cell[field][row.details[field]] += 1
        require(
            all(
                sum(sum(cell[field].values()) for cell in table.values())
                == out[arm]["waves"]["published"]
                for field in ("stages", "gate", "reason")
            ),
            "ba12_binding",
        )
    transitions = out["h90_vs_cur"]["first_form"] = {}
    for k, prior in forms["cur"].items():
        transitions.setdefault(prior, Counter())[forms["h90"][k]] += 1
    return out


def _group(grid, cases, events, reads, chosen):
    # Preserve IDs through the paired comparison. Only counts leave this section.
    results = {
        arm: {
            k: _observe(cases[k], events[arm][k], reads[arm], chosen[arm])
            for k in grid.values()
        }
        for arm in tr.ARMS
    }
    out = _section(results)
    for arm in tr.ARMS:
        out[arm]["capture_totals"] = {
            f: sum(events[arm][k][f] for k in grid.values())
            for f in stages.wake.COUNTERS
        }
    increases = Counter()
    for k in grid.values():
        cur = stages.wake.Acoustic.from_event(events["cur"][k])
        h90 = stages.wake.Acoustic.from_event(events["h90"][k])
        stages.wake.choose(cur, h90)  # Check compatibility, never select a view.
        ticks = sum(y > x for (_, x), (_, y) in zip(cur.trace, h90.trace, strict=True))
        increases.update(frames_increased=ticks, waves_increased=int(ticks > 0))
    out["h90_capture"] = increases
    for dim, name, labels in (
        (0, "by_voice", range(4)),
        (1, "by_profile", ma.PROFILES),
    ):
        strata = out[name] = {}
        for label in labels:
            keys = [k for cell, k in grid.items() if cell[dim] == label]
            strata[str(label)] = _section(
                {a: {k: results[a][k] for k in keys} for a in tr.ARMS}
            )
        require(
            all(
                sum(s[a]["n"] for s in strata.values()) == out[a]["n"] == 16
                for a in tr.ARMS
            ),
            "ba12_grid",
        )
    out["pause_vs_normal"] = {
        a: stages.paired(
            *({v: data[grid[v, p]] for v in range(4)} for p in ("normal", "pause"))
        )
        for a, data in results.items()
    }
    return out


def payload(root, origin):
    fixture = ma1._fixture()
    cases, streams, columns = tr._frozen(root, fixture)
    events, reads = bridge.bind(cases, streams, columns)
    groups = ma._groups(cases)
    focus = _focus(cases, groups["off_literal"])
    chosen = _matrix(cases, groups, events, columns, reads, _house(root, fixture))
    return encode(
        dict(
            schema="nexa-ma1-literal-stages-v1",
            synthetic_only=True,
            production_authorized_by_report=False,
            inference_executed=False,
            independent_validation=False,
            initial=ba10.INITIAL,
            profile=ba10.MODE,
            protocol=PLAN,
            source=origin,
            evidence=dict(
                manifest=fixture.manifest,
                capture=fixture.capture,
                reader=fixture.reader,
                reader_git=fixture.producer,
                reader_sha256=fixture.seal,
                columns=sv._hashes(columns),
                house=HOUSE,
                brain=BRAIN,
                receipts_sha256=PIN,
                verified_conditions=24,
            ),
            **{
                role: _group(grid, cases, events, reads, chosen)
                for role, grid in focus.items()
            },
        )
    )


def _private_mode(path, expected):
    try:
        mode = path.lstat().st_mode
    except OSError:
        raise exp.Invalid("ba12_private") from None
    require(mode == expected, "ba12_private")


def _private(out):
    _private_mode(out, stat.S_IFREG | 0o600)
    return read(out, tr.MAX)


def run(root, label, verify=None):
    require(
        root.is_dir()
        and root == exp.outside(root)
        and re.fullmatch(r"ba12-[a-z0-9]{1,24}", label),
        "ba12_target",
    )
    _private_mode(root, stat.S_IFDIR | 0o700)
    out = root / (label + ".json")
    require(not out.is_symlink() and out == exp.outside(out), "ba12_target")
    if verify is None:
        require(not out.exists(), "ba12_exists")
    else:
        require(
            type(verify) is str
            and tr.PIN.fullmatch(verify)
            and sha(_private(out)) == verify,
            "ba12_pin",
        )
    origin = source()
    raw = payload(root, origin)
    require(0 < len(raw) <= tr.MAX and source() == origin, "ba12_drift")
    _private_mode(root, stat.S_IFDIR | 0o700)
    if verify is None:
        publish(out, raw)
    require(
        _private(out) == raw and (verify is None or sha(raw) == verify), "ba12_output"
    )
    return sha(raw)


def main(argv=None):
    p = exp.Parser(description=__doc__, allow_abbrev=False)
    p.add_argument("root", type=Path)
    p.add_argument("label")
    p.add_argument("--verify", action="append")
    args = p.parse_args(argv)
    try:
        require(not args.verify or len(args.verify) == 1, "ba12_pin")
        print(run(args.root, args.label, args.verify[0] if args.verify else None))
        return 0
    except exp.Invalid as error:
        code = error.args[0] if len(error.args) == 1 else None
        if type(code) is str and code in ERRORS:
            print(code)
            return 2
    except Exception:
        pass
    print("ba12_failed")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
