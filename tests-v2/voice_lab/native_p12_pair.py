"""WK475. Score complete native traversals, never wiring or selected successes.

Supply independently recorded acquisition pins, in plan order, pages grouped
by traversal. The output neither authorizes deployment nor launches controls.
"""

from __future__ import annotations

import os
from pathlib import Path
import re
import sys

import adapted_pair as pair
import experiment as exp
from experiment import require
from hybrid_run import encode, sha
import journey_identity as origin
import journey_inputs as inputs
import journey_reasons as reasons
import journey_run as run
import journey_score as score
import journey_times
import native_p12 as wk
import native_p12_crops as crops
import native_p12_score as compare
import profile_stage as storage
import prompt_pair as pj
import prompt_reference as prompt
import sherpa_inputs
import sherpa_score

SCHEMA = "nexa-synthetic-wk475-pair-v1"
REQUESTS = ("reference", "variant")
CONTROL = ("control",)
LEGS = (
    ("ordinary", "forward"),
    ("probe", "forward"),
    ("probe", "reverse"),
    ("ordinary", "reverse"),
)
REPORT = "comparison.json"


def _plan(root, specs):
    require(
        type(specs) is dict
        and all(type(k) is str for k in specs)
        and set(specs) in (set(REQUESTS), set(CONTROL)),
        "wk497_populations",
    )
    paths = {}
    for cohort in REQUESTS if "reference" in specs else CONTROL:
        entries = specs[cohort]
        pages = wk.driver.BATCHES[cohort]
        legs = LEGS[:2] if cohort == "control" else LEGS
        require(
            type(entries) is list and len(entries) == pages * len(legs), "wk497_count"
        )
        for i, (policy, order) in enumerate(legs):
            labels = pj._inputs(root, entries[pages * i : pages * (i + 1)])
            for batch, (ref, pin) in enumerate(labels):
                folder = root / ("wk475-" + ref.name.removeprefix("fj1-"))
                wk._location(root, folder)
                paths[cohort, policy, order, batch] = (folder, pin)
    folders, pins = zip(*paths.values(), strict=True)
    require(len(set(folders)) == len(set(pins)) == len(paths), "wk497_unique")
    return paths


def _sources():
    # Check for a conflicting import path in the scorer and driver. These
    # stamps bind files in a trusted process, not arbitrary in-memory edits.
    modules = dict(
        native_p12_pair=sys.modules[__name__],
        native_p12=wk,
        native_p12_crops=crops,
        native_p12_score=compare,
        adapted_pair=pair,
        adapted_journey=wk.driver,
        adapted_bracket=wk.driver.adapted_bracket,
        control_expansion=compare.control_expansion,
        sherpa_inputs=sherpa_inputs,
        sherpa_score=sherpa_score,
        prompt_pair=pj,
        prompt_reference=prompt,
        journey_run=run,
        journey_inputs=inputs,
        journey_identity=origin,
        journey_score=score,
        journey_reasons=reasons,
        journey_times=journey_times,
        profile_stage=storage,
        experiment=exp,
    )
    files = {k: run.ROOT / (k + ".py") for k in modules}
    entries = {
        "native_p12": (wk._location, wk._options, wk._freeze, wk.verified),
        "adapted_bracket": (wk.driver.adapted_bracket.check,),
        "sherpa_score": (crops._grid, crops._validate_case),
        "adapted_pair": (pair._bound_rows, pair._bounded),
        "native_p12_score": (compare.report,),
        "native_p12_crops": (crops.report,),
        "prompt_pair": (pj._source, pj._reading),
        "prompt_reference": (prompt.oracle, prompt.analyze),
    }
    require(
        all(
            p.is_file()
            and p == p.resolve()
            and str(p) == getattr(modules[k], "__file__", None)
            for k, p in files.items()
        )
        and crops.CASE is sherpa_inputs.CASE
        and crops._grid is sherpa_score._grid
        and crops._validate_case is sherpa_score._validate_case
        and all(
            getattr(getattr(fn, "__code__", None), "co_filename", None)
            == str(files[name])
            for name, functions in entries.items()
            for fn in functions
        ),
        "wk497_source",
    )
    return files


def _snapshot(root, paths, wt, binary):
    # One service, one driver and one ordered BA1 inventory across all pages.
    files = _sources()
    first = next(iter(paths))
    cohort, policy, order, batch = first
    options = wk._options(policy, cohort, order, batch)
    cases, _, fixed, stamps = wk._freeze(root, wt, binary, policy, options)
    source, oracle, reader = pj._source()
    require(
        encode(source) == encode(fixed["journey"]["source"])
        and fixed["journey"]["binary"]["test"] == inputs.TEST
        and fixed["clock"] == pair.PJ81_PLAN,
        "wk497_source",
    )
    header = dict(
        git=source["git"],
        source_sha256=sha(encode(source)),
        plan=wk.PLAN,
        clock=pair.PJ81_PLAN,
        probe=wk.HEAD,
        matrix=inputs.MATRIX,
        assets=inputs.ASSETS,
        native=wk.REVISION,
        binary=wk.BINARY,
        driver_sha256=sha(encode(fixed["code"])),
        engine=wk.ENGINE,
        service_sha256=sha(encode(fixed["service"])),
        oracle_sha256=oracle,
        reader_sha256=reader,
        scorer={path.name: exp.digest(path) for path in files.values()},
    )
    evidence = []
    for folder, pin in paths.values():
        evidence.append(run._stamp(root, folder))
        storage.locked(folder / wk.INDEX, pin)
    return cases, fixed, header, (stamps, exp.stamps(files), evidence)


def _batch(root, cases, basis, wt, binary, task, path):
    cohort, policy, order, page = task
    folder, pin = path
    inventory, rows, calls, index = wk.verified(
        root, folder, pin, wt, binary, policy, cohort, order, page
    )
    options = wk._options(policy, cohort, order, page)
    schedule = inputs.schedule(cases, options)
    journey = basis["journey"]
    # The manifest binds FJ1's r1 wire. Only the chosen Rust entry changes.
    target = journey["binary"]
    identity = inputs.identity(journey["source"], target, options, schedule)
    if policy == "probe":
        identity["binary"] = dict(target, test=run.SUBORDINATE_TEST)
    fixed = dict(basis, journey=identity, policy=policy)
    require(
        encode(list(inventory.items())) == encode(list(cases.items()))
        and encode({k: index[k] for k in fixed}) == encode(fixed)
        and index["preflight"] == sha(encode(fixed))
        and index["files"][wk.ASR] == sha(encode(calls))
        and sha(encode(index)) == pin,
        "wk497_acquisition",
    )
    rows = pair._bound_rows(cases, folder, index, rows)
    items = prompt.analyze(root, cases, rows, calls)
    metadata = dict(
        pin=pin,
        preflight=index["preflight"],
        native=index["native"],
        calls=calls["counts"],
        asr_load_ns=calls["load_ns"],
    )
    return rows, items, metadata


def _guides(cases):
    pairs = set()
    for c in cases.values():
        if c["expected"] in ("ask_climate", "ask_scene"):
            reply = prompt.oracle(c)["reply"]
            require(type(reply) is str and reply.strip(), "wk497_guides")
            pairs.add((reply, c["expected"].removeprefix("ask_")))
    require(
        len(pairs) == 2
        and {v for _, v in pairs} == {"climate", "scene"}
        and len({k for k, _ in pairs}) == 2,
        "wk497_guides",
    )
    return dict(pairs)


def _clock_absent(row, item):
    """A missing command has no latency. Keep its original FJ2 failure.

    This does not repair clock_ok or award credit. Suppress only the
    comparison-wide clock veto for an otherwise quiet missing delivery, or
    the lack of a reference receipt after a rejected request. Ties, late
    observations and all other clock or session failures still veto.
    """
    clock, bits = item["clock"], item["bits"]
    if (
        clock["clock_ok"]
        or not clock["session_ok"]
        or any(
            bits[k]
            for k in ("admitted", "attempted", "effect", "success", "risky", "exposure")
        )
        or row["history"]["roots"]
        or row["history"]["receipts"]
        or row["house"]["posts"]
    ):
        return False
    reasons = set(clock["reasons"])
    if bits["command"]:
        return (
            item["case"]["request"]
            and item["case"]["action"]
            and reasons == {"no_receipt"}
            and clock["tail_ok"]
        )
    return (
        "no_command" in reasons
        and reasons <= {"no_command", "no_receipt", "tail_missing"}
        and clock["tail"] in ("not_required", "missing")
        and not row["speech"]
        and not row["chunks"]
        and not any(
            e["event"] in ("turn", "tts", "asr", "tail", "play_end")
            for e in row["events"]
        )
    )


def _traversal(cases, cohort, order, batches):
    rows, items, acquisitions = [], [], []
    for page, analysis, record in batches:
        rows.extend(page)
        items.extend(analysis)
        acquisitions.append(record)
    keys = [k for k, c in cases.items() if c["cohort"] == cohort]
    if order == "reverse":
        keys.reverse()
    require(
        [r["case"]["id"] for r in rows] == [i["case"]["id"] for i in items] == keys,
        "wk497_inventory",
    )
    guides = _guides(cases)
    readings = {}
    audit = dict(
        uncertified=0,
        withheld=0,
        added_risk=0,
        clock_invalid=0,
        no_delivery=0,
        no_reference_receipt=0,
    )
    for i, (key, row, item) in enumerate(zip(keys, rows, items, strict=True)):
        reading = pj._reading(cases[key], row, item, guides)
        bracket = wk.driver.adapted_bracket.check(row)
        checked, readings[key] = pair._bounded(row, item, reading, bracket)
        audit["uncertified"] += int(bracket["has_uncertain"] or bracket["has_after"])
        audit["withheld"] += int(
            item["bits"]["success"] and not checked["bits"]["success"]
        )
        audit["added_risk"] += int(
            not item["bits"]["risky"] and checked["bits"]["risky"]
        )
        if _clock_absent(row, checked):
            key_missing = (
                "no_reference_receipt" if checked["bits"]["command"] else "no_delivery"
            )
            audit[key_missing] += 1
        else:
            audit["clock_invalid"] += int(not checked["clock"]["clock_ok"])
        items[i] = checked
    counts, bits = score.summarize(cases, items)
    require(encode(reasons._bits(readings)) == encode(bits), "wk497_bits")
    summary = dict(
        acquisitions=acquisitions,
        observation=audit,
        counts=counts,
        performance=journey_times.summarize(
            rows, [i["clock"] for i in items], [i["signal"] for i in items]
        ),
        corrections=pj._corrections(cases, rows),
    )
    return rows, readings, summary


def _cohort(root, cases, fixed, wt, binary, paths, cohort):
    raw, views, runs = ({p: {} for p in wk.POLICIES} for _ in range(3))
    for policy, order in LEGS[:2] if cohort == "control" else LEGS:
        batches = (
            _batch(root, cases, fixed, wt, binary, t, paths[t])
            for t in paths
            if t[:3] == (cohort, policy, order)
        )
        raw[policy][order], views[policy][order], runs[policy][order] = _traversal(
            cases, cohort, order, batches
        )
    routes = compare.report(cases, cohort, views)
    positions = crops.report(root, cases, cohort, raw)
    require(routes["n"] == positions["n"] == len(raw["probe"]["forward"]), "wk497_size")
    veto = set()
    for source, report in (("route", routes), ("crop", positions)):
        veto.update(source + "_" + k for k in report["veto"])
    for leg in runs.values():
        if any(r["observation"]["clock_invalid"] for r in leg.values()):
            veto.add("clock_invalid")
        if (
            len(leg) == 2
            and leg["forward"]["corrections"] != leg["reverse"]["corrections"]
        ):
            veto.add("repeat_correction")
    return dict(runs=runs, routes=routes, crops=positions, blockers=sorted(veto))


def _decision(panels):
    veto = {
        cohort + "_" + k for cohort, panel in panels.items() for k in panel["blockers"]
    }
    requested = tuple(panels) == REQUESTS
    if requested:
        groups = {c: panels[c]["routes"]["groups"] for c in REQUESTS}
        for cohort, n in (("reference", 80), ("variant", 142)):
            total = groups[cohort]["all"]["recovered"]
            local = groups[cohort]["f02"]["recovered"]
            require(
                type(total) is type(local) is int and 0 <= local <= total <= n,
                "wk497_recoveries",
            )
        if sum(g["all"]["recovered"] for g in groups.values()) < 5:
            veto.add("fewer_than_five_recoveries")
        if groups["reference"]["f02"]["recovered"] < 1:
            veto.add("no_reference_f02_recovery")
    else:
        require(tuple(panels) == CONTROL, "wk497_populations")
    return dict(
        blockers=sorted(veto),
        discard=bool(veto),
        may_measure_controls=requested and not veto,
    )


def _scopes():
    values = dict(
        synthetic_only=True,
        independent_validation=False,
        physical_actions_measured=False,
        production_authorized_by_report=False,
        permission_check_instants_observed=False,
        follow_up_openings_observed=False,
        audible_latency_measured=False,
    )
    require(
        type(score._SCOPES) is dict
        and score._SCOPES.keys() == values.keys()
        and all(score._SCOPES[k] is v for k, v in values.items()),
        "wk497_scopes",
    )
    return values


def build(root, wt, binary, specs):
    with run._evidence():
        paths = _plan(root, specs)
        cases, fixed, header, stamps = _snapshot(root, paths, wt, binary)
        matrix = encode(list(cases.items()))
        seal = encode([fixed, header])
        cohorts = REQUESTS if "reference" in specs else CONTROL
        panels = {c: _cohort(root, cases, fixed, wt, binary, paths, c) for c in cohorts}
        result = encode(
            dict(
                schema=SCHEMA,
                **_scopes(),
                header=header,
                cohorts=panels,
                **_decision(panels),
            )
        )
        end, final, source, after = _snapshot(root, paths, wt, binary)
        require(
            matrix == encode(list(cases.items())) == encode(list(end.items()))
            and seal == encode([fixed, header]) == encode([final, source])
            and stamps == after
            and paths == _plan(root, specs),
            "wk497_changed",
        )
        return result


def publish(root, label, wt, binary, specs, verify=None):
    require(
        type(label) is str and re.fullmatch("[a-z0-9-]{1,49}", label), "wk497_label"
    )
    out = root / ("wk475-score-" + label)
    if verify is None:
        require(not os.path.lexists(out), "wk497_new")
    else:
        require(origin.digest(verify), "wk497_pin")
    body = build(root, wt, binary, specs)
    if verify is None:
        storage.store_new(root, out, {REPORT: body})
        verify = sha(body)
    storage.private(out, folder=True)
    require(
        {p.name for p in out.iterdir()} == {REPORT}
        and storage.locked(out / REPORT, verify) == body,
        "wk497_result",
    )
    return verify


def main(argv=None):
    mask = os.umask(0o077)
    try:
        parser = exp.Parser(
            prog="native_p12_pair", description=__doc__, allow_abbrev=False
        )
        parser.add_argument("root", type=Path)
        parser.add_argument("label")
        for k in ("wt", "binary"):
            parser.add_argument("--" + k, action="append", type=Path, required=True)
        for k in REQUESTS + CONTROL:
            parser.add_argument(
                "--" + k, nargs="+", action="append", metavar="LABEL=PIN"
            )
        parser.add_argument("--verify", action="append")
        args = vars(parser.parse_args(argv))
        root, label = args.pop("root"), args.pop("label")
        require(all(v is None or len(v) == 1 for v in args.values()), "wk497_cli")
        kwargs = {k: v[0] for k, v in args.items() if v is not None}
        specs = {k: kwargs.pop(k) for k in REQUESTS + CONTROL if k in kwargs}
        print(publish(root, label, specs=specs, **kwargs), flush=True)
    except (Exception, KeyboardInterrupt):
        print("wk497_failure", file=sys.stderr)
        return 1
    finally:
        os.umask(mask)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
