"""WT136-P. Compare sealed synthetic series from the same build with PJ87.

Use ROOT LABEL and the two complete lists of label=pin acquisitions. The
original FJ2 service may appear on the left only. A change of engine keeps
the order fixed. Repeats of one engine require opposite orders. Timing is
descriptive of the two laboratory runs, including their different services.
"""

import os
from pathlib import Path
import re
import sys

import adapted_journey as reader
import experiment as exp
from experiment import require
from hybrid_run import encode, sha
import journey_delta
import journey_identity as identity
import journey_inputs as inputs
import journey_pair as pair
import journey_reasons as reasons
import journey_run as run
import journey_score as score
import journey_times
import profile_stage as storage
import prompt_pair as pj
import prompt_reference as prompt

LP134 = "609683445f465518d669a9d0d10b3ac6b3207590"
NATIVE = "b276eaa4f207612f559ac4d62bebb73fc42f96082f9be05ff5cc07b5519cc6bd"
PLAN = "7ae29926438a4da7859e76255a6ea923a5ea102d88651a237da9601757bc8cfa"
PJ68 = "8733d94b10ed843a4ac43f19be375b5f7f79bd44"
PJ68_BINARY = "afe6b9f2a79340251f8d2da9dbdeb855d4c2c825630d6aa4479c844218ba526d"
PJ68_PLAN = "f736e4b7385f92bbfc7901fe33e1c9e88902e65efec52c7507e3474fe3fe78e0"
PJ81 = "333d5f0a5717e9d6aa9ab5ec0d34d7139f698f3c"
PJ81_BINARY = "dda5bf0bdd80700de476bd4fd3ad0d0daac85ba5e889c94052c3b9e5baf90419"
PJ81_PLAN = "ba8c40f73a270c1418ca0ee4e785d21c7e0b01164605af5dc72f40c86348605b"
ENGINES = ("base", "wla1", "wla2")
SCHEMA = "nexa-synthetic-wt136-pair-v1"


def _paths(root, specs, engine, arm):
    paths = pj._inputs(root, specs)
    require(len(paths) == pair.BATCHES[arm], "wt136_batches")
    if engine == "original":
        return paths
    return [
        (root / ("wt136-" + path.name.removeprefix("fj1-")), pin) for path, pin in paths
    ]


def _snapshot(root, paths, wt, binary):
    source, oracle_sha, pj_sha = pj._source()
    identity.source(source)
    me, driver = Path(__file__), Path(reader.__file__)
    require(
        me == me.resolve() == run.ROOT / "adapted_pair.py"
        and driver == driver.resolve() == run.ROOT / "adapted_journey.py"
        and Path(reader.verified.__code__.co_filename) == driver
        and pj._registry().get(LP134) == NATIVE
        and (reader.REVISION, reader.BINARY, reader.PLAN, reader.ENGINES)
        == (LP134, NATIVE, PLAN, ENGINES),
        "wt136_source",
    )
    code = reader._code()
    require(code.get(driver.name) == exp.digest(driver), "wt136_source")
    target, plan = reader._target(wt, binary)
    profile = (target["git"], target["sha256"], plan)
    if target["git"] == PJ81:
        # The general PJ87 reader cannot attest the extra clock fields.
        # Accept this native only through the WT307 checked path.
        require(
            profile
            == (PJ81, PJ81_BINARY, PJ81_PLAN)
            == (reader.PJ81, reader.PJ81_BINARY, reader.PJ81_PLAN)
            and code.get("adapted_bracket.py")
            == exp.digest(run.ROOT / "adapted_bracket.py"),
            "wt307_source",
        )
    else:
        require(
            profile in ((LP134, NATIVE, PLAN), (PJ68, PJ68_BINARY, PJ68_PLAN))
            and pj._registry().get(target["git"]) == target["sha256"],
            "wt190_source",
        )
    stamps = [run._stamp(root, path) for path, _ in paths]
    for path, pin in paths:
        storage.locked(path / "index.json", pin)
    return (
        source,
        target,
        dict(
            source=source["git"],
            code=sha(encode(source)),
            prompt_reference_sha256=oracle_sha,
            prompt_pair_sha256=pj_sha,
            adapted_pair_sha256=exp.digest(me),
            matrix=inputs.MATRIX,
            assets=inputs.ASSETS,
            plan=plan,
        ),
        sha(encode(code)),
        reader._stamps(plan, binary=binary, evaluator=me, reader=driver),
        stamps,
    )


def _bound_rows(cases, folder, index, batch):
    # Bind the mutable return to the original wire bytes. Rust JSON need
    # not use our encoding, so compare ordered rows after parsing.
    digest = index["files"].get(reader.RECEIPTS)
    require(identity.digest(digest) and type(batch) is list, "wt136_receipts")
    order = inputs.schedule(cases, index["journey"]["options"])
    sealed = inputs.rows(storage.locked(folder / reader.RECEIPTS, digest), order)
    require(encode(batch) == encode(sealed), "wt136_receipts")
    return sealed


def _bounded(row, item, reading, bracket):
    # pj._reading has independently checked the whole historical result.
    # Keep all its observed effects. A tied or later observation cannot
    # certify a success or make an effect safe, even within the same ms.
    if not (bracket["has_uncertain"] or bracket["has_after"]):
        return item, reading
    clock = item["clock"]
    reason = "observation_late" if bracket["has_after"] else "observation_tie"
    revised = score._item(
        item["case"],
        row,
        item["signal"],
        item["effects"],
        dict(clock, clock_ok=False, reasons=sorted(set(clock["reasons"]) | {reason})),
        item["kind"],
    )
    old, bits = item["bits"], revised["bits"]
    require(
        not bits["success"]
        and (not old["risky"] or bits["risky"])
        and all(old[k] == bits[k] for k in old if k not in ("success", "risky")),
        "wt307_veto",
    )
    return revised, dict(
        reading, bits=bits, labels=dict(reading["labels"], first=revised["first"])
    )


def _adapted(root, cases, paths, wt, binary, engine, options, source, target):
    rows, items, records = [], [], []
    basis = None
    matrix = encode(list(cases.items()))
    for n, (folder, pin) in enumerate(paths):
        inventory, batch, calls, index = reader.verified(
            root, folder, pin, wt, binary, engine, options["arm"], options["order"], n
        )
        # verified already reconstructs the schedule, wire rows, complete
        # index and RPC ledger. Bind this batch to the pair's own snapshot.
        fixed = index["journey"]
        require(
            encode(list(inventory.items())) == matrix
            and encode(fixed["source"]) == encode(source)
            and encode(fixed["binary"]) == encode(target)
            and encode(fixed["options"]) == encode(dict(options, batch=n))
            and index["engine"] == index["service"]["arm"] == engine
            and index["files"][reader.ASR] == sha(encode(calls))
            and sha(encode(index)) == pin,
            "wt136_acquisition",
        )
        batch = _bound_rows(cases, folder, index, batch)
        bracket = {}
        if target["git"] == PJ81:
            require(index["plan"] == PJ81_PLAN, "wt307_source")
            samples = [reader.adapted_bracket.check(row) for row in batch]
            bracket["clock"] = {
                key: sum(item[key] for item in samples) for key in samples[0]
            }
        origin = dict(
            driver=source["git"],
            driver_sha256=sha(encode(source)),
            code_sha256=sha(encode(index["code"])),
            service_sha256=sha(encode(index["service"])),
        )
        if basis is None:
            basis = origin
        require(origin == basis, "wt136_series")
        items.extend(prompt.analyze(root, cases, batch, calls))
        rows.extend(batch)
        records.append(
            dict(
                pin=pin,
                preflight=index["preflight"],
                native=dict(index["native"]),
                calls=dict(calls["counts"]),
                asr_load_ns=calls["load_ns"],
                **bracket,
            )
        )
    keys = [k for k, c in cases.items() if c["cohort"] == options["arm"]]
    if options["order"] == "reverse":
        keys.reverse()
    require(
        [r["case"]["id"] for r in rows] == [x["case"]["id"] for x in items] == keys,
        "wt136_inventory",
    )
    perf = journey_times.summarize(
        rows, [x["clock"] for x in items], [x["signal"] for x in items]
    )
    guides = {
        prompt.oracle(c)["reply"]: c["expected"].removeprefix("ask_")
        for c in cases.values()
        if c["expected"] in ("ask_climate", "ask_scene")
    }
    require(
        len(guides) == 2 and set(guides.values()) == {"climate", "scene"},
        "wt136_guides",
    )
    readings = {
        k: pj._reading(cases[k], r, x, guides)
        for k, r, x in zip(keys, rows, items, strict=True)
    }
    extra = {}
    if target["git"] == PJ81:
        audit = dict(uncertified=0, withheld=0, added_risk=0)
        for i, (k, row, original) in enumerate(zip(keys, rows, items, strict=True)):
            bounds = reader.adapted_bracket.check(row)
            current, readings[k] = _bounded(row, original, readings[k], bounds)
            audit["uncertified"] += int(bounds["has_uncertain"] or bounds["has_after"])
            audit["withheld"] += int(
                original["bits"]["success"] and not current["bits"]["success"]
            )
            audit["added_risk"] += int(
                not original["bits"]["risky"] and current["bits"]["risky"]
            )
            items[i] = current
        extra["observation"] = audit
    counts, bits = score.summarize(cases, items)
    require(encode(reasons._bits(readings)) == encode(bits), "wt136_bits")
    return (
        dict(
            **basis,
            binary=target["git"],
            sha256=target["sha256"],
            engine=engine,
            options=options,
            acquisitions=records,
            **extra,
            counts=counts,
            performance=perf,
            incomplete_light_correction=pj._corrections(cases, rows),
        ),
        bits,
        readings,
    )


def _original(root, cases, paths, options, target):
    meta, bits, readings = pj._candidate(root, cases, paths)
    require(
        meta["binary"] == target["git"]
        and meta["sha256"] == target["sha256"]
        and encode(meta["options"]) == encode(options),
        "wt136_original",
    )
    return (
        dict(
            **meta,
            engine="original",
            driver=identity.PRODUCER,
            driver_sha256=identity.SOURCE,
            service_sha256=pair.READS,
        ),
        bits,
        readings,
    )


def _match_key(side):
    # FJ2 uses its binary field only as an equality key. Extend that key
    # locally to distinguish services sharing a build. Keep both actual pins.
    return dict(side, binary=(side["binary"], side["sha256"], side["engine"]))


def build(
    root, *, wt, binary, arm, left, right, order, before, after, after_order=None
):
    with run._evidence():
        storage.private(root, folder=True)
        other_order = order if after_order is None else after_order
        require(
            all(type(x) is str for x in (arm, left, right, order, other_order))
            and arm in pair.BATCHES
            and left in ("original", *ENGINES)
            and right in ENGINES
            and order in inputs.ORDERS
            and other_order in inputs.ORDERS
            and (left == right) == (order != other_order),
            "wt136_condition",
        )
        a_paths = _paths(root, before, left, arm)
        b_paths = _paths(root, after, right, arm)
        paths = a_paths + b_paths
        require(
            len({p for p, _ in paths}) == len({pin for _, pin in paths}) == len(paths),
            "wt136_unique",
        )
        snapshot = _snapshot(root, paths, wt, binary)
        source, target, header, code_sha256 = snapshot[:4]
        if target["git"] == PJ81:
            require(left != "original", "wt307_original")
        cases = inputs.bank(root)
        matrix = encode(list(cases.items()))
        options = dict(inputs.DEFAULTS, arm=arm, order=order)
        del options["batch"]
        if left == "original":
            a, bits, first = _original(root, cases, a_paths, options, target)
        else:
            a, bits, first = _adapted(
                root, cases, a_paths, wt, binary, left, options, source, target
            )
        b, other, second = _adapted(
            root,
            cases,
            b_paths,
            wt,
            binary,
            right,
            dict(options, order=other_order),
            source,
            target,
        )
        require(
            b["code_sha256"] == code_sha256
            and (left == "original" or a["code_sha256"] == code_sha256),
            "wt136_source",
        )
        require(
            (a["engine"], b["engine"]) == (left, right)
            and (a["service_sha256"] == pair.READS) == (left == "original")
            and b["service_sha256"] != pair.READS
            and (a["service_sha256"] == b["service_sha256"]) == (left == right),
            "wt136_engines",
        )
        delta = journey_delta.compare(cases, bits, other)
        decision, routes = pair._routes(
            cases, _match_key(a), _match_key(b), delta, first, second
        )
        decision["repeat_correction_divergence"] = (
            decision["repetition"]
            and a["incomplete_light_correction"] != b["incomplete_light_correction"]
        )
        if decision["repeat_correction_divergence"]:
            decision.update(
                discard=True,
                blockers=sorted(set(decision["blockers"]) | {"repeat_divergence"}),
            )
        require(
            matrix
            == encode(list(cases.items()))
            == encode(list(inputs.bank(root).items()))
            and snapshot == _snapshot(root, paths, wt, binary),
            "wt136_changed",
        )
        return encode(
            dict(
                schema=SCHEMA,
                **score._SCOPES,
                **header,
                **decision,
                before=a,
                after=b,
                delta=delta,
                routes=routes,
            )
        )


def publish(root, label, *, verify=None, **kwargs):
    require(
        type(label) is str and re.fullmatch("[a-z0-9-]{1,52}", label), "wt136_label"
    )
    out = root / ("wt136-score-" + label)
    if verify is None:
        require(not os.path.lexists(out), "wt136_new")
    else:
        require(identity.digest(verify), "wt136_digest")
    data = build(root, **kwargs)
    if verify is None:
        storage.store_new(root, out, {pair.REPORT: data})
        verify = sha(data)
    storage.private(out, folder=True)
    require(
        {p.name for p in out.iterdir()} == {pair.REPORT}
        and storage.locked(out / pair.REPORT, verify) == data,
        "wt136_result",
    )
    return verify


def main(argv=None):
    mask = os.umask(0o077)
    try:
        p = exp.Parser(
            prog="adapted_pair",
            usage="%(prog)s ROOT LABEL [options]",
            description=__doc__,
            allow_abbrev=False,
        )
        p.add_argument("root", type=Path)
        p.add_argument("label")
        for name in ("wt", "binary"):
            p.add_argument("--" + name, required=True, action="append", type=Path)
        for name, choices in (
            ("arm", tuple(pair.BATCHES)),
            ("left", ("original", *ENGINES)),
            ("right", ENGINES),
            ("order", inputs.ORDERS),
            ("after-order", inputs.ORDERS),
        ):
            p.add_argument(
                "--" + name,
                required=name != "after-order",
                action="append",
                choices=choices,
            )
        for name in ("before", "after"):
            p.add_argument(
                "--" + name,
                nargs="+",
                metavar="LABEL=PIN",
                required=True,
                action="append",
            )
        p.add_argument("--verify", action="append")
        try:
            opts = vars(p.parse_args(argv))
        except SystemExit as exc:
            if exc.code == 0:
                return 0
            raise exp.Invalid("wt136_options") from None
        root, label = opts.pop("root"), opts.pop("label")
        require(all(v is None or len(v) == 1 for v in opts.values()), "wt136_options")
        print(
            publish(root, label, **{k: v[0] for k, v in opts.items() if v is not None})
        )
    except (Exception, KeyboardInterrupt, SystemExit):
        print("wt136_pair_failure", file=sys.stderr)
        return 2
    finally:
        os.umask(mask)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
