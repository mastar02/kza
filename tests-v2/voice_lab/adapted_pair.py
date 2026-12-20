"""WT136-P. Compare sealed synthetic LP134 series with the PJ87 scorer.

Use ROOT LABEL and the two complete lists of label=pin acquisitions. The
original FJ2 service may appear on the left only. A change of engine keeps
the order fixed. Repeats of one engine require opposite orders. Timing is
descriptive of the two laboratory runs, including their different services.
"""

import os
from pathlib import Path
import re
import sys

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
    me = Path(__file__)
    require(
        me == me.resolve() == run.ROOT / "adapted_pair.py"
        and pj._registry().get(LP134) == NATIVE,
        "wt136_source",
    )
    target = inputs.target(wt, binary, LP134, NATIVE)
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
            plan=PLAN,
        ),
        exp.stamps(dict(binary=binary, evaluator=me)),
        stamps,
    )


def _adapted(root, cases, paths, wt, binary, engine, options, source, target):
    from adapted_journey import verified

    rows, items, records = [], [], []
    basis = None
    matrix = encode(list(cases.items()))
    for n, (folder, pin) in enumerate(paths):
        inventory, batch, calls, index = verified(
            root, folder, pin, wt, binary, engine, options["arm"], options["order"], n
        )
        opts = dict(options, batch=n)
        expected = inputs.schedule(cases, opts)
        fixed = inputs.identity(source, target, opts, expected)
        require(
            encode(list(inventory.items())) == matrix
            and encode(index["journey"]) == encode(fixed)
            and index["schema"] == "nexa-synthetic-wt136-acquisition-v1"
            and index["plan"] == PLAN
            and index["engine"] == engine
            and encode(index["service"]) == encode(calls["identity"])
            and index["files"]["asr.json"] == sha(encode(calls))
            and type(index["code"]) is dict
            and index["code"]
            and all(identity.digest(v) for v in index["code"].values())
            and identity.digest(index["preflight"])
            and sha(encode(index)) == pin,
            "wt136_acquisition",
        )
        # The Rust JSONL has its own representation. Bind the parsed rows
        # to the sealed file without assuming Python would serialize it identically.
        stamp = index["files"]["receipts.jsonl"]
        require(identity.digest(stamp), "wt136_acquisition")
        native = storage.locked(folder / "receipts.jsonl", stamp)
        require(
            encode(inputs.rows(native, expected)) == encode(batch), "wt136_acquisition"
        )
        identity.native(index["native"], run.CLOCK)
        run.check_calls(calls)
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
            )
        )
    keys = [k for k, c in cases.items() if c["cohort"] == options["arm"]]
    if options["order"] == "reverse":
        keys.reverse()
    require(
        [r["case"]["id"] for r in rows] == [x["case"]["id"] for x in items] == keys,
        "wt136_inventory",
    )
    counts, bits = score.summarize(cases, items)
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
    require(encode(reasons._bits(readings)) == encode(bits), "wt136_bits")
    return (
        dict(
            **basis,
            binary=target["git"],
            sha256=target["sha256"],
            engine=engine,
            options=options,
            acquisitions=records,
            counts=counts,
            performance=perf,
            incomplete_light_correction=pj._corrections(cases, rows),
        ),
        bits,
        readings,
    )


def _original(root, cases, paths, options):
    meta, bits, readings = pj._candidate(root, cases, paths)
    require(
        meta["binary"] == LP134
        and meta["sha256"] == NATIVE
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
    # locally to distinguish services sharing LP134. Keep actual pins in both reports.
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
        source, target, header = snapshot[:3]
        cases = inputs.bank(root)
        matrix = encode(list(cases.items()))
        options = dict(inputs.DEFAULTS, arm=arm, order=order)
        del options["batch"]
        if left == "original":
            a, bits, first = _original(root, cases, a_paths, options)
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
        if left != "original":
            require(
                a["code_sha256"] == b["code_sha256"]
                and (left != right or a["service_sha256"] == b["service_sha256"]),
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
        p = exp.Parser(description=__doc__, allow_abbrev=False)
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
            p.add_argument("--" + name, nargs="+", required=True, action="append")
        p.add_argument("--verify", action="append")
        args = list(sys.argv[1:] if argv is None else argv)
        # An unbounded final pin list would otherwise consume trailing ROOT LABEL.
        if len(args) >= 2 and args[0].startswith("--") and Path(args[-2]).is_absolute():
            args = args[-2:] + args[:-2]
        opts = vars(p.parse_args(args))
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
