"""FJ1-R. Compare two complete, pinned, synthetic cohorts. Never dispatch."""

from __future__ import annotations

import os
from pathlib import Path
import re
import signal
import sys

import experiment as exp
from experiment import require
from hybrid_run import encode, sha
import journey_delta
import journey_identity
import journey_inputs as inputs
import journey_reasons
import journey_run
import journey_score
import journey_times
import profile_stage as storage

# The seal for each acquisition is still a required, independent CLI argument.
# Each pair uses two members from this closed set of observed native builds.
READS = "93c7150e39ae15ac8d4160168c92c5a3fdf3ffdb79b12a30caed5351a3310a7d"
NATIVES = {
    "66584f34c5453b240c620ccbf1f6132470de20c0": "845129c129cbb525c083790acb7758c850d3a555674e4055bbc0e06122aa03e7",
    "70d560110f12a954b9d48428b49d8d543ae4ba72": "16afd074aa56e26d8eb8f2189c685ebe4c17ec91add6d2da5c6a5454bcc9502f",
    "fd2013b4b53466d7675ab14b5b7574569058a5af": "a91f2cec667e1991bd7022e36b24800e8640dc93f7a8217bfc00218f1cff92ed",
    "b52c9eaf44fbd7c23d558bfbc189a96b334a1fdd": "27f9c99a0834a285ad3dd3ece51c323edc535427c2cfcfaed17f70423005915c",
    "27786c1b7f0cdf04564c34632cdf2bc200bea015": "f7d9f5eacc4e8cedeb5a83b48e2dfe09737346b6c097524f578cc574b9567724",
    "406935d25e5ab77bce4e791555651db1bcb90352": "137c6ca231e76bb6d5526c2fda3f202837100f546ce4f87a943e81d61270cba3",
    "8f404b413399de6fb5124f2330940f31fba43bae": "477067ff34b96f09ac7e5f7bb60e25aae6db306170517f50a939ae7909ea11c6",
    "13bec681ae1e19bf023122b3f7160223fdc76ed1": "f66419704da12b00323ae6d3f41de3beac818ce4f0a1cc67ba4cab0e780b9bd9",
    "59af7a2c12968b4b7d2fdfb8a8fb9c8954d2773c": "28650b9f4107ebaa3e93a1bbb0682127bf92f80e2f2a3cbbddfeed687e2fc759",
    "a067488047b99eb1ba7bd7180ad2c27fb72e2d82": "4ecfa53f069107e0b304078836b4f9c63b28efb3d432ea6543af7b50d08f2005",
    "c2e41544d5430d587d590a08aedc2d4df4e37d18": "f541ab5e4f29aad5d4472ab93fab171707afe21ac947e7ccd77a7bfea711608b",
    "d32e6ea456f6402a0a3a295907f4c492d6e8b526": "3292119c3b14014558b395c7af53079cf8e543f185ef17f805a20f7b6f9599dd",
}
BATCHES = {"reference": 1, "variant": 2, "control": 13}
REPORT = "comparison.json"


def _origin(idx, asr):
    git = idx["binary"]["git"]
    require(
        idx["source"]["git"] == journey_identity.PRODUCER
        and sha(encode(idx["source"])) == journey_identity.SOURCE
        and sha(encode(asr["identity"])) == READS
        and git in NATIVES
        and idx["binary"]["sha256"] == NATIVES[git],
        "fj_pair_source",
    )
    opts = dict(idx["options"])
    batch = opts.pop("batch")
    require(opts["arm"] in BATCHES and type(batch) is int, "fj_pair_arm")
    return dict(binary=git, sha256=NATIVES[git], options=opts), batch


def _series(root, cases, specs):
    require(
        type(specs) is list and 0 < len(specs) <= max(BATCHES.values()),
        "fj_pair_length",
    )
    records = []
    rows = []
    items = []
    base = None
    for n, spec in enumerate(specs):
        require(
            type(spec) is str and re.fullmatch("[a-z0-9-]{1,55}=[0-9a-f]{64}", spec),
            "fj_pair_pin",
        )
        label, pin = spec.split("=")
        _, batch, asr, idx = journey_run.verified(
            root, root / ("fj1-" + label), pin, cases
        )
        meta, number = _origin(idx, asr)
        if base is None:
            base = meta
        require(
            base == meta
            and number == n
            and len(specs) == BATCHES[meta["options"]["arm"]],
            "fj_pair_batches",
        )
        items.extend(journey_score.analyze(root, cases, batch, asr))
        rows.extend(batch)
        records.append(
            dict(
                pin=pin,
                native=idx["native"],
                calls=asr["counts"],
                asr_load_ns=asr["load_ns"],
            )
        )
    opts = base["options"]
    keys = [k for k, c in cases.items() if c["cohort"] == opts["arm"]]
    if opts["order"] == "reverse":
        keys.reverse()
    require([x["case"]["id"] for x in items] == keys, "fj_pair_inventory")
    # Group latency from the raw observations, not per-process percentiles.
    stats, bits = journey_score.summarize(cases, items)
    perf = journey_times.summarize(
        rows, [x["clock"] for x in items], [x["signal"] for x in items]
    )
    readings = journey_reasons.series(cases, rows, items)
    require(
        encode(bits) == encode({k: v["bits"] for k, v in readings.items()}),
        "fj_pair_alignment",
    )
    return (
        dict(**base, acquisitions=records, counts=stats, performance=perf),
        bits,
        readings,
    )


def _match(left, right, delta):
    a, b = dict(left["options"]), dict(right["options"])
    opposite = a.pop("order") != b.pop("order")
    require(a == b, "fj_pair_condition")
    # A repetition is a test of stability. Neither fluctuations in order nor
    # one good delivery can hide a lost reply or a new control exposure.
    repeat = left["binary"] == right["binary"]
    require(repeat or not opposite, "fj_pair_confound")
    seals = [r["pin"] for side in (left, right) for r in side["acquisitions"]]
    require(len(seals) == len(set(seals)), "fj_pair_unique")
    blockers = set(delta["blockers"])
    if repeat and delta["changed"]:
        blockers.add("repeat_divergence")
    return dict(
        repetition=repeat,
        order_changed=opposite,
        discard=bool(blockers),
        blockers=sorted(blockers),
    )


def _routes(cases, a, b, delta, left, right):
    decision = _match(a, b, delta)
    reasons = journey_reasons.compare(
        cases, left, right, repetition=decision["repetition"]
    )
    item = reasons["total"]
    require(
        item["n"] == delta["n"]
        and item["bits_changed"] == delta["changed"]
        and item["changed"] == item["bits_changed"] + item["hidden_changes"],
        "fj_pair_changes",
    )
    if reasons["repeat_divergence"]:
        decision.update(
            discard=True,
            blockers=sorted(set(decision["blockers"]) | {"repeat_divergence"}),
        )
    return decision, reasons


def build(root, before, after):
    storage.private(root, folder=True)
    src = journey_run.source()
    cases = inputs.bank(root)
    a, bits, left = _series(root, cases, before)
    b, other, right = _series(root, cases, after)
    delta = journey_delta.compare(cases, bits, other)
    decision, reasons = _routes(cases, a, b, delta, left, right)
    require(
        cases == inputs.bank(root) and journey_run.source() == src, "fj_pair_changed"
    )
    return encode(
        dict(
            schema="nexa-synthetic-fj2-pair-v2",
            **journey_score._SCOPES,
            **decision,
            source=src["git"],
            code=sha(encode(src)),
            matrix=inputs.MATRIX,
            assets=inputs.ASSETS,
            driver=journey_identity.PRODUCER,
            driver_sha256=journey_identity.SOURCE,
            asr_sha256=READS,
            before=a,
            after=b,
            delta=delta,
            routes=reasons,
        )
    )


def publish(root, label, before, after, verify=None):
    require(
        type(label) is str and re.fullmatch("[a-z0-9-]{1,52}", label), "fj_pair_name"
    )
    out = root / ("fj1-score-" + label)
    if verify is None:
        require(not os.path.lexists(out), "fj_pair_new")
    else:
        require(journey_identity.digest(verify), "fj_pair_digest")
    data = build(root, before, after)
    if verify is None:
        storage.store_new(root, out, {REPORT: data})
        verify = sha(data)
    storage.private(out, folder=True)
    require(
        {p.name for p in out.iterdir()} == {REPORT}
        and storage.locked(out / REPORT, verify) == data,
        "fj_pair_result",
    )
    return verify


def main(argv=None):
    os.umask(0o077)
    try:
        p = exp.Parser(description=__doc__, allow_abbrev=False)
        p.add_argument("root", type=Path)
        p.add_argument("label")
        p.add_argument("--before", nargs="+", required=True)
        p.add_argument("--after", nargs="+", required=True)
        p.add_argument("--verify")
        a = p.parse_args(argv)
        print(publish(a.root, a.label, a.before, a.after, a.verify))
    except (Exception, KeyboardInterrupt, SystemExit):
        print("fj_pair_failure", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, exp.terminate)
    sys.exit(main())
