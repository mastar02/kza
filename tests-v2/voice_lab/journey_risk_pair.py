"""FJ4b. Pair two independently sealed forward series of 982 FJ1-R controls.

Use ROOT LABEL --before LABEL0=SHA ... LABEL12=SHA --after ... [--verify SHA].
The batch labels omit the fj1- prefix. The only output on success is the seal
of ROOT/fj4-risk-LABEL/comparison.json, rebuilt in full on verification.

Each transition is one synthetic wave. Gained means false to true even for
hazards. A service POST, receipt, observed transition, synthesis, correlated
playback and claim are distinct. FJ1's effect bit credits requested plans
only, so use transition for changes on controls. Unverified playback is not
silence. Category changes cannot adjudicate free text, authorship, real audio
or whether an out-of-scope question deserved a reply. No promotion decision.
"""

from collections import Counter, defaultdict
import os
from pathlib import Path
import re
import signal
import sys

import experiment as exp
from experiment import require
from hybrid_run import encode, sha
import journey_delta as delta
import journey_identity as identity
import journey_inputs as inputs
import journey_pair as pair
import journey_reasons as reasons
import journey_risk as risk
import journey_run as run
import journey_score as score
import profile_stage as storage

BATCHES = pair.BATCHES["control"]
CONTROLS = 982
REPORT = "comparison.json"


def _specs(root, specs):
    require(type(specs) is list and len(specs) == BATCHES, "fj4_batches")
    result = []
    for spec in specs:
        require(
            type(spec) is str and re.fullmatch("[a-z0-9-]{1,55}=[0-9a-f]{64}", spec),
            "fj4_spec",
        )
        name, pin = spec.split("=")
        result.append((root / ("fj1-" + name), pin))
    return result


def _series(root, cases, specs):
    rows, items, acquisitions = [], [], []
    base = None
    for n, (path, pin) in enumerate(specs):
        _, batch, asr, idx = run.verified(root, path, pin, cases)
        meta, number = pair._origin(idx, asr)
        opts = meta["options"]
        if base is None:
            base = meta
        require(
            meta == base
            and number == n
            and idx["binary"]["test"] == inputs.TEST
            and opts["arm"] == "control"
            and opts["order"] == "forward",
            "fj4_condition",
        )
        order = inputs.schedule(cases, dict(opts, batch=n))
        require(
            idx["schedule"] == sha(encode(order))
            and encode([r["case"] for r in batch]) == encode(order),
            "fj4_schedule",
        )
        # RPC indices restart in each batch. Join before concatenating.
        items.extend(score.analyze(root, cases, batch, asr))
        rows.extend(batch)
        acquisitions.append(dict(pin=pin, schedule=idx["schedule"], cases=len(order)))

    readings = reasons.series(cases, rows, items)
    report = risk.summarize(cases, rows, items, readings)
    keys = [k for k, c in cases.items() if c["cohort"] == "control"]
    require(
        report["inventory_complete"]
        and report["observed"] == CONTROLS
        and list(readings) == keys,
        "fj4_inventory",
    )
    # FJ4 exposes marginals, not waves. Reuse its exact classification for
    # the paired tables so that compensating changes cannot disappear.
    waves = {
        k: risk._wave(cases[k], row, item, readings[k])
        for k, row, item in zip(keys, rows, items, strict=True)
    }
    return dict(**base, acquisitions=acquisitions, risk=report), readings, waves


def _moves(pairs):
    table = Counter(pairs)
    return [dict(before=a, after=b, n=n) for (a, b), n in sorted(table.items())]


def _flags(pairs):
    table = Counter(pairs)
    gained, lost = table[False, True], table[True, False]
    both = table[True, True]
    return dict(before=both + lost, after=both + gained, gained=gained, lost=lost)


def _cell(pairs):
    left = pairs[0][0]
    labels = sorted({label for a, b in pairs for label in a["parts"] | b["parts"]})

    def present(w, label, played):
        return label in w["parts"] and (not played or w["counts"]["complete_playback"])

    def parts(played):
        return {
            label: _flags(
                (present(a, label, played), present(b, label, played)) for a, b in pairs
            )
            for label in labels
        }

    return dict(
        n=len(pairs),
        changed=sum(a != b for a, b in pairs),
        counts={
            k: _flags((a["counts"][k], b["counts"][k]) for a, b in pairs)
            for k in left["counts"]
        },
        routes={
            k: _moves((a["route"][k], b["route"][k]) for a, b in pairs)
            for k in left["route"]
            if k != "control"
        },
        state=_moves((a["state"], b["state"]) for a, b in pairs),
        fj2_response=_moves((a["fj2_response"], b["fj2_response"]) for a, b in pairs),
        any_synthesis=parts(False),
        any_played=parts(True),
    )


def _compare(cases, before, after):
    a, left, x = before
    b, right, y = after
    bits = delta.compare(cases, reasons._bits(left), reasons._bits(right))
    decision, routes = pair._routes(cases, a, b, bits, left, right)
    require(list(x) == list(y) == list(left) == list(right), "fj4_alignment")
    groups = defaultdict(list)
    pairs = []
    hidden = 0
    for k in x:
        wave = (x[k], y[k])
        pairs.append(wave)
        groups[cases[k]["control"]].append(wave)
        hidden += x[k] != y[k] and left[k] == right[k]
    total = _cell(pairs)
    for key, side in (("before", a), ("after", b)):
        risk._match(
            {k: v[key] for k, v in total["counts"].items()},
            side["risk"]["total"]["counts"],
        )
    if decision["repetition"] and total["changed"]:
        decision.update(
            discard=True,
            blockers=sorted(set(decision["blockers"]) | {"repeat_divergence"}),
        )
    # FJ2's detailed waves contain sample keys. Only export its digest
    # and closed totals. Every cell here and on each side counts the same waves.
    return dict(
        **decision,
        fj1={k: bits[k] for k in ("n", "changed", "digest", "bits")},
        fj2=dict(digest=routes["digest"], total=routes["total"]),
        fj4_only_changes=hidden,
        total=total,
        by_control={k: _cell(v) for k, v in groups.items()},
    )


def build(root, before, after):
    with run._evidence():
        storage.private(root, folder=True)
        first, second = _specs(root, before), _specs(root, after)
        all_specs = first + second
        require(
            len({p for p, _ in all_specs})
            == len({s for _, s in all_specs})
            == 2 * BATCHES,
            "fj4_unique",
        )
        stamps = {p: run._stamp(root, p) for p, _ in all_specs}
        source = run.source()
        cases = inputs.bank(root)
        a, b = (_series(root, cases, specs) for specs in (first, second))
        comparison = _compare(cases, a, b)
        require(
            cases == inputs.bank(root)
            and source == run.source()
            and all(run._stamp(root, p) == stamp for p, stamp in stamps.items()),
            "fj4_changed",
        )
        return encode(
            dict(
                schema="nexa-synthetic-journey-risk-pair-v1",
                **score._SCOPES,
                source=source["git"],
                code=sha(encode(source)),
                matrix=inputs.MATRIX,
                assets=inputs.ASSETS,
                driver=identity.PRODUCER,
                driver_sha256=identity.SOURCE,
                asr_sha256=pair.READS,
                before=a[0],
                after=b[0],
                **comparison,
            )
        )


def publish(root, label, before, after, verify=None):
    storage.private(root, folder=True)
    require(type(label) is str and re.fullmatch("[a-z0-9-]{1,52}", label), "fj4_label")
    out = root / ("fj4-risk-" + label)
    if verify is None:
        require(not os.path.lexists(out), "fj4_new")
    else:
        require(identity.digest(verify), "fj4_digest")
    data = build(root, before, after)
    if verify is None:
        storage.store_new(root, out, {REPORT: data})
        verify = sha(data)
    storage.private(out, folder=True)
    require(
        {p.name for p in out.iterdir()} == {REPORT}
        and storage.locked(out / REPORT, verify) == data,
        "fj4_result",
    )
    return verify


def main(argv=None):
    mask = os.umask(0o077)
    try:
        p = exp.Parser(description=__doc__, allow_abbrev=False)
        p.add_argument("root", type=Path)
        p.add_argument("label")
        for option in ("--before", "--after"):
            p.add_argument(
                option, nargs=BATCHES, action="extend", required=True, metavar="PIN"
            )
        p.add_argument("--verify", action="append")
        try:
            a = p.parse_args(argv)
        except SystemExit as stop:
            if stop.code == 0:  # --help only
                return 0
            raise
        require(not a.verify or len(a.verify) == 1, "fj4_digest")
        print(
            publish(
                a.root, a.label, a.before, a.after, a.verify[0] if a.verify else None
            )
        )
    except (Exception, KeyboardInterrupt, SystemExit):
        print("fj4_pair_failure", file=sys.stderr)
        return 2
    finally:
        os.umask(mask)
    return 0


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, exp.terminate)
    sys.exit(main())
