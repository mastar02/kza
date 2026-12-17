"""WN9-R. Exact whole-formula CTC checks on paired, synthetic-only windows."""

from copy import deepcopy
import json
import math
import os
from pathlib import Path
import resource
import signal
import sys
import time

import experiment as exp
from experiment import require
from hybrid_run import encode, sha
import measure
import profile_stage as store
import wake_literal as lexicon
import wake_literal_cache as cache
import wake_literal_score as score

inputs = cache.inputs
journey = inputs.journey
prior = journey.wn6
GRAMMAR = "81d64ee276c1ba6eb7a75043abd59ea8250445c442314d9bce991cf2ae874bc9"
LEXICON = "6b1d5da654629889fa62cd002acf7e45df5a66ee6d12a807393750dadfd8f597"
SCORE = "fb96a941b653df8dbdea21faa7eda477ad54e3dddf4a60346a7f4c0c61cf7f4d"
CACHED_BY = "77a9d41cdc6f63de9b05d4522464e70ea5a2e82f"
TRAIN = [
    "7be0be2a01231ff5ffaafd489d049259e54942c2c8b68cc8c3f1fc3945483b11",
    "94bf5b6d017ccac309ba25b09335b5eb773626d8380ea02cc48bc4e5f9c1e887",
]
WEIGHT = "6af81762e90011911ff9fd3ed391fa09f221ecba066b7ce55e78bf461f72d489"
PAIRS = [
    "7885c105fbd30b7fff06cb04bad2f9fa2e88cb41ea91134f9524f2ef09abd334",
    "955fdd931d5727b578fd971b9610a00ce97bc9868442d2c99d1cfd068fd8af69",
]
JOURNEY = [
    "5656c46af1bf84047268f33ff654afef3aee86018fd51743cf1ed1fe729ebeeb",
    "b8c9c262c7f7127125bcf66bae8e084aa4486b5aa678457b1982184dbbaa8779",
]
OUTPUTS = ("wn9-literal1.json", "wn9-literal2.json")


def source(root):
    require(
        exp.digest(exp.LAB / "WAKE_LITERAL.md") == GRAMMAR
        and exp.digest(exp.LAB / "wake_literal.py") == LEXICON
        and exp.digest(exp.LAB / "wake_literal_score.py") == SCORE
        and score.encoder is cache.votes,
        "wn9r_source",
    )
    # Validate every coordinate, including all tokens the grammar never emits.
    tokens = cache.front.paths(root)["vocab.json"]
    vocab = json.loads(
        cache.front.char.checked_bytes(tokens, cache.front.PINS["vocab.json"])
    )
    require(
        vocab == {"<pad>": 0, "<s>": 1, "</s>": 2, "<unk>": 3, **lexicon._ID}
        and len(vocab) == lexicon._WIDTH == cache.front.WIDTH,
        "wn9r_vocabulary",
    )
    return dict(
        cache=cache.source(),
        grammar=GRAMMAR,
        lexicon=LEXICON,
        score=SCORE,
        runner=exp.digest(Path(__file__)),
    )


def _references(root, i):
    require(type(i) is int and i in (1, 2), "wn9r_replica")
    rows = []
    for name, pin in (
        (prior.OUTPUTS[i - 1], PAIRS[i - 1]),
        (journey.OUTPUTS[i - 1], JOURNEY[i - 1]),
    ):
        raw = store.locked(root / name, pin)
        r = store.record(raw, "wn9r_reference")
        require(
            encode(r) == raw
            and r["replica"] == i
            and r["synthetic_only"] is True
            and r["production_authorized"] is False
            and r["cache"] == TRAIN,
            "wn9r_reference",
        )
        rows.append(r)
    a, b = rows
    require(
        a["weights"] == WEIGHT
        and b["weights"] == [prior.WEIGHTS, WEIGHT]
        and b["inventory"] == inputs.FJ
        and encode(a["source"]) == encode(prior.source())
        and encode(b["source"]) == encode(journey.source()),
        "wn9r_reference",
    )
    return rows


def _predictions(torch, models, bank, values, reverse):
    n = cache.SIZE
    require(
        type(reverse) is bool and len(values) == len(bank.slots) == n, "wn9r_length"
    )
    groups = deepcopy(bank.before)
    fj = [dict(r, wn5=None, wn6=None) for r in bank.journey_rows]
    masses = [None] * n
    votes = [None] * n
    evidence = [None] * n
    times = dict(baseline=[], mel=[], literal=[], wn6=[])
    for k in reversed(range(n)) if reverse else range(n):
        part, pos, pin, clip = bank.slots[k]
        x = values[k]
        require(not x.flags.writeable and inputs.key(clip) == pin, "wn9r_window")
        steps = cache.front.char.steps(len(clip))
        cache.front._prob(x, steps)
        token = sha(x.tobytes())
        for task in ("wn6", "literal") if reverse else ("literal", "wn6"):
            start = time.perf_counter_ns()
            if task == "literal":
                masses[k] = lexicon.masses(x)
            else:
                votes[k] = prior.fit.model.classify(torch, *models[1], x)
            times[task].append((time.perf_counter_ns() - start) / 1e6)
        require(sha(x.tobytes()) == token, "wn9r_changed")
        evidence[k] = [part, pos, pin, steps, token, masses[k], votes[k]]
        if part == "fj1":
            fj[pos]["wn6"] = votes[k]
            fj[pos]["wn5"] = journey._baseline(torch, models[0], clip, times)
        else:
            groups[part][pos]["probs"] = votes[k]
    costs = {k: measure.percentiles(v) for k, v in times.items()}
    return evidence, groups, fj, costs


def _bind(bank, values, signature, records, a, b):
    require(len(records) == len(values) == len(bank.slots) == cache.SIZE, "wn9r_length")
    require(all(type(r) is list and len(r) == 7 for r in records), "wn9r_binding")
    _, blocks = cache._blocks(bank.slots, values)
    require(
        sha(encode(blocks)) == signature
        and encode([r[:5] for r in records])
        == encode([r for _, _, rows in blocks for r in rows]),
        "wn9r_binding",
    )
    require(len(a) == 2 and len(b) == 2, "wn9r_prior")
    observed, expected = a
    fj, prior_fj = b
    require(
        encode(observed) == encode(expected["observations"])
        and encode(prior.pairs.compare(bank.before, observed))
        == encode(expected["pairs"]),
        "wn9r_pair",
    )
    report = journey.score.summarize(bank.cases, fj)
    require(encode(report) == encode({k: prior_fj[k] for k in report}), "wn9r_journey")
    # Rows and the two historical tables must carry the same per-window vote.
    for row in records:
        part, i = row[:2]
        require(
            encode(row[6])
            == encode(fj[i]["wn6"] if part == "fj1" else observed[part][i]["probs"]),
            "wn9r_vote",
        )
    return score.summarize(bank, [r[5] for r in records], [r[6] for r in records])


def _cost(cost, rss):
    require(
        type(rss) is int
        and 0 < rss < 2**53
        and type(cost) is dict
        and cost.keys() == {"baseline", "mel", "literal", "wn6"},
        "wn9r_cost",
    )
    for k, r in cost.items():
        require(
            type(r) is dict
            and r.keys() == {"n", "p50", "p95", "p99"}
            and type(r["n"]) is int
            and r["n"] == (1099 if k in ("baseline", "mel") else cache.SIZE),
            "wn9r_cost",
        )
        q = [r[n] for n in ("p50", "p95", "p99")]
        require(
            all(
                type(t) in (float, int) and 0 <= t <= 2**53 and math.isfinite(t)
                for t in q
            )
            and q == sorted(q),
            "wn9r_cost",
        )


def result(root, torch, i, pins):
    git, runner = exp.source(), source(root)
    a, b = _references(root, i)
    models, exposed, windows = journey._nets(root, torch, i, TRAIN, WEIGHT)
    bank, values, signature = cache.verified(root, pins, CACHED_BY, replica=i)
    require(
        bank.split.exposures == exposed and bank.split.windows == windows,
        "wn9r_training",
    )
    rows, groups, fj, costs = _predictions(torch, models, bank, values, i == 2)
    metrics = _bind(bank, values, signature, rows, (groups, a), (fj, b))
    cache._end(root, runner["cache"], bank)
    for j, pin in enumerate(pins, 1):
        store.locked(cache._folder(root, j) / cache.INDEX, pin)
    require(
        exp.source() == git
        and source(root) == runner
        and _references(root, i) == [a, b]
        and prior.fit.files(root, 1, WEIGHT) == prior.fit.files(root, 2, WEIGHT),
        "wn9r_changed",
    )
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        rss = (rss + 1023) // 1024
    _cost(costs, rss)
    return dict(
        schema="nexa-synthetic-wn9-literal-v1",
        synthetic_only=True,
        independent_validation=False,
        physical_actions_measured=False,
        production_authorized=False,
        replica=i,
        source=runner,
        git=git["git"],
        transfer=pins,
        cached_by=CACHED_BY,
        semantic_sha256=signature,
        decisions_sha256=sha(encode(rows)),
        agenda=cache.AGENDA,
        weights=WEIGHT,
        train=TRAIN,
        validated_against=[PAIRS, JOURNEY],
        threads=2,
        rss_kib=rss,
        performance=costs,
        metrics=metrics,
    )


def _receipt(r, i):
    require(type(r) is dict and {"performance", "rss_kib"} <= r.keys(), "wn9r_record")
    require(type(r.get("replica")) is int and r["replica"] == i, "wn9r_replica")
    _cost(r["performance"], r["rss_kib"])


def _compare(reports):
    require(type(reports) is list and len(reports) == 2, "wn9r_length")
    evidence = []
    for i, r in enumerate(reports, 1):
        _receipt(r, i)
        evidence.append(
            encode(
                {
                    k: v
                    for k, v in r.items()
                    if k not in ("replica", "performance", "rss_kib")
                }
            )
        )
    require(evidence[0] == evidence[1], "wn9r_diverged")
    return sha(evidence[0])


def verify(root, torch, pins, proofs):
    paths = [
        (root / p, h) for p, h in zip(OUTPUTS, prior.fit.pins(proofs), strict=True)
    ]
    reports = []
    for i, (path, pin) in enumerate(paths, 1):
        raw = store.locked(path, pin)
        r = store.record(raw, "wn9r_record")
        _receipt(r, i)
        expected = result(root, torch, i, pins)
        expected.update(performance=r["performance"], rss_kib=r["rss_kib"])
        require(encode(expected) == raw, "wn9r_rebuild")
        reports.append(r)
    for path, pin in paths:
        store.locked(path, pin)
    return _compare(reports)


def main(argv=None):
    p = exp.Parser(allow_abbrev=False)
    p.add_argument("root", type=Path)
    p.add_argument("--cache", nargs=2, required=True)
    m = p.add_mutually_exclusive_group(required=True)
    m.add_argument("--replica", type=int, choices=(1, 2))
    m.add_argument("--verify", nargs=2)
    args = p.parse_args(argv)
    os.umask(0o077)
    try:
        store.private(args.root, folder=True)
        pins = prior.fit.pins(args.cache)
        torch = prior.old.fit.base.runtime()
        if args.verify is not None:
            print(verify(args.root, torch, pins, args.verify))
        else:
            out = args.root / OUTPUTS[args.replica - 1]
            require(not os.path.lexists(out), "wn9r_occupied")
            raw = encode(result(args.root, torch, args.replica, pins))
            require(0 < len(raw) <= store.LIMIT, "wn9r_size")
            store.publish(out, raw)
            require(store.locked(out, sha(raw)) == raw, "wn9r_output")
            print(sha(raw))
    except KeyboardInterrupt:
        print("wn9r_interrupted", file=sys.stderr)
        return 130
    except Exception as exc:
        labels = {
            "wn9r_" + k
            for k in "source reference record vocabulary replica length window changed binding pair prior journey vote cost training diverged rebuild occupied size output".split()
        }
        print(
            str(exc)
            if type(exc) is exp.Invalid and str(exc) in labels
            else "wn9r_failed",
            file=sys.stderr,
        )
        return 2
    return 0


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, exp.terminate)
    sys.exit(main())
