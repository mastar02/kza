"""WN13-A. Join authenticated synthetic GR5 votes and lexical reads in each order."""

from pathlib import Path
import re

import experiment as exp
from experiment import require
from hybrid_run import encode, sha
import literal_delivery_run as review
import literal_delivery_score as score
import whisper_lateral_run as prior

ANALYSIS = "851ce79a082b3d44c1ff298d71a9d1311a9e8c25"
PRODUCER = "b229e85de7e5c1b53dbc813690473e583c885509"
ENCODER = "9c3746d787af26230a96b0b2b58db70b02fc928f3ad9980fbe507638a677e5a9"
READS = "b4a9c232ca969eaedfe01a8f99ba1788e7644c8c4b93d1f71f3f29939fe1d758"
REFERENCE = "1c2a6ffaa21a07f03d03fa5c5b8a0fe3e85926fb6c4c1744542478d632fa9d37"
REPORT = "wn13-score1"
INDEX = "index.json"
stage = prior.stage
ORDERS = ("forward", "reverse")


def _pin(value):
    return type(value) is str and bool(re.fullmatch("[a-f0-9]{64}", value))


def _source():
    directory = Path(__file__).resolve().parent
    location = directory.parents[1]

    def git(*args):
        return exp.version(["git", "-C", str(location), *args])

    revision = git("rev-parse", "--verify", "HEAD")
    original = prior.gr.source()
    require(
        re.fullmatch("[a-f0-9]{40}", revision)
        and not git("status", "--porcelain", "--untracked-files=all")
        and Path(prior.__file__).resolve().parent != directory
        and original["analysis"] == ANALYSIS
        and review.inputs.gr is prior.gr is score.gr
        and prior.exp is review.exp is exp
        and review.store is stage
        and prior.ORDERS == review.ORDERS == ORDERS,
        "wn13a_context",
    )
    local = [review, review.inputs, score, score.literal]
    require(
        all(Path(m.__file__).resolve().parent == directory for m in local),
        "wn13a_modules",
    )
    files = [Path(m.__file__) for m in local] + [Path(__file__)]
    files += [directory / f"LITERAL_DELIVERY_{k}.md" for k in ("COMPARE", "SCORE")]
    require(all(p.is_file() and not p.is_symlink() for p in files), "wn13a_files")
    return dict(
        analysis=revision,
        files={p.name: exp.digest(p) for p in files},
        review_producer=PRODUCER,
        prior=original,
    )


def _bindings(bank, report, root, document, metrics):
    require(
        prior.enc.inputs.catalog(bank)
        == stage.locked(root / prior.enc.CATALOG, prior.gr.INTERVALS)
        and encode(report["inputs"]) == encode(bank.identity())
        and encode(metrics) == encode(document["metrics"]) == encode(report["decoder"])
        and report["reads"] == READS
        and report["encoder"] == ENCODER,
        "wn13a_binding",
    )


def _score(bank, votes, passes, decoder):
    require(
        type(votes) is tuple
        and len(votes) == 2
        and set(passes) == set(ORDERS)
        and all(len(v) == len(bank.keys) for v in votes),
        "wn13a_orders",
    )
    reports = {
        name: score.summarize(bank, values, passes[name])
        for name, values in zip(ORDERS, votes, strict=True)
    }
    a, b = ORDERS
    changes = sum(x != y for x, y in zip(*votes, strict=True))
    same_reads = encode(passes[a]) == encode(passes[b])
    same_result = encode(reports[a]) == encode(reports[b])
    blocked = set(decoder["blocked_by"])
    if changes:
        blocked.add("literal_order")
    if not same_reads:
        blocked.add("read_order")
    if not same_result:
        blocked.add("score_order")
    for row in reports.values():
        blocked.update(row["blockers"])
    return dict(
        passes=reports,
        changed_votes=changes,
        same_reads=same_reads,
        same_result=same_result,
        blocked_by=sorted(blocked),
        discard=bool(blocked),
    )


def _persist(root, body, verify):
    seal = sha(body)
    out = root / REPORT
    require(len(body) <= stage.LIMIT, "wn13a_size")
    if verify is None:
        stage.store_new(root, out, {INDEX: body})
    else:
        require(verify == seal, "wn13a_changed")
    stage.private(out, folder=True)
    require(
        {p.name for p in out.iterdir()} == {INDEX}
        and stage.locked(out / INDEX, seal) == body,
        "wn13a_saved",
    )
    return seal


def evaluate(root, seals, verify=None):
    require(
        type(seals) in (list, tuple)
        and len(seals) == 2
        and all(map(_pin, seals))
        and seals[0] != seals[1]
        and (verify is None or _pin(verify)),
        "wn13a_seals",
    )
    seals = tuple(seals)
    source = _source()
    require(
        prior.evaluate(root, ENCODER, READS, verify=REFERENCE) == REFERENCE,
        "wn13a_prior",
    )
    prior_raw, report, _ = prior._open(root, prior.REPORT, REFERENCE, ledger=False)
    before, document, tape = prior._open(root, prior.TRIAL, READS, ledger=True)
    bank = prior.gr.inventory(root)
    passes, metrics = prior.decoder.decode(tape, bank.keys, *prior.prior._lexicon(root))
    _bindings(bank, report, root, document, metrics)
    votes = review.verified(root, review.INDEX_SHA, seals, bank, producer=PRODUCER)
    body = encode(
        dict(
            schema="nexa-synthetic-wn13-compare-v1",
            synthetic_only=True,
            production_authorized_by_report=False,
            independent_validation=False,
            physical_actions_measured=False,
            source=source,
            inputs=bank.identity(),
            reviews=seals,
            manifest=review.INDEX_SHA,
            reads=READS,
            encoder=ENCODER,
            reference=REFERENCE,
            reference_blockers=report["blocked_by"],
            decoder_blockers=metrics["blocked_by"],
            **_score(bank, votes, passes, metrics),
        )
    )
    after, _, second = prior._open(root, prior.TRIAL, READS, ledger=True)
    require(
        after == before
        and second == tape
        and prior._open(root, prior.REPORT, REFERENCE, ledger=False)[0] == prior_raw
        and review.verified(root, review.INDEX_SHA, seals, bank, producer=PRODUCER)
        == votes
        and _source() == source,
        "wn13a_changed_inputs",
    )
    return _persist(root, body, verify)


def main(argv=None):
    parser = exp.Parser(description=__doc__, allow_abbrev=False)
    parser.add_argument("root", type=Path)
    parser.add_argument("--reviews", nargs=2, required=True)
    parser.add_argument("--verify")
    args = parser.parse_args(argv)
    try:
        print(evaluate(args.root, args.reviews, args.verify))
        return 0
    except (Exception, KeyboardInterrupt):
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
