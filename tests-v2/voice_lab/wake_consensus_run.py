"""WN11-R. Rebuild WN9 and join the already verified WN8 votes, offline."""

import os
from pathlib import Path
import re
import signal
import sys

import experiment as exp
from experiment import require
from hybrid_run import encode, sha
import profile_stage as store
import wake_consensus_score as score
import wake_encoder_run as enc
import wake_literal_run as lit

OUTPUT = "wn11-consensus.json"
PLAN = "0282093a078bb36ec35241f91b26a1eafb22d844e29014a4584ed9d37788a21d"
SCORE = "2397e04f71bfa8ba6fc404aa2fe201a2587a1c8a6b97b86219f8dab2efd87a08"
ENCODER = (
    "8d9e33363f7b08d8ada9f5cd32ddbf3b71b57088fcc17bf400ef28bee7f0d2a4",
    "98f31d77e44384ba06947d5c4f75620c852aa338aca66f0caef3c14bdc4bfe69",
)
INDEX = (
    "4dbc3fa72d2b34deadbdea9660483be5ecc58c9bc2264028a84cec3c88a3c36f",
    "01197d67dbc98d7246080876bd3aa5d77f41e065873cc9cbcf84cdea4e8eff25",
)
LITERAL = (
    "0c2eea2dd189cc92645adc38bc89c2a401a4bdda70c4159ca0b75934e3745c43",
    "826199c60217e108a0647452a9f6f38c3041a377e62abedaa030b5eac68d6071",
)


def _source(root):
    require(
        exp.digest(exp.LAB / "WAKE_CONSENSUS_SCORE.md") == PLAN
        and exp.digest(exp.LAB / "wake_consensus_score.py") == SCORE
        and score.literal is lit.score
        and enc.cache.inputs is lit.inputs
        and enc.TRANSFER == lit.cache.AGENDA,
        "wn11r_source",
    )
    return dict(
        plan=PLAN,
        score=SCORE,
        runner=exp.digest(Path(__file__)),
        wn8=enc.source(),
        wn9=lit.source(root),
    )


def _load(path, pin):
    raw = store.locked(path, pin)
    r = store.record(raw, "wn11r_receipt")
    require(type(r) is dict and encode(r) == raw, "wn11r_receipt")
    return r


def _receipts(root, sources, arm):
    reports = []
    paths, pins = (enc.OUTPUTS, ENCODER) if arm == "wn8" else (lit.OUTPUTS, LITERAL)
    for i, (name, pin) in enumerate(zip(paths, pins, strict=True), 1):
        r = _load(root / name, pin)
        require(
            type(r["git"]) is str and re.fullmatch("[a-f0-9]{40}", r["git"]),
            "wn11r_git",
        )
        expected = dict(
            replica=i,
            source=sources[arm],
            git=r["git"],
            threads=2,
            synthetic_only=True,
            independent_validation=False,
            production_authorized=False,
            physical_actions_measured=False,
            performance=r["performance"],
            rss_kib=r["rss_kib"],
        )
        if arm == "wn8":
            enc._cost(r)
            refs = enc._receipts(**r["receipts"])
            require(refs["transfer"] == INDEX, "wn11r_index")
            expected.update(
                schema="nexa-synthetic-wn8-transfer-v1",
                receipts=refs,
                cache_producer=enc.fit.CACHED_BY,
                fit_agenda=enc.fit.AGENDA,
                transfer_agenda=enc.TRANSFER,
                models=dict(before="wn5", after="wn8"),
                producers=[enc.wn6.old.PRODUCER, enc.TRAINED_BY],
                weights=[enc.wn6.WEIGHTS, refs["weights"]],
                historical_key="wn6",
                threshold=enc.fit.base.data.CUT,
                matrix=lit.journey.MATRIX,
                inventory=lit.inputs.FJ,
                versions=enc.fit.base.base.VERSIONS,
                science=r["science"],
            )
        else:
            lit._receipt(r, i)
            expected.update(
                schema="nexa-synthetic-wn9-literal-v1",
                transfer=enc.fit.pins(r["transfer"]),
                cached_by=lit.CACHED_BY,
                semantic_sha256=r["semantic_sha256"],
                decisions_sha256=r["decisions_sha256"],
                agenda=lit.cache.AGENDA,
                weights=lit.WEIGHT,
                train=lit.TRAIN,
                validated_against=[lit.PAIRS, lit.JOURNEY],
                metrics=r["metrics"],
            )
        require(encode(r) == encode(expected), "wn11r_header")
        reports.append(r)
    return reports


def _index(root, i, bank):
    """Authenticate the F16 manifest without reading matrices or loading Turbo."""
    folder = enc.cache._folder(root, "transfer", i)
    store.private(folder, folder=True)
    index = _load(folder / enc.cache.REPORT, INDEX[i - 1])
    inventory = bank.inventory()
    require(sha(encode(inventory)) == enc.TRANSFER, "wn11r_agenda")
    require(
        type(index["frames"]) is list and len(index["frames"]) == len(bank.slots),
        "wn11r_index",
    )
    frames = []
    for row, (part, pos, pin, clip) in zip(index["frames"], bank.slots, strict=True):
        require(type(row) is list and len(row) == 5, "wn11r_index")
        frames.append([part, pos, pin, len(clip) // 320, enc.fit.base.pin(row[4])])
    require(
        encode(index)
        == enc.cache._report(
            enc.fit.CACHED_BY,
            enc.cache.source(),
            index["runtime"],
            inventory,
            i,
            frames,
            index["load"],
            index["performance"],
        ),
        "wn11r_index",
    )
    return index["semantic_sha256"]


def _encoder(root, i, bank, science, fj):
    """Rebuild both WN8 comparisons and match even the WN5 baselines on FJ1."""
    obs, rows = science["observations"], science["journey_rows"]
    require(
        encode([dict(r, wn6=None) for r in rows])
        == encode([dict(r, wn6=None) for r in fj]),
        "wn11r_fj",
    )
    expected = dict(
        semantic_sha256=_index(root, i, bank),
        ready=enc.votes._population(bank),
        observations=obs,
        journey_rows=rows,
        pairs=lit.prior.pairs.compare(bank.before, obs),
        journey=lit.journey.score.summarize(bank.cases, rows),
    )
    require(encode(science) == encode(expected), "wn11r_encoder")
    return [
        tuple(rows[j]["wn6"] if part == "fj1" else obs[part][j]["probs"])
        for part, j, *_ in bank.slots
    ]


def _pass(root, torch, i, w8, w9):
    a, b = lit._references(root, i)
    models, seen, cuts = lit.journey._nets(root, torch, i, lit.TRAIN, lit.WEIGHT)
    bank, values, seal = lit.cache.verified(
        root, w9["transfer"], lit.CACHED_BY, replica=i
    )
    require(
        bank.split.exposures == seen
        and bank.split.windows == cuts
        and seal == w9["semantic_sha256"],
        "wn11r_training",
    )
    records, groups, fj, _ = lit._predictions(torch, models, bank, values, i == 2)
    metrics = lit._bind(bank, values, seal, records, (groups, a), (fj, b))
    require(
        sha(encode(records)) == w9["decisions_sha256"]
        and encode(metrics) == encode(w9["metrics"]),
        "wn11r_literal",
    )
    wn8 = _encoder(root, i, bank, w8["science"], fj)
    wn5 = [
        tuple(fj[j]["wn5"] if part == "fj1" else bank.before[part][j]["probs"])
        for part, j, *_ in bank.slots
    ]
    # _bind matched all five coordinates and every WN6 prediction, including
    # the real row ordinal across holes. Never infer this from a dense counter.
    summary = score.summarize(
        bank, wn5, [r[6] for r in records], wn8, [r[5] for r in records]
    )
    lit.cache._end(root, w9["source"]["cache"], bank)
    require(encode(lit._references(root, i)) == encode([a, b]), "wn11r_changed")
    return summary


def _recheck(root, ctc):
    for paths, pins in ((enc.OUTPUTS, ENCODER), (lit.OUTPUTS, LITERAL)):
        for name, pin in zip(paths, pins, strict=True):
            store.locked(root / name, pin)
    for i, pin in enumerate(ctc, 1):
        store.locked(lit.cache._folder(root, i) / lit.cache.INDEX, pin)
        store.locked(
            enc.cache._folder(root, "transfer", i) / enc.cache.REPORT, INDEX[i - 1]
        )
    for f, weight in (
        (lit.prior.old.fit, lit.prior.WEIGHTS),
        (lit.prior.fit, lit.WEIGHT),
    ):
        require(f.files(root, 1, weight) == f.files(root, 2, weight), "wn11r_weights")


def result(root):
    git, sources = exp.source(), _source(root)
    w8, w9 = (_receipts(root, sources, arm) for arm in ("wn8", "wn9"))
    old = enc.compare(w8)
    require(not old["changed"], "wn11r_encoder_order")
    proof = lit._compare(w9)
    torch = lit.prior.old.fit.base.runtime()
    first, second = (
        _pass(root, torch, i, a, b)
        for i, (a, b) in enumerate(zip(w8, w9, strict=True), 1)
    )
    require(
        first["decisions_sha256"] == second["decisions_sha256"]
        and encode(first) == encode(second),
        "wn11r_order",
    )
    _recheck(root, w9[0]["transfer"])
    require(
        exp.source() == git and encode(_source(root)) == encode(sources),
        "wn11r_changed",
    )
    metrics = w9[0]["metrics"]
    return dict(
        schema="nexa-synthetic-wn11-consensus-v1",
        synthetic_only=True,
        production_authorized=False,
        production_authorized_by_report=False,
        independent_validation=False,
        physical_actions_measured=False,
        git=git["git"],
        source=sources,
        inputs=dict(
            wn8=ENCODER,
            wn9=LITERAL,
            wn8_index=INDEX,
            wn9_index=w9[0]["transfer"],
            agenda=enc.TRANSFER,
            wn9_proof=proof,
            wn8_git=w8[0]["git"],
            wn9_git=w9[0]["git"],
        ),
        before=dict(wn8=old, wn9={k: metrics[k] for k in ("discard", "blockers")}),
        after=first,
        decisions_sha256=first["decisions_sha256"],
        summary_sha256=sha(encode(first)),
        blockers=first["blockers"],
        discard=first["discard"],
    )


def run(root, wn8, wn9, verify=None):
    store.private(root, folder=True)
    require(enc.fit.pins(wn8) == ENCODER and enc.fit.pins(wn9) == LITERAL, "wn11r_pins")
    out = root / OUTPUT
    if verify is None:
        require(not os.path.lexists(out), "wn11r_occupied")
    else:
        store.locked(out, enc.fit.base.pin(verify))
    raw = encode(result(root))
    require(0 < len(raw) <= store.LIMIT, "wn11r_size")
    digest = sha(raw)
    if verify is None:
        store.publish(out, raw)
    require(store.locked(out, verify or digest) == raw, "wn11r_output")
    return digest


def main(argv=None):
    p = exp.Parser(description=__doc__, allow_abbrev=False)
    p.add_argument("root", type=Path)
    p.add_argument("--wn8", nargs=2, required=True)
    p.add_argument("--wn9", nargs=2, required=True)
    p.add_argument("--verify")
    args = p.parse_args(argv)
    old = os.umask(0o077)
    try:
        print(run(args.root, args.wn8, args.wn9, args.verify))
        return 0
    except KeyboardInterrupt:
        print("wn11r_interrupted", file=sys.stderr)
        return 130
    except Exception as exc:
        labels = {
            "wn11r_" + name
            for name in "source receipt git index header agenda fj encoder training literal changed weights encoder_order order pins occupied size output".split()
        }
        print(
            str(exc)
            if type(exc) is exp.Invalid and str(exc) in labels
            else "wn11r_failed",
            file=sys.stderr,
        )
        return 2
    finally:
        os.umask(old)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, exp.terminate)
    sys.exit(main())
