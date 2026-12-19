"""WLA5. Rebuild the paired acoustic comparisons from independent seals."""

from pathlib import Path
import re

import experiment as exp
from experiment import require
from hybrid_run import encode, sha
import literal_delivery_compare as frozen
import whisper_rival_cache as acoustic
import whisper_rival_score as score

PLAN = "0fc1a63db787c3661435e869555f9e9a8cb865ab270a92d0894eefdfcc0bf3da"
REPORT = "wla5-score1"
prior = frozen.prior
stage = prior.stage


def _source():
    here = Path(__file__).resolve().parent
    root = here.parents[1]
    plan = here / "WHISPER_RIVAL.md"
    source = acoustic._source()
    require(
        source["prior"]["analysis"] == frozen.ANALYSIS
        and acoustic.gr is prior.gr
        and score.lateral.score is prior.gr.score
        and score.rival.paths is acoustic.paths
        and Path(score.rival.__file__).resolve().parent == exp.LAB
        and Path(score.lateral.__file__).resolve().parent
        == Path(prior.__file__).resolve().parent
        and all(
            Path(m.__file__).resolve().parent == here for m in (frozen, acoustic, score)
        )
        and not plan.is_symlink()
        and exp.digest(plan) == PLAN,
        "wla5_sources",
    )

    def git(*args):
        return exp.version(["git", "-C", str(root), *args])

    revision = git("rev-parse", "--verify", "HEAD")
    require(
        re.fullmatch(r"[a-f0-9]{40}", revision)
        and not git("status", "--porcelain", "--untracked-files=all"),
        "wla5_dirty",
    )
    files = [Path(__file__), plan] + [
        Path(m.__file__)
        for m in (score, score.lateral, score.rival, frozen, prior, acoustic)
    ]
    return dict(git=revision, files={p.name: exp.digest(p) for p in files}, ctc=source)


def _score(bank, decoded, decoder, keys, matrices):
    require(
        acoustic.ORDERS == ("forward", "reverse")
        and set(decoded) == set(acoustic.ORDERS),
        "wla5_orders",
    )
    passes = {
        order: score.summarize(bank, decoded[order], keys, matrices, reverse=i == 1)
        for i, order in enumerate(acoustic.ORDERS)
    }
    a, b = acoustic.ORDERS
    flags = set(decoder["blocked_by"])
    if encode(decoded[a]) != encode(decoded[b]):
        flags.add("read_order")
    if encode(passes[a]) != encode(passes[b]):
        flags.add("score_order")
    blocked = {
        rule: sorted(
            flags.union(*(result["blocked_by"][rule] for result in passes.values()))
        )
        for rule in score.RULES
    }
    return dict(
        passes=passes,
        blocked_by=blocked,
        primary="anchor",
        discard=bool(blocked["anchor"]),
    )


def _seal(root, data, verify):
    pin = sha(data)
    out = root / REPORT
    require(len(data) <= stage.LIMIT, "wla5_size")
    if verify is None:
        stage.store_new(root, out, {prior.INDEX: data})
    else:
        require(pin == verify, "wla5_mismatch")
    raw, _, _ = prior._open(root, REPORT, pin, ledger=False)
    require(raw == data, "wla5_saved")
    return pin


def evaluate(root, pin, *, verify=None):
    require(
        frozen._pin(pin) and (verify is None or frozen._pin(verify)),
        "wla5_seals",
    )
    source = _source()
    require(
        prior.evaluate(root, frozen.ENCODER, frozen.READS, verify=frozen.REFERENCE)
        == frozen.REFERENCE,
        "wla5_reference",
    )
    raw, report, _ = prior._open(root, prior.REPORT, frozen.REFERENCE, ledger=False)
    before, doc, tape = prior._open(root, prior.TRIAL, frozen.READS, ledger=True)
    bank = prior.gr.inventory(root)
    decoded, decoder = prior.decoder.decode(
        tape, bank.keys, *prior.prior._lexicon(root)
    )
    frozen._bindings(bank, report, root, doc, decoder)
    keys, matrices, metrics = acoustic.verified(root, pin)
    data = encode(
        dict(
            schema="nexa-whisper-rival-v1",
            synthetic_only=True,
            independent_validation=False,
            physical_actions_measured=False,
            production_authorized_by_report=False,
            plan=PLAN,
            source=source,
            reference=frozen.REFERENCE,
            reads=frozen.READS,
            encoder=frozen.ENCODER,
            intervals=bank.identity(),
            cache=pin,
            metrics=metrics,
            **_score(bank, decoded, decoder, keys, matrices),
        )
    )
    after, _, replay = prior._open(root, prior.TRIAL, frozen.READS, ledger=True)
    require(
        source == _source()
        and before == after
        and tape == replay
        and raw == prior._open(root, prior.REPORT, frozen.REFERENCE, ledger=False)[0]
        and encode(acoustic.verified(root, pin)[2]) == encode(metrics),
        "wla5_drift",
    )
    return _seal(root, data, verify)
