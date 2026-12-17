"""WN15-A. Reopen the frozen WN13-A comparison, never run a recognizer.

Use its historical producer and analysis imports unchanged. GR5 numbers
intervals by first appearance, WN15 numbers them by sorted (hash, samples).
Only the slot number is translated. Each vote is fetched in GR5 order before
the per-arm WN15 checksum, with one entry even for an unpublished wave.
"""

from pathlib import Path

from experiment import Invalid, require
from hybrid_run import encode, sha
from literal_complement import Wave
import literal_complement_score as score
import literal_delivery_compare as previous
from ma1_score import ERRORS

VERIFY = "f3a0bf7cf5299269e76120531f97af406243dc4c4c683bd6c22fd7a5f9301b47"
REVIEWS = (
    "1eb86fb5fcc1f8519e792049258079638de809fe791462f354865e420f400cde",
    "cc1e788349820fdc39c5263dcedf63f33053ee8c919da4dbc1ff1faa7cb871dc",
)
_ARMS = ("current", "observe", "veto")


def _restore(root):
    require(previous.evaluate(root, REVIEWS, verify=VERIFY) == VERIFY, "wn15_ba_prior")
    prior = previous.prior
    _, receipt, _ = prior._open(root, previous.REPORT, VERIFY, ledger=False)
    _, report, _ = prior._open(root, prior.REPORT, previous.REFERENCE, ledger=False)
    _, document, tape = prior._open(root, prior.TRIAL, previous.READS, ledger=True)
    bank = prior.gr.inventory(root)
    passes, metrics = prior.decoder.decode(tape, bank.keys, *prior.prior._lexicon(root))
    previous._bindings(bank, report, root, document, metrics)
    votes = previous.review.verified(
        root, previous.review.INDEX_SHA, REVIEWS, bank, producer=previous.PRODUCER
    )
    require(
        previous.ORDERS == ("forward", "reverse")
        and set(passes) == set(receipt["passes"]) == set(previous.ORDERS)
        and type(votes) is tuple
        and len(votes) == 2
        and previous.score is score.wn13,
        "wn15_ba_orders",
    )
    return bank, passes, votes, receipt["passes"]


def _arm(bank, arm, column, ranks, votes):
    cases, events, _ = bank.batch
    waves, picks = [], []
    for index, (key, case) in enumerate(cases.items()):
        target, exact, control = previous.score.literal._reference("ba15", case)
        goal = (index, target, exact is not None, control is not None)
        clips = events[arm][key]["clips"]
        if not clips:
            waves.append(Wave(*goal, "unpublished", False, 0, None, None, None))
            picks.append(None)
            continue
        (clip,) = clips
        position = bank.slots[arm][key]
        pin = bank.keys[position]
        n = clip["end"] - clip["start"]
        shape = previous.score.gr.score.live.coverage(
            (case["onset"], case["end"]), clip
        )
        state = shape["state"]
        require(
            state in ("complete", "partial", "missed") and n == len(bank.pcm[position]),
            "wn15_ba_window",
        )
        # A located publication may miss the marked interval altogether.
        # WN15 has just one status for all incomplete coverage.
        waves.append(
            Wave(
                *goal,
                "partial" if state == "missed" else state,
                clip["leading_speech_cut"],
                n,
                pin,
                column[key]["reads"][0]["text"],
                ranks[pin],
            )
        )
        picks.append(votes[position])
    return waves, picks


def _anchors(summary, baseline):
    for group in score._GROUPS:
        new, old = summary[group], baseline[group]
        require(
            encode(new["turbo"]) == encode(old["turbo"])
            and encode(new["probe"]) == encode(old["wn10_3"])
            and all(
                new[k] == old[k]
                for k in (
                    "n",
                    "published",
                    "eligible",
                    "leading_speech_cut",
                    "complete",
                )
            )
            and new["partial"] == old["partial"] + old["missed"],
            "wn15_ba_baseline",
        )


def _order(bank, readings, votes, sealed):
    _, columns = previous.score._validate(bank, votes, readings)
    baseline = previous.score.summarize(bank, votes, readings)
    require(
        encode(baseline) == encode(sealed) and tuple(columns) == _ARMS,
        "wn15_ba_comparison",
    )
    # GR5 verifies that all 521 PCM hashes are distinct. Sorting the hashes
    # alone gives the same ordering as sorting (hash, samples) here.
    ranks = {pin: i for i, pin in enumerate(sorted(bank.keys))}
    result = {}
    for arm in _ARMS:
        waves, picks = _arm(bank, arm, columns[arm], ranks, votes)
        summary = score.summarize("ba15", waves, picks)
        _anchors(summary, baseline["arms"][arm])
        result[arm] = dict(
            score=summary,
            observations_sha256=sha(
                encode(
                    [
                        [w.index, w.status, w.cut, w.samples, w.pcm_sha256, w.first]
                        for w in waves
                    ]
                )
            ),
            votes_sha256=sha(
                encode([[w.index, v] for w, v in zip(waves, picks, strict=True)])
            ),
        )
    return result


def verified(root: Path) -> dict:
    """Verify without publishing. Preserve both orders even on disagreement."""
    try:
        require(isinstance(root, Path) and root.is_absolute(), "wn15_ba_root")
        bank, passes, votes, sealed = _restore(root)
        return {
            order: _order(bank, passes[order], series, sealed[order])
            for order, series in zip(previous.ORDERS, votes, strict=True)
        }
    except ERRORS:
        raise Invalid("wn15_ba") from None
