"""WN15-A. Synthetic GR5 metadata only. No assets, inference or publication."""

from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from experiment import Invalid
from hybrid_run import encode, sha
import literal_complement_ba as lab
import test_literal_delivery_score as fixtures

inventory = fixtures.inventory
old = lab.previous
ROOT = Path("/synthetic-wn15")
ARMS = ("current", "observe", "veto")


@pytest.fixture(scope="module")
def trial(inventory):
    bank, direct, reads, pin = inventory
    cases, events, _ = bank.batch
    # Length-only stand-ins. Keep two same-length crops of the same wave
    # separate. A missed interval still has a slot in the original catalog.
    lengths = [None] * len(bank.keys)
    for arm in ARMS:
        for key, index in bank.slots[arm].items():
            (clip,) = events[arm][key]["clips"]
            lengths[index] = range(clip["end"] - clip["start"])
    bank = replace(bank, pcm=lengths)
    reverse = direct.copy()
    reverse[0] = (1, 3)
    reverse[bank.slots["current"][list(cases)[2]]] = (2, 3)
    # Model the historical publication. Only synthetic fixture digests
    # stand in for evidence. Both scoring implementations remain unchanged.
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(old.prior.gr, "INTERVALS", pin)
        baseline = {
            name: old.score.summarize(bank, v, reads)
            for name, v in zip(old.ORDERS, (direct, reverse), strict=True)
        }
    return bank, (direct, reverse), reads, pin, baseline


@pytest.fixture
def bound(trial, monkeypatch):
    bank, votes, reads, pin, baseline = trial
    prior = old.prior
    monkeypatch.setattr(prior.gr, "INTERVALS", pin)
    metrics = {"blocked_by": []}
    report = dict(
        inputs=bank.identity(),
        decoder=metrics.copy(),
        reads=old.READS,
        encoder=old.ENCODER,
    )
    t = SimpleNamespace(
        bank=bank,
        calls=[],
        verify=lab.VERIFY,
        report=report,
        metrics=metrics,
        scores=dict(passes=baseline.copy()),
        reads=dict.fromkeys(old.ORDERS, reads),
        votes=votes,
    )

    def evaluate(root, seals, *, verify):
        assert (root, seals, verify) == (ROOT, lab.REVIEWS, lab.VERIFY)
        t.calls.append("verify")
        return t.verify

    def opened(root, folder, seal, *, ledger):
        assert root == ROOT and t.calls[0] == "verify"
        document, expected = {
            old.REPORT: (t.scores, lab.VERIFY),
            prior.REPORT: (t.report, old.REFERENCE),
            prior.TRIAL: (dict(metrics=metrics.copy()), old.READS),
        }[folder]
        assert seal == expected and ledger == (folder == prior.TRIAL)
        t.calls.append(folder)
        return encode(document), document, b"fake tape" if ledger else None

    def decode(tape, keys, vocab):
        assert tape == b"fake tape" and keys is bank.keys and vocab == "fake"
        return t.reads, t.metrics

    def reviews(root, index, seals, received, *, producer):
        assert received is bank
        assert (root, index, seals, producer) == (
            ROOT,
            old.review.INDEX_SHA,
            lab.REVIEWS,
            old.PRODUCER,
        )
        t.calls.append("reviews")
        return t.votes

    def locked(path, digest):
        assert (path, digest) == (ROOT / prior.enc.CATALOG, pin)
        return b"catalog"

    monkeypatch.setattr(old, "evaluate", evaluate)
    monkeypatch.setattr(prior, "_open", opened)
    monkeypatch.setattr(prior.gr, "inventory", lambda root: bank)
    monkeypatch.setattr(prior.decoder, "decode", decode)
    monkeypatch.setattr(prior.prior, "_lexicon", lambda root: ("fake",))
    monkeypatch.setattr(prior.enc.inputs, "catalog", lambda b: b"catalog")
    monkeypatch.setattr(old.stage, "locked", locked)
    monkeypatch.setattr(old.review, "verified", reviews)
    return t


def _digests(bank, arm, votes):
    cases, runs, tables = bank.batch
    # Reconstruct with containment rather than the scorer's coverage helper.
    rows = []
    values = []
    reads = iter(tables[arm])
    for index, (key, case) in enumerate(cases.items()):
        clips = runs[arm][key]["clips"]
        if not clips:
            rows.append([index, "unpublished", False, 0, None, None])
            values.append([index, None])
            continue
        clip = clips[0]
        slot = bank.slots[arm][key]
        complete = clip["start"] <= case["onset"] and case["end"] <= clip["end"]
        read = next(reads)
        assert read["id"] == key
        rows.append(
            [
                index,
                "complete" if complete else "partial",
                read["leading_speech_cut"],
                read["samples"],
                bank.keys[slot],
                read["reads"][0]["text"],
            ]
        )
        values.append([index, votes[slot]])
    assert next(reads, None) is None
    return sha(encode(rows)), sha(encode(values))


def test_both_orders_and_all_arms_bind_first_read_exact_interval_and_votes(
    bound, capsys
):
    t = bound
    result = lab.verified(ROOT)
    assert t.calls == [
        "verify",
        old.REPORT,
        old.prior.REPORT,
        old.prior.TRIAL,
        "reviews",
    ]
    assert tuple(result) == ("forward", "reverse")
    for order, votes in zip(old.ORDERS, t.votes, strict=True):
        assert tuple(result[order]) == ARMS
        for arm, n in zip(ARMS, (260, 520, 4), strict=True):
            row = result[order][arm]
            assert set(row) == {"score", "observations_sha256", "votes_sha256"}
            assert (row["observations_sha256"], row["votes_sha256"]) == _digests(
                t.bank, arm, votes
            )
            score = row["score"]
            assert score["waves"] == 1152 and score["all"]["published"] == n
            assert (
                score["all"]["partial"] == {"current": 4, "observe": 3, "veto": 0}[arm]
            )
            assert score["all"]["leading_speech_cut"] == 1
            assert (
                score["all"]["too_long"]
                == score["all"]["too_short"]
                == int(arm != "veto")
            )
            assert score["off_literal"]["turbo"]["correct_complete"] == 1
            assert not score["production_authorized_by_report"]
    for arm in ARMS:
        a, b = [result[o][arm] for o in old.ORDERS]
        assert a["observations_sha256"] == b["observations_sha256"]
        assert a["votes_sha256"] != b["votes_sha256"]
        assert a["score"]["off_literal"]["anchored"]["gained"] == 1
        assert b["score"]["off_literal"]["anchored"]["wrong_direction"] == 1
        assert b["score"]["all"]["probe"]["incomplete_positive"] == int(
            arm == "current"
        )
    raw = encode(result)
    assert not any(
        s in raw for s in (b"CANARY", b"Nexa", b"blind-40", t.bank.keys[0].encode())
    )
    assert capsys.readouterr() == ("", "")


@pytest.mark.parametrize(
    "bad",
    ["pin", "reference", "decoder", "order", "reviews", "report", "vote", "window"],
)
def test_reject_stale_or_misaligned_receipts(bound, bad, monkeypatch):
    t = bound
    if bad == "pin":
        t.verify = "0" * 64
    elif bad == "reference":
        t.report["reads"] = "0" * 64
    elif bad == "decoder":
        t.metrics = {"blocked_by": ["PRIVATE"]}
    elif bad == "order":
        t.reads.pop("reverse")
    elif bad == "reviews":
        t.votes = t.votes[:1]
    elif bad == "report":
        t.scores["passes"]["forward"] = t.scores["passes"]["reverse"]
    elif bad == "vote":
        t.votes = (t.votes[0][:-1], t.votes[1])
    elif bad == "window":
        monkeypatch.setattr(
            t.bank, "pcm", [range(len(t.bank.pcm[0]) + 1), *t.bank.pcm[1:]]
        )
    with pytest.raises(Invalid, match="^wn15_ba$"):
        lab.verified(ROOT)
    if bad == "pin":
        assert t.calls == ["verify"]


def test_parity_is_typed_and_applies_to_every_group_and_both_baselines(trial):
    baseline = trial[-1]["forward"]["arms"]["current"]
    summary = {}
    for name in lab.score._GROUPS:
        ref = baseline[name]
        summary[name] = dict(
            ref,
            probe=deepcopy(ref["wn10_3"]),
            turbo=deepcopy(ref["turbo"]),
            partial=ref["partial"] + ref["missed"],
        )
    lab._anchors(summary, baseline)
    for cell in summary.values():
        for name in ("turbo", "probe"):
            counts = cell[name]
            original = counts["measured"]
            counts["measured"] = float(original)  # numeric equality is insufficient
            with pytest.raises(Invalid):
                lab._anchors(summary, baseline)
            counts["measured"] = original
        cell["partial"] += 1
        with pytest.raises(Invalid):
            lab._anchors(summary, baseline)
        cell["partial"] -= 1
