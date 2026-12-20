"""FT66-T. Generated BA1 waves, real FJ joins, no recognizer or services."""

from copy import deepcopy

import numpy as np
import pytest

import delivery_tail_observation as t
from experiment import Invalid
from hybrid_run import encode, sha
import test_delivery_signals as synthetic

campaign = synthetic.campaign
archive = synthetic.archive
sealed = synthetic.sealed
distinct_waves = synthetic.distinct_waves
recorded = synthetic.recorded
ROOT = synthetic.ROOT
F = t.F


def frames(n, high=()):
    return tuple(
        t.acoustic.Frame(0.5 if i in high else 0.0, 0.0, 0.0, 0.0) for i in range(n)
    )


@pytest.fixture(scope="module")
def bank(recorded):
    original = recorded[0]
    cases, ledger, _, _ = original
    # Original fixture ends at 8 of 12. Include one crossing at the boundary,
    # one later pair and many EOFs. Ambient precedes the second delivery.
    scores = {
        k: frames(12, {0: (7, 8), 1: (9, 10)}.get(i, ())) for i, k in enumerate(cases)
    }
    index = dict(
        ledger=t.bank._ledger(cases),
        files={
            "scores.json": sha(
                encode(dict(scores=[[f.vad for f in seq] for seq in scores.values()]))
            )
        },
    )

    def snapshot(root, pin):
        assert root == ROOT / t.bank.FOLDER and pin == t.INVENTORY
        return index, None

    with pytest.MonkeyPatch.context() as m:
        m.setattr(t.bank, "_sealed", snapshot)
        m.setattr(t.acoustic, "load", lambda root: scores)
        rows = t.load(ROOT)
        assert len(ledger) == len(rows)
        yield original, scores, index, rows


def test_all_sixteen_batches_and_the_full_wave_denominators(bank, sealed, capsys):
    (cases, ledger, _, _), _, _, rows = bank
    out = t.report(rows)
    assert rows[0].kind == 1 and rows[0].leading_cut is True
    assert rows[1].kind == 5 and rows[1].leading_cut is False
    assert (rows[0].estimate, rows[0].frames) == ("continued", 1)
    assert (rows[1].estimate, rows[1].frames) == ("continued", 3)
    assert rows[2].estimate == "unknown" and rows[2].frames == 4
    assert all(
        (r.reply == "absent") == (entry is None)
        for r, entry in zip(rows, ledger.values(), strict=True)
    )
    groups = out["groups"]
    all_waves = groups["all"]
    assert all_waves["waves"] == 1204 and all_waves["delivered"] == 312
    assert all_waves["tail_end"] == sum(
        e["event"] == "tail_end"
        for batch, _, _ in sealed.batches.values()
        for row in batch
        for e in row["events"]
    )
    assert (
        all_waves["tail_end"]
        == all_waves["state_replies"]
        == all_waves["requested"]
        > 0
    )
    assert all_waves["matched_determinate"] == 0
    assert all_waves["opposite"] == 2 and out["exceptions"][
        "quiet_reply_continued_estimate"
    ] == [0, 1]
    assert all_waves["reasons"] == dict(absent=892, eof=310, adjacent=2)
    assert [groups[g]["delivered"] for g in ("reference", "variant", "control")] == [
        44,
        88,
        180,
    ]
    assert [
        groups[g]["waves"]
        for g in ("f02_literal", "f11", "holdout_request", "holdout_control")
    ] == [6, 8, 120, 160]
    assert out["positions"]["f02_literal"] == [
        i
        for i, c in enumerate(cases.values())
        if c["cohort"] == "reference" and c["goal"] == "f02"
    ]
    assert len(out["unrequested"]["unknown"]) == 312 - all_waves["requested"]
    for cell in groups.values():
        assert (
            sum(sum(c.values()) for c in cell["reply_by_estimate"].values())
            == sum(cell["reasons"].values())
            == sum(cell["labels"].values())
            == cell["waves"]
        )
    public = encode(out)
    assert out["estimate_is_rpc"] is out["production_authorized_by_report"] is False
    assert all(
        c["id"].encode() not in public and c["text"].encode() not in public
        for c in cases.values()
    )
    assert str(ROOT).encode() not in public and b"utterance" not in public
    assert capsys.readouterr() == ("", "")


def estimate(n=24, *, high=(), blank=None):
    wave = np.arange((n + 5) * F, dtype=np.int32).astype("<i2").astype(
        "<f4"
    ) / np.float32(32768)
    if blank is not None:
        wave[blank * F : (blank + 1) * F] = 0
    wave.flags.writeable = False
    entry = dict(begin=F, end=5 * F, key=sha(wave[F : 5 * F]))
    return t._estimate(wave, frames(n + 5, high), entry)


def test_consumes_only_real_frames_after_the_native_close():
    assert estimate(23) == ("unknown", 23, "eof")
    assert estimate(24) == ("quiet", 24, "quiet")
    assert estimate(0) == ("unknown", 0, "eof")
    assert estimate(1, high=(4, 5)) == ("continued", 1, "adjacent")
    assert estimate(high=(3, 4, 6)) == ("quiet", 24, "quiet")
    assert estimate(high=(6, 8)) == ("quiet", 24, "quiet")  # no two-of-three
    assert estimate(high=(28,)) == ("unknown", 24, "final_voice")
    assert estimate(blank=22) == ("unknown", 24, "digital_blank")
    assert estimate(blank=6, high=(27, 28)) == ("continued", 24, "adjacent")
    assert estimate(26, high=(29, 30)) == ("quiet", 24, "quiet")


def test_probes_cannot_use_a_shorter_or_longer_vad_series():
    wave = np.frombuffer(bytes(4 * 29 * F), dtype="<f4")
    entry = dict(begin=F, end=5 * F, key=sha(wave[F : 5 * F]))
    for count in (4, 28, 30):
        with pytest.raises(Invalid, match="^ft58v_pcm$"):
            t._estimate(wave, frames(count, ()), entry)


@pytest.fixture
def sample(bank, sealed):
    (cases, ledger, baseline, items), scores, _, _ = bank
    k = next(iter(cases))
    row = next(iter(sealed.batches.values()))[0][0]
    return deepcopy(
        [ROOT, 0, cases[k], row, ledger[k], baseline[k], items[k], scores[k]]
    )


@pytest.mark.parametrize(
    "change,reply,label",
    [
        ("none", "not_requested", "missing"),
        ("unfinished", "unfinished", "incomplete"),
        ("error", "error", "error"),
        ("timeout", "error", "expired"),
        ("expired", "quiet", "expired"),
        ("unspecified", "unspecified", "unknown"),
        ("continued", "continued", "continued"),
    ],
)
def test_raw_reply_and_fj_label_are_independent(sample, change, reply, label):
    events = sample[3]["events"]
    response = next(e["body"] for e in events if e["event"] == "tail_end")
    if change in ("none", "unfinished"):
        events[:] = [
            e
            for e in events
            if e["event"] != "tail_end"
            and not (change == "none" and e["event"] == "tail")
        ]
    elif change in ("timeout", "error"):
        response.update(state=None, error=4 if change == "timeout" else 14)
    elif change == "expired":
        next(e["body"]["value"] for e in events if e["event"] == "turn")["reason"] = (
            "speech_tail_expired"
        )
    else:
        response["state"] = 0 if change == "unspecified" else 2
    sample[5]["labels"]["tail"] = sample[6]["trace"]["tail"] = label
    out = t._row(*sample)
    assert (out.reply, out.label, out.estimate) == (reply, label, "continued")


@pytest.mark.parametrize(
    "change",
    [
        "id",
        "room",
        "epoch",
        "start",
        "type",
        "state",
        "duplicate",
        "pin",
        "span",
        "label",
        "kind",
        "alias",
        "origin",
    ],
)
def test_never_borrow_an_observation_from_another_turn_or_crop(sample, change):
    row, entry = sample[3:5]
    events = row["events"]
    start = next(e["body"] for e in events if e["event"] == "tail")
    end = next(e for e in events if e["event"] == "tail_end")
    if change in start:
        start[change] = 1 if change == "epoch" else "another"
    elif change == "start":
        end["body"]["start"] -= 1
    elif change in ("type", "state"):
        end["body"]["state"] = True if change == "type" else 3
    elif change == "duplicate":
        events.insert(events.index(end), deepcopy(end))
    elif change == "pin":
        events[1]["body"]["pcm_sha256"] = entry["key"] = "0" * 64
    elif change == "span":
        entry["begin"] += 1
        entry["end"] += 1
    elif change == "label":
        sample[5]["labels"]["tail"] = "unknown"
    elif change == "kind":
        entry["kind"] = True
    elif change == "alias":
        row["case"]["id"] = "other"
    else:
        events[1]["body"]["room"] = start["room"] = "living"
    with pytest.raises(Invalid):
        t._row(*sample)


@pytest.mark.parametrize("change", ["ledger", "vad", "clip", "order", "drift"])
def test_no_mixed_or_reordered_caches(bank, monkeypatch, change):
    original, scores, index, _ = bank
    cases = original[0]
    if change == "ledger":
        monkeypatch.setitem(index, "ledger", "0" * 64)
    elif change in ("vad", "clip"):
        # Also check frames of a wave with no command.
        k = next(k for k, v in original[1].items() if v is None)
        monkeypatch.setitem(
            scores, k, frames(12, (11,)) if change == "vad" else frames(11)
        )
    elif change == "order":
        monkeypatch.setattr(
            t.acoustic, "load", lambda root: dict(reversed(scores.items()))
        )
    else:
        monkeypatch.setattr(t.echo, "load", lambda root: original)
        monkeypatch.setattr(t.signals, "ITEMS", "0" * 64)
    with pytest.raises(Invalid):
        if change == "drift":
            t.load(ROOT)
        else:
            t._frames(ROOT, cases)


def test_report_requires_original_positions_and_closed_categories(bank):
    *_, rows = bank
    for changed in (
        rows[:-1],
        rows[::-1],
        (rows[0], *rows[:-1]),
        (rows[0]._replace(label="foreign"), *rows[1:]),
    ):
        with pytest.raises(Invalid):
            t.report(changed)


def test_projection_partitions_observed_states_without_credit_for_missing(bank):
    first = bank[-1][0]
    replies = ("quiet", "continued", "unspecified")
    estimates = ("quiet", "continued", "unknown")
    grid = [first._replace(reply=a, estimate=b) for a in replies for b in estimates]
    grid += [
        first._replace(reply=v, estimate="quiet")
        for v in ("error", "unfinished", "not_requested")
    ]
    stats = t._cell(grid)
    assert (
        stats["delivered"],
        stats["requested"],
        stats["tail_end"],
        stats["state_replies"],
    ) == (12, 11, 10, 9)
    assert [
        stats[k]
        for k in (
            "matched_determinate",
            "opposite",
            "reply_only",
            "estimate_only",
            "both_unresolved",
        )
    ] == [2, 2, 2, 2, 1]


@pytest.mark.parametrize(
    "problem", ["extra", "permuted", "missing", "binary", "settings"]
)
def test_second_read_must_be_the_same_original_schedule(bank, monkeypatch, problem):
    original = bank[0]
    monkeypatch.setattr(t.echo, "load", lambda root: original)
    verified = t.run.verified

    def broken(*args):
        cases, rows, calls, idx = verified(*args)
        idx = deepcopy(idx)
        if problem == "extra":
            rows = [*rows, rows[-1]]
        elif problem == "permuted":
            rows = rows[::-1]
        elif problem == "missing":
            rows = rows[1:]
        elif problem == "binary":
            idx["binary"]["test"] = t.journey.MARGIN_TEST
        else:
            idx["options"]["scene"] = "tie"
        return cases, rows, calls, idx

    monkeypatch.setattr(t.run, "verified", broken)
    with pytest.raises(Invalid):
        t.load(ROOT)
