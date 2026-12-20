"""FT122 live projection over FT68 synthetic receipts."""

import pytest

import delivery_tail_repeat as replay
from experiment import Invalid
from hybrid_run import encode
import test_delivery_tail_drops as sample

campaign = sample.campaign
archive = sample.archive
sealed = sample.sealed
distinct_waves = sample.distinct_waves
recorded = sample.recorded
bank = sample.bank
panel = sample.panel


def test_receipts_keep_order_cause_and_incomplete_views_separate(panel):
    keys = sample.ft68._keys(panel)[:3]
    first, multi, missing = (
        sample._record(panel, k, states)
        for k, states in zip(keys, ((), (1, 2), ()), strict=True)
    )
    sample._add(first, 0, "secondary_verification", "worker_timeout")
    first["audio"]["rooms"][0].update(detected=1, selected=1, selected_unpublished=1)
    meters = first["audio"]["rooms"]
    meters[0]["lag_us"] = list(range(12, 0, -1))
    meters[0]["wake_us"][-1] = 1337
    meters[2].update(inferred=0, wake_us=[], frames_complete=False)
    multi["commands"][0].update(kind=5)
    multi["commands"][1].update(kind=1)
    missing["audio"]["rooms"][0].update(
        published=1, selected=1, detected=1, selected_unpublished=0
    )
    body = replay.ft._batch(panel[2], keys)
    raw = b"".join(map(encode, (first, multi, missing)))
    indexed = replay._verify_block(panel, "trace", keys, body, raw)
    a, b, c = indexed.values()
    assert a["rooms"]["escritorio"]["drops"] == [
        dict(stage="secondary_verification", cause="worker_timeout")
    ]
    assert b["sequence"] == [["escritorio", 5], ["escritorio", 1]]
    assert b["probe"] == "multiple" and b["first_secondary"] is True
    assert a["first_secondary"] is c["first_secondary"] is False
    assert a["commands"] == c["commands"] == 0
    assert "incomplete_frames" in a["warnings"]
    assert "incomplete_frames" not in c["warnings"]
    assert a["rooms"]["escritorio"]["lag_us"] == dict(n=12, p95=12, max=12)
    assert a["rooms"]["escritorio"]["wake_us"] == dict(n=12, p95=1337, max=1337)
    assert a["rooms"]["cocina"]["wake_us"] == dict(n=0, p95=None, max=None)
    assert (
        "publication_mismatch" in c["warnings"]
        and "publication_mismatch" not in a["warnings"]
    )
    with pytest.raises(Invalid, match="^ft122_order$"):
        replay._verify_block(
            panel, "trace", keys, body, b"".join(map(encode, (multi, first, missing)))
        )
    with pytest.raises(Invalid, match="^fj1_fields$"):
        replay._verify_block(panel, "original", keys, body, raw)
    with pytest.raises(Invalid, match="^ft122_drop_pair$"):
        replay._verify_block(
            panel, "trace", keys, body, raw.replace(b"worker_timeout", b"not-a-cause")
        )
    for r in first, multi, missing:
        r["audio"].pop("ft122")
    raw = b"".join(map(encode, (first, multi, missing)))
    before = replay._verify_block(panel, "original", keys, body, raw)
    assert before[keys[0]]["rooms"]["escritorio"]["drops"] is None
    assert before[keys[0]]["rooms"]["escritorio"]["dropped"] == 1
    for key in keys:
        for room in replay.ROOMS:
            for field in ("lag_us", "wake_us"):
                assert (
                    before[key]["rooms"][room][field]
                    == indexed[key]["rooms"][room][field]
                )
    with pytest.raises(Invalid, match="^ft122_rooms$"):
        replay._verify_block(panel, "trace", keys, body, raw)


def test_summary_from_both_real_receipt_formats_keeps_pairs_and_runs_separate(
    panel, monkeypatch
):
    # Pair positions are fixture roles only, unrelated to historical outcomes.
    controls = {
        k.rsplit("-", 1)[0]: k
        for k in sample.ft68._keys(panel)
        if panel[0][k]["request"] is False
    }
    keys = list(controls.values())[:10]
    monkeypatch.setattr(replay, "PAIRS", tuple(zip(keys[::2], keys[1::2], strict=True)))
    batches = replay._schedule(panel)
    by_tag = {}
    for tag, arm, reverse in replay.RUNS:
        rows = [
            sample._record(panel, k, {0: (), 1: (1, 2), 3: (2, 1)}.get(i, (1,)))
            for i, k in enumerate(keys)
        ]
        for row in rows:
            for cmd in row["commands"]:
                cmd["kind"] = 1
        rows[0]["audio"]["rooms"][2].update(
            inferred=0, wake_us=[], frames_complete=False
        )
        rows[1]["commands"][0]["kind"] = 5
        rows[2]["commands"].clear()  # Published, but no subscriber receipt.
        rows[3]["commands"][1]["kind"] = 5
        if reverse:
            rows[4]["commands"][0]["kind"] = 5
        sample._add(rows[0], 1, "provisional", "primary_active", "primary_active")
        sample._add(rows[0], 1, "arbitration", "claim_expired")
        sample._add(rows[0], 0, "secondary_verification", "worker_timeout")
        sample._add(rows[2], 0, "secondary_verification", "worker_timeout")
        if tag == "br":
            sample._add(rows[5], 3, "standby", "reserve_expired")
        if arm == "original":
            for row in rows:
                del row["audio"]["ft122"]
        order, body = batches[tag]
        raw = b"".join(map(encode, rows[::-1] if reverse else rows))
        block = replay._verify_block(panel, arm, order, body, raw)
        assert list(block) == order
        assert block[keys[3]]["first_secondary"] is False
        by_tag[tag] = block

    summary = replay._summary(by_tag)
    assert set(summary) == {"lost", "retained"}
    for tag, arm, reverse in replay.RUNS:
        traced = arm == "trace"
        assert summary["lost"][tag] == dict(
            n=5,
            no_receipt=2,
            multiple=0,
            first_secondary=int(reverse),
            publication_mismatch=1,
            incomplete=1,
            drops=5,
            causes=[
                ["escritorio", "secondary_verification", "worker_timeout", 2],
                ["living", "arbitration", "claim_expired", 1],
                ["living", "provisional", "primary_active", 2],
            ]
            if traced
            else None,
        )
        causes = [["hall", "standby", "reserve_expired", 1]] if tag == "br" else []
        assert summary["retained"][tag] == dict(
            n=5,
            no_receipt=0,
            multiple=2,
            first_secondary=1,
            publication_mismatch=0,
            incomplete=0,
            drops=len(causes),
            causes=causes if traced else None,
        )
