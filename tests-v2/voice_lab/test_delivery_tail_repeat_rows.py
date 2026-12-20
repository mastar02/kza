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
    assert a["commands"] == c["commands"] == 0
    assert (
        "publication_mismatch" in c["warnings"]
        and "publication_mismatch" not in a["warnings"]
    )
    with pytest.raises(Invalid):
        replay._verify_block(panel, "original", keys, body, raw)
    with pytest.raises(Invalid):
        replay._verify_block(
            panel, "trace", keys, body, raw.replace(b"worker_timeout", b"not-a-cause")
        )
    for r in first, multi, missing:
        r["audio"].pop("ft122")
    raw = b"".join(map(encode, (first, multi, missing)))
    before = replay._verify_block(panel, "original", keys, body, raw)
    assert before[keys[0]]["rooms"]["escritorio"]["drops"] is None
    assert before[keys[0]]["rooms"]["escritorio"]["dropped"] == 1
    with pytest.raises(Invalid):
        replay._verify_block(panel, "trace", keys, body, raw)
