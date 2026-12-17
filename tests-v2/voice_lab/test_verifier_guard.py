"""VT4-C. The control must match native VT3 publications in both orders."""

import pytest
import verifier_guard as guard
import test_verifier_rooms as fixtures
from experiment import Invalid

sample = fixtures.sample


def compare(sample, change=None):
    events, rows = sample
    tagged = {
        o: [dict(r, prefix_waits=0) for r in rows[o, 4]] for o in ("forward", "reverse")
    }
    baseline = fixtures.encode(rows)
    if change:
        change(tagged)
    return guard.summarize(events, baseline, fixtures.encode(tagged))


def test_control_has_no_wait_and_matches_the_same_wave_in_either_order(sample):
    out = compare(sample)
    assert out["blocked_by"] == []
    for order in ("forward", "reverse"):
        all_rows = out["paired"][order]["all"]
        assert all_rows["vs_four"]["matched"] == 129
        assert all_rows["vs_four"]["delivery_us"]["equal"] == 129
        assert all_rows["vs_one"]["delivery_us"]["faster"] == 129
        assert all_rows["exact"] == 129
        assert all_rows["waits"] == all_rows["delayed"] == 0


@pytest.mark.parametrize("n", [None, False, True, 1.0, "0", -1, 2, 2**64])
def test_invalid_waits_do_not_look_like_a_clear_prefix(sample, n):
    with pytest.raises(Invalid):
        compare(sample, lambda g: g["reverse"][0].update(prefix_waits=n))


def test_even_one_wait_is_visible_before_percentiles(sample):
    out = compare(sample, lambda g: g["reverse"][0].update(prefix_waits=1))
    assert out["blocked_by"] == ["reverse_unexpected_wait"]
    assert out["paired"]["reverse"]["all"]["waits"] == 1
    assert out["paired"]["reverse"]["all"]["delayed"] == 1


def test_reverse_waits_use_the_original_wave_for_each_cohort(sample):
    def change(g):
        # Original cases 20 and 22 are both in the four SF2 losses.
        for i in (-21, -23):
            g["reverse"][i].update(prefix_waits=1)

    out = compare(sample, change)
    rows = out["paired"]["reverse"]
    assert rows["sf2_losses"]["waits"] == rows["sf2_losses"]["delayed"] == 2
    assert rows["other"]["waits"] == rows["other"]["delayed"] == 0
    assert out["paired"]["forward"]["all"]["waits"] == 0


@pytest.mark.parametrize(
    "change",
    [
        lambda g: g["forward"].pop(),
        lambda g: g["reverse"].reverse(),
        lambda g: g.pop("reverse"),
        lambda g: g["forward"][0].pop("prefix_waits"),
        lambda g: g["forward"][0].update(threads=2),
        lambda g: g["forward"][10].update(unknown=True),
    ],
)
def test_rejects_partial_or_wrong_arm(sample, change):
    with pytest.raises(Invalid):
        compare(sample, change)


def test_missing_and_selection_loss_reported_separately(sample):
    out = compare(sample, lambda g: fixtures.lose(g["forward"][0]))
    assert {"forward_missing", "forward_dropped", "forward_incomplete_pairs"} <= set(
        out["blocked_by"]
    )
    assert out["paired"]["forward"]["all"]["vs_four"]["lost"] == 1


def test_slower_tail_cannot_hide_behind_an_unchanged_p95(sample):
    def change(g):
        for row in g["reverse"][:2]:
            row["clips"][0]["received_us"] += 800000

    out = compare(sample, change)
    assert "reverse_delivery_us_p99_regression" in out["blocked_by"]
    assert "reverse_delivery_us_p95_insufficient_gain" not in out["blocked_by"]
