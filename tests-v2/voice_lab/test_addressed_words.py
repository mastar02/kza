"""Fabricated BA15 events and decoder rows, without audio or a house."""

from copy import deepcopy

import pytest

import addressed_bank as bank
import addressed_words as lab
from experiment import Invalid
from hybrid_run import encode, sha
from test_bridge_admission import event, turbo
from test_bridge_proof import S


def _case(c):
    return c | dict(
        onset=38400 + 320 * (c["seed"] % 4),
        end=50 * S,
        samples=116 * S,
        clipped=0,
        sha256=sha(c["id"].encode()),
    )


def _stream(cases, choices):
    events, reads = {}, []
    for k, case in cases.items():
        entry = event(case, "ordinary" if k in choices else "unpublished", "current")
        entry["frames"] = case["samples"] // S
        entry["trace"].extend(
            [entry["trace"][0]] * (entry["frames"] - len(entry["trace"]))
        )
        events[k] = entry
        if k in choices:
            row = turbo(case, entry["clips"][0])
            row.update(latency_ms=len(reads) + 2, reread_ms=(len(reads) + 2) * 3)
            for read, text in zip(row["reads"], choices[k], strict=True):
                if text is not None:
                    read["text"] = text
            reads.append(row)
    return events, reads


@pytest.fixture(scope="module")
def cases():
    return {c["id"]: _case(c) for c in bank.grid()}


@pytest.fixture(scope="module")
def inputs(cases):
    events, reads = {}, {}
    off = "¡NEXA! apaga, la luz."
    sparse = {
        "blind-40-000-0": (off, off),
        "blind-40-000-1": ("", off),
        "blind-40-000-2": ("Apagá la luz", "Nexia, apagá la luz"),
        "blind-40-012-0": ("Nexa, apagues la luz", None),
        "blind-40-024-0": (off + " CANCELÁ", None),
        "blind-40-024-1": (off + " no", None),
        "blind-40-024-2": ("", off + " no, cancela"),
        "blind-40-036-0": (off, None),
        "blind-40-048-0": (off, None),
        "blind-40-060-0": ("CANARY-WORD", None),
    }
    events["current"], reads["current"] = _stream(cases, sparse)
    events["current"]["blind-40-048-0"]["detected"] = 2
    events["observe"], reads["observe"] = _stream(
        cases, dict.fromkeys(cases, (None, None))
    )
    events["veto"], reads["veto"] = _stream(cases, {})
    return events, reads


@pytest.fixture(scope="module")
def result(cases, inputs):
    events, reads = inputs
    before = sha(encode(reads))
    report = lab.summarize(cases, events, reads)
    assert sha(encode(reads)) == before
    return report


def test_observed_empty_counts_once_but_unpublished_has_no_latency(result):
    literal = result["arms"]["current"]["off_literal"]
    assert (literal["n"], literal["published"], literal["unpublished"]) == (16, 3, 13)
    first, second = literal["first"], literal["reread_320"]
    assert first["empty"] == 1 and second["empty"] == 0
    assert first["recognition_ms"] == dict(n=3, p50=3, p95=4, p99=4)
    assert second["recognition_ms"] == dict(n=3, p50=9, p95=12, p99=12)
    for r, errors, pct, hits in ((first, 5, 41.67, 1), (second, 1, 8.33, 2)):
        delivered = r["delivered"]
        assert delivered["word_errors"] == errors and delivered["reference_words"] == 12
        assert delivered["n"] == 3 and delivered["wer_pct"] == pct
        assert delivered["initial_nexa"] == delivered["exact"] == hits
        total = r["all"]
        assert total["n"] == 16 and total["reference_words"] == 64
        assert total["exact"] == hits and total["word_errors"] == 52 + errors
        assert total["wer_pct"] == round((52 + errors) * 100 / 64, 2)
    for name in ("first", "reread_320"):
        absent = result["arms"]["veto"]["all"][name]
        assert (
            absent["all"]["wer_pct"] == 100 and absent["delivered"]["wer_pct"] is None
        )
        assert (
            absent["delivered"]["n"]
            == absent["delivered"]["word_errors"]
            == absent["empty"]
            == 0
        )
        assert absent["recognition_ms"] == dict(n=0, p50=None, p95=None, p99=None)


def test_negation_and_cancellation_are_independent_even_when_one_survives(result):
    groups = result["strata"]["current"]["category"]
    cancelled = groups["cancelled"]["first"]["delivered"]
    assert cancelled["reference_no"] == cancelled["reference_cancela"] == 3
    assert cancelled["lost_no"] == cancelled["lost_cancela"] == 2
    assert cancelled["lost_both"] == 1 and cancelled["lost_either"] == 3
    assert groups["negated"]["first"]["delivered"]["lost_no"] == 1
    assert groups["negated"]["first"]["delivered"]["lost_cancela"] == 0
    item = result["arms"]["current"]["addressed_controls"]
    assert item["first"]["delivered"]["lost_either"] == 4
    assert item["reread_320"]["delivered"]["lost_either"] == 0
    assert item["reread_320"]["all"]["lost_either"] == 384 - 4


def test_unaddressed_hour_counts_each_activation_including_repeated_wakes(result):
    current = result["arms"]["current"]
    other = current["unaddressed_controls"]
    assert other["first"]["delivered"]["initial_nexa_without_address"] == 2
    assert other["reread_320"]["delivered"]["initial_nexa_without_address"] == 0
    assert other["published"] == other["detected_waves"] == 3
    hours = 576 * 116 * 0.08 / 3600
    assert (
        other["nonaddressed"]
        == current["all"]["nonaddressed"]
        == dict(
            n=576,
            samples=576 * 116 * S,
            hours=round(hours, 5),
            wakes=4,
            wakes_per_hour=round(4 / hours, 3),
            published=3,
            publications_per_hour=round(3 / hours, 3),
        )
    )
    assert current["addressed_controls"]["nonaddressed"]["wakes_per_hour"] is None
    assert result["arms"]["veto"]["controls"]["nonaddressed"]["wakes_per_hour"] == 0


def test_balanced_grid_closes_by_category_voice_and_profile_without_identifiers(result):
    assert result["waves"] == 1152 and result["synthetic_only"] is True
    for flag in (
        "independent_validation",
        "production_authorized_by_report",
        "physical_actions_measured",
        "internal_checks_measured",
    ):
        assert result[flag] is False
    totals = result["arms"]["observe"]
    for name, n in dict(
        all=1152,
        requests=192,
        actions=160,
        queries=32,
        local_off=64,
        off_literal=16,
        controls=960,
    ).items():
        assert totals[name]["published"] == n
        for r in ("first", "reread_320"):
            assert totals[name][r]["all"] == totals[name][r]["delivered"]
            assert totals[name][r]["all"]["exact"] == n
            assert totals[name][r]["all"]["wer_pct"] == 0
    for arm, groups in result["strata"].items():
        assert set(groups["category"]) == set(bank.CATEGORIES)
        assert all(c["n"] == 192 for c in groups["category"].values())
        for dimension in ("voice", "profile"):
            cells = groups[dimension]
            assert len(cells) == 4
            for cohort, n in (("requests", 48), ("local_off", 16), ("off_literal", 4)):
                assert all(c[cohort]["n"] == n for c in cells.values())
                assert (
                    sum(c[cohort]["published"] for c in cells.values())
                    == result["arms"][arm][cohort]["published"]
                )
    raw = encode(result)
    assert len(raw) < 2 * 1024 * 1024
    assert all(
        token not in raw
        for token in (b"CANARY", b"blind-", b"Nexa", b"la luz", b"es_AR-", b"sha256")
    )


@pytest.mark.parametrize(
    "change", ["script", "label", "omit", "order", "duplicate", "arms", "clock"]
)
def test_incomplete_or_relabelled_grid_cannot_be_scored(cases, inputs, change):
    events, reads = map(dict, inputs)
    grid = cases.copy()
    key, other = list(cases)[-2:]
    if change == "script":
        # Same invocation, category and shape. Only the script seal differs.
        grid[key] = grid[key] | dict(text=grid[key]["text"] + " CANARY")
    elif change == "label":
        grid[key] = grid[key] | dict(pair=False)
    elif change == "omit":
        grid.pop(key)
    elif change == "order":
        grid[key] = grid.pop(key)
        # Match event order without depending on the ASR row order check.
        events = dict.fromkeys(events, {k: events["veto"][k] for k in grid})
        reads = {arm: [] for arm in reads}
    elif change == "duplicate":
        # Keep the digest consistent across all three inputs. The duplicate
        # reference alone must still invalidate an otherwise valid grid.
        replacement = dict(sha256=grid[other]["sha256"])
        grid[key] = grid[key] | replacement
        for arm in events:
            events[arm] = events[arm] | {key: events[arm][key] | replacement}
            reads[arm] = [r | replacement if r["id"] == key else r for r in reads[arm]]
    elif change == "arms":
        reads.pop("observe")
    else:
        reads["current"] = reads["current"].copy()
        reads["current"][0] = reads["current"][0] | dict(latency_ms=float("nan"))
    with pytest.raises(Invalid, match="^addressed_words$"):
        lab.summarize(grid, events, reads)


def test_binding_rejects_an_extra_clip_wrong_event_or_changed_decoder(cases):
    # Small authentic-shaped slice exercises the binding independently of
    # the grid check. Every mutation starts from exactly the same valid rows.
    key, other = list(cases)[:2]
    sample = {k: cases[k] for k in (key, other)}
    baseline = _stream(sample, dict.fromkeys(sample, (None, None)))
    assert list(lab._column(sample, *baseline)) == [key, other]
    for mutate in (
        lambda e, r: e[key].update(id=other),
        lambda e, r: e.update({key: e.pop(key)}),
        lambda e, r: e[key].update(selected=0),
        lambda e, r: e[key]["clips"].append(e[key]["clips"][0]),
        lambda e, r: e[key]["clips"][0].update(start=0),
        lambda e, r: e[key]["clips"][0].update(shadow="CANARY"),
        lambda e, r: e[key]["clips"][0].update(shadow_ms=42),
        lambda e, r: r.pop(),
        lambda e, r: r.reverse(),
        lambda e, r: r.append(r[0]),
        lambda e, r: r[1].update(id=key),
        lambda e, r: r[0].update(clip=False),
        lambda e, r: r[0].update(sha256=sample[other]["sha256"]),
        lambda e, r: r[0].update(reread_padding_ms=0),
        lambda e, r: r[0]["reads"].pop(),
        lambda e, r: r[0]["reads"][0].update(text=None),
        lambda e, r: r[0]["reads"][1].update(latency_ms=99),
    ):
        events, rows = deepcopy(baseline)
        mutate(events, rows)
        with pytest.raises(Invalid):
            lab._column(sample, events, rows)
