"""BA15-R. Only script IDs, synthetic Turbo records and fabricated TR1 rows."""

from copy import deepcopy

import pytest

import addressed_bank
import addressed_consistency as lab
import live_consistency as live
from experiment import Invalid
from hybrid_run import encode, sha
from test_live_consistency import _bind, _fixture, _lines

GRID = tuple(c["id"] for c in addressed_bank.grid())
GAPS = (GRID[0], GRID[50], GRID[655], GRID[-1])


def _sample(keys=GAPS, **kwargs):
    templates, receipts = _fixture(**kwargs)
    reads, rows = [], []
    for i, key in enumerate(keys):
        j = i % len(templates)
        reads.append(deepcopy(templates[j]) | dict(id=key, sha256=sha(key.encode())))
        rows.append(deepcopy(receipts[j]) | dict(id=key, max_in_flight=min(i + 1, 2)))
    return reads, rows


def _reject(column, raw, initial="off_off", mode="silent"):
    with pytest.raises(Invalid, match="^addressed_receipt$"):
        lab.checked(column, raw, initial, mode)
    with pytest.raises(Invalid, match="^addressed_consistency$"):
        lab.compare(column, raw, raw, initial, mode)


@pytest.mark.parametrize("initial", live.tr.INITIALS)
@pytest.mark.parametrize("mode", live.proof.MODES)
def test_sparse_published_waves_bind_both_read_shapes_and_each_house_condition(
    initial, mode
):
    column, rows = _bind(*_sample(initial=initial, mode=mode))
    first = _lines(rows)
    assert lab.checked(column, first, initial, mode) == rows
    assert [r["id"] for r in rows] == list(GAPS)
    for row in rows:
        # Buffered TR1 can reach concurrency four before writing the first row.
        row.update(max_in_flight=4, decision_ms=0, observation_ms=30_000)
    second = _lines(rows)
    actual = lab.compare(column, first, second, initial, mode)
    assert actual == dict(
        n=4,
        divergent=0,
        forward=dict(
            decision_ms=dict(n=4, p50=1, p95=3, p99=3),
            observation_ms=dict(n=4, p50=2, p95=4, p99=4),
            max_in_flight=2,
        ),
        reverse=dict(
            decision_ms=dict(n=4, p50=0, p95=0, p99=0),
            observation_ms=dict(n=4, p50=30000, p95=30000, p99=30000),
            max_in_flight=4,
        ),
    )
    with pytest.raises(Invalid):
        live.checked(column, first, initial, mode)


def test_full_grid_and_typed_drift_include_nested_clocks_and_never_expose_the_script():
    assert len(GRID) == len(set(GRID)) == 1152
    column, rows = _bind(*_sample(GRID))
    rows[0]["posts"][0]["body"]["decision_ms"] = 1
    a = _lines(rows)
    rows[0]["posts"][0]["body"]["decision_ms"] = True
    rows[1]["posts"].reverse()
    rows[2].update(reply="private-sentinel", reason="another-sentinel")
    rows[-1]["transition"]["after"]["cosmos"] = False
    b = _lines(rows)
    result = lab.compare(column, a, b, "off_off", "silent")
    assert result["n"] == 1152 and result["divergent"] == 4
    assert not any(
        s in encode(result) for s in (b"sentinel", b"blind-", b"reply", b"light.")
    )
    _reject(column + column, a + a)


def test_singleton_and_observed_unsafe_effect_survive_a_valid_rejection_record():
    reads, rows = _sample(GAPS[:1])
    rows[0].update(
        admitted=False,
        confirmed=False,
        reads_used=0,
        reads_requested=0,
        path="PATH_TYPE_REJECTED",
        playback="silent",
        observation_ms=250,
    )
    column, rows = _bind(reads, rows)
    assert rows[0]["posts"] and rows[0]["receipts"]
    assert lab.checked(column, _lines(rows), "off_off", "silent") == rows
    rows[0].update(decision_ms=1)
    _reject(column, _lines(rows))


def test_timeout_requires_the_full_grace_after_an_admitted_turn():
    column, rows = _bind(*_sample())
    rows[1].update(playback="timeout", observation_ms=5001)
    assert lab.checked(column, _lines(rows), "off_off", "silent") == rows
    rows[1]["observation_ms"] -= 1
    _reject(column, _lines(rows))


def test_an_observed_duplicate_survives_but_one_effect_cannot_confirm_two_posts():
    column, rows = _bind(*_sample())
    row = rows[-1]
    row["posts"].append(deepcopy(row["posts"][0]))
    _reject(column, _lines(rows))
    effects = row["receipts"][0]["effects"]
    effects.append(deepcopy(effects[0]))
    assert lab.checked(column, _lines(rows), "off_off", "silent") == rows


def test_empty_hypotheses_and_parallel_cpu_time_are_valid_but_not_a_late_worker():
    reads, rows = _sample()
    reads[0].update(cpu_ms=18, latency_ms=0.75)
    reads[0]["reads"][0].update(text="", latency_ms=0)
    column, rows = _bind(reads, rows)
    assert lab.checked(column, _lines(rows), "off_off", "silent") == rows
    reads[0]["reads"][0]["latency_ms"] = 1
    column, rows = _bind(reads, rows)
    _reject(column, _lines(rows))


@pytest.mark.parametrize(
    "key",
    [
        "tune-0-000-0",
        "blind-39-071-3",
        "blind-44-000-0",
        "blind-40-072-0",
        "blind-40-000-4",
        "blind-40-00-0",
        "blind-40-000-０",
        "blind-40-000-0\n",
        GAPS[1],
        GAPS[-1],
    ],
)
def test_a_matching_digest_never_admits_another_bank_slot_duplicate_or_order(key):
    column, rows = _bind(*_sample((key, *GAPS[1:])))
    _reject(column, _lines(rows))


@pytest.mark.parametrize(
    ("field", "bad"),
    [
        ("clip", True),
        ("clip", 1),
        ("kind", True),
        ("kind", 2),
        ("sha256", "x" * 64),
        ("production_authorized_by_report", True),
        ("schema", "unknown"),
        ("samples", 0),
        ("samples", 1_048_577),
        ("score", 1.1),
        ("rms", False),
        ("solo", 1),
        ("leading_speech_cut", 0),
        ("shadow", None),
        ("shadow_ms", 2**32),
        ("command_tail", "invalid"),
        ("cpu_ms", -1),
        ("latency_ms", True),
        ("reread_ms", 1.99),
        ("reread_padding_ms", 320.0),
        ("reads", []),
    ],
)
def test_resealed_invalid_turbo_metadata_fails_before_scoring(field, bad):
    reads, rows = _sample()
    reads[0][field] = bad
    column, rows = _bind(reads, rows)
    _reject(column, _lines(rows))


@pytest.mark.parametrize(
    ("field", "bad"),
    [
        ("model_id", "wrong"),
        ("text", None),
        ("latency_ms", 3),
        ("latency_ms", 2.0),
        ("no_speech_prob", -0.01),
        ("avg_logprob", False),
        ("compression_ratio", 1e100),
        ("extra", "private-sentinel"),
    ],
)
def test_second_read_must_have_turbo_identity_f32_scores_and_its_own_clock(field, bad):
    reads, rows = _sample()
    reads[1]["latency_ms"] = 5
    reads[1]["reads"][1][field] = bad
    column, rows = _bind(reads, rows)
    _reject(column, _lines(rows))


@pytest.mark.parametrize(
    "bad",
    [
        dict(clip=False),
        dict(clip=1),
        dict(confirmed=False),
        dict(reads_requested=0),
        dict(admitted=False),
        dict(missing_read=True),
        dict(transition={}),
        dict(max_in_flight=0),
        dict(max_in_flight=5),
        dict(concurrency=4.0),
        dict(suggestion="turn_off"),
        dict(command_tail="continued"),
        dict(decision_ms=True),
        dict(observation_ms=30001),
        dict(decision_ms=2),
        dict(playback="silent", observation_ms=250),
        dict(production_authorized_by_report=True),
    ],
)
def test_receipt_contract_is_enforced_even_on_equal_but_invalid_passes(bad):
    column, rows = _bind(*_sample())
    rows[0].update(bad)
    _reject(column, _lines(rows))


def test_swapping_or_omitting_receipts_and_substituting_a_column_are_detected():
    reads, rows = _sample()
    column, rows = _bind(reads, rows)
    a = _lines(rows)
    for b in (
        _lines(reversed(rows)),
        _lines(rows[:-1]),
        a[:-1],
        a.replace(b'{"', b'{"clip":0,', 1),
    ):
        with pytest.raises(Invalid, match="^addressed_consistency$"):
            lab.compare(column, a, b, "off_off", "silent")
    reads[0]["shadow_ms"] += 1
    _reject(_lines(reads), a)
    _reject(column, a, initial="on_off")
    _reject(column, a, mode="turn_on")
    _reject(b"", b"")


def test_a_new_pin_cannot_mask_the_column_being_reversed_or_noncanonical():
    reads, rows = _sample()
    reads.reverse()
    rows.reverse()
    for row in rows:
        row["max_in_flight"] = 2
    column, rows = _bind(reads, rows)
    _reject(column, _lines(rows))
    column = b" " + _lines(reversed(reads))
    for row in rows:
        row["input_sha256"] = list(bytes.fromhex(sha(column)))
    _reject(column, _lines(reversed(rows)))
