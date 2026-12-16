"""AC7-D. Two synthetic passes in memory, with genuine AC7-S receipt checks."""

import json
from copy import deepcopy

import pytest

import profile_effects as effects
import profile_repeat as repeat
from experiment import Invalid
from hybrid_run import encode, sha
from test_profile_effects import FIRST, _matrix, _rewrite

LAST = "on_on-h90-turn_off.jsonl"


@pytest.fixture(scope="module")
def batch():
    with pytest.MonkeyPatch.context() as m:
        yield _matrix("ks2", m)


def _reverse(files):
    # Reverse the schedule and key order, never the deliveries within one file.
    reverse = {}
    for p in reversed(files):
        reverse[p] = {}
        for name in reversed(files[p]):
            raw = files[p][name]
            output = []
            for i, line in enumerate(raw.splitlines()):
                row = json.loads(line)
                row.update(
                    decision_ms=i, observation_ms=i + 7, max_in_flight=min(i + 1, 3)
                )
                output.append(
                    json.dumps(dict(reversed(row.items())), ensure_ascii=False).encode()
                    + b"\n"
                )
            reverse[p][name] = b"".join(output)
    return reverse


def _reject(a, b):
    with pytest.raises(Invalid, match="^ac7_repeat$"):
        repeat.compare(a, b)


def test_scored_passes_equal_except_clocks_and_overlap_with_no_pooling(
    batch, monkeypatch
):
    forward = batch[-1]
    reverse = _reverse(forward)
    anchor = deepcopy((forward, reverse))
    assert effects.summarize(*batch) == effects.summarize(*batch[:-1], reverse)

    def fail(*args, **kwargs):
        raise AssertionError("unexpected file access")

    with monkeypatch.context() as m:
        m.setattr("builtins.open", fail)
        m.setattr("pathlib.Path.open", fail)
        result = repeat.compare(forward, reverse)
    assert (forward, reverse) == anchor
    assert result["suite"] == "ks2" and result["conditions"] == 72
    assert result["synthetic_only"] is True
    assert result["production_authorized_by_report"] is False
    raw = encode(result)
    assert len(raw) < 40 * 1024 and json.loads(raw) == result
    for private in (
        b"Listo",
        b"blind-",
        b"light.",
        b"posts",
        b"input_sha256",
        b"reply",
    ):
        assert private not in raw
    digests = {}
    for p, files in forward.items():
        digests[p] = {}
        assert result["profiles"][p].keys() == files.keys()
        for name, body in files.items():
            record = result["profiles"][p][name]
            n = 9 if "-cur-" in name else 10
            assert record["n"] == n
            assert record["forward"] == dict(
                decision_ms=dict(n=n, p50=1, p95=1, p99=1),
                observation_ms=dict(n=n, p50=3, p95=3, p99=3),
                max_in_flight=4,
            )
            assert record["reverse"] == dict(
                decision_ms=dict(n=n, p50=4, p95=n - 1, p99=n - 1),
                observation_ms=dict(n=n, p50=11, p95=n + 6, p99=n + 6),
                max_in_flight=3,
            )
            rows = []
            for line in body.splitlines():
                row = json.loads(line)
                for k in ("decision_ms", "observation_ms", "max_in_flight"):
                    del row[k]
                rows.append(encode(row))
            expected = digests[p][name] = sha(b"".join(rows))
            assert record["semantic_sha256"] == expected
    assert result["semantic_sha256"] == sha(encode(digests))
    assert (
        repeat.compare(reverse, forward)["semantic_sha256"] == result["semantic_sha256"]
    )


def test_nearest_rank_is_not_interpolated_or_clipped(batch):
    row = json.loads(batch[-1]["neutral"][FIRST].splitlines()[0])
    raw = b"".join(
        encode(
            dict(
                row,
                id=f"blind-{i}",
                decision_ms=i,
                observation_ms=30000 if i == 99 else i,
                max_in_flight=4,
            )
        )
        for i in reversed(range(100))
    )
    timing = repeat._rows(raw, "off_off", "silent")[-1]
    assert (
        timing["decision_ms"]
        == timing["observation_ms"]
        == dict(n=100, p50=49, p95=94, p99=98)
    )


def test_digest_includes_input_sha_even_for_otherwise_identical_decisions(batch):
    a = batch[-1]
    b = deepcopy(a)
    for name, raw in b["peak"].items():
        if "-cur-" in name:
            b["peak"][name] = b"".join(
                encode(dict(json.loads(line), input_sha256=[7] * 32))
                for line in raw.splitlines()
            )
    _reject(a, b)
    x, y = repeat.compare(a, a), repeat.compare(b, b)
    assert x["semantic_sha256"] != y["semantic_sha256"]
    assert (
        x["profiles"]["peak"][FIRST]["semantic_sha256"]
        != y["profiles"]["peak"][FIRST]["semantic_sha256"]
    )
    assert x["profiles"]["peak"][LAST] == y["profiles"]["peak"][LAST]


def _swap_two_singletons(rows):
    # Both slots have the same high-water mark. This reversal alone must
    # fail comparison, even though each individual file remains well formed.
    assert rows[5]["clip"] == rows[8]["clip"] == 0
    assert rows[5]["max_in_flight"] == rows[8]["max_in_flight"]
    rows[5], rows[8] = rows[8], rows[5]


def test_semantic_changes_typed_values_nested_clocks_and_post_order(batch):
    original = batch[-1]
    candidate = deepcopy(original)
    raw = original["neutral"][FIRST]
    for change in (
        lambda rows: rows[0].update(confirmed=1),
        lambda rows: rows[0].update(llm_calls=False),
        lambda rows: rows[0].update(reason="canary"),
        lambda rows: rows[0].update(reply="canary"),
        lambda rows: rows[0]["posts"][0]["body"].update(decision_ms=1),
        lambda rows: rows[0]["transition"]["after"].update(cosmos=True),
        lambda rows: rows[0]["receipts"][0]["effects"][0].update(operation="turn_on"),
        lambda rows: rows[3]["posts"].reverse(),
        lambda rows: rows[3]["receipts"][0]["effects"].reverse(),
        _swap_two_singletons,
        lambda rows: rows.pop(),
    ):
        candidate["neutral"][FIRST] = _rewrite(raw, change)
        _reject(original, candidate)
    candidate = deepcopy(original)
    candidate["hp100"][LAST] = _rewrite(
        candidate["hp100"][LAST], lambda rows: rows[-1].update(path="canary")
    )
    _reject(original, candidate)


def test_invalid_volatile_evidence_and_corrupt_json_rejected_even_if_identical(batch):
    x = deepcopy(batch[-1])
    raw = x["neutral"][FIRST]
    for change in (
        lambda r: r.pop("decision_ms"),
        lambda r: r.update(decision_ms=-1),
        lambda r: r.update(decision_ms=True),
        lambda r: r.update(observation_ms=3.0),
        lambda r: r.update(observation_ms=False),
        lambda r: r.update(observation_ms=0),
        lambda r: r.update(observation_ms=30001),
        lambda r: r.update(max_in_flight=True),
        lambda r: r.update(max_in_flight=0),
        lambda r: r.update(max_in_flight=5),
        lambda r: r.update(max_in_flight=4),  # decreases on row 2
        lambda r: r.update(concurrency=2),
        lambda r: r.update(suggestion="turn_off"),
        lambda r: r.update(clip=False),
        lambda r: r.update(clip=1),
        lambda r: r.update(input_sha256=[False] * 32),
        lambda r: r.update(input_sha256=[7] * 32),
    ):
        x["neutral"][FIRST] = _rewrite(raw, lambda rows: change(rows[0]))
        _reject(batch[-1], x)
        _reject(x, x)
    for malformed in (
        b"",
        raw[:-1],
        bytearray(raw),
        raw + b"\n",
        raw.replace(b'"decision_ms":1', b'"decision_ms":NaN', 1),
        raw.replace(b'"observation_ms":3', b'"observation_ms":1e999', 1),
        raw.replace(b'"clip":0', b'"clip":0,"clip":0', 1),
        raw.replace(b'"light_on":false', b'"light_on":false,"light_on":false', 1),
        _rewrite(raw, lambda rows: rows.__setitem__(1, rows[0])),
    ):
        x["neutral"][FIRST] = malformed
        _reject(x, x)


def test_common_omissions_slot_shuffles_and_mixed_inputs_are_not_a_repeat(batch):
    for change in (
        lambda x: x.pop("hp100"),
        lambda x: x.update(other=x["neutral"]),
        lambda x: x["peak"].pop(LAST),
        lambda x: x["neutral"].update(other=x["peak"][FIRST]),
        lambda x: x["neutral"].update({FIRST: x["neutral"]["on_on-cur-silent.jsonl"]}),
        lambda x: x["neutral"].update({FIRST: x["peak"][FIRST]}),
        lambda x: x["neutral"].update(
            {
                FIRST: _rewrite(
                    x["neutral"][FIRST],
                    _swap_two_singletons,
                )
            }
        ),
    ):
        x = deepcopy(batch[-1])
        change(x)
        _reject(x, x)
    x = deepcopy(batch[-1])
    for files in x.values():
        for name, raw in files.items():
            if "-cur-" in name:
                files[name] = _rewrite(raw, lambda rows: rows.pop())
    _reject(x, x)
