"""WLA5 provenance, order invariance and negative publication tests."""

from importlib import import_module
from unittest.mock import patch
import pytest

from experiment import Invalid
from hybrid_run import encode, sha

pytest.importorskip("numpy")
lab = import_module("whisper_rival_run")


def compare(reads=("first", "first"), decoder=(), mismatch=False, block=False):
    reports = [
        {"index": 1, "blocked_by": {"contrast": ["lexical"], "anchor": []}},
        {
            "index": 2 if mismatch else 1,
            "blocked_by": {
                "contrast": ["lexical"],
                "anchor": ["partial_changed"] if block else [],
            },
        },
    ]
    with patch.object(lab.score, "summarize", side_effect=reports) as score:
        out = lab._score(
            object(),
            dict(zip(lab.acoustic.ORDERS, reads, strict=True)),
            {"blocked_by": list(decoder)},
            [],
            [],
        )
    assert [call.kwargs["reverse"] for call in score.call_args_list] == [False, True]
    return out


def test_hypothetical_arm_never_controls_primary():
    out = compare()
    assert out["primary"] == "anchor"
    assert out["blocked_by"] == {"anchor": [], "contrast": ["lexical"]}
    assert out["discard"] is False


@pytest.mark.parametrize(
    "kwargs,reason",
    [
        (dict(reads=("first", "other")), "read_order"),
        (dict(decoder=("incomplete",)), "incomplete"),
        (dict(mismatch=True), "score_order"),
        (dict(block=True), "partial_changed"),
    ],
)
def test_cannot_select_a_convenient_order(kwargs, reason):
    out = compare(**kwargs)
    assert out["discard"] and reason in out["blocked_by"]["anchor"]


@pytest.mark.parametrize(
    "value", [b"a" * 64, False, None, "", "x" * 64, "A" * 64, "1" * 63]
)
def test_invalid_cache_seal_never_calls_a_reader(value):
    with patch.object(lab, "_source") as source:
        with pytest.raises(Invalid, match="wla5_seals"):
            lab.evaluate(None, value)
        source.assert_not_called()


def test_saved_comparison_is_not_replaced(tmp_path):
    tmp_path.chmod(0o700)
    body = encode(dict(synthetic_only=True))
    pin = lab._seal(tmp_path, body, None)
    assert pin == sha(body)
    assert lab._seal(tmp_path, body, pin) == pin
    with pytest.raises((Invalid, FileExistsError)):
        lab._seal(tmp_path, body, None)
    with pytest.raises(Invalid):
        lab._seal(tmp_path, b"{}", pin)
    output = tmp_path / lab.REPORT / lab.prior.INDEX
    output.write_bytes(b"{}")
    with pytest.raises(Invalid):
        lab._seal(tmp_path, body, pin)
