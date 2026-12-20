"""Offline replay authentication with two fabricated PCM keys and three deliveries."""

from copy import deepcopy
from unittest.mock import patch

import pytest

import delivery_replay as r
from experiment import Invalid
import test_delivery_reads as source

demo = source.demo


def test_reader_source_accepts_only_the_exact_additions_to_the_fj2_registry(
    monkeypatch,
):
    monkeypatch.setattr(r.offline.exp, "source", lambda: {"git": "1" * 40})
    current = r.offline._source()
    original = deepcopy(current)
    restored = r._producer_source(current)
    assert current == original
    assert r._digest(restored) == r.SOURCE
    assert restored == r._producer_source(restored)
    assert restored["reader"]["git"] == r.PRODUCER
    assert (
        current["modules"]["journey_pair"]
        == "404db45cddc900f6e5235c8e1147635e697a97a9bce8a59b156dbe2b08dbbce4"
    )
    assert restored["modules"]["journey_pair"] != current["modules"]["journey_pair"]
    for inventory in (current, restored):
        for module in ("journey_pair", "journey_signal", "unlisted"):
            mutation = deepcopy(inventory)
            mutation["modules"][module] = "0" * 64
            with pytest.raises(Invalid, match="ft59i_source"):
                r._producer_source(mutation)


@pytest.fixture
def archive(monkeypatch, demo):
    root, data = demo
    cases, pcm, ledger, _ = data
    version = {"reader": {"git": r.PRODUCER}}
    monkeypatch.setattr(r.offline, "_source", lambda: deepcopy(version))
    monkeypatch.setattr(r, "SOURCE", r._digest(version))
    monkeypatch.setattr(r, "LEDGER", r._digest(ledger))
    raw = dict(zip(pcm, ("", "Nexa"), strict=True))
    monkeypatch.setattr(r.native, "load", lambda *_: raw.copy())
    monkeypatch.setattr(r, "ORIGINAL", r._digest(raw))
    col = {
        k: dict(status="ok" if text else "empty", text=text, tokens=None)
        for k, text in raw.items()
    }
    monkeypatch.setattr(r, "SCORE", r._digest(r.offline._score(cases, ledger, col)))
    result = source.measure(pcm)
    result["passes"][1][0]["read"].update(text="Nexa", status="ok")
    with patch.object(r.vd, "_infer", return_value=result):
        pins = {"rnnte": r.offline.run(root, "rnnte")}
    version["reader"]["git"] = "1" * 40
    return root, pins, data, version


def test_exact_same_native_observation_vs_two_orders(archive):
    root, pins, (cases, pcm, ledger, baseline), _ = archive
    with (
        patch.object(r.vd, "_infer") as infer,
        patch.object(r.vd, "_runtime") as runtime,
    ):
        a, b, c, d = r.load(root, pins)
        infer.assert_not_called()
        runtime.assert_not_called()
    assert list(a.items()) == list(cases.items()) and b == ledger and c == baseline
    assert list(d) == ["turbo", "rnnte"]
    assert d["turbo"][0] is d["turbo"][1]
    assert d["rnnte"][0] != d["rnnte"][1]
    assert d["turbo"][0] == d["rnnte"][1]
    assert list(d["rnnte"][1]) == list(pcm)
    assert d["turbo"][0][next(iter(pcm))]["status"] == "empty"


@pytest.mark.parametrize(
    "issue",
    [
        "source",
        "version",
        "ledger",
        "original",
        "score",
        "baseline",
        "empty",
        "unplanned",
        "repeated",
        "pinned",
        "context",
        "passes",
        "aggregate",
        "bad_read",
        "late_read",
        "order",
        "foreign",
    ],
)
def test_resealed_or_drifting_inputs_never_rescue_a_read(archive, issue, monkeypatch):
    root, pins, (cases, pcm, ledger, baseline), version = archive
    folder = root / "ft59r-rnnte"
    if issue == "source":
        version["reader"]["other"] = "unexpected"
    if issue == "version":
        versions = iter([version, {"reader": {"git": r.PRODUCER}}])
        monkeypatch.setattr(r.offline, "_source", lambda: next(versions))
    if issue in ("original", "ledger", "score"):
        monkeypatch.setattr(r, issue.upper(), "b" * 64)
    if issue == "baseline":
        baseline.clear()
    if issue == "empty":
        pins.clear()
    if issue == "unplanned":
        pins["turbo"] = pins.pop("rnnte")
    if issue == "repeated":
        pins["cohere"] = pins["rnnte"]
    if issue == "pinned":
        pins["rnnte"] = "a" * 64
    if issue == "context":
        monkeypatch.setattr(r.offline, "CONTEXT", {"rnnte": "b" * 64})
    if issue == "passes":
        (folder / "passes.json").write_bytes(b"{}")
    if issue == "aggregate":
        (folder / "reverse.json").write_bytes(b"{}")
    if issue == "bad_read":
        monkeypatch.setattr(r.native, "load", lambda *_: dict.fromkeys(pcm, "dummy"))
    if issue == "late_read":
        raw = r.native.load()
        it = iter((raw, dict.fromkeys(pcm, "dummy")))
        monkeypatch.setattr(r.native, "load", lambda *_: next(it))
    if issue == "order":
        raw = r.native.load()
        monkeypatch.setattr(r.native, "load", lambda *_: dict(reversed(raw.items())))
    if issue == "foreign":
        (folder / "new").touch()
    with pytest.raises(Invalid) as exc:
        r.load(root, pins)
    assert "dummy" not in str(exc.value)
