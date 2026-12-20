"""VN99. Test the final paired report with fictional decoder output."""

from copy import deepcopy
import json

import pytest

from experiment import Invalid
import fresh_transfer as lab
from hybrid_run import encode, sha
import test_fresh_proposals as dummy

cases, observations, bank = dummy.cases, dummy.observations, dummy.bank
A, B, C = "1" * 64, "2" * 64, "3" * 64


@pytest.fixture()
def scoring(tmp_path, monkeypatch, bank):
    root = tmp_path.resolve()
    root.chmod(0o700)
    binary = root / "dummy"
    # deepcopy of an immutable NumPy array makes it writeable.
    slots = bank[0]
    layout, overlap, keys, passes, outcomes = deepcopy(bank[1:])
    binding = lab.intervals._Scope((slots, None, None, None))
    binding.anchor = (root, A)
    binding.binding = b"fixed"
    source = {"git": "9" * 40}
    n = len(keys)
    evidence = dict(
        baseline=A,
        encoder=B,
        source=source,
        order=lab._digest(keys),
        layout=lab._digest(layout),
        overlap=lab._digest(overlap),
        ledger=C,
        metrics=dict(
            ledger=C,
            signals=n,
            rows=n * 6,
            between_orders={
                a: dict(tokens=0, ended=0, text=0) for a in lab.decoder.ARMS
            },
        ),
    )
    seal = lab._digest(evidence)
    calls = []

    def read(r, a, b, c):
        assert (r, a, b, c) == (root, A, B, seal)
        calls.append("reads")
        return keys, passes, evidence

    def inspect(r, x, pin, k, p):
        assert (r, x, pin) == (root, binary, lab.BINARY)
        assert (k, p) == (keys, passes)
        calls.append("routes")
        return outcomes

    monkeypatch.setattr(lab.project, "_source", lambda: source.copy())
    monkeypatch.setattr(lab.reader, "verified", read)
    monkeypatch.setattr(lab.router, "inspect", inspect)
    monkeypatch.setattr(lab.intervals, "scope", lambda r, a: binding)
    monkeypatch.setattr(lab.intervals, "inputs", lambda r, s: (None, layout, overlap))
    monkeypatch.setattr(lab.intervals, "_anchor", lambda r, a: (r, a))
    monkeypatch.setattr(lab.intervals, "_binding", lambda s: b"fixed")
    monkeypatch.setattr(lab.enc, "_catalog", lambda *args: keys)
    return (root, binary, A, B, seal), calls, binding, evidence


def test_combined_evidence_keeps_every_unread_position_and_rebuilds(scoring, capsys):
    args, calls, _, _ = scoring
    cmd = list(map(str, args))
    first = lab.run(*args)
    file = args[0] / lab.OUT / lab.onset.SUMMARY
    blob = file.read_bytes()
    pin = sha(blob)
    assert first == pin
    d = json.loads(blob)
    assert d["results_are_proposals"] and not d["room_labels"]
    assert d["physical_actions_measured"] is d["independent_validation"] is False
    assert d["lexical"]["cohorts"] == d["proposals"]["cohorts"]
    assert d["lexical"]["cohorts"]["request"] == 768
    assert d["proposals"]["slots"] == 1536
    assert str(args[0]).encode() not in blob and b"Nexa" not in blob
    assert lab.main(cmd + ["--verify", pin]) == 0
    assert capsys.readouterr() == (pin + "\n", "")
    assert calls == ["reads", "routes"] * 2
    for extra in ([], ["--verify", pin, "--verify", pin], ["--verify", C]):
        assert lab.main(cmd + extra) == 1
        assert capsys.readouterr() == ("", "vn99_invalid\n")
    data = encode(dict(d, production_authorized_by_report=True))
    file.write_bytes(data)
    with pytest.raises(Invalid):
        lab.run(*args, verify=sha(data))
    assert file.read_bytes() == data


@pytest.mark.parametrize(
    "bad",
    [
        "report",
        "seal",
        "evidence",
        "readers",
        "codes",
        "anchors",
        "inputs",
        "source",
        "n",
        "eos",
        "truncated",
        "typed",
        "read_counts",
        "policy",
    ],
)
def test_no_summary_on_input_or_count_drift(scoring, monkeypatch, bad):
    args, calls, binding, evidence = scoring
    args = list(args)
    if bad == "report":
        args.append(C)
    if bad == "seal":
        args[2] = False
    if bad == "evidence":
        evidence["baseline"] = C
    if bad == "anchors":
        binding.anchor = None
    if bad == "inputs":
        binding.binding = b"drift"
    if bad == "source":
        monkeypatch.setattr(lab.project, "_source", lambda: {})
    report = lab.typed.report

    def tamper(*a):
        doc = report(*a)
        if bad == "readers":
            a[4]["forward"]["base"][0] = ("changed", True)
        if bad == "codes":
            a[5].clear()
        if bad == "n":
            doc["cohorts"]["control"] -= 1
        if bad == "eos":
            doc["between_orders"]["base"]["ended"] += 1
        if bad == "typed":
            doc["forward"]["by_view"]["native"]["wla2"]["control"]["partial"]["n"] += 1
        if bad == "policy":
            doc["physical_actions_measured"] = True
        if bad in ("read_counts", "truncated"):
            flag = "read" if bad == "read_counts" else "truncated"
            doc["reverse"]["by_view"]["pause"]["base"]["request"]["all"][flag] += 1
        return doc

    monkeypatch.setattr(lab.typed, "report", tamper)
    with pytest.raises(Invalid):
        lab.run(*args)
    if bad in ("seal", "report"):
        assert not calls
    assert not (args[0] / lab.OUT).exists()
