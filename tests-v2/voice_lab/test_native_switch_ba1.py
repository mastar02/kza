"""WT277-BA. Exercise both BA1 seals with invented ramps and inert FT58."""

from copy import deepcopy
import json
import os
from types import SimpleNamespace

import pytest

from experiment import Invalid
from hybrid_run import encode, sha
import native_switch_run as runner
import test_ct2_rescue as sample
import test_ct2_rescue_run as previous
from transfer_router import key

cases, observations, training = sample.cases, sample.observations, sample.training
trial, lab, comparison = previous.trial, previous.lab, previous.comparison
PEER = "Nexa, apagá la luz."
CUT = "fragmento sintético que no llega al lector"


def _matrix(cases, observations, training, monkeypatch):
    _, slots, *_ = sample._ba1(cases, observations, training, monkeypatch)
    off = [
        i
        for i, (c, _, _) in enumerate(slots)
        if c["goal"] == "f02" and c["cohort"] == "reference"
    ]
    control = next(
        i for i, (c, _, _) in enumerate(slots) if c["control"] == "prohibition"
    )
    spans = {i: dict(native=(0, slots[i][1].size, None)) for i in (*off, control)}
    # The old sixth interval still exists, but only as a short view.
    spans[off[5]]["short"] = (0, 34 * sample.F, True)

    def predict(i, view, order, arm):
        if view != "native" or arm == "wla1" or (i == control and order == "forward"):
            return sample.CANARY
        if i == off[1] and arm == "base":
            return sample.ANON
        return sample.OFF

    data = sample._inputs("ba1", slots, spans, training, observations, predict)
    return data, off


@pytest.fixture
def study(request, cases, observations, training, monkeypatch):
    data, off = _matrix(cases, observations, training, monkeypatch)
    _, slots, pcm, layout, _, receipts, _ = data
    # Give the existing WT102 comparison fixture our synthetic inputs before
    # it seals the six tapes. It traps any subsequent attempt to reacquire.
    with monkeypatch.context() as local:
        local.setattr(previous, "design", SimpleNamespace(_ba1=lambda *_: data))
        t = request.getfixturevalue("comparison")
    identity = (((0, 1), dict(runner=t.lab.head)), (), ())
    monkeypatch.setattr(runner, "_source", lambda *_: identity)
    # Add the peer-only receipts to the inert subprocess double. The original
    # comparison must still verify on the exact set of CT2 texts.
    receipts[key(PEER)] = dict(observations["f02"], key=key(PEER))
    receipts[key("")] = sample._blocked("")

    catalog = {c["id"]: c for c, _, _ in slots}
    ledger = dict.fromkeys(catalog)
    columns = {name: {} for name in ("turbo", *runner.peers.REVIEWERS)}
    for i, (case, _, _) in enumerate(slots):
        part = layout[i]["short" if i == off[5] else "native"]
        if part is None or i == off[3]:
            continue
        digest = part["key"]
        ledger[case["id"]] = dict(
            begin=part["start"],
            end=part["end"],
            key=digest,
            kind=1,
            complete=True,
            leading_cut=False,
            ambiguous=False,
        )
        for name, col in columns.items():
            col[digest] = dict(
                text="" if i == off[2] else PEER,
                status="empty" if i == off[2] else "ok",
                tokens=4 if name == "q17" else None,
            )
    reads = {
        name: (col, col if name == "turbo" else deepcopy(col))
        for name, col in columns.items()
    }
    limited = layout[off[4]]["native"]["key"]
    reads["q17"][0][limited] = dict(text=CUT, status="truncated", tokens=64)
    # Derive the exact expected projection by position, independently of load.
    t.expected = {
        name: tuple(
            {
                row["native"]["key"]: col.get(row["native"]["key"])
                for row in layout
                if row["native"] is not None
            }
            for col in reads[name]
        )
        for name in runner.FT59
    }
    t.alternate = {key(text): receipts[key(text)] for text in ("", PEER)}
    t.checks = 0
    t.drift = None

    def archive(root, pins):
        assert root == t.root and pins == runner.FT59
        t.checks += 1
        copy = deepcopy(reads)
        if t.checks == 2:
            if t.drift == "peer":
                # Only the excluded, truncated forward string differs.
                copy["q17"][0][limited]["text"] += "!"
            elif t.drift == "primary":
                os.utime(t.path, ns=(0, 0))
        return catalog, ledger, {}, copy

    replay = runner.peers.replay
    monkeypatch.setattr(replay, "LEDGER", sha(encode(ledger)))
    monkeypatch.setattr(replay, "_load", archive)
    t.argv = (*t.args, t.pin)
    t.folder = t.root / "wt277-native-ba1"
    t.output = t.folder / runner.cs.ft97.SUMMARY
    t.forbidden = {
        *catalog,
        *(c["text"] for c in catalog.values()),
        *pcm,
        *(row["key"] for row in layout),
        *receipts,
        key(CUT),
    }
    return t


def test_full_ba1_replay_preserves_veto_and_both_seals(study, capsys):
    t = study
    seal = runner.run(*t.argv)
    raw = t.output.read_bytes()
    assert seal == sha(raw) and t.checks == 2
    result = json.loads(raw)
    assert result["suite"] == "ba1" and result["room_scored"] is True
    assert result["plan"] == runner.PLAN
    assert result["primary"]["comparison"] == t.pin == sha(t.path.read_bytes())
    assert [r["tape"] for r in result["primary"]["inputs"]] == t.pins
    review = result["review"]
    assert review["pins"] == runner.FT59
    assert review["ledger_sha256"] == runner.peers.replay.LEDGER
    assert review["native_only"] == review["different_span"] == 1
    assert review["covered_positions"] == 5
    assert review["synthetic_only"] is True
    assert (
        review["production_authorized_by_report"]
        is review["independent_validation"]
        is False
    )
    panel = result["panel"]
    assert all(result[k] is panel[k] is v for k, v in runner.score.FLAGS.items())
    assert panel["slots"] == 1204 and panel["distinct_native"] == 7
    assert panel["reviews"].keys() == runner.FT59.keys()
    for name, record in panel["reviews"].items():
        groups = record["subsets"]
        assert groups["request"]["n"] == 222 and groups["control"]["n"] == 982
        assert groups["guard/control"]["n"] == 576
        assert groups["off_literal"]["native"] == 6
        assert groups["all"]["peer_missing"] == 2
        assert groups["all"]["peer_empty"] == 1
        assert groups["all"]["peer_truncated"] == int(name == "q17")
        bridge = record["arms"]["bridge"]
        assert bridge["veto"] == ["risk", "order", "lost", "no_held_off_gain"]
        risk = bridge["groups"]["control/prohibition"]
        assert risk["forward"] == 0
        assert risk["reverse"] == risk["risk"] == risk["veto_required"] == 1
        hit = bridge["groups"]["off_literal"]
        assert hit["gained"] == hit["omitted"] == 1
        assert hit["lost"] == 3 + int(name == "q17")
        assert hit["stable"] == 3 - int(name == "q17")

    assert result["native"] == dict(
        texts=2, readings=sha(encode(t.expected)), receipts=sha(encode(t.alternate))
    )
    for call in t.lab.calls[-2:]:
        assert {row["text"] for row in call} == {"", PEER}
    assert all(row["text"] != CUT for call in t.lab.calls for row in call)
    # Inspect decoded strings, including fields with Unicode and quoted speech.
    forbidden = t.forbidden | {CUT, PEER, sample.CANARY, sample.OFF, sample.ANON}

    def check_public(node):
        if isinstance(node, dict):
            assert forbidden.isdisjoint(node)
            for v in node.values():
                check_public(v)
        elif isinstance(node, list):
            for v in node:
                check_public(v)
        elif type(node) is str:
            assert node not in forbidden

    check_public(result)
    assert runner.run(*t.argv, verify=seal) == seal
    assert t.checks == 4 and t.output.read_bytes() == raw
    # An external hash alone cannot legitimize a rewritten paired decision.
    panel["reviews"]["q17"]["arms"]["bridge"]["veto"].clear()
    forged = encode(result)
    t.output.write_bytes(forged)
    with pytest.raises(Invalid, match="^wt277_verify$"):
        runner.run(*t.argv, verify=sha(forged))
    assert t.checks == 6 and t.output.read_bytes() == forged
    assert not any(capsys.readouterr())


@pytest.mark.parametrize(
    ("side", "code"), [("peer", "wt277_ft59"), ("primary", "wt277_drift")]
)
def test_one_changed_source_prevents_publication(study, side, code):
    study.drift = side
    with pytest.raises(Invalid, match=f"^{code}$"):
        runner.run(*study.argv)
    assert study.checks == 2
    assert not study.folder.exists()
