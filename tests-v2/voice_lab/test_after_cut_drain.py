"""Only a drained non-wake may be quarantined. Both full observations stay signed."""

from copy import deepcopy

import pytest
import after_cut_drain as d
from experiment import Invalid
from hybrid_run import encode, sha


def _pair():
    return [
        dict(
            first={"kind": "Command"},
            detected=1,
            clips=[
                dict(kind="FollowUp", after_snapshot=False),
                dict(kind="Ambient", after_snapshot=False, ordinal=2, samples=17920),
            ],
        ),
        dict(first={"kind": "Command"}, detected=1, clips=[]),
    ]


def test_last_ambient_drain_is_explicit_and_reversible():
    old = _pair()
    new = deepcopy(old)
    assert d._difference(10, old, new) == []
    new[0]["clips"][-1]["after_snapshot"] = True
    assert d._difference(10, old, new) == [
        dict(index=10, ordinal=2, arm="a", previous=False, observed=True)
    ]
    assert d._difference(10, new, old) == [
        dict(index=10, ordinal=2, arm="a", previous=True, observed=False)
    ]
    assert old == _pair()


@pytest.mark.parametrize(
    "name",
    (
        "sibling",
        "parent",
        "position",
        "later",
        "score",
        "late",
        "bytes",
        "count",
        "end",
        "type",
        "paired",
    ),
)
def test_ambient_label_does_not_hide_wake_or_changed_audio(name):
    old = _pair()
    new = deepcopy(old)
    new[0]["clips"][-1]["after_snapshot"] = True
    if name == "sibling":
        for obs in old, new:
            obs[1]["clips"].append(dict(kind="MultiRateWake"))
    if name == "parent":
        old[0]["clips"][0]["kind"] = "Command"
    if name == "position":
        new[0]["clips"][-1]["ordinal"] = 3
    if name == "later":
        for obs in old, new:
            obs[0]["clips"].append(dict(kind="Ambient", after_snapshot=True))
    if name == "score":
        new[0]["first"]["wake_score"] = 1.0
    if name == "late":
        new[0]["clips"][0]["after_snapshot"] = True
    if name == "bytes":
        new[0]["clips"][-1]["samples"] -= 1280
    if name == "count":
        new[0]["detected"] = 0
    if name == "end":
        new[0]["clips"].pop()
    if name == "type":
        new[0]["clips"][-1]["after_snapshot"] = 1
    if name == "paired":
        new[0]["clips"][-1]["kind"] = "FollowUp"
    with pytest.raises(Invalid):
        d._difference(1, old, new)


@pytest.mark.parametrize("damage", ("none", "old", "new", "header", "count"))
def test_reconcile_links_both_digests(monkeypatch, damage):
    hf = d.receipts.hf31
    monkeypatch.setattr(hf.ba, "CASES", 1)
    base = _pair()
    variant = deepcopy(base)
    variant[0]["clips"][-1]["after_snapshot"] = True
    meta = d.receipts._identity("cut", hf.A, hf.B)
    prev = sha(encode([meta, [(0, *base)]]))
    now = sha(encode([meta, [(0, *variant)]]))

    def rows(pair):
        return [
            [dict(id="i", index=0, observation=dict(o, elapsed_ms=[710, 2300, 2450]))]
            for o in pair
        ]

    old = rows(base)
    new = rows(variant)
    for row in new:
        row[0]["observation"]["first"].update(shadow="", rms=0.4, command_tail="quiet")
    if damage == "header":
        new[0][0]["id"] = "j"
    doc = dict(waves=1, mode="cut", observation_sha256="x" if damage == "old" else prev)
    report = dict(
        waves=2 if damage == "count" else 1,
        legacy_observation_sha256="y" if damage == "new" else now,
    )
    monkeypatch.setattr(d.prior, "_receipt", lambda *a: (doc, old))
    if damage != "none":
        with pytest.raises(Invalid):
            d.reconcile(None, None, None, new, report)
        return
    audit = d.reconcile(None, None, None, new, report)
    assert audit["quarantined_waves"] == [0] and not audit["legacy_identical"]
    assert audit["legacy"] == prev != now == audit["observed"]
