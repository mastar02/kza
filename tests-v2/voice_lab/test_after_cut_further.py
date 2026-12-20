"""HF32-F. A receipt is not interchangeable with text from another publication."""

from copy import deepcopy
from pathlib import Path

import pytest
import after_cut_further as f
from experiment import Invalid
from hybrid_run import encode, sha
import test_after_cut_bind as seed


def _sample():
    bank, col, c = seed.setup()
    c.update(shadow="prueba", command_tail="quiet", rms=0.05)
    return bank, col, c


def _rows(c):
    return [dict(id=seed.K, index=0, sha256="d" * 64, observation=dict(clips=[c]))]


def test_bind_all_fields_and_keep_missing_separate():
    bank, col, c = _sample()
    a, later, g, m = f._column(bank, col, _rows(c), "a")
    assert not g and not later and m == dict(paired=1, later=0, gaps=0, no_wake=0)
    assert a == f.old._find(bank, col, seed.K, c)[1]
    c["pcm_sha256"] = "a" * 64
    a, later, g, m = f._column(bank, col, _rows(c), "a")
    assert not a and not later and m["gaps"] == 1 and m["no_wake"] == 0
    assert len(g) == 1 and not (set(g[0]["header"]) & {"reads", "text"})
    assert g[0]["header"]["shadow"] == "prueba"
    c["kind"] = "Ambient"
    assert f._column(bank, col, _rows(c), "b")[3]["no_wake"] == 1


@pytest.mark.parametrize(
    "k,v",
    [
        ("shadow", "pista"),
        ("command_tail", "continued"),
        ("rms", 0.041),
        ("rms", 0.050001),
        ("ambiguous_source", True),
        ("continues_segment", True),
        ("parent", 1),
        ("has_parent", True),
        ("start", None),
        ("samples", 44544),
        ("shadow", ""),
    ],
)
def test_mismatched_fields_are_not_missing_text(k, v):
    bank, col, c = _sample()
    with pytest.raises(Invalid, match="hf32f_mismatch|hf32f_flags"):
        f._match(bank, col, seed.K, c | {k: v})


def test_profiles_disagree_fail_closed():
    bank, col, c = _sample()
    col["current"][seed.K]["reads"][1]["text"] = "distinto"
    with pytest.raises(Invalid, match="disagreement"):
        f._match(bank, col, seed.K, c)


def test_ordinal_two_reuses_only_matching_pcm_without_renumbering():
    bank, col, c = _sample()
    c.update(ordinal=2, kind="Command", shadow="", shadow_nonempty=False)
    for name in col:
        bank.batch[1][name][seed.K]["clips"][0].update(kind=1, shadow="")
        col[name][seed.K].update(kind=1, shadow="")
    raw = f._match(bank, col, seed.K, c)
    assert f.stage.record(raw, "test")["clip"] == 2
    assert f.old._find(bank, col, seed.K, c) == ("later_turn", None)
    assert f._match(bank, col, seed.K, c | {"pcm_sha256": "e" * 64}) is None
    with pytest.raises(Invalid, match="hf32f_later"):
        f._column(bank, col, _rows(c), "b")


def _sequence():
    return [
        dict(
            ordinal=1,
            kind="FollowUp",
            start=34560,
            end=46080,
            samples=11520,
            parent=0,
            has_parent=True,
            after_snapshot=False,
        ),
        dict(
            ordinal=2,
            kind="Command",
            start=37120,
            end=92160,
            parent=None,
            has_parent=False,
            after_snapshot=False,
        ),
    ]


@pytest.mark.parametrize("idx", f.LATER)
def test_complete_sequence(idx):
    f._later(f"blind-40-{idx//4:03}-2", idx, _sequence())


@pytest.mark.parametrize(
    "j,k,value",
    [
        (0, "kind", "Ambient"),
        (0, "ordinal", 2),
        (0, "start", 0),
        (0, "end", 47280),
        (0, "samples", 0),
        (0, "parent", None),
        (0, "has_parent", False),
        (0, "after_snapshot", True),
        (1, "ordinal", 1),
        (1, "kind", "MultiRateWake"),
        (1, "start", 35840),
        (1, "end", 55040),
        (1, "parent", 0),
        (1, "has_parent", True),
        (1, "after_snapshot", True),
    ],
)
def test_intervening_stimulus_cannot_change(j, k, value):
    pair = _sequence()
    pair[j][k] = value
    with pytest.raises(Invalid, match="hf32f_sequence"):
        f._later("blind-40-001-2", 6, pair)


def _gaps():
    def row(i, arm):
        return dict(
            index=i,
            sha256=sha(encode(i)),
            pcm_sha256=sha(encode([i])),
            header=dict(id=str(i), start=34560, samples=51200, parent=arm == "a"),
        )

    return {arm: [row(i, arm) for i in f.GAPS[arm]] for arm in "ab"}


def test_pcm_alias_does_not_alias_the_parent():
    gaps = _gaps()
    assert f._distinct(gaps) == 8
    assert gaps["a"][0]["header"]["parent"] is True
    assert gaps["b"][1]["header"]["parent"] is False
    other = deepcopy(gaps)
    other["a"][0]["header"]["start"] += 1280
    with pytest.raises(Invalid, match="collision"):
        f._distinct(other)
    gaps["a"][0]["pcm_sha256"] = "e" * 64
    with pytest.raises(Invalid, match="gap_count"):
        f._distinct(gaps)


@pytest.mark.parametrize("name", ("a", "b"))
def test_census_requires_previous_missing_class(name):
    g = _gaps()[name]
    later = [(i, b"record") for i in f.LATER] if name == "a" else []
    data = (b"kept", later, g, dict(observed=1152))
    previous = dict(
        input_sha256=sha(b"kept"),
        unresolved=sorted(
            [[i, 2, "later_turn"] for i, _ in later]
            + [[i, 1, "no_frozen_match"] for i in f.GAPS[name]]
        ),
    )
    f._reconcile(name, data, previous)
    with pytest.raises(Invalid, match="hf32f_lineage"):
        f._reconcile(name, (b"new", *data[1:]), previous)
    previous["unresolved"][1][2] = "later"
    with pytest.raises(Invalid, match="hf32f_census"):
        f._reconcile(name, data, previous)


@pytest.mark.parametrize(
    "case",
    ("ok", "previous", "proof", "direction", "pilot", "legacy", "count", "duplicates"),
)
def test_rebuilds_from_captures_and_checks_projection(monkeypatch, case):
    doc = dict(waves=1152, legacy_observation_sha256="a" * 64)
    old = dict(mode="cut", waves=1152, observation_sha256="a" * 64)
    pin = sha(encode(doc))
    pair = [Path(x) for x in ("a", "b", "b2", "a2")]
    if case == "duplicates":
        pair[3] = pair[0]
    if case == "proof":
        doc["extra"] = True
    if case == "previous":
        old["observation_sha256"] = "c" * 64
    if case == "direction":
        doc["legacy_observation_sha256"] = "b" * 64
    if case == "pilot":
        old["mode"] = "cut-pilot"
    if case == "legacy":
        old["waves"] = 24
    if case == "count":
        pair.pop()

    def got(root, mode, a, b, repeat):
        assert (mode, a, b, repeat) == ("cut-proof", pair[0], pair[1], pair[2:])
        return doc, "authorized_synthetic_inputs"

    def locked(p, s):
        if p == "legacy":
            assert s == f.ORIGINAL
            return encode(old)
        assert p == "receipt" and s == pin
        return encode(dict(waves=1152, legacy_observation_sha256="a" * 64))

    monkeypatch.setattr(f.stamps, "acquire", got)
    monkeypatch.setattr(f.stage, "locked", locked)

    def run():
        return f._authenticate(None, "receipt", pin, "legacy", pair)

    if case == "ok":
        assert run() == "authorized_synthetic_inputs"
    else:
        with pytest.raises(Invalid, match="hf32f_projection|hf32f_arguments"):
            run()
