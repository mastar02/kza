"""AC7. Synthetic intervals, frozen Turbo doubles and a simulated light."""

from copy import deepcopy
from dataclasses import replace

import numpy as np
import pytest

import profile_bind as b
import test_transition_score as tr
from experiment import Invalid
from hybrid_run import encode, sha

F = 1280


def _observation(text, j):
    return dict(
        obs=dict(
            text=text,
            compression_ratio=0.75,
            avg_logprob=-0.125 * (1 + j),
            no_speech_prob=0.125 * j,
        ),
        timing=dict(wall_ms=9.5 + j, cpu_ms=1.25 + j, worker_ms=8 + j),
    )


@pytest.fixture
def fixture(monkeypatch):
    # Three synthetic KS2 waves. A shared cut occurs at different local clip
    # numbers, next to a different cut with identical PCM. The middle wave
    # has no delivery. Keep the untouched KS2 rows for the TR1 scoring test.
    current = tr.bank()
    keys = list(current[0])[:3]
    cases = {k: current[0][k] for k in keys}
    waves = {}
    for i, (key, case) in enumerate(cases.items()):
        units = np.arange(case["samples"], dtype="<i4") % (F + i) - 600
        wav = b.to_wave(units.astype("<i2").tobytes())
        current[1][key]["sha256"] = case["sha256"] = sha(wav)
        waves[key] = b.ep.pcm(wav, case)
    alt = deepcopy(current)
    first, _, last = keys
    tr.trial(current, first, start=31 * F, end=60 * F)
    tr.trial(alt, first, start=30 * F, end=59 * F)
    tr.trial(alt, first, start=31 * F, end=60 * F, secondary=True)
    tr.trial(alt, last, start=31 * F, end=60 * F, tail="continued")
    events, slots, columns = {}, {}, {}
    for arm, batch in (("cur", current), ("h90", alt)):
        events[arm] = [batch[1][k] for k in keys]
        slots[arm] = batch[2]
        for delivery in batch[2].values():
            delivery["reads"][0]["avg_logprob"] = -0.125
            delivery["reads"][1]["text"] = "sólo segunda"
        columns[arm] = b"".join(map(encode, batch[2].values()))

    # Nonzero initial ordinal exercises a continuation of the global grid.
    signals = [np.frombuffer(b"\x00" * (4 * F), "<f4")]
    rows = tuple(
        b.q._row(
            "ks2", cases[k], (current[1][k], alt[1][k]), slots, waves[k], signals, []
        )
        for k in keys
    )
    meta = dict(
        banks=dict(
            ks2=dict(
                manifest_sha256=sha(b"".join(map(encode, cases.values()))),
                columns_sha256={a: sha(raw) for a, raw in columns.items()},
            )
        )
    )
    data = b.q.Inputs(tuple(signals), tuple(map(sha, signals)), rows, meta)
    selected = {c["index"]: c["turbo"] for r in rows for a in b.q.ARMS for c in r[a]}
    observations = {
        i: {
            p: _observation(t if not j else f"{i} {p}", j)
            for j, p in enumerate(b.ac.PROFILES)
        }
        for i, t in reversed(selected.items())
    }
    monkeypatch.setattr(b.ac, "inventory", lambda data: selected)
    monkeypatch.setitem(b.EVENTS, "ks2", sha(encode(events)))
    monkeypatch.setitem(b.sc.SIZES, "ks2", 3)
    monkeypatch.setitem(b.ac.SIZES, "ks2", (1, 3, 3))
    return (data, "ks2", (cases, events, columns), observations), current


def test_global_ordinals_and_frozen_acoustic_evidence(fixture):
    args, _ = fixture
    data, _, (cases, events, columns), observations = args
    before = encode([data.rows, events, observations]), columns.copy()
    result = b.rebind(*args)
    assert tuple(result) == b.ac.PROFILES
    assert result["neutral"] == columns
    reversed_cells = {
        i: dict(reversed(list(profiles.items())))
        for i, profiles in reversed(list(observations.items()))
    }
    assert b.rebind(*args[:-1], reversed_cells) == result
    assert (encode([data.rows, events, observations]), columns) == before
    assert data.keys[2] == data.keys[3] and list(observations) == [6, 3, 2]
    key, missed, last = cases
    _, base = b.bridge_reserves.bind(cases, events, columns)
    for profile in ("peak", "hp100"):
        _, bound = b.bridge_reserves.bind(cases, events, result[profile])
        for arm in b.q.ARMS:
            assert list(bound[arm]) == list(base[arm])
            assert (missed, 0) not in bound[arm]
            for slot, original in base[arm].items():
                ordinal = {
                    ("cur", key, 0): 2,
                    ("h90", key, 0): 3,
                    ("h90", key, 1): 2,
                    ("h90", last, 0): 6,
                }[arm, *slot]
                entry = observations[ordinal][profile]
                obs, costs = entry["obs"], entry["timing"]
                expected = deepcopy(original)
                expected["reads"][0].update(obs, latency_ms=costs["worker_ms"])
                expected.update(latency_ms=costs["wall_ms"], cpu_ms=costs["cpu_ms"])
                assert encode(expected) == encode(bound[arm][slot])
        assert bound["h90"][key, 1]["shadow"] and not bound["cur"][key, 0]["shadow"]
        assert bound["h90"][last, 0]["command_tail"] == "continued"


def test_transition_can_consume_columns_with_non_deliveries(fixture):
    args, current = fixture
    _, _, (cases, events, _), _ = args
    for result in b.rebind(*args).values():
        _, slots = b.bridge_reserves.bind(cases, events, result)
        _, _, _, receipts = current
        for receipt in receipts.values():
            receipt["input_sha256"] = list(bytes.fromhex(sha(result["cur"])))
        summary = tr.score((*current[:2], slots["cur"], receipts))
        assert len(summary["cases"]) == 216
        assert summary["overall"]["requests"]["counts"]["published"] == 1
        assert summary["production_authorized_by_report"] is False


@pytest.mark.parametrize(
    "fault,code",
    [
        ("foreign", "ac7_indices"),
        ("missing", "ac7_indices"),
        ("float", "ac7_indices"),
        ("swap", "ac7_reference"),
        ("peak", "ac7_profiles"),
        ("level", "ac7_profiles"),
        ("obs", "ac7_cell"),
        ("timing", "fa1_timing"),
        ("quality", "ac7_neutral"),
        ("probability", "ac7_probability"),
        ("wire", "fa1_read"),
    ],
)
def test_only_native_and_full_first_reading(fixture, fault, code):
    args, _ = fixture
    observations = args[-1]
    cell = observations[2]
    if fault == "foreign":
        observations[1] = observations[2]
    elif fault == "missing":
        del observations[6]
    elif fault == "float":
        observations[2.0] = observations.pop(2)
    elif fault == "swap":
        cell["neutral"], cell["peak"] = cell["peak"], cell["neutral"]
    elif fault == "peak":
        del cell["peak"]
    elif fault == "level":
        cell["quiet"] = cell["neutral"]
    elif fault == "obs":
        cell["hp100"]["unexpected"] = 0
    elif fault == "timing":
        cell["hp100"]["timing"]["worker_ms"] = True
    elif fault == "quality":
        cell["neutral"]["obs"]["avg_logprob"] = -0.25
    elif fault == "probability":
        cell["peak"]["obs"]["no_speech_prob"] = 1.125
    else:
        cell["hp100"]["obs"]["avg_logprob"] = -0.1
    with pytest.raises(Invalid, match=f"^{code}$"):
        b.rebind(*args)


@pytest.mark.parametrize(
    "fault,code",
    [
        ("order", "ac7_source"),
        ("omitted", "ac7_source"),
        ("sha", "ac7_source"),
        ("position", "ac7_source"),
        ("column", "ac7_source"),
        ("tail", "unbound_read"),
        ("second", "ac7_binding"),
        ("index", "ac7_interval"),
        ("kind", "ac7_interval"),
        ("shadow", "ac7_interval"),
        ("wave", "ac7_wave"),
        ("pcm", "ac7_interval"),
        ("count", "ac7_population"),
    ],
)
def test_reject_drift_even_for_a_missed_wave_or_a_shared_clip(
    fixture, monkeypatch, fault, code
):
    args, _ = fixture
    data, _, (cases, events, columns), _ = args
    key, missed, _ = cases
    bank = data.meta["banks"]["ks2"]
    if fault == "order":
        events["h90"].reverse()
    elif fault == "omitted":
        del cases[missed]
    elif fault == "sha":
        cases[key]["sha256"] = sha(b"changed")
    elif fault == "position":
        # Identical PCM, duration, coverage and indices at another offset.
        c = events["h90"][0]["clips"][0]
        c.update(start=29 * F, end=58 * F)
    elif fault == "column":
        columns["cur"] = columns["h90"]
    elif fault == "tail":
        events["h90"][-1]["clips"][0]["command_tail"] = "unknown"
        monkeypatch.setitem(b.EVENTS, "ks2", sha(encode(events)))
    elif fault == "second":
        # Even past the external seal, a reread mismatch between occurrences
        # cannot be hidden by sharing the first result of batch().
        _, slots = b.bridge_reserves.bind(cases, events, columns)
        slots["h90"][key, 1]["reads"][1]["text"] = "otra"
        columns["h90"] = b"".join(map(encode, slots["h90"].values()))
        bank["columns_sha256"]["h90"] = sha(columns["h90"])
    elif fault == "index":
        data.rows[0]["h90"][0]["index"] = 2
    elif fault == "kind":
        data.rows[0]["h90"][1]["kind"] = 1
    elif fault == "shadow":
        data.rows[0]["h90"][1]["shadow"] = ""
    elif fault == "wave":
        # Swap out the whole PCM of the missed row, retaining its frame count.
        args = (
            replace(data, pcm=data.pcm[:4] + (data.pcm[5],) + data.pcm[5:]),
            *args[1:],
        )
    elif fault == "pcm":
        keys = data.keys[:6] + (data.keys[2],)
        args = (replace(data, keys=keys), *args[1:])
    else:
        monkeypatch.setitem(b.ac.SIZES, "ks2", (1, 3, 4))
    with pytest.raises(Invalid, match=f"^{code}$"):
        b.rebind(*args)


@pytest.mark.parametrize("suite", ["ks2", "lq1", "ma1"])
def test_only_transition_fixtures_and_registered_capture_adapter(
    tmp_path, monkeypatch, suite
):
    seen = []

    def frozen(root, spec):
        assert root == tmp_path.resolve()
        seen.append(spec.bank)
        if suite == "ma1":
            assert spec == b.ma1_report._fixture()
        else:
            assert spec.inputs.func is b.bridge_reserves.historical_inputs
            assert spec.inputs.keywords == dict(suite=suite)
            assert replace(spec, inputs=None) == replace(
                b.aux_tempo.FIXTURES[suite][0], inputs=None
            )
        return {}, {}, {}

    monkeypatch.setattr(b.tr, "_frozen", frozen)
    monkeypatch.setitem(b.EVENTS, suite, sha(encode({})))
    assert b.historical(tmp_path.resolve(), suite) == ({}, {}, {})
    monkeypatch.setitem(b.EVENTS, suite, sha(b"incorrect"))
    with pytest.raises(Invalid, match="ac7_events"):
        b.historical(tmp_path.resolve(), suite)
    with pytest.raises(Invalid, match="ac7_suite"):
        b.historical(tmp_path.resolve(), "other")
    assert seen == [suite, suite]
