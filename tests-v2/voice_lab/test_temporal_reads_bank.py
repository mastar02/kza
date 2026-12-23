"""HX927. Exact intervals from invented mono PCM and simulated paired logs."""

from copy import deepcopy
import json
from types import SimpleNamespace

import numpy as np
import pytest

from experiment import Invalid
from hybrid_run import encode, sha
import temporal_reads_bank as s
import test_temporal_endpoint_score as data

F = data.F


def _grid(*keys):
    cases, base, trial, ticks = data._rows(*keys)
    for key in keys:
        data._publish(trial[key], data.fake._clip())
    return cases, base, trial, {}, ticks


def _samples(n):
    units = np.arange(n, dtype="<i2")
    units[:4] = [-32768, -1, 0, 32767]
    return units.tobytes()


@pytest.mark.parametrize("n", [640, F, 2 * F, 112000])
def test_pcm_includes_exact_s16_limits_and_only_the_specified_interval(n):
    parsed = _samples(n)
    expected = np.frombuffer(parsed, "<i2").astype("<f4") / 32768
    assert s._pcm(bytes(2 * F) + parsed + bytes(2 * F), F, F + n) == sha(
        expected.tobytes()
    )


@pytest.mark.parametrize(
    "start,end", [(0, F + 1), (0, 112640), (F, F), (-1, F), (1, 641)]
)
def test_bad_span_is_not_trimmed_or_padded(start, end):
    with pytest.raises(Invalid):
        s._pcm(_samples(120000), start, end)


def test_pcm_never_selects_the_first_of_two_identical_intervals():
    with pytest.raises(Invalid, match="^wk300_ambiguous_pcm$"):
        s._pcm(bytes(4 * F), 0, F)


def _one(monkeypatch, change=None):
    k = data.OFF
    cases, base, trial, _, ticks, *_ = _grid(k)
    stamps = {d: (d, {}) for d in s.ep.DIRECTIONS}

    def capture(d, inv, stem, split, arm, count, reverse, *_):
        assert d == ("inverse" if reverse else "forward")
        assert (stem, split, arm, count) == ("geometry-tune-g0", "tune", "geometry", 0)
        event, clock = deepcopy((trial, ticks))
        if reverse:
            event[k]["clips"][0]["shadow_ms"] += 1
            if change:
                change(event[k], clock)
        return event, clock, {"wall": int(reverse)}

    monkeypatch.setattr(s.ep, "_capture", capture)
    monkeypatch.setattr(
        s.ep.receipts, "_schedule", lambda *a: (None, ticks, None, None)
    )
    return s._pair(stamps, cases, base, b"plan", "tune", 0, "geometry")


def test_matching_pair_keeps_both_clocks_but_counts_each_occurrence_once(monkeypatch):
    runs, ticks, proof = _one(monkeypatch)
    assert proof["publications"] == proof["waves"] == 1
    assert proof["resources"]["forward"] != {"wall": 1}
    assert proof["resources"]["inverse"] == {"wall": 1}
    assert ticks == {data.OFF: 40}
    a, b = (r[data.OFF]["clips"][0] for r in runs.values())
    assert a["shadow_ms"] + 1 == b["shadow_ms"]


@pytest.mark.parametrize(
    "change",
    [
        lambda e, t: e.update(dropped=2),
        lambda e, t: e["clips"].append(e["clips"][0]),
        lambda e, t: e["clips"][0].update(shadow="other"),
        lambda e, t: e["clips"][0].update(end=65 * F),
        lambda e, t: e["clips"][0].update(rms=0.5),
        lambda e, t: t.update({data.OFF: None}),
    ],
)
def test_changed_outcomes_do_not_become_extra_training_cases(monkeypatch, change):
    with pytest.raises(Invalid, match="^hx927_(repeat|ticks)$"):
        _one(monkeypatch, change)


def _bank(monkeypatch, tmp_path):
    cases, base, trial, _, ticks, *_ = _grid(data.OFF, data.NEGATED, data.VARIANT)
    keys = list(cases)
    # Two copies in one delivery, one with a partial last frame, one absent.
    clip = trial[keys[0]]["clips"][0]
    data._publish(trial[keys[0]], clip, clip.copy())
    trial[keys[1]]["clips"][0]["end"] -= F // 2
    trial[keys[2]] = deepcopy(base[keys[2]])
    waves = {k: _samples(c["samples"]) for k, c in cases.items()}
    prepared = []
    for k in keys:
        v = {k: base[k]}
        modes = dict.fromkeys([*s.ep.MODES, "original"], v)
        prepared.append(
            (
                cases[k]["split"],
                json.dumps([{k: cases[k]}, modes, {k: sha(waves[k])}]).encode(),
            )
        )
    monkeypatch.setattr(
        s.ep, "SPLITS", dict.fromkeys((k.split("-")[0] for k in keys), 1)
    )
    monkeypatch.setattr(
        s.ep.ssl_guard, "prepare", lambda *_: SimpleNamespace(splits=tuple(prepared))
    )
    monkeypatch.setattr(s.ep, "_waveforms", lambda *a: waves)
    monkeypatch.setattr(
        s.ep, "_inventories", lambda *a: {d: (d, {}) for d in s.ep.DIRECTIONS}
    )
    monkeypatch.setattr(
        s.ep, "_prior", lambda *_: ({}, {k.split("-")[0]: k for k in keys}, ["prior"])
    )
    monkeypatch.setattr(
        s.ep.receipts,
        "_schedule",
        lambda k, _, a: (None, {k: None if a == "silent" else ticks[k]}),
    )
    monkeypatch.setattr(s.exp, "outside", lambda p: p)

    def fake(d, inv, stem, split, arm, n, rev, k, *unused):
        event = deepcopy(base[k] if arm == "silent" else trial[k])
        if rev:
            for c in event["clips"]:
                c["shadow_ms"] += 1
        return {k: event}, {k: None if arm == "silent" else ticks[k]}, dict(wall=8)

    monkeypatch.setattr(s.ep, "_capture", fake)
    return lambda **kw: s.prepare(tmp_path, {}, {}, **kw)


def test_bank_binds_positions_without_any_publication_and_duplicate_ordinals(
    monkeypatch, tmp_path
):
    seen = []
    bank = _bank(monkeypatch, tmp_path)(progress=lambda *args: seen.append(args))
    header = bank.manifest()
    assert len(seen) == len(header["evidence"]["captures"]) == 27
    assert header["waves"] == 3 and header["positions"] == 27
    assert header["publications"] == 18 and header["unique_clips"] == 2
    assert len({r[0] for r in bank.rows}) == 2 and bank.rows[1][-1] % F == 640
    assert sum(not p["clips"] for p in bank.positions) == 15
    assert [r for p in bank.positions for r in p["clips"]] == list(bank.deliveries)
    assert b'"shadow"' not in encode(header)
    assert not header["production_authorized_by_report"] and header["synthetic_only"]
    assert (
        not header["physical_actions_measured"] and not header["independent_validation"]
    )
    assert header["evidence"]["external_veto"] == ["prior"]
    first = next(p for p in bank.positions if p["clips"])
    a, b = (bank.deliveries[r] for r in first["clips"])
    assert a["digest"] == b["digest"] and [a["ordinal"], b["ordinal"]] == [1, 2]
    assert a["clip"]["shadow_ms"] + 1 == a["inverse_shadow_ms"]
    assert header["rows_sha256"] == sha(encode(bank.rows))
    assert (
        header["evidence"]["captures"]["geometry-guard-g0"]["veto"][
            "control_publication"
        ]
        == 1
    )


@pytest.mark.parametrize(
    "alter",
    [
        lambda b: b.rows.reverse(),
        lambda b: b.positions.pop(),
        lambda b: b.cases[data.OFF].update(samples=1),
        lambda b: next(iter(b.deliveries.values()))["clip"].update(shadow="different"),
        lambda b: next(iter(b.deliveries.values())).update(inverse_shadow_ms=91),
        lambda b: b.evidence.update(external_veto=[]),
    ],
)
def test_binding_covers_every_identity(monkeypatch, tmp_path, alter):
    b = _bank(monkeypatch, tmp_path)()
    before = b.binding()
    alter(b)
    assert b.binding() != before


@pytest.mark.parametrize("kind", ["source", "inputs", "baseline"])
def test_inputs_are_reopened_after_last_occurrence(monkeypatch, tmp_path, kind):
    make = _bank(monkeypatch, tmp_path)

    def replace(*a):
        if kind == "source":
            monkeypatch.setattr(s, "_source", dict)
        if kind == "inputs":
            monkeypatch.setattr(s.ep, "_inventories", lambda *_: {})
        if kind == "baseline":
            monkeypatch.setattr(s.ep.ssl_guard, "prepare", lambda *_: None)

    with pytest.raises(Invalid, match="^hx927_drift$"):
        make(progress=replace)


def test_published_manifest_cannot_clear_an_input_veto(monkeypatch, tmp_path):
    bank = _bank(monkeypatch, tmp_path)()
    sealed = bank.binding()
    evidence = bank.manifest()["evidence"]
    evidence["external_veto"].clear()
    evidence["captures"]["geometry-guard-g0"]["veto"].clear()
    assert bank.binding() == sealed


def test_progress_failure_is_not_an_input_error(monkeypatch, tmp_path):
    def broken(*args):
        raise BrokenPipeError

    with pytest.raises(Invalid, match="^hx927_progress$"):
        _bank(monkeypatch, tmp_path)(progress=broken)


def test_cannot_open_root(monkeypatch, tmp_path):
    make = _bank(monkeypatch, tmp_path)

    def denied(_):
        raise PermissionError

    monkeypatch.setattr(s.exp, "outside", denied)
    with pytest.raises(Invalid, match="^hx927_root$"):
        make()


def test_disappearing_files_after_first_read_are_drift(monkeypatch, tmp_path):
    def missing(*a):
        raise FileNotFoundError

    def changed(*a):
        monkeypatch.setattr(s.ep.ssl_guard, "prepare", missing)

    with pytest.raises(Invalid, match="^hx927_drift$"):
        _bank(monkeypatch, tmp_path)(progress=changed)


@pytest.mark.parametrize("progress", [False, "", 0, {}])
def test_progress_shape_is_checked_before_io(monkeypatch, tmp_path, progress):
    make = _bank(monkeypatch, tmp_path)
    monkeypatch.setattr(s, "_source", lambda: pytest.fail("unexpected inventory"))
    with pytest.raises(Invalid, match="^hx927_parameters$"):
        make(progress=progress)


@pytest.mark.parametrize("error", [RuntimeError, TypeError])
def test_callback_errors_are_separate_from_evidence(monkeypatch, tmp_path, error):
    def broken(*args):
        raise error("private progress detail")

    with pytest.raises(Invalid, match="^hx927_progress$"):
        _bank(monkeypatch, tmp_path)(progress=broken)
