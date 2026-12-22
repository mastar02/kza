"""Synthetic WN4-V2 geometry, no real wave, model or held replica."""

from dataclasses import replace
from itertools import product
from types import SimpleNamespace

import numpy as np
import pytest

from experiment import Invalid
from hybrid_run import encode, sha
import adapt_eval
import temporal_held as study

F = 1280
N = 80
GATE = float(np.float32(0.9))


def _waves():
    # Keep the public WN4 grid and ordering. Shorten only the synthetic
    # fixtures, with one sample recording their row for both fake readers.
    records = []
    for v, f, r, p in product(range(4), range(8), range(6), range(2)):
        key = sha(f"WN4-V/{v}/{f}/{r}/{p}".encode())
        records.append(
            study.held.Case(
                key,
                v,
                study.PROFILES[p],
                study.FAMILIES[f],
                study.ROLES[r],
                r < 3,
                26 * F,
                35 * F,
                12 * F,
            )
        )
    return tuple(
        (
            c,
            np.array([-32768, i, 32767], dtype="<i2").tobytes()
            + bytes((N * F - 3) * 2),
        )
        for i, c in enumerate(sorted(records, key=lambda x: x.key))
    )


@pytest.fixture(scope="module")
def waves():
    return _waves()


@pytest.fixture
def lab(tmp_path, monkeypatch, waves):
    t = SimpleNamespace(
        root=tmp_path.resolve(),
        waves=waves,
        checks=0,
        p12={},
        candidate={},
        inputs=[],
        scans=[],
        low=0.05,
        margin=1.0,
    )
    t.roles = {
        role: [i for i, (c, _) in enumerate(waves) if c.role == role]
        for role in study.ROLES
    }
    monkeypatch.setattr(study.held.acoustic, "SAMPLES", N * F)

    def verified(root, pin, producer):
        assert root == t.root
        assert pin == "5db0ca33138475cf4d5f331b89fbb161df050dfd25bad006ff296ed2238ac098"
        assert producer == "3dee23213f5716f84f08a25214fd53bde2636248"
        t.checks += 1
        return t.waves

    monkeypatch.setattr(study.held, "verified", verified)
    wake = study.grid.wake
    folder = t.root / "assets/models/wakeword"
    folder.mkdir(parents=True)
    for name in (*wake.FRONT, wake.REFERENCE):
        data = ("invented " + name).encode()
        (folder / name).write_bytes(data)
        if name == wake.REFERENCE:
            monkeypatch.setattr(wake, "P12", sha(data))
            t.model = folder / name
        else:
            monkeypatch.setitem(wake.FRONT, name, sha(data))

    def index(x):
        assert type(x) is np.ndarray and x.shape == (N * F,) and x.dtype == np.float32
        assert x.flags.c_contiguous and not x.flags.writeable
        with pytest.raises(ValueError):
            x.flags.writeable = True
        assert x[0] == -1 and x[2] == 32767 / 32768 and x[-1] == 0
        return int(x[1] * 32768)

    def stream(x):
        i = index(x)
        t.scans.append(i)
        vectors = np.zeros((N, 96), dtype=np.float32)
        vectors[:, 0] = i
        vectors[:, 1] = np.arange(1, N + 1)
        return vectors

    def head(window):
        assert window.shape == (12, 96)
        i, tick = map(int, window[-1, :2])
        return GATE if tick in t.p12.get(i, ()) else t.low

    def observe(x):
        i = index(x)
        t.inputs.append(i)
        tick = t.candidate.get(i)
        if tick is None:
            return dict(anchor=None, decision=None, margin=None)
        if tick == 0:
            return dict(anchor=N - 1, decision=None, margin=None)
        return dict(
            anchor=abs(tick) - 15,
            decision=abs(tick),
            margin=t.margin if tick > 0 else 0.0,
        )

    monkeypatch.setattr(wake, "Stream", lambda paths: stream)
    monkeypatch.setattr(wake, "detector", lambda path: head)
    t.observe = observe
    t.run = lambda reverse=False: study.evaluate(t.root, t.observe, reverse)
    return t


def test_held_uses_the_same_read_only_waves_without_returning_rows(lab):
    direct, negated, cancel = (lab.roles[r][0] for r in ("direct", "negated", "cancel"))
    lab.candidate = {direct: 27, negated: 28, cancel: 29}
    a, b = lab.run(), lab.run(True)
    assert a == b and lab.checks == 4
    assert lab.inputs == lab.scans == [*range(384), *reversed(range(384))]
    assert a["cases"] == 384 and len(a["results_sha256"]) == 64
    assert a["synthetic_only"] and not a["physical_actions_measured"]
    assert not a["independent_validation"] and not a["production_authorized_by_report"]
    groups = a["groups"]
    assert groups["all"]["n"] == 384
    assert groups["addressed"]["n"] == groups["unaddressed"]["n"] == 192
    assert groups["directed_veto"]["n"] == 128 and groups["off_request"]["n"] == 8
    assert all(groups[role]["n"] == 64 for role in study.ROLES)
    assert groups["direct"]["union"]["timely_gained"] == 1
    assert groups["direct"]["p12"]["timely"] == 0
    assert groups["directed_veto"]["adapted"]["any_added"] == 2
    assert a["blockers"] == dict(union=[], adapted=[], intersection=["no_direct_gain"])
    for axis, levels, size in [
        ("by_profile", study.PROFILES, 192),
        ("by_family", study.FAMILIES, 48),
        ("by_direct_family", study.FAMILIES, 8),
        ("by_voice", ("0", "1", "2", "3"), 96),
    ]:
        assert {k: g["n"] for k, g in a[axis].items()} == dict.fromkeys(levels, size)
    raw = encode(a)
    assert str(lab.root).encode() not in raw
    assert all(c.key.encode() not in raw for c, _ in lab.waves)
    assert sha(lab.waves[0][1]).encode() not in raw
    lab.margin = 0.5
    shifted = lab.run()
    assert (
        shifted["groups"] == groups and shifted["results_sha256"] != a["results_sha256"]
    )
    lab.margin = 1.0
    lab.low = 0.06
    changed = lab.run()
    assert (
        changed["groups"] == groups and changed["results_sha256"] != a["results_sha256"]
    )


def test_first_hit_clock_changes_are_paired_before_aggregation(lab):
    a, b, c, d, e, f = lab.roles["direct"][:6]
    # Exact onset is early. The next frame is timely. Frame 45 (end+10)
    # is still timely. The second P12 run cannot replace its first.
    lab.p12 = {a: [26, 27, 40, 41], b: [45], d: [46], e: [27], f: [45]}
    lab.candidate = {a: 27, c: 45, d: 44, e: 46, f: 26}
    report = lab.run()
    req = report["groups"]["direct"]
    assert req["p12_gate_runs"] == dict(total=6, repeated_waves=1, extra=1)
    assert req["p12"]["timely"] == req["adapted"]["timely"] == 3
    assert req["adapted"]["timely_gained"] == req["adapted"]["timely_lost"] == 3
    for change in ("from", "to"):
        for edge in ("premature", "late", "missing"):
            assert req["adapted"][f"timely_{change}_{edge}"] == 1
    assert req["union"]["timely"] == 4
    assert req["intersection"]["timely"] == 2
    assert req["paired"]["both_timely"] == 0
    assert req["adapted"]["unsafe_advance"] == 1
    assert set(report["blockers"]["adapted"]) == {
        "no_direct_gain",
        "lost_timely_direct",
        "new_premature",
        "new_late",
        "unsafe_advance",
    }
    assert "lost_timely_direct" in report["blockers"]["union"]


def test_advances_and_replacements_on_controls_remain_visible(lab):
    direct, early = lab.roles["direct"][:2]
    quote, rival, unnamed = (lab.roles[r][0] for r in ("quoted", "rival", "unnamed"))
    lab.p12 = {early: [24], quote: [45], rival: [38]}
    lab.candidate = {direct: 27, early: 20, quote: 37, unnamed: 42}
    out = lab.run()
    groups = out["groups"]
    assert (
        groups["unaddressed"]["adapted"]["any"]
        == groups["unaddressed"]["p12"]["any"]
        == 2
    )
    assert groups["quoted"]["adapted"]["unsafe_advance"] == 1
    assert groups["unnamed"]["adapted"]["any_added"] == 1
    assert groups["rival"]["adapted"]["any_removed"] == 1
    assert groups["all"]["adapted"]["unsafe_advance"] == 2
    assert groups["all"]["adapted"]["premature_added"] == 0
    for arm in ("adapted", "union"):
        assert set(out["blockers"][arm]) == {"unsafe_advance", "new_unaddressed"}
    assert out["blockers"]["intersection"] == ["no_direct_gain"]


def test_missing_tied_short_and_extended_are_distinct(lab):
    lab.candidate = {0: 0, 1: -15, 2: N}
    lab.p12 = {1: [12]}
    out = lab.run()
    group = out["groups"]["all"]
    assert group["window"] == dict(
        no_anchor=381, short_tail=1, decisions=2, left_padded=1, tied_margin=1
    )
    assert group["adapted"]["late"] == group["adapted"]["any"] == 1
    assert group["intersection"]["any"] == 0
    assert group["p12"]["premature"] == 1
    assert out["groups"]["above_eight_seconds"]["n"] == 0
    cases = study._catalog(lab.waves)
    for c, n in zip(cases.values(), (128000, 128001)):
        c["original_samples"] = n
    rows = {
        k: dict(
            window=dict(anchor=None, decision=None, margin=None),
            p12=dict(first=None),
            p12_gate_runs=0,
        )
        for k in cases
    }
    groups = study._summarize(cases, rows)["groups"]
    assert groups["above_eight_seconds"]["n"] == 1
    assert groups["within_eight_seconds"]["n"] == 383


@pytest.mark.parametrize(
    "fault,reason",
    [
        ("lost", "size"),
        ("order", "order"),
        ("key", "key"),
        ("addressed", "case"),
        ("bounds", "case"),
        ("role", "case"),
        ("type", "case"),
        ("short", "pcm"),
        ("mutable", "pcm"),
        ("repeat", "duplicate"),
    ],
)
def test_catalog_fails_closed_before_observing(lab, fault, reason):
    (a, x), (b, y), *rest = lab.waves
    changes = {
        "key": dict(key=b.key),
        "addressed": dict(addressed=not a.addressed),
        "bounds": dict(end=a.onset),
        "role": dict(role="unknown"),
        "type": dict(voice=True),
    }
    c = replace(a, **changes.get(fault, {}))
    raw = {"short": x[:-2], "mutable": bytearray(x), "repeat": y}.get(fault, x)
    lab.waves = ((c, raw), (b, y), *rest)
    if fault == "lost":
        lab.waves = lab.waves[1:]
    if fault == "order":
        lab.waves = ((b, y), (a, x), *rest)
    with pytest.raises(Invalid, match=f"^wk233w_{reason}$"):
        lab.run()
    assert lab.inputs == lab.scans == []


@pytest.mark.parametrize(
    "row,reason",
    [
        (dict(anchor=0, decision=15, margin=1.0, role="off"), "observation"),
        (dict(anchor=False, decision=15, margin=1.0), "anchor"),
        (dict(anchor=0, decision=14, margin=1.0), "decision"),
        (dict(anchor=0, decision=15, margin=float("nan")), "decision"),
        (dict(anchor=N - 1, decision=N, margin=1.0), "incomplete"),
    ],
)
def test_cannot_shift_the_decision_or_use_a_partial_window(lab, row, reason):
    with pytest.raises(Invalid, match=f"^sc2g_{reason}$"):
        study.evaluate(lab.root, lambda _: row, False)
    assert lab.scans == []


@pytest.mark.parametrize("drift", ["bank", "p12"])
def test_full_recheck_after_both_readers(lab, drift):
    def observe(pcm):
        if not lab.inputs:
            if drift == "bank":
                (c, x), *rest = lab.waves
                lab.waves = ((c, x[:-2] + b"xx"), *rest)
            else:
                lab.model.write_bytes(b"changed")
        return lab.observe(pcm)

    with pytest.raises(
        Invalid, match="^wk233w_changed$" if drift == "bank" else "^input_changed$"
    ):
        study.evaluate(lab.root, observe, True)
    assert lab.checks == 2 and len(lab.scans) == 384


def test_contract_and_opaque_failure(lab, monkeypatch):
    with pytest.raises(Invalid, match="^wk233w_arguments$"):
        study.evaluate(lab.root, lab.observe, 1)
    with pytest.raises(Invalid, match="^wk233w_root$"):
        study.evaluate(lab.root / "not-here" / "..", lab.observe, True)

    def fail(_):
        raise RuntimeError("synthetic canary")

    with pytest.raises(Invalid, match="^wk233w_failed$"):
        study.evaluate(lab.root, fail, False)
    monkeypatch.setattr(study.grid, "FUTURE", 14)
    with pytest.raises(Invalid, match="^wk233w_contract$"):
        lab.run()


def test_last_complete_decision_and_p12_are_scored_on_the_whole_wn4_wave():
    # The same closure at frame 320 is valid. A boundary at 321 cannot use
    # any synthetic padding. Exercise the real SC2 observer around doubles.
    assert study.held.acoustic.SAMPLES == 320 * F
    raw = bytes((320 * F - 1) * 2) + b"\x00\x80"
    features = np.zeros(adapt_eval.window.SHAPE, dtype=np.float32)
    seen = []

    def stream(pcm):
        assert not pcm.flags.writeable and pcm.shape == (320 * F,) and pcm[-1] == -1
        seen.append(len(pcm))
        return np.arange(1, 321)

    def head(x):
        return GATE if x[-1] == 320 else 0.0

    def predict(x, valid):
        assert x.shape == (1, *adapt_eval.window.SHAPE)
        assert valid.tolist() == [True]
        seen.append("decision")
        return [0.3]

    model = SimpleNamespace(predict=predict)
    for anchor, decision in ((305, 320), (306, None)):
        when = adapt_eval.window.Window(anchor, decision)
        encoder = SimpleNamespace(window=lambda _: (when, features))
        row = study._pair(
            raw, lambda x: adapt_eval.observe(encoder, model, x), stream, head
        )
        assert row["p12"]["first"] == 320
        assert row["window"]["decision"] == decision
        assert study.grid._crossings(row) == dict(
            p12=320, adapted=decision, union=320, intersection=decision
        )
    assert seen == ["decision", 320 * F, 320 * F]


def test_coverage_edges_are_sample_exact(lab):
    i, j = lab.roles["direct"][:2]
    waves = list(lab.waves)
    lab.p12 = {i: [26], j: [45]}
    lab.candidate = {i: 26, j: 45}
    for index in (i, j):
        c, x = waves[index]
        waves[index] = (replace(c, onset=c.onset - 1, end=c.end - 1), x)
    lab.waves = tuple(waves)
    req = lab.run()["groups"]["direct"]
    for arm in study.grid.ARMS:
        assert (req[arm]["premature"], req[arm]["timely"], req[arm]["late"]) == (
            0,
            1,
            1,
        )
