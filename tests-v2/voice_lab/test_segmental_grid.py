"""WK264-E. Synthetic inventories, blind callbacks and integer sample clocks."""

from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from experiment import Invalid
from hybrid_run import encode, sha
import segmental_grid as study
from test_fresh_score import corpus as corpus, hit
from test_temporal_held import lab as lab, waves as waves

F = 1280


def _index(pcm):
    assert type(pcm) is np.ndarray and pcm.ndim == 1 and len(pcm) % F == 0
    assert pcm.dtype == np.float32 and pcm.flags.c_contiguous
    assert pcm[0] == -1 and pcm[2] == 32767 / 32768 and pcm[-1] == 0
    with pytest.raises(ValueError):
        pcm.flags.writeable = True
    return int(pcm[1] * 32768)


@pytest.fixture
def fresh(request, tmp_path, monkeypatch):
    # Keep the HF2 recipe and marks. Replace the samples with short row
    # markers followed by silence so a callback can count and identify calls.
    cases, old = deepcopy(request.getfixturevalue("corpus"))
    root = tmp_path.resolve()

    def raw(i, n):
        return np.array([-32768, i, 32767], "<i2").tobytes() + bytes(2 * (n - 3))

    requests, entries, visits = [], {}, []
    for i, (k, c) in enumerate(cases.items()):
        if c["request"]:
            requests.append(i)
        c["pcm_sha256"] = sha(raw(i, c["samples"]))
        entries[k] = dict(metadata=c, index=i)
    for i in requests[1:101]:
        hit(old, list(cases)[i], p12=34)
    baseline = dict(
        cases=512,
        rows=old,
        bank=dict(manifest_sha256=study.sc2.BANK, waves_sha256=study.hf2.WAVES),
    )
    path = root / "rc36hf2eval1/compare.json"
    path.parent.mkdir()
    path.write_bytes(encode(baseline))
    monkeypatch.setattr(study.sc2, "ORIGINAL", sha(path.read_bytes()))

    def inventory(assets, weights, bank, pin):
        assert assets == root / "assets"
        assert weights == root / "rc35lma/mel.weights"
        assert bank == root / "rc36hf2bank1/bank" and pin == study.sc2.BANK
        visits.append(pin)
        return None, None, entries, None

    def signal(path, case, entry):
        assert path == root / "rc36hf2bank1/bank" / (case.key + ".wav")
        assert entry is entries[case.key]
        pcm = np.frombuffer(raw(entry["index"], entry["metadata"]["samples"]), "<i2")
        pcm = pcm.astype("<f4") / 32768
        pcm.flags.writeable = False
        return pcm

    monkeypatch.setattr(study.hf2, "inventory", inventory)
    monkeypatch.setattr(study.hf2, "signal", signal)
    monkeypatch.setattr(study.wake, "Stream", lambda _: pytest.fail("HF2 P12 replay"))
    return root, requests, cases, visits, path


def test_hf2_all_rows_pinned_reference_order_and_rival_pairs(fresh):
    root, requests, cases, visits, _ = fresh
    active = set(requests[:105])
    seen = []

    def observe(pcm):
        seen.append(_index(pcm))
        return 34 if seen[-1] in active else None

    report = study.evaluate(root, "hf2", observe, False)
    assert encode(report) == encode(study.evaluate(root, "hf2", observe, True))
    assert seen == [*range(512), *reversed(range(512))]
    assert len(visits) == 4
    assert report["cases"] == 512 and report["synthetic_only"] is True
    assert not report["production_authorized_by_report"]
    assert not report["independent_validation"]
    assert len(report["results_sha256"]) == 64
    raw = encode(report)
    assert all(k.encode() not in raw for k in cases)
    assert all(encode(c["text"]).strip() not in raw for c in cases.values())
    summary = report["summary"]
    assert (summary["requests"], summary["controls"], summary["off"]) == (192, 320, 64)
    assert summary["arms"]["p12"]["timely_requests"] == 100
    assert report["blockers"] == dict(segmental=[], union=[])
    for arm in study.CANDIDATES:
        assert summary["arms"][arm]["timely_requests"] == 105
        paired = summary["paired"][arm]
        assert paired["new_timely_off"] >= 1
        assert paired["timely_requests"] == dict(both=100, gained=5, lost=0, neither=87)
        assert report["rival_pairs"]["paired"][arm] == paired["timely_requests"]
    assert report["rival_pairs"]["n"] == 192
    # Same aggregates, different closure on just one row.
    changed = study.evaluate(
        root, "hf2", lambda p: 35 if _index(p) == requests[0] else observe(p), False
    )
    assert changed["summary"] == summary
    assert changed["results_sha256"] != report["results_sha256"]


def test_hf2_rejects_repeated_keys_before_inventory_or_pcm(fresh, monkeypatch):
    root, _, _, visits, _ = fresh
    cases = tuple(study.hf2.fw.grid())
    monkeypatch.setattr(study.hf2.fw, "grid", lambda: cases[:-1] + cases[:1])
    monkeypatch.setattr(study.hf2, "signal", lambda *_: pytest.fail("read PCM"))
    with pytest.raises(Invalid, match="wk264_hf_keys"):
        study.evaluate(root, "hf2", lambda _: pytest.fail("observed PCM"), False)
    assert not visits


def test_hf2_rejects_repeat_rival_member_even_with_all_pairs():
    cases = {
        (i, r): dict(voice=0, profile=0, pair=i, role=r)
        for i in range(192)
        for r in ("request", "phonetic")
    }
    cases["duplicate"] = cases[0, "request"]
    with pytest.raises(Invalid, match="wk264_hf_pairs"):
        study._rivals(cases, {})


@pytest.mark.parametrize("bank,n", [("hf2", 512), ("wn4", 384)])
def test_full_count_does_not_allow_role_drift(bank, n):
    cases = dict.fromkeys(range(n), dict(role="request"))
    with pytest.raises(Invalid, match="wk264_quota"):
        study._report(bank, cases, dict.fromkeys(cases))


def test_hf2_binding_before_and_after_scoring(fresh, monkeypatch):
    root, _, _, _, path = fresh
    signal = study.hf2.signal

    def fractional(*args):
        pcm = signal(*args).copy()
        pcm[-1] = 0.5 / 32768
        pcm.flags.writeable = False
        return pcm

    with monkeypatch.context() as m:
        m.setattr(study.hf2, "signal", fractional)
        with pytest.raises(Invalid, match="wk264_hf_pcm"):
            study.evaluate(root, "hf2", lambda _: pytest.fail("fractional"), False)

    def change(pcm):
        if _index(pcm) == 0:
            path.write_bytes(b"{}")

    with pytest.raises(Invalid, match="sc2_pin"):
        study.evaluate(root, "hf2", change, True)
    with pytest.raises(Invalid, match="sc2_pin"):
        study.evaluate(root, "hf2", lambda _: pytest.fail("unsealed"), False)


def test_wn4_p12_first_even_when_premature_whole_grid_and_reverse(request):
    held = request.getfixturevalue("lab")
    direct = held.roles["direct"]
    held.p12 = {i: (27,) for i in direct[:38]}
    held.p12[direct[38]] = (26, 30)
    seen = []

    def observe(pcm):
        i = _index(pcm)
        seen.append(i)
        return 45 if i in direct[:39] else None

    report = study.evaluate(held.root, "wn4", observe, False)
    assert report == study.evaluate(held.root, "wn4", observe, True)
    assert seen == held.scans == [*range(384), *reversed(range(384))]
    assert report["cases"] == 384 and held.checks == 4
    raw = encode(report)
    assert all(c.key.encode() not in raw for c, _ in held.waves)
    assert not report["physical_actions_measured"]
    assert report["groups"]["unaddressed"]["n"] == 192
    assert report["groups"]["directed_veto"]["n"] == 128
    assert all(report["groups"][g]["n"] == 64 for g in study.wn4.ROLES)
    arms = report["summary"]["arms"]
    assert [arms[a]["timely_requests"] for a in study.ARMS] == [38, 39, 38]
    assert [arms[a]["premature"] for a in study.ARMS] == [1, 0, 1]
    assert report["blockers"] == dict(segmental=[], union=["no_direct_gain"])
    # The reference time must also be bound even if no count changes.
    held.p12[direct[0]] = (28,)
    altered = study.evaluate(held.root, "wn4", observe, False)
    assert altered["summary"] == report["summary"]
    assert altered["results_sha256"] != report["results_sha256"]


def test_wn4_exposure_is_distinct_from_direct_credit(request):
    held = request.getfixturevalue("lab")
    index = {r: v[0] for r, v in held.roles.items()}
    held.p12[index["rival"]] = (38,)
    report = study.evaluate(
        held.root, "wn4", lambda p: 31 if _index(p) in index.values() else None, True
    )
    for arm in study.CANDIDATES:
        assert report["blockers"][arm] == ["new_unaddressed", "unsafe_advance"]
        assert report["summary"]["arms"][arm]["timely_requests"] == 1
        assert report["summary"]["arms"][arm]["control_exposures"] == 5
        assert report["groups"]["directed_veto"]["arms"][arm]["control_exposures"] == 2
        assert report["groups"]["unaddressed"]["paired"][arm]["crossed"]["gained"] == 2


def test_wn4_early_losses_and_new_late_exposure_even_on_directed_veto(request):
    held = request.getfixturevalue("lab")
    a, b, c = held.roles["direct"][:3]
    d = held.roles["cancel"][0]
    held.p12 = {a: (27,), d: (35,)}
    ticks = {a: 26, b: 27, c: 29, d: 46}
    report = study.evaluate(held.root, "wn4", lambda p: ticks.get(_index(p)), False)
    changes = report["summary"]["paired"]
    assert changes["segmental"]["timely_requests"] == dict(
        both=0, gained=2, lost=1, neither=61
    )
    assert changes["segmental"]["late"]["gained"] == 1
    assert changes["union"]["late"]["gained"] == 0
    veto = ["timely_lost", "unsafe_advance", "new_premature"]
    assert report["blockers"] == dict(segmental=[*veto, "new_late"], union=veto)


def test_wn4_full_scan_even_after_first_hit(monkeypatch):
    pcm = np.zeros(14 * F, np.float32)
    vectors = np.arange(1, 15)
    visits = []

    def head(window):
        visits.append(int(window[-1]))
        return float(np.float32(0.9))

    assert study._p12(pcm, lambda _: vectors, head) == 12
    assert visits == [12, 13, 14]
    with pytest.raises(Invalid, match="wk264_p12_length"):
        study._p12(pcm, lambda _: vectors[:-1], head)
    monkeypatch.setattr(study.wake, "scan", lambda *_: {"first": 12})
    with pytest.raises(Invalid, match="wk264_p12_length"):
        study._p12(pcm, lambda _: vectors, head)


def test_wn4_requires_all_replicas_and_final_model_recheck(request):
    held = request.getfixturevalue("lab")
    complete = held.waves
    held.waves = complete[:-1]
    with pytest.raises(Invalid, match="wk233w_size"):
        study.evaluate(held.root, "wn4", lambda _: pytest.fail("incomplete"), False)
    held.waves = complete

    def mutate(pcm):
        if _index(pcm) == 383:
            held.model.write_bytes(b"changed")

    with pytest.raises(Invalid, match="input_changed"):
        study.evaluate(held.root, "wn4", mutate, False)


def _hf(values):
    # onset, end and distinct embedded name on exact sample edges.
    cases, hits = {}, {}
    for k, (role, p12, proposed) in enumerate(values):
        cases[k] = dict(
            role=role,
            family="off" if k == 0 else "on",
            onset=12 * F,
            end=24 * F,
            name_onset=18 * F if role == "mention" else 12 * F,
        )
        hits[k] = study._first(p12, proposed)
    summary = study._panel("hf2", set(cases), cases, hits)
    groups = {
        g: study._panel(
            "hf2", {k for k, c in cases.items() if c["role"] == g}, cases, hits
        )
        for g in study.adapt_score.CONTROLS
    }
    return summary, {
        a: study._blockers("hf2", a, summary, groups) for a in study.CANDIDATES
    }


def test_hf2_correcting_a_late_off_is_not_a_new_off_and_loss_is_not_net():
    rows = [("request", 35, 34), ("request", 13, None)] + [("request", None, 13)] * 4
    summary, veto = _hf(rows)
    assert summary["paired"]["segmental"]["timely_requests"] == dict(
        both=0, gained=5, lost=1, neither=0
    )
    assert veto["segmental"] == [
        "fewer_than_five_new",
        "no_new_timely_off",
        "timely_lost",
    ]
    assert veto["union"] == ["no_new_timely_off"]
    _, veto = _hf(
        [("request", None, 13), ("request", 13, None)]
        + rows[2:]
        + [("request", None, 20)]
    )
    assert veto == dict(segmental=["timely_lost"], union=[])


def test_hf2_name_boundary_controls_and_late_on_first_crossing():
    rows = [("request", None, 13)] * 5 + [
        ("mention", 20, 18),
        ("phonetic", None, 35),
        ("named_nonorder", None, 34),
        ("request", 14, 12),
        ("mention", None, 19),
    ]
    summary, veto = _hf(rows)
    for arm in study.CANDIDATES:
        pair = summary["paired"][arm]
        assert pair["control_exposures"] == dict(both=1, gained=3, lost=0, neither=0)
        assert pair["unsafe_advance"] == 2
        assert set(veto[arm]) == {
            "fewer_than_five_new",
            "timely_lost",
            "new_phonetic",
            "new_mention",
            "new_named_nonorder",
            "new_premature",
            "new_late",
            "unsafe_advance",
        }


@pytest.mark.parametrize("tick", [0, -1, 5, True, 1.0, np.int32(2), {}, "1"])
def test_candidate_must_return_a_real_closure(tick):
    with pytest.raises(Invalid, match="wk264_tick"):
        study._observe(bytes(4 * F * 2), lambda _: tick)


def test_no_anchor_no_mutation_and_closed_failure():
    for tick in (None, 1, 4):
        assert study._observe(bytes(4 * F * 2), lambda _: tick)[1] == tick
    for raw in (b"", bytes(2 * F - 1), bytes(2 * F + 2)):
        with pytest.raises(Invalid, match="wk264_pcm"):
            study._observe(raw, lambda _: pytest.fail("short tail"))

    def reshape(pcm):
        pcm.resize((2, F))

    with pytest.raises(Invalid, match="wk264_changed_pcm"):
        study._observe(bytes(4 * F), reshape)

    def fail(_):
        raise ValueError("canary")

    with pytest.raises(Invalid, match="^wk264_observer$"):
        study._observe(bytes(4 * F), fail)


@pytest.mark.parametrize(
    "name,reverse", [("wn4", 0), ("hf2", "forward"), ("tune", True), (None, False)]
)
def test_closed_scope(name, reverse):
    with pytest.raises(Invalid, match="wk264_arguments"):
        study.evaluate(Path("/invented"), name, lambda _: None, reverse)
