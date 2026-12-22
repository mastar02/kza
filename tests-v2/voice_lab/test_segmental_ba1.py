"""WK266-A. Fabricated manifests, short in-memory signals and scripted readers."""

from types import SimpleNamespace

import numpy as np
import pytest

from experiment import Invalid
from hybrid_run import encode, sha
import segmental_ba1 as study
from test_boundary_trace import _manifest

F = 1280
N = 32
KEYS = (
    "tune-0-001-0",
    "tune-1-001-0",
    "tune-2-001-0",
    "holdout-0-000-0",
    "holdout-0-001-0",
    "holdout-0-024-0",
    "guard-0-008-0",
    "guard-0-024-0",
)


@pytest.fixture(scope="module")
def grid():
    fj = study.journey.fj
    cases, _ = fj._matrix([r for s in fj.SPLITS for r in _manifest(s)])
    study.journey.score._population(cases)
    return cases


def test_fj1_grid_denominators_and_empty_subgroups(grid):
    first = {k: dict.fromkeys(study.ARMS) for k in grid}
    report = study._summarize(grid, first, {k: sha(k.encode()) for k in grid})
    assert report["cases"] == 1204
    assert report["synthetic_only"] is True
    for key in (
        "independent_validation",
        "physical_actions_measured",
        "production_authorized_by_report",
    ):
        assert report[key] is False
    sizes = {
        "requests": 222,
        "controls": 982,
        "reference": 80,
        "variant": 142,
        "off": 48,
        "off_here": 14,
        "off_escritorio": 14,
        "room_off": 20,
        "f02": 28,
        "off_literal": 6,
    }
    for group, n in sizes.items():
        assert report["groups"][group]["n"] == n
        assert report["groups"][group]["union"]["missed"] == n
        for attr in ("profiles", "splits"):
            assert sum(g[group]["n"] for g in report[attr].values()) == n
    assert [g["all"]["n"] for g in report["splits"].values()] == [348, 280, 576]
    assert report["splits"]["guard"]["requests"]["n"] == 0
    assert len(report["by_control"]) == 7
    assert sum(c["n"] for c in report["by_control"].values()) == 982
    assert report["blockers"] == {
        a: ["no_off_gain", "no_unseen_voice_gain"] for a in ("segmental", "union")
    }


@pytest.fixture
def lab(tmp_path, monkeypatch, grid):
    cases = {k: dict(grid[k], onset=12 * F, end=20 * F, samples=N * F) for k in KEYS}
    lab = SimpleNamespace(
        cases=cases,
        root=tmp_path,
        raw={
            k: np.array([-32768, i, 32767], dtype="<i2").tobytes()
            + bytes((N * F - 3) * 2)
            for i, k in enumerate(KEYS)
        },
        p12={},
        candidate={},
        scans=[],
        calls=[],
        order=[],
        tick_count=N,
        gate=float(np.float32(0.9)),
        version=1,
    )

    def bank(root):
        assert root == lab.root
        lab.order.append("bank")
        return lab.cases

    def fixed(assets, training):
        assert assets == tmp_path / "assets" and training is False
        lab.order.append("assets")
        return {study.grid.wake.REFERENCE: "script"}, {}, lab.version

    def index(pcm):
        assert type(pcm) is np.ndarray and pcm.shape == (N * F,)
        assert pcm.flags.c_contiguous and not pcm.flags.writeable
        assert pcm.dtype == np.float32
        with pytest.raises(ValueError):
            pcm.flags.writeable = True
        assert pcm[0] == -1 and pcm[2] == 32767 / 32768
        return int(pcm[1] * 32768)

    def stream(pcm):
        i = index(pcm)
        lab.scans.append(i)
        return [(i, end) for end in range(1, lab.tick_count + 1)]

    def head(window):
        assert len(window) == 12
        i, tick = window[-1]
        return lab.gate if tick in lab.p12.get(i, ()) else 0.0

    def observe(pcm):
        i = index(pcm)
        lab.calls.append(i)
        return lab.candidate.get(i)

    monkeypatch.setattr(study.exp, "outside", lambda path: path)
    monkeypatch.setattr(study.journey, "_bank", bank)
    monkeypatch.setattr(study.journey, "_pcm", lambda r, c, f: lab.raw[c["id"]])
    monkeypatch.setattr(
        study.journey.fj.files._Files, "verify", lambda _: lab.order.append("verified")
    )
    wake = study.grid.wake
    monkeypatch.setattr(wake, "fixed_inputs", fixed)
    monkeypatch.setattr(wake, "Stream", lambda paths: stream)
    monkeypatch.setattr(wake, "detector", lambda path: head)
    lab.observe = observe
    lab.run = lambda reverse=False: study.evaluate(lab.root, lab.observe, reverse)
    return lab


@pytest.mark.parametrize("tick", [True, 11, 12.0, N + 1])
def test_invalid_reference_closure_fails_before_candidate(lab, monkeypatch, tick):
    monkeypatch.setattr(study.grid.wake, "scan", lambda *_: {"first": tick})
    with pytest.raises(Invalid, match="wk266a_p12_tick"):
        lab.run()
    assert lab.calls == []


def test_reverse_changes_only_the_order_of_complete_waves(lab):
    lab.p12 = {0: (12, 24), 1: (13,), 4: (32,)}
    lab.candidate = {0: 17, 1: 30, 2: 16, 4: 30}
    raw = encode(lab.cases)
    a = lab.run()
    assert encode(a) == encode(lab.run(True)) and encode(lab.cases) == raw
    scan = list(range(len(KEYS)))
    assert lab.calls == lab.scans == scan + scan[::-1]
    assert lab.order == ["bank", "assets", "verified", "bank", "assets"] * 2
    expected = [
        [
            k,
            sha(lab.raw[k]),
            min(lab.p12.get(i, ()), default=None),
            lab.candidate.get(i),
        ]
        for i, k in enumerate(KEYS)
    ]
    assert a["results_sha256"] == sha(encode(expected))
    for value in (KEYS[0], lab.cases[KEYS[0]]["text"], expected[0][1], str(lab.root)):
        assert value.encode() not in encode(a)
    g = a["groups"]["requests"]
    assert g["p12"]["premature"] == g["union"]["premature"] == 1
    assert g["segmental"]["timely_from_premature"] == 1
    assert g["union"]["timely_from_late"] == 1
    assert g["union"]["timely_gained"] == 2
    assert a["blockers"] == dict(segmental=[], union=[])


@pytest.mark.parametrize(
    "tick,state",
    [
        (1, "premature"),
        (12, "premature"),
        (13, "timely"),
        (30, "timely"),
        (31, "late"),
        (32, "late"),
        (None, "missed"),
    ],
)
def test_first_close_is_one_based_without_a_minimum_anchor(lab, tick, state):
    lab.candidate = {0: tick}
    a = lab.run()["groups"]["off_literal"]
    assert a["segmental"][state] == a["union"][state] == (3 if tick is None else 1)


def test_swapping_two_first_crossings_or_pcm_changes_the_seal_not_the_totals(lab):
    lab.candidate = {0: 13, 1: 15}
    a = lab.run()
    lab.candidate = {0: 15, 1: 13}
    b = lab.run(True)
    lab.raw[KEYS[0]] = lab.raw[KEYS[0]][:-2] + b"\1\0"
    c = lab.run()
    assert len({r.pop("results_sha256") for r in (a, b, c)}) == 3
    assert a == b == c


def test_p12_uses_the_float32_tie_and_never_replaces_an_early_crossing(lab):
    lab.p12 = {0: (12, 24), 1: (32,)}
    literal = lab.run()["groups"]["off_literal"]["p12"]
    assert literal["premature"] == literal["late"] == 1 and literal["timely"] == 0
    lab.gate = float(np.nextafter(np.float32(0.9), np.float32(0)))
    assert lab.run()["groups"]["off_literal"]["p12"]["any"] == 0


def test_an_even_earlier_premature_crossing_is_an_unsafe_advance(lab):
    lab.p12 = {0: (12,)}
    lab.candidate = {0: 1, 1: 14, 4: 15}
    result = lab.run()
    for arm in ("segmental", "union"):
        assert result["groups"]["off"][arm]["premature_added"] == 0
        assert result["blockers"][arm] == ["unsafe_advance"]


def test_a_net_gain_cannot_hide_an_early_union_loss(lab):
    lab.p12 = {0: (20,)}
    lab.candidate = {0: 12, 1: 20, 2: 21, 4: 23}
    a = lab.run()
    for arm, reasons in a["blockers"].items():
        assert set(reasons) == {
            "lost_timely_request",
            "new_premature",
            "unsafe_advance",
        }
        g = a["groups"]["off_literal"][arm]
        assert g["timely_gained"] == 2 and g["timely_to_premature"] == 1


def test_each_partition_needs_off_gain_and_holdout_needs_request_gain(lab):
    lab.candidate = {0: 13, 3: 20}
    assert lab.run()["blockers"]["union"] == ["no_off_gain"]
    lab.candidate = {4: 15}
    assert lab.run()["blockers"]["union"] == ["no_off_gain"]
    lab.candidate = {0: 13, 4: 15}
    assert lab.run()["blockers"]["union"] == []


def test_a_missing_or_late_request_is_lost_only_in_the_affected_arm(lab):
    lab.p12 = {0: (19,), 1: (24,)}
    lab.candidate = {1: 31, 2: 13, 4: 15}
    a = lab.run()
    r = a["groups"]["requests"]["segmental"]
    assert r["timely_to_missing"] == r["timely_to_late"] == 1
    assert set(a["blockers"]["segmental"]) == {
        "lost_timely_request",
        "new_late",
        "no_off_gain",
    }
    assert a["blockers"]["union"] == []


def test_no_control_can_replace_another_or_move_earlier_unnoticed(lab):
    lab.p12 = {5: (21,), 6: (25,)}
    lab.candidate = {0: 18, 4: 18, 5: 20, 7: 32}
    a = lab.run()
    c = a["groups"]["controls"]
    assert c["segmental"]["any"] == c["p12"]["any"] == 2
    assert c["segmental"]["any_added"] == c["segmental"]["any_removed"] == 1
    assert a["by_control"]["withdrawal"]["union"]["unsafe_advance"] == 1
    for reasons in a["blockers"].values():
        assert set(reasons) == {"new_unnamed", "unsafe_advance"}
    lab.candidate[6] = 25
    del lab.p12[6]
    assert "new_named_nonorder" in lab.run()["blockers"]["union"]


@pytest.mark.parametrize("bad", [True, 0, -1, N + 1, 1.0, "1", np.int64(12), {}])
def test_invalid_close_is_not_a_miss(lab, bad):
    lab.candidate = {7: bad}
    with pytest.raises(Invalid, match="^wk266a_crossing$"):
        lab.run()


@pytest.mark.parametrize("bad", [0, 1, "reverse", None])
def test_reverse_is_exact_bool_before_lookup(lab, bad):
    with pytest.raises(Invalid, match="^wk266a_arguments$"):
        lab.run(bad)
    assert lab.order == []


@pytest.mark.parametrize("mutation", ["assets", "bank", "order"])
def test_drift_at_last_call_invalidates_the_batch(lab, mutation):
    observe = lab.observe

    def change(pcm):
        value = observe(pcm)
        if len(lab.calls) == len(KEYS):
            if mutation == "assets":
                lab.version += 1
            elif mutation == "bank":
                lab.cases[KEYS[0]]["end"] += 1
            else:
                lab.cases = dict(reversed(list(lab.cases.items())))
        return value

    lab.observe = change
    with pytest.raises(Invalid, match="^wk266a_changed$"):
        lab.run()


def test_bad_lengths_duplicate_pcm_and_broken_observer(lab):
    lab.tick_count = N - 1
    with pytest.raises(Invalid, match="^wk266a_p12_length$"):
        lab.run()
    lab.tick_count = N
    lab.raw[KEYS[1]] = lab.raw[KEYS[0]]
    with pytest.raises(Invalid, match="^wk266a_duplicate$"):
        lab.run()
    lab.raw[KEYS[0]] = lab.raw[KEYS[0]][:-2]
    with pytest.raises(Invalid, match="^wk266a_pcm$"):
        lab.run()

    def broken(pcm):
        raise RuntimeError("synthetic canary")

    with pytest.raises(Invalid, match="^wk266a_observer$"):
        study.evaluate(lab.root, broken, True)
