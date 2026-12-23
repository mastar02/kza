"""HX892. A reduced synthetic BA1 matrix through the real HX885 aggregators."""

from copy import deepcopy
from itertools import product
import json

import pytest

from experiment import Invalid
from hybrid_run import encode, sha
import temporal_endpoint_compare as lab
import test_temporal_endpoint_score as sample


def test_single_wave_counts_are_integers_even_for_true_false_and_empty_groups():
    cases, base, trial, _ = sample._rows(sample.OFF)
    sample._publish(trial[sample.OFF], sample.fake._clip())
    ticks = dict(silent=None, geometry=40, instant=39, budget=40, delayed=41)
    states = {
        arm: {sample.OFF: lab.observation((trial if tick else base)[sample.OFF])}
        for arm, tick in ticks.items()
    }
    one = lab._sensitivity(
        cases, states, {a: {sample.OFF: t} for a, t in ticks.items()}
    )
    assert one["f02"]["shifts"] == 1 and one["f02"]["shift_changes"] == 0
    assert not any(one["controls"].values())
    assert all(type(n) is int for row in one.values() for n in row.values())
    assert lab._sum([one, one])["f02"]["shifts"] == 2


@pytest.mark.parametrize("invalid", [True, False, 0, -1, 1.0])
def test_totals_do_not_coerce_invalid_counts(invalid):
    with pytest.raises(Invalid, match="^hx885_veto$"):
        lab._sum([{"veto": {}}, {"veto": {"lost_clip": invalid}}])
    if type(invalid) is int and invalid == 0:
        assert lab._sum([{"n": 1}, {"n": invalid}]) == {"n": 1}
    else:
        with pytest.raises(Invalid, match="^hx885_totals$"):
            lab._sum([{"n": 1}, {"n": invalid}])


_SPLITS = {
    "tune": (sample.OFF, sample.ROOM, sample.QUERY),
    "guard": (sample.NEGATED, sample.UNNAMED),
    "holdout": (sample.CANCEL,),
}
_OFFSETS = dict(silent=None, geometry=0, instant=-1, budget=0, delayed=1)
_MODES = dict(normal=0, strict=3, cooldown=9)
_CAMPAIGNS = dict(forward="hx1", inverse="hx2")
_PINS = dict(forward="a" * 64, inverse="b" * 64)


def _snapshots(monkeypatch):
    # Only the synthetic bank sizes change. Keep the three splits, guard modes,
    # five pulse schedules and both traversals, including empty subgroups.
    monkeypatch.setattr(lab, "SPLITS", {s: len(keys) for s, keys in _SPLITS.items()})
    snapshots, waves = [], {}
    for split, keys in _SPLITS.items():
        cases, base, _, _ = sample._rows(*keys)
        if sample.QUERY in cases:
            sample._publish(base[sample.QUERY], sample.fake._clip())
        digests = {}
        for key in keys:
            frames = base[key]["frames"]
            waves[key] = b"".join(
                bytes([i, len(waves)]) * sample.F for i in range(frames)
            )
            digests[key] = sha(waves[key])
        blob = json.dumps([cases, dict.fromkeys(_MODES, base), digests]).encode()
        snapshots.append((split, blob))
    monkeypatch.setattr(lab.closing_inputs, "pcm", lambda root, s, k, digest: waves[k])
    return lab.ssl_guard._Prepared(tuple(snapshots))


def _trial(base, arm, count, fault):
    events, ticks = deepcopy(base), {}
    for key, event in events.items():
        eligible = key in (sample.OFF, sample.ROOM) or (
            fault == "veto" and key == sample.NEGATED
        )
        enabled = arm != "silent" and (eligible or arm == "geometry")
        ticks[key] = 40 + _OFFSETS[arm] if enabled else None
        if not enabled:
            continue
        # One new full request. A counter changes at -80 ms, the clip at +80 ms.
        gain = sample.ROOM if fault == "veto" and count == 3 else sample.OFF
        if key == gain and arm != "delayed":
            sample._publish(event, sample.fake._clip())
            if arm == "instant":
                event.update(detected=2, dropped=1)
        if key in (sample.NEGATED, sample.CANCEL) and (not eligible or count == 9):
            sample._publish(event, sample.fake._clip())
    return events, ticks


def _run(tmp_path, monkeypatch, fault=None):
    root = tmp_path.resolve()
    prepared = _snapshots(monkeypatch)
    marker = root / "synthetic-mask"
    marker.write_bytes(b"fixed")
    plans = {s: s.encode() for s in _SPLITS}
    seen, progress = [], {}
    monkeypatch.setattr(
        lab, "_prior", lambda path: ({marker: sha(b"fixed")}, plans, ["ks840_control"])
    )

    def prepare(path):
        if fault == "split":
            return lab.ssl_guard._Prepared(prepared.splits + prepared.splits[:1])
        if fault == "inputs" and len(seen) == 90:
            return lab.ssl_guard._Prepared(prepared.splits[::-1])
        return prepared

    def inventory(path, campaign, pin):
        direction = "forward" if campaign == "hx1" else "inverse"
        assert (
            path == root
            and campaign == _CAMPAIGNS[direction]
            and pin == _PINS[direction]
        )
        if fault == "receipt" and direction == "inverse" and len(seen) == 90:
            pin = "c" * 64
        return {path / f"{campaign}.done": pin}

    def capture(folder, inv, stem, split, arm, count, reverse, plan, cases, base):
        direction = "inverse" if reverse else "forward"
        campaign = _CAMPAIGNS[direction]
        assert folder == root / campaign and inv == {
            root / f"{campaign}.done": _PINS[direction]
        }
        assert stem == f"{arm}-{split}-g{count}" and plan == split.encode()
        assert tuple(cases) == tuple(base) == _SPLITS[split]
        seen.append((direction, stem))
        events, ticks = _trial(base, arm, count, fault)
        if stem == "silent-tune-g0" and fault == "silent":
            ticks[sample.OFF] = 40
        if stem == "delayed-holdout-g9" and reverse and fault == "repeat":
            ticks[sample.CANCEL] = 41
        return events, ticks, {"wall_ms": 20 if reverse else 10}

    def advance(stem, n):
        assert stem not in progress
        progress[stem] = n
        if fault == "mask" and len(progress) == 45:
            marker.write_bytes(b"changed")

    monkeypatch.setattr(lab.ssl_guard, "prepare", prepare)
    monkeypatch.setattr(lab.files, "inventory", inventory)
    monkeypatch.setattr(lab, "_capture", capture)
    result = lab.compare(root, _CAMPAIGNS, _PINS, progress=advance)
    expected = {
        f"{arm}-{s}-g{level}": len(_SPLITS[s])
        for s, level, arm in product(_SPLITS, _MODES.values(), _OFFSETS)
    }
    assert len(seen) == 90 and set(seen) == set(product(_CAMPAIGNS, expected))
    assert progress == expected and result["captures"].keys() == expected.keys()
    for proof in result["captures"].values():
        assert proof["resources"] == dict(
            forward={"wall_ms": 10}, inverse={"wall_ms": 20}
        )
    return result


def test_compare_preserves_prior_veto_and_separates_diagnostic_clocks(
    tmp_path, monkeypatch
):
    out = _run(tmp_path, monkeypatch)
    assert out["schema"] == "nexa-synthetic-hx885-v1" and out["synthetic_only"] is True
    for key in (
        "physical_actions_measured",
        "production_authorized_by_report",
        "independent_validation",
    ):
        assert out[key] is False
    assert out["pins"] == _PINS and out["campaigns"] == _CAMPAIGNS
    assert out["source"]["TEMPORAL_ENDPOINT.md"] == lab.PLAN
    assert out["ks840"] == lab.SOURCE and out["ks849"] == lab.PRIOR
    assert (
        out["masks"] == lab.receipts._SOURCE and out["baseline"] == lab.ssl_guard._DONE
    )
    assert out["veto"] == dict(budget=[], ks840=["ks840_control"])
    for mode in _MODES:
        arms = out["panels"][mode]
        assert arms["silent"]["total"]["all"]["changed"] == 0
        assert arms["geometry"]["total"]["all"]["veto"] == {
            "control_publication": 2,
            "unnamed_pulse": 1,
        }
        assert arms["delayed"]["total"]["f02"]["gained_full"] == 0
        budget = arms["budget"]["total"]
        assert budget["all"]["n"] == 6 and budget["f02"]["gained_full"] == 1
        assert budget["all"]["with_pulse"]["n"] == 2
        assert budget["all"]["without_pulse"]["n"] == 4
        shifts = out["sensitivity"][mode]
        assert shifts["guard"]["f02"]["n"] == 0
        assert shifts["total"]["all"] == dict(
            n=6,
            shifts=2,
            shift_changes=1,
            instant_change=1,
            delayed_change=1,
            shift_publications=1,
            missing=5,
            pulsed_missing=2,
            pulsed_still_missing=1,
            geometry_only=2,
        )
        assert shifts["total"]["controls"]["geometry_only"] == 2
        assert shifts["total"]["f02"]["shift_changes"] == 1
    assert sample.fake._clip()["shadow"].encode() not in encode(out)


def test_other_gains_cannot_cancel_strict_f02_or_cooldown_control_veto(
    tmp_path, monkeypatch
):
    out = _run(tmp_path, monkeypatch, "veto")
    assert out["panels"]["strict"]["budget"]["total"]["requests"]["gained_full"] == 1
    assert out["veto"] == dict(
        budget=["strict_no_complete_f02", "cooldown_control_publication"],
        ks840=["ks840_control"],
    )


@pytest.mark.parametrize(
    "fault,reason",
    [
        ("split", "hx885_splits"),
        ("inputs", "hx885_drift"),
        ("receipt", "hx885_drift"),
        ("mask", "hx885_drift"),
        ("silent", "hx885_silent"),
        ("repeat", "hx885_repeat"),
    ],
)
def test_compare_refuses_changed_inputs_and_unpaired_observations(
    tmp_path, monkeypatch, fault, reason
):
    with pytest.raises(Invalid, match=f"^{reason}$"):
        _run(tmp_path, monkeypatch, fault)
