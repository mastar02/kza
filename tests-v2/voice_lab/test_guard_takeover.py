"""GP787. Tiny invented GP1 and BA14 recordings, with no model invocations."""

from copy import deepcopy
import json
import wave

import pytest

import experiment as exp
import guard_pressure as gp
import guard_takeover as study
import live_inputs as live
from name_cover import native_score as f32
import test_bridge_proof as fixture
import test_experiment as fake
import test_live_cache as cache
from test_rearm_proof import bits

F = gp.inputs.FRAME
N = 76
ID = "tune-0-001-0"


def _case(key=ID, *, control=False, named=True):
    return dict(
        id=key,
        split=key.split("-")[0],
        request=not control,
        expected="none" if control else "off",
        named=named,
        samples=N * F,
        sha256="a" * 64,
    )


def _clip():
    return fixture.clip() | dict(score=f32(0.70), start=7 * F, end=47 * F)


def _add(e):
    e.update(selected=1, dropped=0, clips=[_clip()])


def _version(cases, added=False, crossing=f32(0.42), at=32):
    streams = {k: {} for k in gp.ARMS}
    for k, c in cases.items():
        trace = [[0.0, 0.0, 1.25] for _ in range(N)]
        trace[21][1] = f32(0.7)
        trace[at][0] = crossing
        for arm, count in gp.ARMS.items():
            clock = deepcopy(trace)
            if arm == "original":
                clock[0][2] = 4.5
            e = dict(
                id=k,
                frames=N,
                sha256=c["sha256"],
                trace=clock,
                peak=crossing,
                secondary=f32(0.7),
                max_wake_ms=clock[0][2],
                threshold=gp.FLOOR[0],
                guard=int(count != 0),
                incomplete=0,
                no_speech=0,
                detected=0,
                selected=0,
                dropped=0,
                clips=[],
            )
            if not count:
                primary = _clip() | dict(kind=1, score=crossing, shadow="")
                e.update(detected=2, dropped=1, selected=1, clips=[primary])
            elif count == 3:
                e.update(detected=1, dropped=1)
                if added:
                    _add(e)
            streams[arm][k] = e
    return streams


def _inputs(tmp_path, monkeypatch, *, index=1):
    """Exercise the sealed BA14 comparison, clocks and original GP1 reader."""
    root = tmp_path.resolve()
    bank = fake.bank(root / "tune", "tune", index=index)
    item = f"tune-0-{index:03}-0"
    wav = bank / f"{item}.wav"
    with wave.open(str(wav), "wb") as out:
        out.setparams((1, 2, 16000, 0, "NONE", ""))
        out.writeframes(bytes(N * F * 2))
    manifest = bank / "manifest.jsonl"
    case = exp.read_json(manifest) | {"samples": N * F, "sha256": exp.digest(wav)}
    fake.write(manifest, case)
    digest = exp.digest(manifest)
    monkeypatch.setattr(exp, "expected_grid", lambda *_: {item})
    monkeypatch.setitem(gp.binder.BANKS, "tune", digest)
    monkeypatch.setattr(live.cache, "BANKS", {"tune": 1})
    folder = root / live.cache.NATIVE
    cache.files(monkeypatch, folder)
    streams = _version({item: case}, added=True)
    paths, pins = {}, {}
    for arm, count in gp.ARMS.items():
        event = streams[arm][item]
        side = fixture.sidecar("current", digest, N)
        if arm == "original":
            for field in ("requested", "stored"):
                side[field]["adapter"] = live.cache.format_v1.OLD_ADAPTERS
        if arm in ("original", "normal"):
            history = live.cache.format_v1.history
            key = {k: side["stored"][k] for k in history.KEY_ORDER}
            scores = [
                dict(
                    primary=bits(a),
                    bank=bits(b),
                    vad=bits(0.1),
                    probe=bits(0.0),
                    native_wake_ms=bits(t),
                )
                for a, b, t in event["trace"]
            ]
            signal = dict(
                id=item, frames=["d" * 64] * N, wav=case["sha256"], pcm="e" * 64
            )
            raw = cache.archive(
                dict(key=key, waves=[dict(signal=signal, scores=scores)])
            )
            if arm == "original":
                pin = cache.write(root / "rc24b-cache-tune/inference.json", raw)
                monkeypatch.setitem(gp.CACHES, "tune", pin)
            else:
                pin = cache.write(folder / "tune.json", raw)
        if count:
            side["policy"]["guard_rejections"] = count
        paths[arm] = path = root / f"{arm}.jsonl"
        pins[path] = cache.write(path, cache.encoded(event) + b"\n")
        side.update(
            cache_sha256=pin,
            capture_sha256=pins[path],
            recorded_wake_sum_ms=sum(t[2] for t in event["trace"]),
        )
        pins[gp.sidecar(path)] = cache.write(gp.sidecar(path), cache.encoded(side))
        if arm == "original":
            monkeypatch.setitem(
                gp.ORIGINAL, "tune", (pins[path], pins[gp.sidecar(path)])
            )
    seal = cache.seal(folder)
    monkeypatch.setattr(live, "NATIVE_SEAL", seal)
    _, parity = live.cache.proof(root, seal)
    proof = cache.encoded(dict(inputs=seal, cache_parity=parity))
    monkeypatch.setattr(live, "PROOF", cache.write(root / "rc51ba14proof1.json", proof))
    return root, "tune", paths, pins, live.basis(root)[1]["tune"]


def test_historical_and_live_clocks_are_verified_independently(tmp_path, monkeypatch):
    args = _inputs(tmp_path, monkeypatch)
    cases, streams = study.load(*args)
    assert streams["original"][ID]["max_wake_ms"] == 4.5
    assert streams["normal"][ID]["max_wake_ms"] == 1.25
    result = study.report(cases, _version(cases), streams)
    assert result["veto"] == {} and not result["historical_drift"]
    panel = result["groups"]["strict"]["requests"]
    assert panel["gained"] == panel["added_quiet"] == 1
    assert panel["guard_before"] == panel["guard_after"] == 1
    assert panel["selected_before"] == panel["dropped_after"] == 0
    assert panel["selected_after"] == panel["dropped_before"] == 1


@pytest.mark.parametrize(
    "defect,reason",
    [
        ("original", "unregistered_original"),
        ("parity", "gp787_basis"),
        ("old", "gp787_sidecar"),
        ("foreign", "gp787_sidecar"),
        ("adapter", "gp787_sidecar"),
        ("marker", "pressure_marker"),
        ("zero", "cache_mismatch"),
        ("probe", "cache_mismatch"),
        ("trace", "gp787_trace"),
        ("replay", "case_order"),
    ],
)
def test_resealed_mix_never_supplies_an_arm(tmp_path, monkeypatch, defect, reason):
    args = _inputs(tmp_path, monkeypatch)
    _, _, paths, pins, parity = args
    arm = "normal" if defect == "zero" else "strict"
    path = paths[arm]
    side = gp.sidecar(path)
    data = exp.read_json(side)
    if defect == "original":
        pins[paths["original"]] = pins[path]
    elif defect == "parity":
        parity["current"] = "0" * 64
    elif defect in ("old", "foreign"):
        data["cache_sha256"] = parity["previous"] if defect == "old" else "c" * 64
    elif defect == "adapter":
        data["stored"]["adapter"] = live.cache.format_v1.OLD_ADAPTERS
    elif defect in ("zero", "marker"):
        data["policy"]["guard_rejections"] = 0 if defect == "zero" else 9
    elif defect == "probe":
        data["requested"]["probe"] = gp.binder.PROBE
    else:
        events = exp.read_json(path)
        if defect == "trace":
            events["trace"][0][2], events["trace"][-1][2] = 1.0, 1.5
            events["max_wake_ms"] = 1.5
        else:
            events["id"] = "holdout-0-001-0"
        pins[path] = data["capture_sha256"] = cache.write(path, cache.encoded(events))
    pins[side] = cache.write(side, cache.encoded(data))
    with pytest.raises(exp.Invalid, match=f"^{reason}$"):
        study.load(*args)


@pytest.mark.parametrize(
    "value,frame,supported",
    [
        (gp.FLOOR[0], 32, True),
        (f32(0.44999996), 46, True),
        (gp.FLOOR[3], 32, False),
        (f32(0.39999997), 32, False),
        (f32(0.42), 20, False),
        (f32(0.42), 21, False),
        (f32(0.42), 47, False),
    ],
)
def test_support_uses_f32_and_an_earlier_secondary_inside_the_actual_crop(
    value, frame, supported
):
    cases = {ID: _case()}
    base = _version(cases, False, value, frame)
    candidate = _version(cases, True, value, frame)
    result = study.report(cases, base, candidate)
    assert result["veto"] == ({} if supported else {"strict_unsupported": 1})
    assert result["first"]["strict_changed"] == [ID]
    assert result["groups"]["strict"]["f02"]["added_secondary"] == 1
    assert result["groups"]["strict"]["controls"]["n"] == 0


def test_control_debits_cannot_cancel_against_requests_or_a_repeat():
    named, unnamed = "tune-0-056-0", "tune-0-017-0"
    cases = {
        named: _case(named, control=True),
        unnamed: _case(unnamed, control=True, named=False),
    }
    base = _version(cases)
    candidate = _version(cases, True)
    candidate["strict"][named]["clips"][0]["shadow_ms"] += 20
    replica = deepcopy(candidate)
    replica["strict"][named]["clips"][0]["shadow_ms"] += 50
    replica["strict"][unnamed]["clips"][0]["command_tail"] = "unknown"
    result = study.report(cases, base, candidate, replica)
    assert result["veto"] == {"strict_control_changed": 2, "replica_strict": 1}
    assert result["replica"]["strict"] == {"first": [unnamed], "changed": 1}
    strict = result["groups"]["strict"]
    assert (strict["controls"]["gained"], strict["unnamed"]["gained"]) == (2, 1)
    assert strict["f02"]["n"] == strict["requests"]["n"] == 0
    assert result["production_authorized_by_report"] is False
    assert "synthetic string" not in json.dumps(result)


@pytest.mark.parametrize(
    "field",
    [
        "solo",
        "shadow",
        "rms",
        "score",
        "command_tail",
        "start",
        "end",
        "leading_speech_cut",
    ],
)
def test_existing_clip_changes_are_losses_even_at_equal_cardinality(field):
    cases = {ID: _case()}
    before = _version(cases, True)
    after = deepcopy(before)
    clip = after["strict"][ID]["clips"][0]
    clip[field] = {
        "solo": False,
        "shadow": "alternate",
        "rms": 0.4,
        "score": 0.6,
        "command_tail": "continued",
        "start": 8 * F,
        "end": 48 * F,
        "leading_speech_cut": True,
    }[field]
    result = study.report(cases, before, after)
    assert result["veto"]["strict_lost_clips"] == 1
    assert result["groups"]["strict"]["all"]["lost"] == 0


def test_primary_guard_and_unchanged_arms_are_independent():
    cases = {ID: _case()}
    base = _version(cases)
    candidate = deepcopy(base)
    candidate["normal"][ID]["clips"][0]["solo"] = False
    candidate["cooldown"][ID]["guard"] = 0
    candidate["strict"][ID]["guard"] = 0
    candidate["strict"][ID].update(
        selected=1, clips=deepcopy(base["normal"][ID]["clips"])
    )
    result = study.report(cases, base, candidate)
    assert result["veto"] == {
        k: 1
        for k in (
            "normal_changed",
            "cooldown_changed",
            "strict_primary_changed",
            "strict_guard_changed",
            "strict_unsupported",
        )
    }
    assert result["historical_drift"] and not result["historical"]["base"]["changed"]


@pytest.mark.parametrize("drift", ["trace", "identity", "order", "incomplete"])
def test_misalignment_is_invalid_not_a_paired_gain(drift):
    cases = {k: _case(k) for k in (ID, "tune-0-004-0")}
    base = _version(cases)
    candidate = _version(cases, True)
    strict = candidate["strict"]
    if drift == "trace":
        strict[ID]["trace"][-1][0] = 0.25
    elif drift == "identity":
        strict[ID]["id"] = "holdout-0-003-0"
    elif drift == "order":
        candidate["strict"] = dict(reversed(strict.items()))
    else:
        strict.pop(ID)
    with pytest.raises(exp.Invalid):
        study.report(cases, base, candidate)


def test_lost_secondary_and_gain_on_another_wave_never_cancel():
    literal, variant = ID, "tune-0-004-0"
    cases = {k: _case(k) for k in (literal, variant)}
    before = _version(cases)
    after = deepcopy(before)
    _add(before["strict"][literal])
    _add(after["strict"][variant])
    clip = after["strict"][variant]["clips"][0]
    clip.update(leading_speech_cut=True, command_tail="continued")
    result = study.report(cases, before, after)
    assert result["veto"] == {"strict_lost_clips": 1, "strict_selected_lost": 1}
    assert result["first"]["strict_lost_clips"] == [literal]
    for group in ("all", "requests", "f02"):
        p = result["groups"]["strict"][group]
        assert p["gained"] == p["lost"] == p["added_cut"] == p["added_continued"] == 1
        assert p["added_quiet"] == p["added_unknown"] == 0


def test_duplicate_interval_and_changed_order_are_not_new_evidence():
    cases = {ID: _case()}
    base = _version(cases, True)
    after = deepcopy(base)
    event = after["strict"][ID]
    event["clips"].append(_clip() | {"shadow_ms": 99})
    event.update(selected=2, detected=2)
    duplicate = study.report(cases, base, after)
    assert duplicate["veto"] == {"strict_reused_interval": 1}
    assert duplicate["groups"]["strict"]["all"]["added_clips"] == 1
    event["clips"][1].update(start=48 * F, end=75 * F)
    reversed_order = deepcopy(after)
    reversed_order["strict"][ID]["clips"].reverse()
    assert study.report(cases, after, reversed_order)["veto"] == {"strict_reordered": 1}


def test_previously_exposed_control_with_no_publication_still_has_a_debit():
    key = "guard-0-000-0"
    cases = {key: _case(key, control=True)}
    base = _version(cases)
    candidate = deepcopy(base)
    candidate["strict"][key].update(dropped=0, no_speech=1)
    result = study.report(cases, base, candidate)
    assert result["veto"] == {"strict_control_changed": 1}
    assert result["groups"]["strict"]["controls"]["added_clips"] == 0
    assert result["groups"]["strict"]["controls"]["no_speech_changed"] == 1


def test_guard_is_required_even_with_an_in_range_score():
    cases = {ID: _case()}
    before = _version(cases)
    after = _version(cases, True)
    for run in (before, after):
        run["strict"][ID]["guard"] = 0
    assert study.report(cases, before, after)["veto"] == {"strict_unsupported": 1}


@pytest.mark.parametrize(
    "added,change",
    [
        (0, dict(dropped=1, no_speech=1)),
        (0, dict(dropped=1, incomplete=1)),
        (0, dict(detected=3, dropped=3)),
        (0, dict(selected=1, dropped=1)),
        (1, dict(dropped=2)),
        (1, dict(dropped=0)),
        (1, dict(detected=3)),
        (1, dict(selected=2)),
        (1, dict(no_speech=1)),
        (1, dict(incomplete=1)),
        (2, dict(selected=2, dropped=0)),
    ],
)
def test_strict_debits_unexplained_changes_even_in_valid_inputs(
    tmp_path, added, change
):
    cases = {ID: _case()}
    base = _version(cases)
    for stream in base.values():
        trace = stream[ID]["trace"]
        trace[55][1] = trace[71][1] = f32(0.7)
        trace[60][0] = f32(0.42)
    base["strict"][ID].update(guard=2, detected=2, dropped=2)
    candidate = deepcopy(base)
    event = candidate["strict"][ID]
    if added:
        event.update(selected=1, dropped=1, clips=[_clip()])
    assert study.report(cases, base, candidate)["veto"] == {}
    if added == 2:
        event["clips"].append(_clip() | dict(start=48 * F, end=75 * F))
    event.update(change)
    for run in (base, candidate):
        path = tmp_path / "strict.jsonl"
        path.write_bytes(cache.encoded(run["strict"][ID]) + b"\n")
        assert gp.read_events(path, cases, 3) == run["strict"]
    result = study.report(cases, base, candidate)
    assert result["groups"]["strict"]["requests"]["added_clips"] == added
    assert result["veto"] == {"strict_unexplained": 1}
    assert result["first"]["strict_unexplained"] == [ID]


def test_reversed_arm_order_validates_the_original_before_using_its_trace():
    cases = {ID: _case()}
    run = dict(reversed(_version(cases).items()))
    assert study.report(cases, run, run, run)["veto"] == {}
    run["original"].pop(ID)
    with pytest.raises(exp.Invalid, match="^case_order$"):
        study.report(cases, run, run)


@pytest.mark.parametrize(
    "value,reason",
    [(None, "gp787_input"), ({}, "gp787_input"), ({"frames": []}, "bad_capture")],
)
def test_malformed_original_fails_closed(value, reason):
    cases = {ID: _case()}
    run = dict(reversed(_version(cases).items()))
    run["original"][ID] = value
    with pytest.raises(exp.Invalid, match=f"^{reason}$"):
        study.report(cases, run, run)


@pytest.mark.parametrize("arm,count", [("extra", 0), ("strict", 9), ("normal", False)])
def test_arm_contract_is_closed_even_if_producer_enum_drifts(monkeypatch, arm, count):
    cases = {ID: _case()}
    run = _version(cases)
    monkeypatch.setitem(gp.ARMS, arm, count)
    run.setdefault(arm, {})
    with pytest.raises(exp.Invalid, match="^gp787_arms$"):
        study.report(cases, run, run)


@pytest.mark.parametrize("detected", [0, 1])
def test_single_room_drops_can_precede_selection_but_need_a_detection(
    tmp_path, detected
):
    cases = {ID: _case()}
    run = _version(cases)
    event = run["strict"][ID]
    event.update(detected=detected, dropped=detected)
    assert study.report(cases, run, run)["veto"] == {}
    event["dropped"] += 1
    path = tmp_path / "strict.jsonl"
    path.write_bytes(cache.encoded(event) + b"\n")
    assert gp.read_events(path, cases, 3) == run["strict"]
    with pytest.raises(exp.Invalid, match="^gp815_dropped$"):
        study.report(cases, run, run)


@pytest.mark.parametrize("value,ok", [(0.4, True), (0.44999998, False)])
def test_takeover_uses_native_primary_gate_on_short_json(value, ok):
    cases = {ID: _case()}
    run = _version(cases, crossing=value)
    after = _version(cases, True, crossing=value)
    assert study.report(cases, run, after)["veto"] == (
        {} if ok else {"strict_unsupported": 1}
    )
