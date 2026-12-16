"""LP6. Tiny local traces from synthetic LP1 frames only."""

from copy import deepcopy

import pytest

import early_quiet as eq
import late_pressure as sealed
import late_pressure_inputs as lp
import onset_pressure as lp4
from experiment import Invalid
from late_pressure_test import F, N, event, signal


def _sample():
    data = signal()
    row, pcm, ticks = data
    meta = lp4.schedule(row, ticks)

    def side(candidate):
        runs = []
        for s in lp.arms(row | {"slots": lp4.physical(meta)}):
            pulse = s["p"]
            start = max(8, pulse + 33 - N) if pulse is not None and not candidate else 8
            run = event(data, s, start=start)
            if pulse is not None:
                run["timeline"]["no_speech"] = [pulse + (20 if candidate else 32)]
            runs.append(run)
        return meta | dict(runs=runs)

    return row, pcm, ticks, side(False), side(True)


def test_two_anchors_count_once_per_physical_trial():
    data = _sample()
    parts = eq.aggregate(*data)
    assert parts["grid"]["n"] == 4
    assert parts["control"]["n"] == 1
    assert parts["control"]["changed"] == parts["control"]["early_rejections"] == 0
    assert parts["causal_31"]["alias"] == parts["annotated_31"]["n"] == 1
    p = parts["pressure"]
    assert p["waves"] == p["waves_gained_complete_request"] == 1
    assert p["early_rejections"] == p["paired_releases"] == p["n"] == 3
    assert (p["paired_before_ms"], p["paired_after_ms"], p["paired_saved_ms"]) == (
        7680,
        4800,
        2880,
    )
    assert p["before_complete"] == 1 and p["after_complete"] == 3
    assert (
        p["gained_complete_request"] == p["pcm_change"] == p["publication_change"] == 2
    )
    assert p["before_prefix_samples"] == 3 * F - 4 and p["after_prefix_samples"] == 0
    assert p["before_fragmented"] == p["after_fragmented"] == 0
    assert p["detection_change"] == p["veto"] == 0
    summary = eq.Summary()
    summary.add(*data)
    assert (
        summary.groups["off"]["pressure"]
        == p
        == summary.banks["tune"]["actions"]["pressure"]
    )
    assert data[0]["id"].encode() not in sealed.encode(summary.groups)


@pytest.mark.parametrize("offset", [0, 1, 19, 20])
@pytest.mark.parametrize("fault", ["zero", "loud", "vad"])
def test_quiet_window_includes_trigger_and_frame_twenty(offset, fault):
    top = lp.native_score(0.004)
    quiet = lp.Tick(lp.bits(0.2) - 1, 0, top)
    ticks = [quiet] * 36
    eq._silence(ticks, 15, 0)
    ticks[15 + offset] = dict(
        zero=lp.Tick(0, 0, 0.0),
        loud=lp.Tick(0, 0, lp.cache.probability(lp.bits(0.004) + 1)),
        vad=lp.Tick(lp.bits(0.2), 0, 0.001),
    )[fault]
    with pytest.raises(Invalid, match="not_quiet"):
        eq._silence(ticks, 15, 0)


def test_full_unvoiced_prefix_can_be_loud_but_inherited_cut_is_ineligible():
    quiet = lp.Tick(0, 0, 0.001)
    voiced = lp.Tick(lp.bits(0.35), 0, lp.native_score(0.002))
    ticks = [quiet] * 65
    ticks[25:40] = [lp.Tick(lp.bits(0.35) - 1, 0, 0.06)] * 15
    eq._silence(ticks, 40, 25)
    with pytest.raises(Invalid, match="not_quiet"):
        eq._silence(ticks, 40, 26)
    ticks[25] = voiced
    with pytest.raises(Invalid, match="not_quiet"):
        eq._silence(ticks, 40, 0)
    ticks[25] = quiet
    ticks[5:9] = [voiced] * 4
    with pytest.raises(Invalid, match="prior_clause"):
        eq._silence(ticks, 40, 0)
    eq._silence(ticks, 40, 6)
    ticks[4:9] = [voiced] * 4 + [quiet]
    eq._silence(ticks, 40, 0)


@pytest.mark.parametrize(
    "fault",
    [
        "nineteen",
        "twenty_one",
        "baseline",
        "same_timeline",
        "guard",
        "cut",
        "dropped",
        "reused",
        "score",
        "unexpected_detection",
        "slot",
        "repeated_control",
        "pcm",
        "lost_terminal",
    ],
)
def test_unexplained_or_mixed_evidence_fails_closed(fault):
    row, pcm, ticks, a, b = _sample()
    x, y = a["runs"][1], b["runs"][1]
    if fault in ("nineteen", "twenty_one"):
        y["timeline"]["no_speech"][0] += -1 if fault == "nineteen" else 1
    elif fault == "baseline":
        x["timeline"]["no_speech"][0] -= 12
    elif fault == "same_timeline":
        y["timeline"] = deepcopy(x["timeline"])
        y["clips"] = deepcopy(x["clips"])
        y["clips"][0]["cut"] = True
    elif fault == "guard":
        trace = y["timeline"]
        i = y["p"] + 20
        trace["states"] = trace["states"][:i] + "S" + trace["states"][i + 1 :]
    elif fault == "cut":
        b["runs"][0]["clips"][0]["cut"] = b["runs"][-1]["clips"][0]["cut"] = True
    elif fault == "dropped":
        y["timeline"]["dropped"] = 1
    elif fault == "reused":
        y["clips"] = event((row, pcm, ticks), y, start=-3)["clips"]
    elif fault == "score":
        y["clips"][0]["score"] = lp.bits(0.99)
    elif fault == "unexpected_detection":
        y["timeline"]["detected"][1] += 1
    elif fault == "slot":
        b["slots"][0]["run"] = True
    elif fault == "repeated_control":
        b["runs"][-1]["clips"].clear()
    elif fault == "pcm":
        y["clips"][0]["pcm"] = "0" * 64
    elif fault == "lost_terminal":
        y["timeline"]["no_speech"].clear()
    with pytest.raises(Invalid):
        eq.aggregate(row, pcm, ticks, a, b)


def test_prior_events_publications_and_terminal_must_match_until_release():
    a = dict(
        timeline=dict(
            states="N" * 60,
            detected=[1, 25],
            selected=[8],
            no_speech=[57],
            yielded=[],
            incomplete=[],
            blocked=[],
        ),
        clips=[dict(cut=False)],
    )
    b = deepcopy(a)
    b["timeline"]["no_speech"] = [45]
    assert eq._difference(a, b, {45}) == (25, 57)
    b["clips"][0]["cut"] = True
    with pytest.raises(Invalid, match="prior_publication"):
        eq._difference(a, b, {45})
    b["clips"] = a["clips"]
    b["timeline"]["blocked"] = [23]
    with pytest.raises(Invalid, match="prior_event"):
        eq._difference(a, b, {45})
    a["timeline"]["no_speech"] = [45]
    with pytest.raises(Invalid, match="prior_transition"):
        eq._difference(a, b, {45})


def test_lp5_membership_and_fragmentation_come_only_from_b():
    row, pcm, ticks, a, b = _sample()
    run = a["runs"][1]
    first = event((row, pcm, ticks), run, start=run["p"] - N, stop=10)["clips"][0]
    first["score"] = lp.bits(0.99)
    run["clips"].insert(0, first)
    run["timeline"].update(selected=[N + 9, N + 18], published=2, no_speech=[])
    parts = eq.aggregate(row, pcm, ticks, a, b)
    tally = parts["lp5"]
    assert tally["n"] == tally["waves"] == tally["before_fragmented"] == 1
    assert tally["before_complete"] == tally["after_fragmented"] == 0
    assert tally["gain_complete"] == tally["after_complete"] == 1
    assert tally["veto"] == 0
    # Neither order nor splitting can turn two fragments into an intact request.
    reverse = eq._metrics(row, ticks, b["runs"][1], run, set(), None)
    assert (
        reverse["more_multiple"]
        == reverse["lost_complete_request"]
        == reverse["veto"]
        == 1
    )


def test_cut_exposure_including_different_pcm_and_new_control():
    row, pcm, ticks, a, b = _sample()
    a["runs"][1]["clips"][0]["cut"] = True
    p = eq.aggregate(row, pcm, ticks, a, b)["annotated_31"]
    assert (
        p["veto"] == p["gain_complete"] == p["exposed_marked"] == p["pcm_change"] == 1
    )
    run = a["runs"][1]
    run["clips"].clear()
    run["timeline"].update(selected=[], published=0)
    control = dict(row, request=False, action=False)
    p = eq.aggregate(control, pcm, ticks, a, b)["annotated_31"]
    assert p["veto"] == p["new_control"] == p["gain_published"] == 1
    assert p["exposed_marked"] == p["gained_complete_request"] == 0


def test_no_pulse_release_and_unclosed_original_are_not_padded():
    row, _, ticks = signal(first=2, onset=26, frames=36)
    hit = N + 2
    trace = dict(
        states="N" * len(ticks),
        detected=[hit],
        no_speech=[],
        selected=[],
        incomplete=[],
        blocked=[],
        yielded=[],
        dropped=0,
        published=0,
    )
    old = dict(timeline=trace, p=None, clips=[])
    new = deepcopy(old)
    new["timeline"]["no_speech"] = [hit + 20]
    assert eq._audit(row, old, ticks, False) == set()
    early = eq._audit(row, new, ticks, True)
    first = eq._difference(old, new, early)
    assert first == (hit, None)
    out = eq._metrics(row, ticks, old, new, early, first)
    assert (
        out["early_natural"]
        == out["original_open_at_eof"]
        == out["before_first_open_at_eof"]
        == 1
    )
    assert out["paired_releases"] == out["paired_saved_ms"] == 0
    assert out["after_first_release_ms"] == 1600


def test_unrecorded_crossing_after_release_is_rejected():
    row, _, ticks, _, right = _sample()
    run = right["runs"][1]
    index = run["p"] + 21
    ticks[index] = lp.Tick(0, lp.bits(0.4), 0.001)
    with pytest.raises(Invalid, match="crossings"):
        eq._audit(row, run, ticks, True)


def test_lp5_reference_cannot_be_dropped_to_get_a_report():
    summary = eq.Summary()
    summary.add(*_sample())
    with pytest.raises(Invalid, match="lp6_cohort"):
        summary.finish()


def test_sources_bind_both_historical_trees_independently_of_current_head(monkeypatch):
    trees = dict(lp4.ARMS.values()) | {eq.COMMIT: eq.TREE}
    monkeypatch.setattr(sealed, "git", lambda _, arg: trees[arg.split(":")[0]])

    def capture(command, **kwargs):
        ref, path = command[-1].split(":")
        assert ref in trees
        changed = path.endswith(("tests/onset_pressure.rs", "src/runtime.rs"))
        return (ref if changed else "same source").encode()

    monkeypatch.setattr(eq.subprocess, "check_output", capture)
    assert eq.producers()["C"]["git"] == eq.COMMIT
    trees[eq.COMMIT] = "0" * 40
    with pytest.raises(Invalid, match="lp6_producer"):
        eq.producers()


@pytest.fixture
def mini(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    path = root / "plan.json"
    row, pcm, ticks, a, b = _sample()
    monkeypatch.setattr(lp, "SPLITS", dict(tune=1, guard=0, holdout=0))
    monkeypatch.setattr(eq, "LP5", dict.fromkeys(eq.LP5, 0))
    monkeypatch.setattr(lp, "inputs", lambda _: iter([(row, pcm, ticks)]))
    monkeypatch.setattr(sealed, "identify", lambda: ("restored", {}))
    monkeypatch.setattr(lp4, "PLAN", sealed.save(path, sealed.plan([row], {})))
    headers = {arm: dict(arm=arm, git=arm, plan=lp4.PLAN) for arm in ("B", "C")}
    monkeypatch.setattr(eq, "producers", lambda: headers)
    args = [str(root), str(path)]
    for arm, side in (("B", a), ("C", b)):
        output = root / (arm + ".jsonl")
        raw = b"".join(
            map(sealed.encode, [headers[arm], side, dict(complete=1, plan=lp4.PLAN)])
        )
        output.write_bytes(raw)
        monkeypatch.setattr(eq, arm, lp.sha(raw))
        args.extend(["--" + arm.lower(), str(output), lp.sha(raw)])
    report = root / "out.json"
    return args + ["--report", str(report)], report


def test_reproduction_from_a_later_clean_checkout_and_no_clobber(
    mini, monkeypatch, capsys
):
    args, report = mini
    assert eq.main(args) == 0
    digest = sealed.parse(capsys.readouterr().out)["sha256"]
    raw = sealed.pinned(report, digest)
    data = sealed.parse(raw)
    assert not data["production_authorized"] and not data["veto"]
    assert data["groups"]["all"]["pressure"]["n"] == 3
    assert b"tune-0-001-0" not in raw
    assert report.stat().st_mode & 0o077 == 0
    assert eq.main(args) == 1
    monkeypatch.setattr(sealed, "identify", lambda: ("later", {}))
    assert eq.main([*args, "--verify", digest]) == 0
    report.write_bytes(raw + b" ")
    assert eq.main([*args, "--verify", lp.sha(raw + b" ")]) == 1


@pytest.mark.parametrize(
    "defect",
    ["sha", "source", "footer", "extra", "duplicate", "changed", "score", "plan"],
)
def test_bad_provenance_writes_nothing(mini, monkeypatch, defect, capsys):
    args, out = mini
    path = out.parent / "C.jsonl"
    lines = path.read_bytes().splitlines(keepends=True)
    if defect == "source":
        lines[0] = sealed.encode({"arm": "secret"})
    elif defect == "footer":
        lines.pop()
    elif defect == "extra":
        lines.append(lines[-1])
    elif defect == "duplicate":
        lines[1] = b'{"id":"secret","id":true}\n'
    elif defect == "changed":
        lines[1] = lines[1].replace(b'"frames":24', b'"frames":25')
    elif defect == "score":
        record = sealed.parse(lines[1])
        record["runs"][1]["served"] = "1" * 64
        lines[1] = sealed.encode(record)
    elif defect == "plan":
        (out.parent / "plan.json").write_bytes(b"secret")
    else:
        lines[1] += b" "
    raw = b"".join(lines)
    path.write_bytes(raw)
    args[7] = lp.sha(raw)
    if defect != "sha":
        monkeypatch.setattr(eq, "C", lp.sha(raw))
    assert eq.main(args) == 1
    assert not out.exists() and "secret" not in capsys.readouterr().err
