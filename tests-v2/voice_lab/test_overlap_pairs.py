"""WK219-A. Fabricated VD86 inputs, including both historical verification paths."""

from copy import deepcopy
import json
from pathlib import Path
import shutil

import numpy as np
import pytest

from experiment import Invalid
from hybrid_run import encode, sha
import overlap_pairs as lab
from test_dual_phase_events import F, cross, publish
import test_fresh_detection as samples
from test_onset_evidence import _activity, _case, _ticks, _vd86

sparse = samples.lab


@pytest.fixture(scope="module")
def panel(sparse):
    grid, raw = sparse
    slots = [(case, x, m) for case, m, x in grid]
    events = deepcopy([raw.get(i) for i in range(len(slots))])
    activity = [
        None if x is None else _activity(x, e["id"], m["sha256"])
        for (_, x, m), e in zip(slots, events, strict=True)
    ]

    def deliver(k, kind):
        clip = publish(events[k], kind)
        x = slots[k][1][clip["start"] : clip["end"]].astype("<f8")
        clip["rms"] = float(np.float32(np.sqrt(np.mean(x * x))))
        return clip

    # A control loses its publication after selection. A different
    # control acquires one despite a bank crossing already present in far.
    deliver(641, 1)
    cross(events[642], 5)
    events[642].update(detected=1, selected=1, dropped=1)
    cross(events[765], 5)
    cross(events[765], 5, tick=37)
    deliver(766, 5)
    deliver(1021, 1)
    cross(events[1023], 1)
    events[1023].update(detected=1, no_speech=1)
    return slots, events, activity


@pytest.fixture(scope="module")
def result(panel):
    return lab.report(*panel)


def test_all_denominators_and_same_position_transitions(result):
    assert result.keys() == {"overlap", "music"}
    for groups in result.values():
        assert len(groups) == 24
        for k, n in {
            "all": 384,
            "request": 192,
            "control": 192,
            "f02": 30,
            "off_literal": 6,
            "off_variant": 24,
            "split/design/off_literal": 2,
            "split/evaluation/request": 128,
            "split/evaluation/control": 128,
        }.items():
            assert groups[k]["scheduled"] == n
        for cell in groups.values():
            n = cell["paired"]
            assert (
                cell["scheduled"]
                == n + cell["far_only"] + cell["other_only"] + cell["both_missing"]
            )
            for value in cell["counts"].values():
                assert value["far"] == value["lost"] + value["both"]
                assert value["other"] == value["gained"] + value["both"]
                assert value["other"] + value["lost"] + value["neither"] == n
            for key in ("lost", "gained"):
                assert (
                    sum(cell[f"detection_{key}"].values())
                    == cell["counts"]["detected"][key]
                )
                assert (
                    sum(cell[f"publication_{key}"].values())
                    == cell["counts"]["published"][key]
                )
    overlap = result["overlap"]
    assert overlap["all"]["paired"] == 4 and overlap["all"]["far_only"] == 3
    assert result["music"]["all"]["paired"] == 7
    # A pair of opposite changes is not a stable population.
    controls = overlap["split/evaluation/control"]
    assert controls["counts"]["published"] == dict(
        far=2, other=1, both=0, lost=2, gained=1, neither=0
    )
    assert controls["publication_lost"] == dict(
        no_crossing=1, crossing_no_detection=0, detected_no_publication=1
    )
    assert controls["publication_gained"]["crossing_no_detection"] == 1
    assert controls["detection_lost"] == dict(
        neither=1, primary_only=0, secondary_only=0, both=0
    )
    assert controls["detection_gained"] == dict(
        neither=0, primary_only=0, secondary_only=1, both=0
    )
    assert controls["counts"]["dropped"]["gained"] == 1
    assert controls["counts"]["ft97_no_prior_vad"]["lost"] == 1
    assert controls["counts"]["secondary_crossing"]["both"] == 1
    assert controls["counts"]["primary_crossing"]["lost"] == 2
    assert result["music"]["control"]["counts"]["no_speech"]["gained"] == 1


def test_nominal_start_end_and_cut_are_separate_from_delivery(result):
    cell = result["overlap"]["off_literal"]
    assert cell["paired"] == cell["far_only"] == 1
    flags = cell["counts"]
    assert flags["published"]["both"] == 1
    assert flags["first_full"]["lost"] == flags["first_full_quiet_uncut"]["lost"] == 1
    assert flags["first_early"]["gained"] == flags["first_continued"]["gained"] == 1
    assert flags["first_cut"]["gained"] == 0
    # A far clip lacking its overlap counterpart counts only in music.
    assert flags["first_cut"]["far"] == 0
    music = result["music"]["off_literal"]
    assert music["counts"]["first_cut"]["far"] == 1
    assert music["counts"]["first_secondary"]["lost"] == 1
    assert music["publication_lost"] == dict(
        no_crossing=1, crossing_no_detection=1, detected_no_publication=0
    )


@pytest.mark.parametrize("index", [517, 518])
def test_missing_or_rejected_mix_never_adds_a_transition(panel, index):
    slots, events, activity = map(list, panel)
    case, _, m = slots[index]
    missing = dict(
        m,
        status="vd54_saturation",
        samples=None,
        onset=None,
        end=None,
        active_onset=None,
        active_end=None,
        pcm_sha256=None,
        sha256=None,
    )
    slots[index] = (case, None, missing)
    events[index] = activity[index] = None
    cell = lab.report(slots, events, activity)["overlap"][
        "split/evaluation/off_literal"
    ]
    assert cell["paired"] == 0 and cell["scheduled"] == 4
    assert cell["far_only"] == cell["other_saturation_rejected"] == int(index == 518)
    assert cell["other_only"] == cell["far_saturation_rejected"] == int(index == 517)
    assert all(sum(value.values()) == 0 for value in cell["counts"].values())


def test_lost_silent_lead_not_inferred_as_delivery():
    slot, event, activity = _case(_ticks() + _ticks())
    slot[1].setflags(write=False)
    slot[2].update(onset=0, end=len(slot[1]), active_onset=11 * F, active_end=30 * F)
    flags = lab._observe(slot, event, activity)
    assert {
        "ft97_opportunity",
        "ft97_short_lead",
        "ft97_eligible",
        "crossing_no_detection",
        "secondary_crossing",
    } <= flags
    assert not {"detected", "published", "primary_crossing"} & flags
    event["guard"] = 1
    assert lab._observe(slot, event, activity) == {
        "secondary_only",
        "secondary_crossing",
        "crossing",
        "guard",
        "crossing_no_detection",
    }


@pytest.mark.parametrize("axis,threshold", [(0, 0.4), (1, 0.55)])
def test_crossings_include_exact_binary32_threshold(panel, axis, threshold):
    slots, events, activity = panel
    for crossed, level in enumerate(
        (np.nextafter(np.float32(threshold), np.float32(0)), np.float32(threshold))
    ):
        row = deepcopy(events[1022])
        row[("peak", "secondary")[axis]] = float(level)
        row["trace"][32] = [0.0, 0.0, 1.0]
        row["trace"][32][axis] = float(level)
        flags = lab._observe(slots[1022], row, activity[1022])
        assert ("crossing" in flags) == bool(crossed)
        assert (("primary_crossing", "secondary_crossing")[axis] in flags) == bool(
            crossed
        )


@pytest.mark.parametrize("side", range(3))
@pytest.mark.parametrize("edit", ("truncate", "duplicate", "swap", "hole"))
def test_reject_wrong_grid_alias_order_and_holes(panel, side, edit):
    data = list(map(list, panel))
    column = data[side]
    if edit == "truncate":
        column.pop()
    elif edit == "duplicate":
        column[517] = column[518]
    elif edit == "swap":
        column[517], column[518] = column[518], column[517]
    else:
        column[6] = column[517]
    with pytest.raises(Invalid):
        lab.report(*data)


def test_clock_only_and_read_only(panel, result):
    slots, events, activity = panel
    copy = deepcopy(events)
    copy[517]["max_wake_ms"] = 2.0
    copy[517]["trace"][0] = [*copy[517]["trace"][0][:2], 2.0]
    before = sha(encode((copy, activity)))
    assert lab.report(slots, copy, activity) == result
    assert before == sha(encode((copy, activity)))
    assert all(x is None or not x.flags.writeable for _, x, _ in slots)
    copy[517]["clips"][0]["rms"] = 0.97
    with pytest.raises(Invalid, match="vd54f_rms"):
        lab.report(slots, copy, activity)


@pytest.fixture(scope="module")
def source(tmp_path_factory):
    root = tmp_path_factory.mktemp("invented").resolve()
    baseline, activity = _vd86(root)
    ft97 = lab.onset.evaluate(root, "vd86", baseline, activity)
    return root, baseline, ft97, activity


@pytest.fixture
def case(source, tmp_path, monkeypatch):
    base, vd86, ft97, activity = source
    root = tmp_path.resolve()
    shutil.copytree(base, root, dirs_exist_ok=True)
    monkeypatch.setattr(lab, "VD86", vd86)
    monkeypatch.setattr(lab, "FT97", ft97)
    monkeypatch.setattr(lab, "ACTIVITY", tuple(activity))
    return root, [str(root), vd86, ft97, "--activity", *activity]


def test_only_approved_sources(source):
    assert (
        lab.VD86 == "8b334090ebe3013c21c1159dfb98b653c3f842610af4d6c8bc372d6100e0a6b1"
    )
    assert (
        lab.FT97 == "68d6b8a8a48585de048e2fe28f491358ec4cf994e8b95b9847aaa50bcb3aa253"
    )
    assert len(set(map(lab.bank._pin, lab.ACTIVITY))) == 2
    with pytest.raises(Invalid, match="wk219_pins"):
        lab.evaluate(*source)


def test_two_pass_authenticated_reconstruction_is_aggregates_only(
    case, capsys, monkeypatch
):
    root, args = case
    assert lab.main(args) == 0
    seal = capsys.readouterr().out.strip()
    dest = root / lab.OUT
    raw = lab.store.locked(dest / "summary.json", seal)
    assert len(raw) < 2**20
    data = json.loads(raw)
    assert encode(data) == raw
    assert (data["vd86"], data["ft97"]) == (lab.VD86, lab.FT97)
    assert data["activity"] == dict(
        zip(("forward", "reverse"), lab.ACTIVITY, strict=True)
    )
    assert data["source"]["files"]["overlap_pairs"] == sha(
        Path(lab.__file__).read_bytes()
    )
    assert data["slots"] == 1536 and data["readable"] == 7
    assert data["ignored_for_content"] == [
        "max_wake_ms",
        "trace[*][2]",
        "clips[*].shadow_ms",
    ]
    assert data["primary_threshold"] == float(np.float32(0.4))
    assert data["secondary_threshold"] == float(np.float32(0.55))
    assert data["synthetic_only"] is data["repeats_match"] is True
    for key in (
        "independent_validation",
        "production_authorized_by_report",
        "physical_actions_measured",
        "functional_success_measured",
        "binary_identity_verified",
    ):
        assert data[key] is False
    assert data["result"]["overlap"]["all"]["paired"] == 1
    assert data["result"]["music"]["all"]["paired"] == 2
    for sentinel in (
        b"vd86-v",
        b"blind-vd86-",
        b"synthetic-sentinel",
        b'"text"',
        b'"trace"',
        b"absolute path",
        str(root).encode(),
    ):
        assert sentinel not in raw
    before = lab.bank._snapshot(dest)
    assert lab.main(args) == 2
    assert capsys.readouterr() == ("", "WK219-A invalid\n")
    monkeypatch.setattr(
        lab.store, "store_new", lambda *_: pytest.fail("unexpected publication")
    )
    assert lab.main([*args, "--verify", seal]) == 0
    assert capsys.readouterr() == (seal + "\n", "")
    assert lab.bank._snapshot(dest) == before
    altered = encode(dict(data, production_authorized_by_report=True))
    (dest / "summary.json").write_bytes(altered)
    assert lab.main([*args, "--verify", sha(altered)]) == 2
    assert capsys.readouterr() == ("", "WK219-A invalid\n")


@pytest.mark.parametrize(
    "relative",
    [
        "rc97v1/vd86-adapter-forward.jsonl",
        "rc97v1/vd86-adapter-reverse.jsonl",
        "vd86-capture/forward.jsonl",
        "vd86-capture/reverse.jsonl",
        "ft97-vd86/summary.json",
        "vd86-measure/summary.json",
    ],
)
def test_refuse_changed_capture_activity_or_summary(case, relative, capsys):
    root, args = case
    path = root / relative
    path.write_bytes(path.read_bytes() + b"private-sentinel\n")
    assert lab.main(args) == 2
    assert capsys.readouterr() == ("", "WK219-A invalid\n")
    assert not (root / lab.OUT).exists()


def test_bad_cli_seals_reversals_and_missing_verification(case, capsys):
    root, args = case
    for bad in [
        [],
        args[:-1],
        args[:4] + args[4:][::-1],
        args[:5] + [args[4]],
        [args[0], args[2], args[1], *args[3:]],
        args + ["--activity", *args[4:]],
        args + ["--verify", "0" * 64],
        args + ["--verify", "a" * 64] * 2,
    ]:
        assert lab.main(bad) == 2
        assert capsys.readouterr() == ("", "WK219-A invalid\n")
    assert not (root / lab.OUT).exists()


@pytest.mark.parametrize("replace", ["activity", "capture", "source"])
def test_identical_input_replacement_or_scoring_source_change_blocks_publish(
    case, monkeypatch, replace
):
    root, args = case
    original = lab.report

    def raced(*a):
        result = original(*a)
        if replace == "source":
            monkeypatch.setattr(lab, "_source", lambda: {})
        else:
            path = root / (
                "vd86-capture/reverse.jsonl"
                if replace == "capture"
                else "rc97v1/vd86-adapter-forward.jsonl"
            )
            tmp = root / "replacement"
            shutil.copy(path, tmp)
            tmp.replace(path)
        return result

    monkeypatch.setattr(lab, "report", raced)
    with pytest.raises(Invalid, match="^wk219_changed$"):
        lab.evaluate(root, args[1], args[2], args[4:])
    assert not (root / lab.OUT).exists()
