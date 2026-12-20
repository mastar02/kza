"""VD54-ZS. Artificial signals on the real schedule, no files or recognizer."""

from copy import deepcopy
from dataclasses import replace

import numpy as np
import pytest

from experiment import Invalid
from hybrid_run import encode, sha
import measure
import voice_design_border_score as score
import voice_design_borders as borders
from voice_design_intervals import Inventory
import voice_design_matrix as matrix
import voice_design_mix as mix

# (crop start - active start, crop end - active end) in milliseconds.
_OFF = "Nexa, apagá la luz"
_BOUNDS = {
    0: (20, 0),
    2: (0, -20),
    4: (-40, 40),
    82: (40, 700),
    83: (40, 700),
    162: (40, 700),
    163: (-40, 380),
    40: (-40, 0),
    132: (0, 40),
    136: (40, 0),
    138: (-40, -40),
    140: (40, -20),
    142: (0, 0),
}


def _item(text):
    return dict(text=text, tokens=None, status="ok" if text.strip() else "empty")


def _signal(i, case, profile):
    if i // 2 in (45, 72):
        return (
            None,
            dict(status="truncated", native_status="truncated", profile=profile),
            None,
        )
    clip = None
    if i in _BOUNDS:
        late, end = _BOUNDS[i]
        lo, hi = 32 * mix.FRAME, 45 * mix.FRAME
        start = mix.LEAD * mix.FRAME + (case["seed"] % 4) * mix.BLOCK
        left = lo - late * 16
        right = hi - end * 16
        raw = np.zeros(17 * mix.NATIVE_FRAME, dtype="<f4")
        active = raw[(left - start) * 3 // 2 : (right - start) * 3 // 2]
        active[:] = np.cos(np.arange(active.size) * (0.04 + i / 10000))
        x, marks = mix.mix(case, raw, profile)
        assert (marks["active_onset"], marks["active_end"]) == (left, right)
        clip = dict(start=lo, end=hi, leading_speech_cut=i == 140)
    else:
        x = np.full(10 * mix.FRAME, (i + 1) / 32768, dtype="<f4")
        marks = dict(
            profile=profile,
            pcm_sha256=sha((x * 32768).astype("<i2")),
            active_onset=1280,
            active_end=5 * 1280,
        )
        if i == 6:
            clip = dict(start=1280, end=6 * 1280, leading_speech_cut=False)
    marks.update(status="ok", native_status="ok", sha256=sha(x))
    return np.frombuffer(x.tobytes(), dtype="<f4"), marks, clip


@pytest.fixture(scope="module")
def bank():
    slots, arms, pcm = [], ([], []), {}
    core = dict(whole=[], a=[], b=[])
    for i in range(240):
        case = matrix.cases()[i // 2]
        profile = ("near", "far")[i % 2]
        wave, marks, clip = _signal(i, case, profile)
        slots.append((case, "forward", profile, wave, dict(marks, wav="a")))
        whole = cut = None
        if wave is not None:
            whole = sha(wave)
            pcm[whole] = wave
            if clip:
                x = wave[clip["start"] : clip["end"]]
                cut = sha(x)
                pcm[cut] = x
        core["whole"].append(whole)
        for side, arm in zip(("a", "b"), arms, strict=True):
            core[side].append(cut)
            arm.append(
                None if wave is None else dict(clips=[dict(clip)] if clip else [])
            )
    slots.extend(
        (dict(c), "reverse", p, wave, dict(m, wav="b")) for c, _, p, wave, m in slots[:]
    )
    for row in core.values():
        row.extend(row[:])
    for arm in arms:
        arm.extend(deepcopy(arm))
    inv = Inventory(slots, arms, pcm, core, {})
    inputs, views = borders.matrix(inv)
    reads = {
        col[i]: _item(slots[i][0]["text"]) for col in views.values() for i in _BOUNDS
    }
    assert set(inputs) == reads.keys()
    return inv, views, reads


@pytest.fixture
def sample(bank):
    inv, views, reads = bank
    slots = [(dict(c), o, p, x, dict(m)) for c, o, p, x, m in inv.slots]
    return (
        replace(inv, slots=slots, arms=deepcopy(inv.arms), views=deepcopy(inv.views)),
        deepcopy(views),
        deepcopy(reads),
    )


def test_physical_population_missing_slots_and_fixed_crop_groups(sample):
    inv, views, reads = sample
    data = score.report(inv, views, reads)
    assert data["population"] == dict(
        slots=480,
        scheduled=240,
        unique_waves=236,
        published=14,
        scored=13,
        unique_inputs=len(reads),
    )
    req, ctrl = data["requests"], data["controls"]
    for group in (req, ctrl):
        cov = group["coverage"]
        assert cov["scheduled"] == 120 and cov["failed"] == 2
        assert cov["failures"] == {"truncated": 2} and cov["readable"] == 118
        assert (
            cov["unpublished"] + cov["insufficient_margin"] + group["all"]["n"] == 118
        )
        for col in group["all"]["views"].values():
            assert col["wer_pct"] == 0 and col["exact"] == group["all"]["n"]
    assert req["coverage"]["insufficient_margin"] == 1
    assert req["coverage"]["a"]["late_under_40ms"] == 1
    assert req["late_40ms"]["n"] == 3 and req["not_late"]["n"] == 3
    assert req["complete"]["n"] == 2 and req["early_end"]["n"] == 1
    assert req["off_literal"]["n"] == 4
    assert req["off_literal"]["views"]["pre"]["literal_off_exact"] == 4
    assert req["coverage"]["a"]["lost_start_samples"] == 16 * 140
    assert req["coverage"]["pre_last"]["lost_start_samples"] == 0
    assert req["coverage"]["pre"]["lost_end_samples"] == 320
    assert ctrl["coverage"]["a"]["both"] == 1
    assert ctrl["coverage"]["pre"]["original_leading_speech_cut"] == 1
    assert not data["production_authorized_by_report"]
    assert encode(data) == encode(
        score.report(inv, dict(reversed(views.items())), reads)
    )


def test_switch_negation_payment_and_withdrawal_are_paired_per_eligible_control(sample):
    inv, views, reads = sample
    for i, text in {
        132: _OFF,
        136: "",
        140: _OFF,
        142: "Nexa, prendé el escritorio",
    }.items():
        reads[views["pre_zero"][i]] = _item(text)
    ctrl = score.report(inv, views, reads)["controls"]
    common = ctrl["all"]
    assert common["n"] == 6
    assert common["eligible"]["no"] == 3
    assert common["eligible"]["cancela"] == 2
    assert common["eligible"]["either"] == 4
    assert common["eligible"]["paga"] == 1
    observed = common["views"]["pre_zero"]
    assert observed["lost_no"] == observed["lost_cancela"] == 2
    assert observed["lost_either"] == 3 and observed["empty"] == 1
    assert (
        observed["control_as_switch"] == 3 and observed["control_as_literal_off"] == 2
    )
    assert observed["paga_to_apaga"] == 1
    assert common["pairs"]["a_to_pre_zero"]["lost_either"] == dict(gained=3, lost=0)
    assert common["pairs"]["pre_zero_to_post_silence"]["paga_to_apaga"] == dict(
        gained=0, lost=1
    )
    assert ctrl["late_40ms"]["eligible"]["either"] == 2
    assert ctrl["late_40ms"]["views"]["pre_zero"]["lost_either"] == 2
    assert ctrl["early_end"]["eligible"]["either"] == 2
    assert ctrl["early_end"]["views"]["pre_zero"]["lost_either"] == 1
    assert ctrl["not_late"]["views"]["pre_zero"]["lost_either"] == 1
    assert common["views"]["a"]["lost_either"] == 0


def test_wer_can_exceed_100_and_equal_totals_can_hide_opposite_transitions(sample):
    inv, views, reads = sample
    text = "only-marker " * 80
    reads[views["a"][82]] = _item(text)
    reads[views["pre_zero"][83]] = _item(text)
    reads[views["post_silence"][162]] = _item('"' + _OFF + '"')
    report = score.report(inv, views, reads)
    off = report["requests"]["off_literal"]
    assert off["reference_words"] == 16
    errors = measure.edits(measure.words(_OFF), measure.words(text))
    assert errors > 16
    for name in ("a", "pre_zero"):
        entry = off["views"][name]
        assert entry["word_errors"] == errors
        assert entry["wer_pct"] == round(errors * 100 / 16, 2)
        assert entry["exact"] == 3 and entry["initial_nexa_correct"] == 3
    assert off["pairs"]["a_to_pre_zero"]["exact"] == dict(gained=1, lost=1)
    assert off["views"]["post_silence"]["exact"] == 4
    assert off["views"]["post_silence"]["literal_off_exact"] == 3
    assert b"only-marker" not in encode(report)
    assert all(k.encode() not in encode(report) for k in reads)


@pytest.mark.parametrize("left,right", score.PAIRS)
def test_all_six_paired_directions_and_named_and_unnamed_controls(sample, left, right):
    inv, views, reads = sample
    assert all(views[left][i] != views[right][i] for i in (82, 136, 140))
    different = int(views[left][40] != views[right][40])
    reads[views[left][82]] = _item("")
    reads[views[left][136]] = _item(_OFF)
    reads[views[right][140]] = _item(_OFF)
    reads[views[right][40]] = _item(_OFF)
    data = score.report(inv, views, reads)
    key = left + "_to_" + right
    req = data["requests"]["late_40ms"]
    assert req["eligible"]["off_literal"] == 3
    assert req["pairs"][key]["literal_off_exact"] == dict(gained=1, lost=0)
    assert req["pairs"][key]["initial_nexa_correct"] == dict(gained=1, lost=0)
    ctrl = data["controls"]
    pair = ctrl["all"]["pairs"][key]
    assert pair["lost_either"] == dict(gained=1, lost=1)
    assert pair["control_as_switch"] == dict(gained=1 + different, lost=1)
    assert pair["initial_nexa_without_address"] == dict(gained=different, lost=0)
    assert (
        ctrl["leading_speech_cut"]["n"]
        == ctrl["leading_speech_cut"]["eligible"]["either"]
        == 1
    )
    assert ctrl["leading_speech_cut"]["views"][right]["lost_either"] == 1


def test_first_truncated_read_counts_without_imputing_absent_reads(sample):
    inv, views, reads = sample
    for row in reads.values():
        row["tokens"] = 1
    reads[views["a"][140]] = dict(
        text="Nexa, apagá la luz, no", tokens=64, status="truncated"
    )
    controls = score.report(inv, views, reads)["controls"]
    row = controls["all"]["views"]["a"]
    assert row["lost_cancela"] == row["lost_either"] == row["truncated"] == 1
    assert row["lost_no"] == 0 and row["empty"] == 0
    assert controls["coverage"]["missing_reference_words"] > 0
    assert controls["all"]["eligible"]["either"] == 4


def test_empty_strata_are_not_zero_wer_and_equal_pcm_does_not_count_as_a_gain(
    sample, monkeypatch
):
    inv, views, reads = sample
    for arm in inv.arms:
        for i in (140, 380):
            arm[i]["clips"][0]["leading_speech_cut"] = False
    seen = []
    original = score._score

    def count(case, item):
        seen.append(id(item))
        return original(case, item)

    monkeypatch.setattr(score, "_score", count)
    data = score.report(inv, views, reads)
    assert len(set(seen)) == len(seen) == len(reads)
    empty = data["controls"]["leading_speech_cut"]
    assert empty["n"] == empty["reference_words"] == 0
    assert all(v["wer_pct"] is None for v in empty["views"].values())
    # Pure background exists inside some original margins. Equal inputs
    # within a row should always be read once, even under different names.
    assert views["pre_last"][40] == views["pre_floor"][40]
    same = data["controls"]["all"]["pairs"]["pre_floor_to_pre_last"]
    assert same["same_pcm"] >= 1 and same["exact"] == dict(gained=0, lost=0)


@pytest.mark.parametrize(
    "bad",
    [
        "swap_first",
        "swap_both_labels",
        "reverse_veto",
        "reverse_kind",
        "reverse_tail",
        "reverse_span",
        "reverse_source",
        "bad_mark",
        "non_digest",
        "crop",
        "view_size",
        "missing_key",
        "extra_key",
        "malformed",
        "bad_status",
        "mixed_tokens",
        "bad_text",
        "view_mirror",
        "missing_view",
        "oversupply",
        "grid",
        "core",
        "bad_alias",
        "whole_alias",
        "all_views_omitted",
        "invented_capture",
        "misplaced_failed",
    ],
)
def test_reject_mutations_without_choosing_a_favorable_representative(sample, bad):
    inv, views, reads = sample
    x = 82
    y = x + 240
    key = views["a"][x]
    if bad == "swap_first":
        inv.slots[x][0]["text"] = "bad"
    if bad == "swap_both_labels":
        for i in (x, y):
            inv.slots[i][0]["request"] = False
    if bad == "reverse_veto":
        inv.arms[1][y]["clips"][0]["leading_speech_cut"] = True
    if bad == "reverse_kind":
        inv.arms[0][y]["clips"][0]["kind"] = 5
    if bad == "reverse_tail":
        inv.arms[1][y]["clips"][0]["command_tail"] = "continued"
    if bad == "reverse_span":
        inv.arms[1][y]["clips"][0]["end"] -= 1
    if bad == "reverse_source":
        inv.slots[y][-1]["pcm_sha256"] = sha(b"altered")
    if bad == "bad_mark":
        for i in (x, y):
            inv.slots[i][-1]["active_onset"] = -1
    if bad == "non_digest":
        views["pre_zero"][x] = views["pre_zero"][y] = "nan"
    if bad == "crop":
        for arm in inv.arms:
            for i in (x, y):
                arm[i]["clips"][0]["end"] -= 1
    if bad == "view_size":
        views["pre"].pop()
    if bad == "missing_key":
        reads.pop(key)
    if bad == "extra_key":
        reads[sha(b"extra")] = reads[key]
    if bad == "malformed":
        reads[key]["label"] = False
    if bad == "bad_status":
        reads[key]["status"] = "empty"
    if bad == "mixed_tokens":
        reads[key]["tokens"] = 1
    if bad == "bad_text":
        reads[key]["text"] = "bad\0"
    if bad == "view_mirror":
        views["pre_noise"][y] = None
    if bad == "missing_view":
        del views["pre_last"]
    if bad == "oversupply":
        for i in (6, 246):
            views["pre"][i] = key
    if bad == "grid":
        inv.slots.pop()
    if bad == "core":
        inv.views["b"][x] = inv.views["b"][y] = None
    if bad == "bad_alias":
        views["pre_noise"][x] = views["pre_noise"][y] = views["a"][x + 1]
    if bad == "whole_alias":
        inv.views["whole"][x] = inv.views["whole"][y] = inv.views["whole"][0]
    if bad == "all_views_omitted":
        for row in views.values():
            row[x] = row[y] = None
    if bad == "invented_capture":
        for arm in inv.arms:
            for i in (8, 248):
                arm[i]["clips"].append(
                    dict(start=1280, end=2560, leading_speech_cut=False)
                )
    if bad == "misplaced_failed":
        inv.arms[0][90] = dict(clips=[])
    if bad in ("bad_alias", "all_views_omitted"):
        wanted = {k for row in views.values() for k in row if k}
        reads = {k: reads[k] for k in wanted}
    with pytest.raises(Invalid):
        score.report(inv, views, reads)
