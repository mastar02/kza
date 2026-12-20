"""FT70-E. Synthetic BA1, real crop, clock, house, gating and paired counts."""

from copy import deepcopy

import pytest

import delivery_script_table as table
from experiment import Invalid
from hybrid_run import encode, sha
from test_delivery_bank import F, _signal
import test_delivery_echo as source

campaign, archive, sealed = source.campaign, source.archive, source.sealed
ROOT = source.ROOT


@pytest.fixture(scope="module")
def sample(sealed):
    data = source.echo.load(ROOT)
    cases, ledger, baseline, items = data
    attempts = {}
    for rows, asr, _ in sealed.batches.values():
        for row, js in zip(rows, table.rpc.join(rows, asr), strict=True):
            key = row["case"]["id"]
            if ledger[key] is None:
                continue
            row = deepcopy(row)
            row["events"][js[0]["finish"]]["body"]["model"] = "ft70-script"
            row["events"][js[0]["finish"]]["body"]["latency_ms"] = 0
            attempts[key] = (row, js)
    keys = [k for k, e in ledger.items() if e]
    with pytest.MonkeyPatch.context() as m:
        m.setattr(table, "CASES", sha(encode(cases)))
        m.setattr(table, "INVENTORY", sha(encode(list(items.items()))))
        panels = {}
        for arm in table.ARMS:
            rows, joins = [], []
            for k in keys:
                row, js = deepcopy(attempts[k])
                if arm == "reference" and ledger[k]["complete"]:
                    row["events"][js[0]["finish"]]["body"]["text"] = cases[k]["text"]
                rows.append(row)
                joins.append(js)
            panels[arm] = table.evaluate(ROOT, *data, keys, rows, joins)
        yield data, panels, attempts


def test_all_scheduled_and_absent_are_retained_without_transcripts(sample):
    data, panels, _ = sample
    cases, ledger, baseline, items = data
    summary = table.report(*data, panels)
    raw = encode(summary)
    assert raw == encode(table.report(*data, panels)) and len(raw) < 8 << 20
    for private in (
        next(iter(cases)),
        next(iter(ledger.values()))["key"],
        "Nexa",
        source.PRIVATE,
    ):
        assert private.encode() not in raw
    assert summary["synthetic_only"] and not summary["production_authorized_by_report"]
    groups = summary["groups"]
    all_rows = groups["all"]
    assert all_rows["fj2"]["n"] == 1204 and all_rows["absent"] == 892
    assert all_rows["raw"]["n"] == all_rows["fj2_delivered"]["n"] == 312
    assert [
        groups["by_cohort"][x]["raw"]["n"] for x in ("reference", "variant", "control")
    ] == [44, 88, 180]
    assert (
        groups["off_literal"]["fj2"]["n"] == groups["desk_off_literal"]["fj2"]["n"] == 6
    )
    assert len(groups["by_goal"]) == 12
    assert groups["holdout"]["fj2"]["n"] == sum(
        c["split"] == "holdout" for c in cases.values()
    )
    assert all_rows["same_profile"]["n"] == 312
    assert all_rows["comparable"]["n"] == 306
    assert all_rows["changed_text"]["n"] == 1
    assert all_rows["recorded"]["first"] == dict(empty=1, read=311)
    for arm in table.ARMS:
        assert all(
            sum(counter.values()) == 312 for counter in all_rows[arm]["labels"].values()
        )
        assert all_rows[arm]["counts"]["receipts"] > 0
        assert all_rows[arm]["counts"]["posts"] > 0
        assert all_rows[arm]["flags"]["route_matches"] > 0
        assert all_rows[arm]["flags"]["leading_cut"] == 3
    assert all_rows["raw"]["bits"]["exact"]["reference_only"] == 2
    assert all_rows["changed_text"]["bits"]["exact"]["reference_only"] == 1
    assert (
        all_rows["raw"]["bits"]["success"]["recorded"]
        == all_rows["fj2_delivered"]["bits"]["success"]
    )


def _one(data, k, row, js):
    return table.evaluate(ROOT, *data, [k], [row], [js])[k]


def _replace(sample, replacements):
    data, panels, _ = sample
    changed = dict(panels, recorded={**panels["recorded"], **replacements})
    return table.report(*data, changed)["groups"]["all"]


def _clean(sample, action=True):
    data, panels, _ = sample
    return next(
        k
        for k, c in data[0].items()
        if k in panels["recorded"]
        and panels["recorded"][k]["flags"]["comparable"]
        and (
            c["action"] and panels["recorded"][k]["reading"]["bits"]["success"]
            if action
            else not c["request"]
        )
    )


def test_profiles_compare_earlier_signals_and_detection_not_volatile_timings(sample):
    data, panels, attempts = sample
    rows, joins = [], []
    keys = [_clean(sample), list(panels["recorded"])[1], _clean(sample, False)]
    for k in keys:
        row, js = deepcopy(attempts[k])
        rows.append(row)
        joins.append(js)
    rows[0]["audio"]["rooms"][0]["detected"] += 1
    rows[1]["events"][1]["body"]["rms"] += (
        0.001  # preceding ambient, same count and position
    )
    rows[2]["events"][1]["body"]["shadow_ms"] += 1
    measured = table.evaluate(ROOT, *data, keys, rows, joins)
    assert list(measured) == keys and all(
        v["flags"]["same_profile"] for v in measured.values()
    )
    result = _replace(sample, measured)
    assert result["disagreements"] == dict(detection=1, prior=1, first=0)
    assert result["same_profile"]["n"] == 310 and result["comparable"]["n"] == 304
    assert result["changed_text"]["n"] == 0


def test_new_cut_and_interrupted_playback_do_not_hide_observed_effects(sample):
    data, _, attempts = sample
    k = _clean(sample)
    for cut in (True, False):
        row, js = deepcopy(attempts[k])
        if cut:
            row["events"][1]["body"]["leading_speech_cut"] = True
        else:
            stop = next(e["body"] for e in row["events"] if e["event"] == "play_end")
            stop.update(completed=False, interrupted=True)
        v = _one(data, k, row, js)
        assert v["flags"]["new_cut"] is cut and v["flags"]["interrupted"] is (not cut)
        assert v["reading"]["bits"]["effect"] and not v["reading"]["bits"]["success"]
        result = _replace(sample, {k: v})
        assert result["raw"]["bits"]["success"]["reference_only"] == 1
        assert result["comparable"]["bits"]["success"]["reference_only"] == int(not cut)


def test_no_publication_is_still_a_scheduled_wave(sample):
    data, _, attempts = sample
    k = _clean(sample, False)
    row, _ = deepcopy(attempts[k])
    row["events"] = row["events"][:1]
    row["audio"]["rooms"][0].update(detected=0, selected=0, published=0)
    v = _one(data, k, row, [])
    assert v["first"] == "none" and not v["reading"]["bits"]["command"]
    result = _replace(sample, {k: v})
    assert result["raw"]["n"] == 312 and result["absent"] == 892
    assert result["raw"]["bits"]["command"]["reference_only"] == 1
    assert result["recorded"]["first"]["none"] == 1
    assert result["comparable"]["n"] == 305


@pytest.mark.parametrize("code", [5, 14])
def test_missing_book_entry_and_transport_failure_differ_from_empty(sample, code):
    data, _, attempts = sample
    k = _clean(sample, False)
    row, js = deepcopy(attempts[k])
    j = js[0]
    _, x = _signal(list(data[0]).index(k))
    clip = x[5 * F : 8 * F]
    for i in (j["start"] - 1, j["start"]):
        row["events"][i]["body"].update(samples=len(clip), pcm_sha256=sha(clip))
    j.update(paired=False, reasons=["client_error"])
    row["events"][j["finish"]]["body"] = dict(start=j["start"], error=code)
    v = _one(data, k, row, js)
    assert not v["flags"]["same_pcm"] and not v["flags"]["comparable"]
    assert v["flags"]["new_cut"] and not v["flags"]["unlocated"]
    result = _replace(sample, {k: v})
    assert result["recorded"]["first"] == {
        "empty": 1,
        "read": 310,
        "not_found" if code == 5 else "error": 1,
    }
    assert result["recorded"]["counts"]["not_found"] == int(code == 5)
    assert result["raw"]["recorded_read"] == 311


@pytest.mark.parametrize("padding", [2560, 5120])
def test_a_padded_reread_must_bind_the_whole_historical_pcm(sample, padding):
    data, _, attempts = sample
    k = _clean(sample)
    row, js = deepcopy(attempts[k])
    case, entry = data[0][k], data[1][k]
    pcm = table.crops._tracks(ROOT, case, "solo")[case["room"]][0]
    crop = pcm[entry["begin"] : entry["end"]].tobytes()
    assert sha(crop) == entry["key"]
    events = row["events"]
    start = len(events)
    before = deepcopy(events[js[0]["start"]])
    after = deepcopy(events[js[0]["finish"]])
    before["body"]["samples"] += padding
    before["body"]["pcm_sha256"] = sha(bytes(4 * padding) + crop)
    before["us"] = events[-1]["us"] + 1
    after["body"]["start"] = start
    after["us"] = before["us"] + 1
    events.extend([before, after])
    js.append(dict(start=start, finish=start + 1, call=42, paired=True, reasons=[]))
    measured = _one(data, k, row, js)
    assert measured["first"] == "read" and measured["counts"]["calls"] == 2
    for wrong in (
        sha(bytes(4 * padding) + crop[4:]),
        sha(bytes(4 * padding - 4) + crop),
        sha(crop + bytes(4 * padding)),
    ):
        before["body"]["pcm_sha256"] = wrong
        with pytest.raises(Invalid):
            _one(data, k, row, js)


def test_later_miss_does_not_substitute_for_the_first_read_or_erase_the_receipt(sample):
    data, _, attempts = sample
    k = _clean(sample)
    row, js = deepcopy(attempts[k])
    events = row["events"]
    start = len(events)
    before = deepcopy(events[js[0]["start"]])
    before["body"].update(pcm_sha256="a" * 64, samples=before["body"]["samples"] + 2560)
    before["us"] = events[-1]["us"] + 1
    events.extend(
        [
            before,
            dict(event="asr_end", us=before["us"] + 1, body=dict(start=start, error=5)),
        ]
    )
    js.append(
        dict(
            start=start,
            finish=start + 1,
            call=42,
            paired=False,
            reasons=["client_not_found"],
        )
    )
    v = _one(data, k, row, js)
    assert (
        v["first"] == "read"
        and v["counts"]["not_found"] == 1
        and v["counts"]["calls"] == 2
    )
    b = v["reading"]["bits"]
    assert b["exact"] and b["effect"] and not b["asr_ok"] and not b["success"]


@pytest.mark.parametrize(
    "fault",
    [
        "foreign",
        "quality",
        "altered",
        "model",
        "paired",
        "missing",
        "finish",
        "order",
        "position",
        "incomplete",
    ],
)
def test_reject_foreign_or_misbound_evidence(sample, fault):
    data, panels, attempts = sample
    cases = data[0]
    k = list(panels["recorded"])[2] if fault == "incomplete" else _clean(sample)
    row, js = deepcopy(attempts[k])
    j = js[0]
    body = row["events"][j["finish"]]["body"]
    if fault == "foreign":
        row["events"][j["start"]]["body"]["pcm_sha256"] = "1" * 64
    elif fault == "quality":
        body["no_speech_prob"] += 0.01
    elif fault == "altered":
        body["text"] = source.PRIVATE
    elif fault == "model":
        body["model"] = table.rpc.MODEL
    elif fault == "paired":
        j["paired"] = 1
    elif fault == "missing":
        js.clear()
    elif fault == "finish":
        j["finish"] = j["start"]
    elif fault == "order":
        row["case"]["id"] = "other"
    elif fault == "position":
        j["start"] += 1
    else:
        assert not data[1][k]["complete"] and cases[k]["text"] != body["text"]
        body["text"] = cases[k]["text"]
    with pytest.raises(Invalid) as exc:
        _one(data, k, row, js)
    assert source.PRIVATE not in str(exc.value)


@pytest.mark.parametrize(
    "fault", ["swapped", "order", "missing", "extra", "source", "type", "label"]
)
def test_report_cannot_relabel_arms_or_drop_trials(sample, fault):
    data, panels, _ = sample
    panels = deepcopy(panels)
    p = panels["recorded"]
    k = next(iter(p))
    if fault == "swapped":
        panels = dict(zip(table.ARMS, reversed(list(panels.values())), strict=True))
    elif fault == "order":
        p[k] = p.pop(k)
    elif fault == "missing":
        p.pop(k)
    elif fault == "extra":
        p["unknown"] = p[k]
    elif fault == "source":
        data = deepcopy(data)
        data[3][k]["trace"]["prior_publications"] += 1
    elif fault == "type":
        p[k]["flags"]["stable"] = 1
    else:
        p[k]["reading"]["labels"]["tail"] = source.PRIVATE
    with pytest.raises(Invalid):
        table.report(*data, panels)


def test_same_pcm_without_the_first_attempt_or_with_a_new_shadow_is_not_comparable(
    sample,
):
    data, _, attempts = sample
    k = _clean(sample, False)
    row, js = deepcopy(attempts[k])
    j = js[0]
    row["events"][j["start"] - 1]["body"]["shadow"] = source.PRIVATE
    v = _one(data, k, row, js)
    assert v["flags"]["same_pcm"] and not v["flags"]["same_metadata"]
    assert not v["flags"]["same_profile"] and source.PRIVATE.encode() not in encode(v)
    row, js = deepcopy(attempts[k])
    del row["events"][j["start"] : j["finish"] + 1]
    missing = _one(data, k, row, [])
    assert missing["first"] == "none" and missing["flags"]["same_profile"]
    assert (
        not missing["flags"]["comparable"] and not missing["reading"]["bits"]["success"]
    )


def test_compensating_barge_ins_do_not_erase_individual_gains_and_losses(sample):
    data, panels, attempts = sample
    paired = {arm: dict(panel) for arm, panel in panels.items()}
    clean = [
        k
        for k, v in panels["recorded"].items()
        if v["flags"]["comparable"]
        and v["reading"]["bits"]["success"]
        and all(v["matches"].values())
    ]
    for arm, k in zip(table.ARMS, clean[:2], strict=True):
        row, js = deepcopy(attempts[k])
        stop = next(e["body"] for e in row["events"] if e["event"] == "play_end")
        stop.update(completed=False, interrupted=True)
        paired[arm][k] = _one(data, k, row, js)
    totals = table.report(*data, paired)["groups"]["all"]
    bits = totals["unchanged_text"]["bits"]["success"]
    assert bits["recorded"] == bits["reference"]
    assert bits["recorded_only"] == bits["reference_only"] == 1
    assert totals["fj2_vs_recorded"]["success"]["fj2_only"] == 1


def test_ambiguous_or_missing_location_is_not_measured_loss(sample):
    data, _, attempts = sample
    k = _clean(sample, False)
    row, js = deepcopy(attempts[k])
    row["events"][js[0]["start"] - 1]["body"]["pcm_sha256"] = "f" * 64
    row["events"] = row["events"][: js[0]["start"]]
    v = _one(data, k, row, [])
    assert v["flags"]["unlocated"] and not v["flags"]["new_cut"]
    assert not v["flags"]["same_profile"]
