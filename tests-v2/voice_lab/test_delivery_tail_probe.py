"""FT68-V. Synthetic traces over the sealed-in-memory FJ2 fixture."""

from copy import deepcopy
from uuid import UUID

import pytest

import delivery_tail_probe as probe
from experiment import Invalid
from hybrid_run import encode, sha
import test_delivery_tail_observation as synthetic
from test_journey_onset import _meter

campaign = synthetic.campaign
archive = synthetic.archive
sealed = synthetic.sealed
distinct_waves = synthetic.distinct_waves
recorded = synthetic.recorded
bank = synthetic.bank


@pytest.fixture(scope="module")
def panel(bank):
    source, _, _, observations = bank
    pin = sha(
        encode(
            dict(
                rows=[r._asdict() for r in observations],
                report=probe.history.report(observations),
            )
        )
    )
    with pytest.MonkeyPatch.context() as m:
        m.setattr(probe, "OBSERVATIONS", pin)
        m.setattr(probe.schedule, "CASES", sha(encode(source[0])))
        yield (*source, observations)


def _keys(panel):
    return [k for k, item in panel[3].items() if item is not None]


def _record(panel, k, *, states=(1,)):
    cases, ledger, baseline, items, _ = panel
    item, frames = items[k], cases[k]["samples"] // 1280
    commands = []
    for j, state in enumerate(states):
        commands.append(
            dict(
                id=str(UUID(int=10 * list(cases).index(k) + j + 1, version=4)),
                room="escritorio",
                kind=item["kind"],
                capture_epoch=0,
                rate=16000,
                captured_ms=12000 if item["age_ms"] is not None else 0,
                bound_ms=11500 if item["bound_age_ms"] is not None else 0,
                pcm_sha256=ledger[k]["key"],
                samples=item["samples"],
                wake=item["score"],
                rms=item["rms"],
                solo=item["solo"],
                ambiguous=item["ambiguous"],
                leading_speech_cut=item["leading_speech_cut"],
                continues=False,
                parent="",
                shadow_sha256=sha(item["shadow"].encode()),
                shadow_ms=50,
                received_us=900_000 + 1_000 * j,
                started_us=901_000 + 1_000 * j,
                ended_us=1_010_000 - j,
                state=state,
                error=None if state is not None else 14,
            )
        )
    audio = dict(
        frames=frames,
        rooms=[_meter(room, frames, len(commands)) for room in probe.signal.ROOMS],
        subscribers_at_start=1,
        subscribers_at_stop=1,
        eof_wait_us=1_800_001,
        eof_timeout=False,
        shutdown_us=1000,
    )
    return dict(
        schema=probe.SCHEMA,
        case=baseline[k]["condition"].copy(),
        audio=audio,
        ambient=1,
        followup=0,
        commands=commands,
        elapsed_us=3_000_000,
    )


def _one(panel, k, record):
    cases, ledger, baseline, items, observations = panel
    return probe._row(
        cases[k],
        ledger[k],
        baseline[k]["condition"],
        items[k],
        observations[list(cases).index(k)],
        record,
        set(),
    )


def test_full_population_reverse_orders_and_privacy(panel, capsys):
    cases = panel[0]
    keys = _keys(panel)
    rows = [_record(panel, k) for k in keys]
    result = probe.verify(*panel, keys, rows)
    reverse = probe.verify(*panel, keys[::-1], rows[::-1])
    assert list(reverse) == keys[::-1] and list(result) == keys and result == reverse
    groups = probe.report(cases, keys, result)["groups"]
    assert groups == probe.report(cases, keys[::-1], reverse)["groups"]
    assert [
        groups[g]["waves"] for g in ("request", "control", "reference", "variant")
    ] == [132, 180, 44, 88]
    all_rows = groups["all"]
    assert all_rows["commands"] == all_rows["waves"] == all_rows["eligible"] == 312
    assert all_rows["first_wait_us"] == 312 * 1000
    assert all_rows["first_rpc_us"] == 312 * 109000
    estimate = all_rows["vs_estimate"]
    assert estimate["paired"] == 312 and estimate["probe_only"] == 310
    assert estimate["opposite"] == estimate["continued_to_quiet"] == 2
    by_reason = all_rows["eligible_probe_by_reason"]
    assert by_reason["eof"] == {"quiet": 310}
    assert by_reason["adjacent"] == {"quiet": 2}
    assert all(
        sum(sum(v.values()) for v in g["eligible_probe_by_reason"].values())
        == g["eligible"]
        for g in groups.values()
    )
    assert all_rows["vs_reply"]["matched_determinate"] == all_rows["reply"]["quiet"]
    assert all_rows["vs_reply"]["paired"] < estimate["paired"]
    assert groups["not_requested"]["vs_reply"]["paired"] == 0
    assert groups["not_requested"]["vs_estimate"]["paired"] > 0
    public = encode(groups)
    assert all(
        k.encode() not in public and cases[k]["text"].encode() not in public
        for k in cases
    )
    assert rows[0]["commands"][0]["id"].encode() not in encode(result)
    assert rows[0]["commands"][0]["pcm_sha256"].encode() not in encode(result)
    assert capsys.readouterr() == ("", "")


def test_absence_overlap_inverted_completion_unknown_and_error(panel):
    cases = panel[0]
    keys = _keys(panel)[:5]
    states = ((), (None, 1), (0,), (2,), (None,))
    rows = [_record(panel, k, states=s) for k, s in zip(keys, states, strict=True)]
    rows[0]["followup"] = 1
    result = probe.verify(*panel, keys, rows)
    assert [r["probe"] for r in result.values()] == [
        "absent",
        "multiple",
        "unspecified",
        "continued",
        "error",
    ]
    assert result[keys[0]]["received_us"] is None and not result[keys[0]]["exact"]
    assert result[keys[1]]["first"] == "error" and not result[keys[1]]["eligible"]
    cell = probe.report(cases, keys, result)["groups"]["all"]
    assert cell["waves"] == cell["commands"] == 5
    assert cell["followup"] == cell["rpc_quiet"] == 1
    assert cell["first_errors"]["14"] == cell["rpc_error"] == 2
    assert cell["eligible"] == 3 and "quiet" not in cell["eligible_probe"]
    comp = cell["vs_estimate"]
    assert comp["probe_available"] == comp["paired"] == 2
    assert comp["probe_only"] == comp["both_unresolved"] == 1
    assert comp["matched_determinate"] == comp["opposite"] == 0


def test_expired_label_and_missing_rpc_never_fill_in_for_each_other():
    # Independent denominators on known labels, historical raw replies and proxy.
    rows = [
        dict(
            reply="quiet",
            label="expired",
            estimate="continued",
            probe="continued",
            eligible=True,
        ),
        dict(
            reply="not_requested",
            label="not_required",
            estimate="quiet",
            probe="continued",
            eligible=True,
        ),
        dict(
            reply="unspecified",
            label="unknown",
            estimate="quiet",
            probe="unspecified",
            eligible=True,
        ),
        dict(
            reply="continued",
            label="continued",
            estimate="quiet",
            probe="quiet",
            eligible=False,
        ),
    ]
    rpc = probe._contrast(rows, "reply")
    assert rpc["paired"] == 2 and rpc["quiet_to_continued"] == 1
    assert rpc["both_unresolved"] == 1 and not rpc["matched_determinate"]
    labels = probe._contrast(rows, "label")
    assert labels["paired"] == labels["both_unresolved"] == 1
    assert not labels["opposite"] and not labels["matched_determinate"]
    estimate = probe._contrast(rows, "estimate")
    assert estimate["paired"] == 3
    assert (
        estimate["matched_determinate"]
        == estimate["opposite"]
        == estimate["reference_only"]
        == 1
    )


def test_identity_and_relative_clock_values_are_ephemeral(panel):
    k = _keys(panel)[0]
    row = _record(panel, k)
    p = row["commands"][0]
    p.update(
        id=str(UUID(int=9900, version=4)),
        shadow_ms=120,
        captured_ms=53000,
        bound_ms=51000,
    )
    p.update(received_us=1_000_000, started_us=1_003_000, ended_us=1_003_000)
    p["wake"] = float(format(p["wake"], ".9g"))
    result = _one(panel, k, row)
    assert result["eligible"] and result["exact"]
    assert result["leading_cut"] and result["probe"] == "quiet"
    assert result["ended_us"] == result["started_us"]


def test_all_well_formed_drifts_remain_visible_without_comparison(panel):
    k = _keys(panel)[0]
    record = _record(panel, k)
    pub = record["commands"][0]
    for name, value, flag in (
        ("pcm_sha256", "a" * 64, "pcm"),
        ("shadow_sha256", "c" * 64, "shadow"),
        ("kind", 5, "kind"),
        ("samples", pub["samples"] - 1280, "samples"),
        ("wake", 0.4375, "wake"),
        ("rms", 0.0625, "rms"),
        ("leading_speech_cut", False, "leading_cut"),
        ("solo", not pub["solo"], "solo"),
        ("ambiguous", not pub["ambiguous"], "ambiguous"),
        ("continues", True, "continues"),
        ("parent", str(UUID(int=9901, version=4)), "parent"),
        ("bound_ms", 0, "bound_stamp"),
        ("captured_ms", 0, "capture_stamp"),
    ):
        other = deepcopy(record)
        other["commands"][0][name] = value
        got = _one(panel, k, other)
        assert got[flag + "_changed"] and not got["exact"] and not got["eligible"]
        assert got["probe"] == "quiet" and not probe._contrast([got], "reply")["paired"]
    pub["room"] = "living"
    desk, living = record["audio"]["rooms"][:2]
    for m, n in ((desk, 0), (living, 1)):
        m.update(detected=n, selected=n, published=n)
    assert _one(panel, k, record)["room_changed"]
    signed = probe._differences(
        pub | {"rms": -0.0}, panel[3][k] | {"rms": 0.0}, panel[1][k]
    )
    assert signed["rms_changed"]


@pytest.mark.parametrize(
    "warning",
    (
        "subscribers",
        "eof_timeout",
        "playback_blocked",
        "dropped",
        "reopened_mic",
        "unresolved",
        "not_published",
        "publication_mismatch",
    ),
)
def test_damaged_session_or_meter_retains_raw_state_only(panel, warning):
    k = _keys(panel)[1]
    row = _record(panel, k)
    audio = row["audio"]
    room = audio["rooms"][0]
    if warning == "subscribers":
        audio["subscribers_at_stop"] = 0
    elif warning == "eof_timeout":
        audio.update(eof_timeout=True, eof_wait_us=2_000_000)
    elif warning == "playback_blocked":
        room["playback_blocked_frames"] = 1
    elif warning == "dropped":
        room["dropped"] = 1
    elif warning == "reopened_mic":
        room.update(recoveries=1, frames_complete=False)
    elif warning == "unresolved":
        room.update(detected=2, unresolved_min=1)
    elif warning == "not_published":
        room.update(detected=2, selected=2, selected_unpublished=1, unresolved_min=1)
    else:
        room.update(detected=2, selected=2, published=2)
    got = _one(panel, k, row)
    assert got["exact"] and got[warning] and not got["eligible"]
    assert got["ambiguous"] and got["probe"] == "quiet"


def test_bad_composition_timeline_types_and_unbound_error_fail_closed(panel):
    k = _keys(panel)[0]
    for patch in (
        dict(id="bad"),
        dict(id="x" * 36),
        dict(parent="x" * 36),
        dict(id=str(UUID(int=9, version=1))),
        dict(parent="bad"),
        dict(room="bad"),
        dict(rate=16000.0),
        dict(capture_epoch=1),
        dict(kind=True),
        dict(kind=4),
        dict(kind=5, parent=str(UUID(int=3, version=4))),
        dict(samples=0),
        dict(samples=999999),
        dict(continues=1),
        dict(shadow_ms=False),
        dict(pcm_sha256="a" * 63),
        dict(shadow_sha256="A" * 64),
        dict(raw="text"),
        dict(wake=True),
        dict(wake=float("nan")),
        dict(rms=1.1),
        dict(ambiguous=0),
        dict(bound_ms=12001),
        dict(captured_ms=-1),
        dict(started_us=1),
        dict(ended_us=900000),
        dict(ended_us=3000001),
        dict(received_us=True),
        dict(state=None),
        dict(state=True),
        dict(state=3),
        dict(error=1),
        dict(state=None, error=17),
        dict(state=None, error=False),
    ):
        row = _record(panel, k)
        row["commands"][0].update(patch)
        with pytest.raises(Invalid):
            _one(panel, k, row)
    for target, patch in (
        ("row", dict(ambient=False)),
        ("row", dict(followup=-1)),
        ("row", dict(schema="bad")),
        ("row", dict(elapsed_us=1)),
        ("row", dict(commands=[], reason="extra")),
        ("case", dict(initial="bad")),
        ("audio", dict(eof_timeout=True)),
        ("audio", dict(eof_timeout=0)),
        ("audio", dict(eof_timeout=1, eof_wait_us=2_000_000)),
        ("audio", dict(eof_wait_us=1_799_999)),
        ("audio", dict(shutdown_us=-1)),
        ("audio", dict(eof_wait_us=12)),
        ("audio", dict(subscribers_at_start=True)),
        ("meter", dict(primary_high=13)),
        ("meter", dict(selected=0)),
        ("meter", dict(extra_high=13)),
        ("meter", dict(unresolved_min=1)),
        ("meter", dict(selected_unpublished=1)),
        ("meter", dict(frames_complete=False)),
        ("meter", dict(lag_us=[])),
        ("meter", dict(published=0, selected_unpublished=1, unresolved_min=1)),
    ):
        row = _record(panel, k)
        parts = dict(
            row=row,
            case=row["case"],
            audio=row["audio"],
            meter=row["audio"]["rooms"][0],
        )
        parts[target].update(patch)
        with pytest.raises(Invalid):
            _one(panel, k, row)
    for name in ("id", "received_us", "ended_us"):
        row = _record(panel, k, states=(2, 1))
        first, second = row["commands"]
        second[name] = first["id"] if name == "id" else 1
        with pytest.raises(Invalid):
            _one(panel, k, row)


def test_pilot_rejects_schedule_drift_duplicate_and_unpublished_case(panel):
    keys = _keys(panel)[:16]
    rows = [_record(panel, k) for k in keys]
    verified = probe.verify(*panel, keys, rows)
    assert list(verified) == keys
    missing = next(k for k, item in panel[3].items() if item is None)
    malformed = deepcopy(rows[0])
    malformed["commands"][0]["id"] = "x" * 36
    with pytest.raises(Invalid) as rejected:
        probe.verify(*panel, keys[:1], [malformed])
    assert "x" * 36 not in str(rejected.value)
    duplicate = deepcopy(rows[1])
    duplicate["commands"][0]["id"] = rows[0]["commands"][0]["id"]
    for order, batch in (
        ([], []),
        ([keys[0]] * 2, rows[:2]),
        (keys[:1], rows[:2]),
        (keys[:1], ()),
        (
            [missing],
            [_record(panel, keys[0]) | {"case": panel[2][missing]["condition"]}],
        ),
        (keys[:2], rows[1::-1]),
        (keys[:2], [rows[0], duplicate]),
    ):
        with pytest.raises(Invalid):
            probe.verify(*panel, order, batch)


def test_full_seals_even_when_tampering_outside_the_requested_subset(panel):
    cases, ledger, baseline, items, observations = panel
    k, other = _keys(panel)[:2]
    rows = [_record(panel, k)]
    for index, inventory in (
        (0, cases | {other: cases[other] | {"seed": -1}}),
        (1, ledger | {other: ledger[other] | {"key": "c" * 64}}),
        (2, baseline | {other: baseline[other] | {"decisions": [], "extra": 0}}),
        (3, items | {other: items[other] | {"shadow": "changed"}}),
        (4, (*observations[:-1], observations[-1]._replace(playback_blocked=True))),
    ):
        changed = list(panel)
        changed[index] = inventory
        with pytest.raises(Invalid):
            probe.verify(*changed, [k], rows)


def test_projection_rejects_reordering_forged_labels_totals_and_comparability(panel):
    keys = _keys(panel)[:2]
    results = {k: _one(panel, k, _record(panel, k)) for k in keys}
    with pytest.raises(Invalid):
        probe.report(panel[0], keys[::-1], results)
    k = keys[0]
    for patch in (
        dict(position=True),
        dict(commands=2),
        dict(ambient=False),
        dict(followup=-1),
        dict(authorized=True),
        dict(delayed_poll=True),
        dict(rpc_continued=1),
        dict(estimate="quiet"),
        dict(reason="unknown_field"),
        dict(first="other"),
        dict(first_error=4),
        dict(eligible=False),
        dict(probe="continued"),
        dict(incomplete_frames=True),
        dict(extra_label="unexpected"),
        dict(started_us=0),
    ):
        with pytest.raises(Invalid):
            probe.report(panel[0], keys, results | {k: results[k] | patch})


def test_poll_delay_diagnostic_allows_ties_and_inverted_completion(panel):
    k = _keys(panel)[0]
    row = _record(panel, k, states=(None, 1))
    first, second = row["commands"]
    assert (
        first["started_us"]
        == second["received_us"]
        < second["ended_us"]
        < first["ended_us"]
    )
    got = _one(panel, k, row)
    assert got["first"] == "error" and got["first_error"] == 14
    assert got["probe"] == "multiple" and got["rpc_quiet"] == 1
    assert not got["eligible"] and not got["delayed_poll"]
    # Individually well ordered and nondecreasing by receipt, but accepted
    # the second packet before even polling the first lookup.
    second["received_us"] -= 1
    assert first["received_us"] < second["received_us"] < second["started_us"]
    delayed = _one(panel, k, row)
    assert delayed == got | {"delayed_poll": True}
    assert (
        probe.report(panel[0], [k], {k: delayed})["groups"]["all"]["delayed_poll"] == 1
    )
    # Three packets are ready on the same tick, as in the paused Rust test.
    burst = _record(panel, k, states=(1, 2, None))
    for j, p in enumerate(burst["commands"]):
        p.update(
            received_us=900_000, started_us=900_000, ended_us=900_000 if j else 990_000
        )
    got = _one(panel, k, burst)
    assert got["first"] == "quiet" and got["probe"] == "multiple"
    assert not got["eligible"] and not got["delayed_poll"]


def test_parent_belongs_to_the_probe_kind_even_when_it_changed(panel):
    for k in _keys(panel)[:2]:
        source = _record(panel, k)
        pub = source["commands"][0]
        pub.update(kind=1, parent=str(UUID(int=10000, version=4)))
        got = _one(panel, k, source)
        assert got["parent_changed"] and got["kind_changed"] is (got["kind"] == 5)
        probe._check(got, got["position"])
        with pytest.raises(Invalid):
            probe._check(
                got | {"kind_changed": not got["kind_changed"]}, got["position"]
            )


def test_no_command_has_no_first_publication_drift_or_timestamp_evidence(panel):
    k = _keys(panel)[0]
    row = _one(panel, k, _record(panel, k, states=()))
    for f in (*probe._CHANGED, "missing_capture", "missing_bound"):
        with pytest.raises(Invalid):
            probe._check(row | {f: True}, row["position"])
    for other in (
        dict(elapsed_us=0),
        dict(reopened_mic=True),
        dict(delayed_poll=True),
        dict(first_error=1),
        dict(started_us=0),
    ):
        with pytest.raises(Invalid):
            probe._check(row | other, row["position"])


@pytest.mark.parametrize(
    "field,available,omitted",
    (
        ("reply", "unspecified", "not_requested unfinished error"),
        ("label", "unknown", "expired not_required incomplete error missing"),
        ("estimate", "unknown", ""),
    ),
)
def test_exact_partition_with_unavailable_unresolved_and_disqualified_rows(
    field, available, omitted
):
    states = (available, "quiet", "continued")
    missing = omitted.split()
    rows = [
        {field: a, "probe": b, "eligible": True}
        for a in (*states, *missing)
        for b in ("unspecified", "quiet", "continued", "error")
    ]
    rows.extend(
        {field: "quiet", "probe": p, "eligible": False}
        for p in ("absent", "multiple", "quiet")
    )
    x = probe._contrast(rows, field)
    assert x["ineligible"] == 3 and x["ineligible"] + x["eligible"] == len(rows)
    assert x["reference_available_only"] == 3
    assert x["probe_available_only"] == 3 * len(missing)
    assert x["neither_available"] == len(missing)
    assert x["eligible"] == sum(
        x[f]
        for f in (
            "paired",
            "reference_available_only",
            "probe_available_only",
            "neither_available",
        )
    )
    assert x["reference_available"] == x["paired"] + x["reference_available_only"]
    assert x["probe_available"] == x["paired"] + x["probe_available_only"]
    assert (
        x["paired"]
        == 9
        == sum(
            x[f]
            for f in (
                "matched_determinate",
                "opposite",
                "probe_only",
                "reference_only",
                "both_unresolved",
            )
        )
    )
    assert x["both_determinate"] == 4 == x["matched_determinate"] + x["opposite"]
    assert x["opposite"] == 2 == x["quiet_to_continued"] + x["continued_to_quiet"]
