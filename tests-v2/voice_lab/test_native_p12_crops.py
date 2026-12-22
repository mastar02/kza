"""WK485. Fabricated FJ1 schedules and in-memory frame patterns only."""

from collections import OrderedDict
from copy import deepcopy
from dataclasses import replace
from functools import lru_cache
from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest

import function_journey as fj
import journey_inputs as inputs
import journey_score
import native_p12_crops as lab
import test_journey_onset as rig
from corpus import FRAME as F
from experiment import Invalid
from fresh_bank import to_wave
from hybrid_run import encode
from test_boundary_trace import _manifest

ROOT = Path("/synthetic")


class Alias(str):
    pass


@lru_cache
def _wave(n):
    # Many cases intentionally share the same bytes. Repeated leading frames
    # also admit more than one alignment *inside* a single wave.
    raw = np.repeat(np.arange(n // F, dtype="<i2"), F)
    raw[: 6 * F] = 0
    blob = to_wave(raw.tobytes())
    return blob, sha256(blob).hexdigest(), raw.astype("<f4") / 32768


@pytest.fixture(scope="module")
def inventory():
    rows = [r for split in fj.SPLITS for r in _manifest(split)]
    for row in rows:
        row["sha256"] = _wave(row["samples"])[1]
    return fj._matrix(rows)[0]


@pytest.fixture
def cases(inventory, monkeypatch):
    def read(files, path, pin):
        case = inventory[path.stem]
        assert path == ROOT / case["split"] / (case["id"] + ".wav")
        raw, expected, _ = _wave(case["samples"])
        assert pin == expected
        return raw

    monkeypatch.setattr(lab.journey_crops._Files, "read", read)
    return inventory


def _pub(lo=28, hi=70, kind=1, **changes):
    pcm = _wave(122 * F)[2][lo * F : hi * F]
    body = dict(
        id="synthetic",
        room="escritorio",
        samples=len(pcm),
        rate=16000,
        pcm_sha256=sha256(pcm).hexdigest(),
        kind=kind,
        ambiguous=False,
        solo=True,
        leading_speech_cut=False,
        wake=0.6,
        rms=0.02,
        shadow="synthetic",
        shadow_ms=1,
    )
    return dict(event="publication", us=1, body=body | changes)


def _series(cases, cohort="reference"):
    keys = [k for k, c in cases.items() if c["cohort"] == cohort]
    rows = [
        dict(
            schema=inputs.SCHEMA,
            case=dict(
                id=k,
                initial=cases[k]["initial"],
                scene="solo",
                model="silent",
                fault="none",
            ),
            events=[],
        )
        for k in keys
    ]
    data = {}
    for arm in ("ordinary", "probe"):
        data[arm] = {"forward": deepcopy(rows)}
        if cohort != "control":
            data[arm]["reverse"] = deepcopy(rows[::-1])
    return data


def _assign(columns, key, *events):
    for rows in columns.values():
        row = next(r for r in rows if r["case"]["id"] == key)
        row["events"] = deepcopy(list(events))


def _goal(cases, cohort="reference", goal="f02"):
    return [k for k, c in cases.items() if c["cohort"] == cohort and c["goal"] == goal]


def _closed(obj):
    if type(obj) is dict:
        for k, v in obj.items():
            assert type(k) is str and "sha256" not in k
            _closed(v)
    else:
        assert type(obj) is int and obj >= 0


def test_added_lost_substituted_and_same_bytes_different_kind(cases):
    series = _series(cases)
    a, b = series["ordinary"], series["probe"]
    extra, lost, late, warning, other_kind, same = _goal(cases)
    _assign(b, extra, _pub())
    _assign(a, lost, _pub())
    for key in (late, warning, other_kind, same):
        _assign(a, key, _pub())
    _assign(b, late, _pub(32, 53))
    _assign(b, warning, _pub(leading_speech_cut=True))
    _assign(b, other_kind, _pub(kind=5))
    _assign(
        b, same, dict(_pub(id="regenerated", shadow="different", shadow_ms=12), us=9)
    )
    initial = deepcopy(series)
    out = lab.report(ROOT, cases, "reference", series)
    assert series == initial
    assert out["n"] == 80 and out["veto"] == {"lost_command": 1}
    assert out["orders"]["forward"] == out["orders"]["reverse"]
    groups = out["orders"]["forward"]["groups"]
    assert groups["all"]["n"] == 80 and groups["f04"]["before"]["no_command"] == 6
    off = groups["f02"]
    assert off["n"] == 6
    assert off["before"]["command"] == off["after"]["command"] == 5
    assert off["after"]["coverage"] == 4 and off["after"]["multi_rate"] == 1
    assert off["after"]["end_lost"] == off["after"]["onset_lost"] == 1
    paired = off["paired"]
    assert paired["extra"] == paired["lost"] == paired["substituted"] == 1
    assert paired["same_crop"] == 3 and paired["both"] == 4
    assert paired["different_pcm"] == paired["same_pcm_other_kind"] == 1
    assert paired["named_onset_lost"] == paired["warning_added"] == 1
    assert paired["coverage_gained"] == 1 and paired["coverage_lost"] == 2
    assert paired["unique_coverage_gained"] == 0 and paired["unique_coverage_lost"] == 1
    assert paired["publication_changed"] == 5
    _closed(out)
    serialized = encode(out)
    assert all(
        v.encode() not in serialized
        for v in (extra, lost, "synthetic", _pub()["body"]["pcm_sha256"])
    )


def test_first_publication_matches_fj1_on_full_synthetic_rows(cases):
    series = _series(cases)
    key = rig.OFF
    bank = cases, {key: _wave(cases[key]["samples"])[2]}
    for arm, lo in (("ordinary", 33), ("probe", 28)):
        rows, calls = rig._batch(bank, key, lo=lo, warning=lo == 28, earlier=True)
        # The wire reader owns the full r1 schema. The crop scorer projects
        # only schema, case and events from each authenticated row.
        expected = [rows[0]["case"]]
        assert inputs.rows(encode(rows[0]), expected) == rows
        with pytest.raises(Invalid, match="^fj_alignment$"):
            inputs.rows(encode(dict(rows[0], extra=True)), expected)
        [item] = journey_score.analyze(ROOT, cases, rows, calls)
        assert item["bits"]["coverage"] == (lo == 28)
        assert item["signal"]["primary_read"]["initial_name"]
        for column in series[arm].values():
            index = next(i for i, r in enumerate(column) if r["case"]["id"] == key)
            column[index] = rows[0]
    out = lab.report(ROOT, cases, "reference", series)
    off = out["orders"]["forward"]["groups"]["f02"]
    assert off["before"]["coverage"] == off["after"]["onset_lost"] == 0
    assert off["after"]["coverage"] == off["after"]["leading_speech_cut"] == 1
    assert off["paired"]["named_onset_gained"] == off["paired"]["substituted"] == 1
    assert off["paired"]["unique_coverage_gained"] == 1 and not out["veto"]


def test_ambiguous_absent_and_unaligned_never_certify_the_same_crop(cases):
    series = _series(cases, "variant")
    keys = _goal(cases, "variant", "f04")
    for arm in series.values():
        for k, pub in zip(
            keys[:4],
            [
                _pub(0, 2),
                _pub(pcm_sha256="f" * 64),
                _pub(samples=17921),
                _pub(room="living"),
            ],
            strict=True,
        ):
            _assign(arm, k, pub)
    _assign(series["probe"], keys[0], _pub(0, 2, kind=4))
    # Same bytes as the scheduled signal, but the claimed room has no track.
    _assign(series["ordinary"], keys[3], _pub())
    out = lab.report(ROOT, cases, "variant", series)
    assert out["n"] == 142 and not out["veto"]
    r = out["orders"]["forward"]["groups"]["f04"]
    assert r["n"] == 14
    assert r["before"]["ambiguous"] == r["before"]["unaligned"] == 1
    assert r["after"]["absent"] == 2
    assert r["paired"]["both"] == r["paired"]["unresolved"] == 4
    assert r["paired"]["same_pcm_other_kind"] == 1
    assert not any(
        r["paired"][k] for k in ("same_crop", "substituted", "named_onset_lost")
    )
    assert r["paired"]["room_changed"] == 1 and r["paired"]["different_pcm"] == 0
    assert (
        r["paired"]["coverage_lost"] == 1 and r["paired"]["unique_coverage_lost"] == 0
    )
    assert r["before"]["unique"] == r["before"]["coverage"] == 1
    assert r["after"]["named_unique"] == r["after"]["coverage"] == 0


def test_arrival_of_ambient_view_cannot_change_first_command(cases):
    series = _series(cases)
    key = _goal(cases)[0]
    _assign(series["ordinary"], key, _pub(32, 53), _pub(kind=4))
    _assign(series["probe"], key, _pub(kind=2), _pub(32, 53), _pub(kind=4))
    out = lab.report(ROOT, cases, "reference", series)
    group = out["orders"]["forward"]["groups"]["all"]
    assert not out["veto"]
    assert group["after"]["publications"] == 3 and group["after"]["commands"] == 2
    assert group["after"]["multiple"] == 1 and group["after"]["coverage"] == 0
    assert group["paired"]["publication_changed"] == 1
    assert group["paired"]["same_crop"] == 1 and group["paired"]["crop_changed"] == 0


def test_later_crop_drift_and_evidence_drift_are_not_lost_commands(cases):
    series = _series(cases)
    later, flag, lost = _goal(cases)[:3]
    for arm in series.values():
        _assign(arm, later, _pub(), _pub(10, 20))
        _assign(arm, flag, _pub())
        _assign(arm, lost, _pub())
        reverse = {"reverse": arm["reverse"]}
        _assign(reverse, later, _pub(), _pub(11, 20))
        _assign(reverse, flag, _pub(ambiguous=True, solo=False))
        _assign(reverse, lost)
    out = lab.report(ROOT, cases, "reference", series)
    assert out["veto"] == {"repeat_publication": 3, "repeat_crop": 1}
    for side in out["orders"].values():
        assert not side["veto"]
    for repeated in out["repetitions"].values():
        paired = repeated["groups"]["all"]["paired"]
        assert (
            paired["lost"] == 1
            and paired["same_crop"] == 2
            and paired["crop_changed"] == 1
        )


def test_control_losses_are_descriptive_and_extras_do_not_cancel(cases):
    series = _series(cases, "control")
    a, b = series["ordinary"], series["probe"]
    added, multiple, removed, still = [
        k for k, c in cases.items() if c["cohort"] == "control" and not c["named"]
    ][:4]
    _assign(a, added, _pub(kind=3))
    _assign(b, added, _pub(32, 53, kind=5))
    _assign(a, multiple, _pub())
    _assign(b, multiple, _pub(), _pub())
    _assign(a, removed, _pub())
    _assign(a, still, _pub(), _pub())
    _assign(b, still, _pub())
    out = lab.report(ROOT, cases, "control", series)
    assert out["n"] == 982 and not out["repetitions"]
    assert out["veto"] == {"new_control_command": 2}
    view = out["orders"]["forward"]["groups"]
    assert view["f02"]["n"] == view["f04"]["n"] == 0
    panel = view["all"]
    assert panel["before"]["commands"] == panel["after"]["commands"] == 4
    assert panel["before"]["noncommand_only"] == 1
    assert panel["after"]["onset_lost"] == 1 and not panel["after"]["named_onset_lost"]
    paired = panel["paired"]
    assert paired["extra"] == paired["lost"] == 1
    assert paired["more_commands"] == paired["fewer_commands"] == 1
    _closed(out)


@pytest.mark.parametrize("exposure", [False, True])
def test_control_identity_multiset_ignores_background_and_withdrawals(cases, exposure):
    series = _series(cases, "control")
    first, second, third = _pub(), _pub(32, 56), _pub(28, 61)
    if exposure:
        changes = [
            ([], [first]),
            ([first], [first, first]),
            ([first], [second]),
            ([first, second], [third]),
            ([first, second], [second, second]),
            ([first], [_pub(kind=5)]),
            ([first], [_pub(room="living")]),
            ([first], [_pub(ambiguous=True)]),
            ([first], [_pub(solo=False)]),
            ([first], [_pub(leading_speech_cut=True)]),
        ]
    else:
        changes = [
            ([first, first], [first]),
            ([first, second], [second]),
            ([first, second], [second, first]),
            ([first, second], [first, _pub(32, 56, id="fresh", shadow_ms=3)]),
            ([first], [first, _pub(kind=2)]),
            ([], [_pub(kind=3)]),
        ]
    keys = _goal(cases, "control", None)[-len(changes) :]
    for k, (old, new) in zip(keys, changes, strict=True):
        _assign(series["ordinary"], k, *old)
        _assign(series["probe"], k, *new)
    result = lab.report(ROOT, cases, "control", series)
    assert result["veto"] == ({"new_control_command": len(changes)} if exposure else {})
    paired = result["orders"]["forward"]["groups"]["all"]["paired"]
    assert paired["new_command_identity"] == (len(changes) if exposure else 0)
    assert paired["more_commands"] == paired["extra"] == int(exposure)
    assert paired["fewer_commands"] == (1 if exposure else 2)


@pytest.mark.parametrize("old,new", [(0, 1), (1, 2), (1, 0), (2, 1), (1, 1), (0, 0)])
def test_control_presence_and_multiplicity_use_disjoint_counts(cases, old, new):
    series = _series(cases, "control")
    k = _goal(cases, "control", None)[-1]
    _assign(series["ordinary"], k, *[_pub() for _ in range(old)])
    _assign(series["probe"], k, *[_pub() for _ in range(new)])
    result = lab.report(ROOT, cases, "control", series)
    paired = result["orders"]["forward"]["groups"]["all"]["paired"]
    assert paired["extra"] == int(old == 0 < new)
    assert paired["lost"] == int(new == 0 < old)
    assert paired["more_commands"] == int(0 < old < new)
    assert paired["fewer_commands"] == int(0 < new < old)
    assert paired["new_command_identity"] == int(new > old)
    assert result["veto"] == ({"new_control_command": 1} if new > old else {})


def test_crop_identity_binds_length_digest_and_location_individually(cases):
    case = cases[rig.OFF]
    row = dict(case=dict(id=rig.OFF, scene="solo"), events=[_pub(), _pub(29, 71)])
    first, shifted = lab._observe(ROOT, case, row)
    length, digest = first.pcm
    assert length == shifted.pcm[0] == 42 * F
    assert digest == row["events"][0]["body"]["pcm_sha256"] != shifted.pcm[1]
    # Vary a single component *after* location: the same bytes cannot have
    # two different unique intervals on the same authenticated track.
    for change in (
        dict(pcm=(length + F, digest)),
        dict(pcm=(length, shifted.pcm[1])),
        dict(interval=shifted.interval),
    ):
        other = replace(first, **change)
        paired = lab._position(True, case["onset"], [first], [other])["paired"]
        assert paired["substituted"] and paired["new_command_identity"]
        assert paired["different_pcm"] is ("pcm" in change)


def test_half_open_nominal_onset_and_nonfirst_command_loss(cases):
    series = _series(cases)
    k = next(k for k in _goal(cases) if cases[k]["onset"] == 30 * F)
    _assign(series["ordinary"], k, _pub(30, 56), _pub())
    _assign(series["probe"], k, _pub(8, 30))
    out = lab.report(ROOT, cases, "reference", series)
    assert out["veto"] == {"lost_command": 1}
    off = out["orders"]["forward"]["groups"]["f02"]
    assert off["before"]["coverage"] == 1 and off["before"]["named_onset_covered"] == 1
    assert off["after"]["named_onset_lost"] == off["after"]["end_lost"] == 1
    assert off["after"]["onset_lost"] == 0
    assert off["paired"]["named_onset_lost"] == 1
    assert off["paired"]["lost"] == 0 and off["paired"]["fewer_commands"] == 1


@pytest.mark.parametrize(
    "change,code",
    [
        (dict(room=Alias("escritorio")), "wk485_publication"),
        (dict(pcm_sha256=Alias("f" * 64)), "wk485_publication"),
        (dict(kind=True), "wk485_publication"),
        (dict(kind=6), "wk485_publication"),
        (dict(solo=1), "wk485_publication"),
        (dict(leading_speech_cut=0), "wk485_publication"),
        (dict(samples=0), "fj_crop_publication"),
        (dict(samples=True), "fj_crop_publication"),
        (dict(pcm_sha256="stale"), "fj_crop_publication"),
        (dict(rate=8000), "fj_crop_publication"),
    ],
)
def test_later_publication_malformed(cases, change, code):
    series = _series(cases)
    series["ordinary"]["forward"][0]["events"] = [_pub(), _pub(**change)]
    with pytest.raises(Invalid, match=f"^{code}$"):
        lab.report(ROOT, cases, "reference", series)


@pytest.mark.parametrize(
    "field,code",
    [
        ("room", "fj_crop_invalid"),
        ("samples", "fj_crop_invalid"),
        ("pcm_sha256", "fj_crop_invalid"),
        ("rate", "fj_crop_invalid"),
        ("kind", "wk485_publication"),
        ("solo", "wk485_publication"),
        ("ambiguous", "wk485_publication"),
        ("leading_speech_cut", "wk485_publication"),
    ],
)
def test_missing_publication_field(cases, field, code):
    series = _series(cases)
    event = _pub()
    del event["body"][field]
    series["ordinary"]["forward"][0]["events"] = [_pub(), event]
    # locate() validates room, samples, digest and rate before the scorer.
    with pytest.raises(Invalid, match=f"^{code}$"):
        lab.report(ROOT, cases, "reference", series)


@pytest.fixture
def before_locating(monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("should validate the inventory first")

    monkeypatch.setattr(lab.journey_crops, "locate", unexpected)


@pytest.mark.parametrize(
    "error,code",
    [
        ("branch", "wk485_schedule"),
        ("reverse", "wk485_schedule"),
        ("wrong_order", "wk485_inventory"),
        ("duplicate_order", "wk485_inventory"),
        ("duplicated", "wk485_inventory"),
        ("missing_last", "wk485_inventory"),
        ("bad_scene", "wk485_inventory"),
        ("wrong_schema", "wk485_inventory"),
        ("schema", "wk485_inventory"),
        ("case", "wk485_inventory"),
        ("events", "wk485_inventory"),
        ("bank", "wk485_bank"),
        ("wrong_goal", "wk485_labels"),
    ],
)
def test_rejects_mixed_populations_before_opening(cases, error, code, before_locating):
    series = _series(cases)
    rows = series["probe"]["reverse"]
    if error == "branch":
        del series["ordinary"]
    elif error == "reverse":
        del series["probe"]["reverse"]
    elif error == "wrong_order":
        rows.reverse()
    elif error == "duplicate_order":
        series["probe"]["reverse"] = series["probe"]["forward"]
    elif error == "duplicated":
        rows[-1] = rows[0]
    elif error == "missing_last":
        rows.pop()
    elif error == "bad_scene":
        rows[-1]["case"]["scene"] = "tie"
    elif error == "wrong_schema":
        rows[-1]["schema"] = "other"
    elif error in ("schema", "case", "events"):
        del rows[-1][error]
    elif error == "bank":
        cases = dict(reversed(cases.items()))
    else:
        key = _goal(cases)[0]
        cases = cases | {key: dict(cases[key], goal="f04")}

    with pytest.raises(Invalid, match=f"^{code}$"):
        lab.report(ROOT, cases, "reference", series)


@pytest.mark.parametrize(
    "field,value,reason",
    [
        ("goal", None, "wk485_labels"),
        ("control", None, "wk485_labels"),
        ("cohort", Alias("control"), "wk485_labels"),
        ("room", Alias("escritorio"), "wk485_case"),
        ("request", 1.0, "wk485_case"),
        ("action", 0.0, "wk485_case"),
        ("named", 0.0, "wk485_case"),
        ("speaker", False, "wk485_case"),
        ("seed", True, "wk485_case"),
        ("length_scale", 1, "wk485_case"),
        ("clipped", -1, "wk485_case"),
        ("clipped", 400001, "wk485_case"),
        ("extra", 1, "wk485_case"),
    ],
)
def test_closed_conditions_and_nullable_fields(
    cases, before_locating, field, value, reason
):
    k = rig.OFF if field in ("control", "request") else rig.OTHER
    if field in ("request", "action", "named"):
        assert type(cases[k][field]) is bool and cases[k][field] == value
    assert not cases[rig.OTHER]["named"]
    changed = dict(cases[k])
    if value is None:
        assert changed.pop(field) is None
    else:
        changed[field] = value
    with pytest.raises(Invalid, match=f"^{reason}$"):
        lab.report(ROOT, cases | {k: changed}, "reference", _series(cases))


@pytest.mark.parametrize(
    "cohort,order",
    [("variant", "forward"), ("variant", "reverse"), ("control", "forward")],
)
@pytest.mark.parametrize("arm", ["ordinary", "probe"])
@pytest.mark.parametrize(
    "damage",
    ["duplicate", "switch", "alias", "truncated", "schema", "extra", "missing"],
)
def test_last_page_identity(cases, cohort, order, arm, damage, before_locating):
    series = _series(cases, cohort)
    rows = series[arm][order]
    if damage == "duplicate":
        rows[-1] = rows[-2]
    elif damage == "switch":
        rows[-1], rows[-2] = rows[-2], rows[-1]
    elif damage == "truncated":
        rows.pop()
    elif damage == "schema":
        rows[-1]["schema"] = Alias(inputs.SCHEMA)
    elif damage == "extra":
        rows[-1]["case"]["extra"] = True
    elif damage == "missing":
        del rows[-1]["case"]["fault"]
    else:
        rows[-1]["case"]["id"] = Alias(rows[-1]["case"]["id"])
    with pytest.raises(Invalid, match="^wk485_inventory$"):
        lab.report(ROOT, cases, cohort, series)


@pytest.mark.parametrize("damage", ["alias", "nonstr", "subclass"])
@pytest.mark.parametrize(
    "target,code",
    [
        ("series", "wk485_schedule"),
        ("orders", "wk485_schedule"),
        ("bank", "wk485_bank"),
        ("case", "wk485_case"),
        ("row", "wk485_inventory"),
        ("condition", "wk485_inventory"),
    ],
)
def test_strict_mapping_keys_and_types(cases, before_locating, target, code, damage):
    def changed(mapping):
        if damage == "subclass":
            return OrderedDict(mapping)
        if damage == "nonstr":
            return mapping | {1: None}
        # Rebuild in order: overwriting a str with an equal alias keeps the str key.
        first = next(iter(mapping))
        return {Alias(k) if k == first else k: v for k, v in mapping.items()}

    series = _series(cases)
    branch = series["ordinary"]
    rows = branch["forward"]
    if target == "series":
        series = changed(series)
    elif target == "orders":
        series["ordinary"] = changed(branch)
    elif target == "bank":
        cases = changed(cases)
    elif target == "case":
        cases = cases | {rig.OFF: changed(cases[rig.OFF])}
    elif target == "row":
        rows[-1] = changed(rows[-1])
    else:
        rows[-1]["case"] = changed(rows[-1]["case"])
    with pytest.raises(Invalid, match=f"^{code}$"):
        lab.report(ROOT, cases, "reference", series)
