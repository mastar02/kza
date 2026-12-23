"""HX936. Synthetic HX927 positions, verified row shapes and inert FT63 replies."""

from copy import deepcopy
import json

import pytest

from experiment import Invalid
from hybrid_run import encode, sha
import temporal_reads_bank as source
from temporal_reads_scripts import build
import temporal_reads_simulator as simulator
from test_boundary_trace import _event, _manifest
from test_temporal_reads_frame import F, _clip, _row
from test_temporal_reads_simulator import _entry

CALL = "Nexa, apagá la luz."
EXTRA = CALL + " No, esperá."


def _cut(start, samples, kind=5, shadow=CALL):
    return dict(
        _clip(samples, kind),
        start=start * F,
        end=start * F + samples,
        solo=True,
        leading_speech_cut=False,
        command_tail="quiet",
        shadow=shadow if kind == 5 else "",
    )


@pytest.fixture(scope="module")
def population():
    guard = _manifest("guard")
    off, negated, absent = _manifest("tune")[2], guard[0], guard[96]
    cases = {c["id"]: c for c in (off, negated, absent)}
    # The second wave contains the same samples one frame later.
    waves = {
        k: b"".join(
            i.to_bytes(2, "little") * F for i in range(2 - j, 2 - j + c["samples"] // F)
        )
        for j, (k, c) in enumerate(cases.items())
    }
    a = _cut(8, 25 * F)
    half = 25 * F + 640
    clips = {
        ("normal", "geometry", off["id"]): [a, a.copy(), _cut(40, half)],
        ("normal", "budget", off["id"]): [dict(a, shadow=EXTRA)],
        ("strict", "geometry", off["id"]): [_cut(40, half, 1), _cut(70, 640)],
        ("cooldown", "geometry", off["id"]): [_cut(8, 24 * F), _cut(40, 26 * F, 1)],
        ("normal", "geometry", negated["id"]): [_cut(9, 25 * F)],
    }
    positions, deliveries, sources = [], {}, {}
    for split in source.ep.SPLITS:
        subset = {k: c for k, c in cases.items() if c["split"] == split}
        for mode in source.ep.MODES:
            for arm in source.ARMS:
                events = {}
                for k, case in subset.items():
                    c = clips.get((mode, arm, k), [])
                    events[k] = dict(
                        _event(case), clips=c, detected=len(c), selected=len(c)
                    )
                source._register(
                    subset,
                    waves,
                    mode,
                    arm,
                    dict.fromkeys(source.ep.DIRECTIONS, events),
                    dict.fromkeys(subset, None if arm == "silent" else 40),
                    positions,
                    deliveries,
                    sources,
                )
    bank = source.Bank(cases, positions, deliveries, list(sources.values()), {})
    wla, nano = {}, {}
    for item in deliveries.values():
        pin, clip = item["digest"], item["clip"]
        n = clip["end"] - clip["start"]
        wla[pin] = dict(_row(clip, "" if n == 24 * F else CALL), key=pin)
        if n % F == 0:
            nano[pin] = "" if n == 25 * F else CALL
    return bank, wla, nano


@pytest.fixture
def sample(population):
    return deepcopy(population)


def test_uses_first_pcm_only_for_reads_and_all_occurrences_for_decisions(sample):
    bank, wla, nano = sample
    before = bank.binding(), deepcopy(wla), nano.copy()
    plans, reasons, flags = build(*sample)
    p, n = plans["parakeet"], plans["nano"]
    refs = list(bank.deliveries)
    a, duplicate, half, changed, primary_half, tiny, short, primary, control = refs
    assert tuple(plans) == ("parakeet", "nano")
    assert list(reasons) == list(flags) == refs
    assert list(reasons.values()) == [
        None,
        None,
        "nano_length",
        None,
        None,
        "short_clock",
        "short_clock",
        None,
        None,
    ]
    assert list(p) == [ref for ref in refs if ref not in (tiny, short)]
    assert list(n) == [ref for ref in p if ref != half]
    assert len(wla) == 5 and len(nano) == 3
    assert p[a] == p[duplicate] and n[a] == n[duplicate] == n[changed]
    assert p[a][1]["shadow"] == CALL and p[changed][1]["shadow"] == EXTRA
    assert n[a][1]["shadow"] == ""
    assert n[primary] == p[primary] and n[primary_half] == p[primary_half]
    assert n[primary][1]["shadow"] == n[primary_half][1]["shadow"] == ""
    assert flags[a] == dict(wla=True, parakeet=True, nano=False)
    assert flags[changed] == dict(wla=True, parakeet=False, nano=False)
    assert flags[primary] == dict(wla=True, parakeet=False, nano=True)
    assert flags[primary_half] == dict(wla=True, parakeet=False, nano=None)
    assert flags[short] == dict(wla=False, parakeet=True, nano=True)
    assert flags[tiny] == flags[half] == dict(wla=True, parakeet=True, nano=None)
    assert bank.deliveries[a]["digest"] == bank.deliveries[control]["digest"]
    assert p[a][0] != p[control][0] and p[a][1]["key"] != p[control][1]["key"]
    assert (
        p[a][1]["reads"]
        == p[control][1]["reads"]
        == [
            dict(
                text=CALL,
                avg_logprob=-0.375,
                compression_ratio=1.5,
                no_speech_prob=0.125,
            )
        ]
    )
    absent = next(reversed(bank.cases))
    assert sum(pos["id"] == absent and not pos["clips"] for pos in bank.positions) == 9
    assert all(k != absent for k, _ in p.values())
    p[a][1]["reads"][0]["text"] = ""
    assert p[duplicate][1]["reads"][0]["text"] == n[a][1]["reads"][0]["text"] == CALL
    assert before == (bank.binding(), wla, nano)


def test_empty_wla_read_preserves_the_attempt_and_does_not_fall_back_to_shadow(sample):
    bank, wla, _ = sample
    ref = next(iter(bank.deliveries))
    wla[bank.deliveries[ref]["digest"]]["text"] = ""
    plans, reasons, flags = build(*sample)
    assert reasons[ref] is None
    assert flags[ref] == dict(wla=False, parakeet=True, nano=False)
    assert all(plan[ref][1]["reads"][0]["text"] == "" for plan in plans.values())


def test_simulator_accepts_both_plans_and_replays_every_ordinal(sample):
    bank, _, _ = sample
    plans, _, _ = build(*sample)
    for plan in plans.values():
        owners = {p["key"]: key for key, p in plan.values()}

        def execute(body):
            replies = []
            for line in body.splitlines():
                p = json.loads(line)
                _, row = _entry(bank.cases[owners[p["key"]]], p["kind"])
                replies.append(encode(dict(row, key=p["key"], input_sha256=sha(line))))
            return b"".join(replies)

        result = simulator.evaluate(bank.cases, plan, execute)
        files, _, scores, rows = result
        assert list(rows) == list(scores) == list(plan)
        assert sum(s["control"] for s in scores.values()) == 1
        assert simulator.evaluate(bank.cases, plan, pytest.fail, files) == result


def _reseal(bank, index, **changes):
    old = list(bank.deliveries)[index]
    bank.deliveries[old].update(changes)
    new = sha(encode(bank.deliveries[old]))
    ordered = {new if k == old else k: v for k, v in bank.deliveries.items()}
    bank.deliveries.clear()
    bank.deliveries.update(ordered)
    for p in bank.positions:
        p["clips"] = [new if k == old else k for k in p["clips"]]


@pytest.mark.parametrize(
    "changes",
    [
        dict(ordinal=True),
        dict(ordinal=3),
        dict(mode="strict"),
        dict(arm="budget"),
        dict(id="guard-0-000-0"),
        dict(wave_sha256="c" * 64),
        dict(inverse_shadow_ms=False),
        dict(inverse_shadow_ms=2**32),
        dict(digest="A" * 64),
        dict(extra=True),
    ],
)
def test_resealing_cannot_change_an_occurrence_binding(sample, changes):
    _reseal(sample[0], 0, **changes)
    with pytest.raises(Invalid, match="^hx936_delivery$"):
        build(*sample)


@pytest.mark.parametrize("change", ["moved", "repinned", "length"])
def test_each_later_copy_binds_the_interval_and_size(sample, change):
    bank, _, _ = sample
    if change == "length":
        _reseal(bank, -1, clip=_cut(9, 26 * F))
    elif change == "moved":
        _reseal(bank, 1, clip=_cut(9, 25 * F))
    else:
        _reseal(bank, 1, digest="c" * 64)
    with pytest.raises(
        Invalid, match="^wt102_row$" if change == "length" else "^hx936_interval$"
    ):
        build(*sample)


@pytest.mark.parametrize(
    "change",
    [
        "clip",
        "ref",
        "unlinked",
        "positions",
        "empty",
        "clock",
        "order",
        "observation",
        "case",
        "source",
        "rows",
        "coordinate",
        "count",
    ],
)
def test_join_rejects_wrong_or_incomplete_inventory(sample, change):
    bank, _, _ = sample
    pos = next(p for p in bank.positions if p["clips"])
    first = bank.deliveries[pos["clips"][0]]
    if change == "clip":
        first["clip"]["shadow"] = EXTRA
    elif change == "ref":
        pos["clips"].reverse()
    elif change == "unlinked":
        pos["clips"].pop()
    elif change == "positions":
        bank.positions.reverse()
    elif change == "empty":
        assert not bank.positions.pop()["clips"]
    elif change == "clock":
        pos["tick"] = True
    elif change == "order":
        k = next(iter(bank.deliveries))
        bank.deliveries[k] = bank.deliveries.pop(k)
    elif change == "observation":
        pos["observation"] = None
    elif change == "case":
        bank.cases[next(reversed(bank.cases))]["id"] = first["id"]
    elif change == "source":
        # Same PCM in a different wave cannot replace the first-use pointer.
        k = list(bank.cases)[1]
        other = bank.cases[k]
        bank.rows[0][1:] = [k, other["sha256"], other["samples"], 9 * F, 34 * F]
    elif change == "rows":
        bank.rows.reverse()
    elif change == "coordinate":
        bank.rows[0][-1] = float(bank.rows[0][-1])
    else:
        bank.rows.append(bank.rows[0].copy())
    with pytest.raises(Invalid):
        build(*sample)


@pytest.mark.parametrize("column", [1, 2])
@pytest.mark.parametrize("change", ["omit", "extra", "order", "type"])
def test_rejects_misaligned_or_unverified_columns(sample, column, change):
    _, wla, nano = sample
    mapping = sample[column]
    key = next(iter(mapping))
    if change == "omit":
        del mapping[key]
    elif change == "extra":
        mapping[next(k for k in wla if k not in nano) if column == 2 else "0" * 64] = ""
    elif change == "order":
        mapping[key] = mapping.pop(key)
    else:
        mapping[key] = CALL if column == 1 else None
    with pytest.raises(Invalid):
        build(*sample)


@pytest.mark.parametrize(
    "change", [dict(key="c" * 64), dict(samples=True), dict(no_speech_prob=-1.0)]
)
def test_rejects_mixed_wla_identity_or_metadata(sample, change):
    next(iter(sample[1].values())).update(change)
    with pytest.raises(Invalid):
        build(*sample)


def test_ineligible_ticks_are_still_present_in_geometry(sample):
    # HX867 only the budget arm requires eligibility.
    bank, _, _ = sample
    for p in bank.positions:
        if p["arm"] == "budget":
            p["tick"] = None
    build(*sample)
    for p in bank.positions:
        if p["arm"] == "budget":
            p["tick"] = 41
    with pytest.raises(Invalid, match="^hx936_tick$"):
        build(*sample)


@pytest.mark.parametrize("index", [1, -1])
@pytest.mark.parametrize("alter", ["float", "past_end"])
def test_actual_repeated_clip_bounds_are_checked_on_every_occurrence(
    sample, index, alter
):
    bank, _, _ = sample
    d = list(bank.deliveries.values())[index]
    c = d["clip"].copy()
    if alter == "float":
        c["start"] = float(c["start"])
    else:
        size = c["end"] - c["start"]
        c["start"] = bank.cases[d["id"]]["samples"]
        c["end"] = c["start"] + size
    _reseal(bank, index, clip=c)
    with pytest.raises(Invalid):
        build(*sample)
