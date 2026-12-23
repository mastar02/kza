"""HX939. Tiny HX927 calendars and synthetic witnesses through HX936 and HX923."""

from collections import Counter
from copy import deepcopy
import json

import pytest

from experiment import Invalid
from hybrid_run import encode, sha
import temporal_endpoint_score as endpoint
import temporal_reads_bank as source
from temporal_reads_score import report
from temporal_reads_scripts import build
from temporal_reads_simulator import evaluate
from test_boundary_trace import _event, _manifest
from test_temporal_reads_scripts import CALL, EXTRA, F, _cut, _row
from test_temporal_reads_simulator import _entry
from test_temporal_reads_verdict import _denied

OFF = [f"tune-{i}-001-{j}" for i in range(3) for j in range(2)]
NO, CANCEL, UNNAMED = "guard-0-000-0", "guard-0-015-0", "guard-0-024-0"
VARIANT = "holdout-0-001-0"


def _clips(mode, arm, key):
    a = _cut(16, 48 * F)
    b = _cut(17, 48 * F, shadow=EXTRA)
    bad = dict(a, shadow=EXTRA)
    if mode == "strict":
        if arm == "silent":
            return [a] if key == OFF[0] else []
        if key == OFF[0]:
            return (
                [dict(a, shadow_ms=200), a]
                if arm == "geometry"
                else [dict(a, shadow_ms=200)]
            )
        if key == VARIANT:
            return [_cut(5, 24 * F), a] if arm == "geometry" else [_cut(5, 25 * F)]
        return []
    if mode == "cooldown":
        if key == OFF[0]:
            return [a, b] if arm == "silent" else [b, a]
        if key == VARIANT and arm != "silent":
            return [_cut(5, 25 * F + 640, kind=1)]
        return []
    both = {
        OFF[0]: ([], [a]),
        OFF[1]: ([a], []),
        OFF[2]: ([bad], [a]),
        OFF[3]: ([a], [bad]),
        OFF[4]: ([b], [a]),
        OFF[5]: ([a], [b]),
        NO: ([], [a]),
        CANCEL: ([a], []),
        UNNAMED: ([a], [b]),
        VARIANT: ([], [_cut(16, 48 * F + 640), a]),
    }
    return both[key][arm != "silent"]


def _bank(cases):
    sources, deliveries, positions, captures = {}, {}, [], {}
    # All waves may share the same bytes. Distinct source intervals stay unique.
    blob = b"".join(i.to_bytes(2, "little") * F for i in range(128))
    for split in source.ep.SPLITS:
        subset = {k: c for k, c in cases.items() if c["split"] == split}
        waves = {k: blob[: 2 * c["samples"]] for k, c in subset.items()}
        for mode, count in source.ep.MODES.items():
            prior = {}
            for arm in source.ARMS:
                events, ticks, veto = {}, {}, Counter()
                for k, c in subset.items():
                    clips = _clips(mode, arm, k)
                    n = len(clips)
                    events[k] = dict(
                        _event(c), clips=clips, detected=n, selected=n, no_speech=0
                    )
                    if arm == "silent":
                        prior[k] = events[k]
                    ticks[k] = None if arm == "silent" else 50
                    point = endpoint._position(c, prior[k], events[k], ticks[k])
                    veto.update(name for name, flag in point["veto"].items() if flag)
                captures[f"{arm}-{split}-g{count}"] = dict(
                    waves=len(subset),
                    publications=sum(len(e["clips"]) for e in events.values()),
                    veto=dict(veto),
                )
                source._register(
                    subset,
                    waves,
                    mode,
                    arm,
                    dict.fromkeys(source.ep.DIRECTIONS, events),
                    ticks,
                    positions,
                    deliveries,
                    sources,
                )
    return source.Bank(
        cases,
        positions,
        deliveries,
        list(sources.values()),
        dict(captures=captures, external_veto=["prior"]),
    )


def _simulate(bank, plan):
    owners = {p["key"]: k for k, p in plan.values()}

    def run(body):
        response = []
        for line in body.splitlines():
            p = json.loads(line)
            k = owners[p["key"]]
            c = bank.cases[k]
            _, r = _entry(bank.cases[OFF[0]] if k == NO else c, p["kind"])
            if p["shadow"] == EXTRA and c["request"]:
                r.update(_denied(c), multi_rate_gate="tokens_disagree")
            response.append(encode(dict(r, key=p["key"], input_sha256=sha(line))))
        return b"".join(response)

    return evaluate(bank.cases, plan, run)[2:]


@pytest.fixture(scope="module")
def sample():
    wanted = {*OFF, NO, CANCEL, UNNAMED, VARIANT}
    cases = {
        c["id"]: c
        for split in source.ep.SPLITS
        for c in _manifest(split)
        if c["id"] in wanted
    }
    bank = _bank(cases)
    wla, nano = {}, {}
    for item in bank.deliveries.values():
        pin, clip = item["digest"], item["clip"]
        wla[pin] = dict(_row(clip, CALL), key=pin)
        if wla[pin]["samples"] % F == 0:
            nano[pin] = CALL
    plans, reasons, literals = build(bank, wla, nano)
    outcomes = {name: _simulate(bank, plan) for name, plan in plans.items()}
    return bank, reasons, literals, outcomes


@pytest.fixture
def trial(monkeypatch, sample):
    monkeypatch.setattr(source.ep, "SPLITS", {"tune": 6, "guard": 3, "holdout": 1})
    return deepcopy(sample)


def _integers(data):
    if type(data) is dict:
        assert all(type(k) is str for k in data)
        for v in data.values():
            _integers(v)
    else:
        assert type(data) is int and data >= 0


def test_three_splits_and_silent_positions_are_counted_once(trial):
    before = deepcopy(trial)
    result = report(*trial)
    assert trial == before and result == report(*trial)
    assert result["synthetic_only"] and not result["production_authorized_by_report"]
    assert result["external_veto"] == ["prior"]
    assert (
        result["capture_veto"]["normal"]["budget"]["total"]["control_publication"] == 2
    )
    assert "normal_control_publication" in result["budget_veto"]
    assert "strict_no_complete_f02" in result["budget_veto"]
    assert "normal_no_complete_requests" not in result["budget_veto"]
    _integers(result["reports"])
    _integers(result["capture_veto"])
    raw = encode(result)
    assert len(raw) < 10 * 1024**2 and EXTRA.encode() not in raw
    assert all(x.encode() not in raw for x in [*trial[0].cases, *trial[0].deliveries])
    for mode, arms in result["reports"].items():
        assert mode in source.ep.MODES and tuple(arms) == source.ARMS
        for arm, panels in arms.items():
            assert list(panels) == [*source.ep.SPLITS, "total"]
            for split, n in {**source.ep.SPLITS, "total": 10}.items():
                panel = panels[split]
                assert set(panel) == set(endpoint._GROUPS)
                assert (
                    panel["all"]["n"]
                    == n
                    == panel["requests"]["n"] + panel["controls"]["n"]
                )
                assert ("vs_silent" in panel["all"]) is (arm != "silent")
                for g in panel.values():
                    assert g["publications"] == g["literal"]["wla"]["available"]
                    assert g["parakeet"]["missing_publications"] == g["short_clock"]
                    assert (
                        g["nano"]["missing_publications"]
                        == g["short_clock"] + g["nano_length"]
                    )
                    for name in ("parakeet", "nano"):
                        assert (
                            g[name]["n"]
                            == g["n"]
                            == g[name]["published"] + g[name]["unpublished"]
                        )
                        assert (
                            g[name]["represented"] + g[name]["missing_publications"]
                            == g["publications"]
                        )
            assert panels["guard"]["f02"]["n"] == panels["tune"]["controls"]["n"] == 0
            assert panels["total"]["f02"]["n"] == 7
            assert (
                panels["total"]["unnamed"]["n"]
                == panels["total"]["withdrawal"]["n"]
                == 1
            )


def test_signed_changes_with_opposite_gains_and_losses_and_same_pcm(trial):
    panels = report(*trial)["reports"]["normal"]["budget"]
    delta = panels["tune"]["f02"]["vs_silent"]
    assert (delta["gained"], delta["lost"], delta["both"], delta["neither"]) == (
        1,
        1,
        4,
        0,
    )
    assert delta["metadata_only"] == delta["pcm_changed"] == 2
    assert delta["first_pcm_changed"] == 2 and delta["substituted"] == 4
    for side in ("success_gained", "success_lost"):
        for name, n in (("parakeet", 3), ("nano", 1)):
            counts = delta[name]
            assert counts[side] == n and counts[side + "_absent"] == 1
            assert (
                counts[side + "_changed_pcm"]
                == counts[side + "_same_pcm"]
                == int(n == 3)
            )
    assert delta["parakeet"]["veto"]["success_lost"] == 3
    assert delta["nano"]["veto"]["hit_lost"] == 1
    assert panels["tune"]["requests"]["literal"]["parakeet"]["positive"] == 3
    controls = panels["guard"]["controls"]["vs_silent"]
    assert controls["control_gained"] == controls["control_lost"] == 1
    assert controls["control_added_clips"] == controls["control_lost_clips"] == 2
    for name in ("parakeet", "nano"):
        risk = panels["guard"]["prohibition"][name]
        assert risk["accidental"] == risk["control_effect"] == risk["exposure"] == 1
        assert risk["success"] == 0 and controls[name]["veto"]["risk"] == 1


def test_multiplicity_exclusions_and_no_first_substitution(trial):
    panels = report(*trial)["reports"]
    holdout = panels["normal"]["budget"]["holdout"]["f02"]
    assert holdout["publications"] == 2 and holdout["nano_length"] == 1
    assert holdout["literal"]["nano"] == dict(
        available=1, positive=1, first_available=0, first=0, any=1
    )
    assert holdout["nano"]["first_missing"] == holdout["nano"]["later_hit"] == 1
    assert holdout["nano"]["success"] == 0
    assert (
        holdout["parakeet"]["multiple_actions"] == holdout["parakeet"]["duplicate"] == 1
    )
    trial1 = panels["strict"]["geometry"]
    assert trial1["tune"]["all"]["vs_silent"]["competitor"] == 1
    assert trial1["holdout"]["all"]["short_clock"] == 1
    assert trial1["holdout"]["all"]["literal"]["wla"]["positive"] == 2
    assert trial1["holdout"]["all"]["parakeet"]["later_complete"] == 1
    assert trial1["holdout"]["all"]["parakeet"]["success"] == 0
    strict = panels["strict"]["budget"]
    assert strict["tune"]["f02"]["vs_silent"]["clip_changed"] == 0
    assert strict["holdout"]["f02"]["parakeet"]["success"] == 1
    assert strict["holdout"]["f02"]["parakeet"]["full_success"] == 0
    primary = panels["cooldown"]["budget"]["holdout"]["all"]
    assert (
        primary["literal"]["parakeet"]["available"]
        == primary["literal"]["nano"]["available"]
        == 0
    )
    assert primary["nano_length"] == 0 and primary["nano"]["represented"] == 1
    swapped = panels["cooldown"]["budget"]["tune"]["all"]["vs_silent"]
    assert swapped["reordered"] == swapped["pcm_changed"] == swapped["displaced"] == 1
    assert swapped["added_clips"] == swapped["lost_clips"] == 0


@pytest.mark.parametrize(
    "change,code",
    [
        ("missing", "hx936_bank"),
        ("swapped", "hx936_position"),
        ("twice", "hx936_delivery"),
        ("reasons", "hx939_inventory"),
        ("flags", "hx939_inventory"),
        ("bad_reason", "hx939_reason"),
        ("non_boolean", "hx939_literal"),
        ("missing_witness", "hx939_literal"),
        ("shadow", "hx939_literal"),
        ("pcm", "hx939_pcm"),
        ("column", "hx939_inventory"),
        ("list", "hx939_order"),
        ("missing_output", "hx939_order"),
        ("included", "hx939_order"),
        ("reverse", "hx939_order"),
        ("one_reverse", "hx939_order"),
        ("kind", "hx939_clip"),
        ("external", "hx939_external"),
        ("lost_veto", "hx939_veto"),
        ("zero_veto", "hx939_capture"),
        ("wrong_count", "hx939_capture"),
        ("missing_capture", "hx939_capture"),
    ],
)
def test_calendar_column_and_prior_guards(trial, change, code):
    bank, reasons, flags, outcomes = trial
    ns, nr = outcomes["nano"]
    items = bank.deliveries
    last = next(reversed(items))
    first = next(iter(items))
    half = next(k for k, v in reasons.items() if v == "nano_length")
    captures = bank.evidence["captures"]
    guard = captures["budget-guard-g0"]
    if change == "missing":
        bank.positions.pop(
            next(i for i, p in enumerate(bank.positions) if not p["clips"])
        )
    elif change == "swapped":
        bank.positions[:2] = bank.positions[:2][::-1]
    elif change == "twice":
        refs = next(p["clips"] for p in bank.positions if len(p["clips"]) == 2)
        refs[1] = refs[0]
    elif change == "reasons":
        reasons.pop(last)
    elif change == "flags":
        flags[first] = flags.pop(first)
    elif change == "bad_reason":
        reasons[half] = None
    elif change == "non_boolean":
        flags[last]["wla"] = 1
    elif change == "shadow":
        flags[last]["parakeet"] = True
    elif change == "missing_witness":
        flags[half]["nano"] = False
    elif change == "pcm":
        repeated = [
            k for k, item in items.items() if item["digest"] == items[first]["digest"]
        ]
        flags[repeated[-1]]["wla"] = False
    elif change == "column":
        outcomes.pop("parakeet")
    elif change == "list":
        outcomes["nano"] = [ns, nr]
    elif change == "missing_output":
        ns.pop(last)
        nr.pop(last)
    elif change == "included":
        ns[half], nr[half] = (
            outcomes["parakeet"][0][half],
            outcomes["parakeet"][1][half],
        )
    elif change == "reverse":
        outcomes["nano"] = tuple(dict(reversed(d.items())) for d in (ns, nr))
    elif change == "one_reverse":
        outcomes["nano"] = ns, dict(reversed(nr.items()))
    elif change == "kind":
        ns[last]["multi_rate"] = True
    elif change == "external":
        bank.evidence["external_veto"] = []
    elif change == "lost_veto":
        guard["veto"].pop("control_publication")
    elif change == "zero_veto":
        guard["veto"]["control_publication"] = False
    elif change == "wrong_count":
        guard["publications"] += 1
    elif change == "missing_capture":
        captures.pop("silent-holdout-g0")
    with pytest.raises(Invalid, match=f"^{code}$"):
        report(*trial)


@pytest.mark.parametrize("flag", ["unnamed_detection", "unnamed_selection"])
@pytest.mark.parametrize("split,n", [("tune", 1), ("guard", 2)])
def test_unnamed_veto_cannot_exceed_that_population(trial, flag, split, n):
    captures = trial[0].evidence["captures"]
    captures[f"budget-{split}-g0"]["veto"][flag] = n
    with pytest.raises(Invalid, match="^hx939_veto$"):
        report(*trial)
