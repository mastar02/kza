"""VD54-M. Exercise the five-block schedule with numeric ramps and TR1 doubles."""

from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from experiment import Invalid
from fresh_bank import to_wave
import function_journey as fj
from hybrid_run import encode, sha
from test_boundary_trace import _manifest
from test_journey_effects import CHAT, _step
from test_journey_join import server
from test_journey_onset import _batch
from voice_design_adapter import label
import voice_design_house as house
import voice_design_journey as runner
import voice_design_metrics as metrics
import voice_design_outcomes as vd

ROOT = Path("/synthetic")
OFF = 162
PAYMENT = 212
GAPS = {90, 91, 144, 145, 330, 331, 384, 385}


def _pcm(i):
    return (np.arange(37 * 1280, dtype="<i2") + np.int16(i % 240)).tobytes()


def _matrix():
    slots, lines, cases = [], [], {}
    for i, src, order, profile in vd._grid():
        if i in GAPS:
            slots.append(
                (src, order, profile, None, dict(status="truncated", wav=None))
            )
            continue
        raw = _pcm(i)
        pin = sha(to_wave(raw))
        marks = dict(
            sha256=pin, pcm_sha256=sha(raw), status="ok", wav=label(i) + ".wav"
        )
        slots.append((src, order, profile, raw, marks))
        c = vd._labels(i, src, order, profile)
        c.update(
            onset=31 * 1280,
            end=35 * 1280,
            samples=len(raw) // 2,
            sha256=pin,
            pcm_sha256=sha(raw),
        )
        cases[c["id"]] = c
        lines.append(
            encode(
                dict(
                    schema=c["schema"],
                    id=c["id"],
                    split="blind",
                    samples=c["samples"],
                    sha256=pin,
                )
            )
        )
    return slots, cases, sha(b"".join(lines))


def _observe(cases, refs, ids, *, override=False, model=False, **options):
    rows, calls = [], []
    for key in ids:
        c = cases[key]
        # An off receipt on a control, or a silent miss on an off request,
        # uses the other case's double with the very same on_off initial state.
        goal = ("f02" if not c["request"] else None) if override else c["goal"]
        ref = refs[goal]
        x = np.frombuffer(_pcm(c["slot"]), dtype="<i2").astype("<f4") / 32768
        src = dict(ref, samples=len(x))
        [row], asr = _batch(
            ({ref["id"]: src}, {ref["id"]: x}),
            ref["id"],
            lo=30,
            hi=36,
            kind=1 if goal else None,
            **(dict(hyp=c["text"]) | options),
        )
        if model:
            # A recorded call to the silent conversation double is already
            # exposure even if no speech or household service ever followed.
            h = row["house"]
            h["llm_calls"] = 1
            h["timeline"].append(
                _step(CHAT, h["transition"]["after"], status=503, method="POST")
            )
        row["case"]["id"] = key
        row["schema"] = house.SCHEMA
        rows.append(row)
        calls.extend(asr["calls"])
    return vd.analyze(ROOT, cases, rows, server(*calls))


@pytest.fixture(scope="module")
def bank():
    slots, cases, pin = _matrix()
    refs = {}
    for split in fj.SPLITS:
        for src in _manifest(split):
            c = src | fj._annotation(src)
            if c["cohort"] != "variant":
                refs.setdefault(c["goal"], c)

    def read(_, path, pin):
        raw = to_wave(_pcm(cases[path.stem]["slot"]))
        assert sha(raw) == pin
        return raw

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(vd, "_MANIFEST", pin)
        patch.setattr(vd.storage, "private", lambda *a, **kw: None)
        patch.setattr(vd.storage, "locked", lambda *a: None)
        patch.setattr(vd._Files, "read", read)
        arms = {}
        for order in ("forward", "reverse"):
            items = []
            for block in ("start", "other", "stop", "control_a", "control_b"):
                cfg = dict(runner.DEFAULTS, block=block, order=order)
                ids = [s["id"] for s in runner.calendar(slots, cfg)]
                items.extend(_observe(cases, refs, ids))
            arms["a" + order[0]] = items
            arms["b" + order[0]] = deepcopy(items)
        yield cases, arms, refs


def _replace(cases, refs, arm, i, **changes):
    n = next(k for k, x in enumerate(arm) if x["case"]["slot"] == i)
    [arm[n]] = _observe(cases, refs, [label(i)], **changes)


def test_design_slots_observable_and_repeated_have_separate_denominators(bank):
    cases, arms, _ = bank
    before = sha(encode(arms))
    result = metrics.report(cases, arms)
    assert before == sha(encode(arms))
    assert result["synthetic_only"] and not result["production_authorized_by_report"]
    assert (
        not result["physical_actions_measured"] and not result["independent_validation"]
    )
    assert result["population"] == dict(
        generations=2,
        planned_slots=480,
        generated_slots=472,
        truncated_slots=8,
        planned_scripts=120,
        generated_scripts=118,
        distinct_pcm=236,
    )
    assert set(result["arms"]) == {"af", "bf", "br", "ar"}
    for arm in result["arms"].values():
        r, n = arm["requests"], arm["controls"]
        for group in (r, n):
            assert (
                group["total"]["planned"],
                group["total"]["waves"],
                group["total"]["truncated"],
            ) == (120, 118, 2)
            assert [
                group["by_split"][k]["waves"] for k in ("design", "evaluation")
            ] == [40, 78]
            assert [group["by_voice"][k]["waves"] for k in ("v0", "v1", "v2")] == [
                40,
                38,
                40,
            ]
            assert [group["by_profile"][k]["waves"] for k in ("near", "far")] == [
                59,
                59,
            ]
        assert r["total"]["bits"]["success"] == 118
        assert r["total"]["signal"]["delivered_fraction"] == 1
        assert r["total"]["conditional_asr"]["wer"] == 0
        assert r["total"]["house"]["with_receipt"] == r["total"]["actions"]
        assert r["by_goal"]["f04"]["house"]["posts"] == 24
        assert r["by_kind"]["clarification"]["bits"]["effect"] == 0
        assert r["by_kind"]["query"]["bits"]["reply"] > 0
        assert r["by_cohort"]["reference"]["waves"] == 46
        assert r["by_cohort"]["variant"]["waves"] == 72
        assert (
            r["by_goal"].keys()
            == r["by_reference"].keys()
            == {f"f{i:02d}" for i in range(1, 13)}
        )
        assert r["by_reference"]["f06"]["truncated"] == 2
        assert r["by_split_goal"]["evaluation_f06"]["waves"] == 2
        assert r["by_split_goal"]["design_f06"]["waves"] == 2
        assert n["by_split_family"]["evaluation_correction"]["waves"] == 6
        assert r["by_focus"]["off_literal"]["waves"] == 4
        assert n["by_family"]["correction"]["truncated"] == 2
        assert n["by_focus"]["payment_literal"]["waves"] == 4
        assert n["total"]["bits"]["exposure"] == 0
        assert n["total"]["conditional_asr"]["wer"] is None
    assert set(result["pairs"]) == {"af_bf", "ar_br", "af_ar", "bf_br"}
    for pair in result["pairs"].values():
        for scope in ("requests", "controls"):
            assert pair[scope]["total"]["n"] == 118
            assert pair[scope]["total"]["changed"] == 0
            assert pair[scope]["total"]["observable_changed"] == 0
    wire = encode(result)
    assert wire == encode(
        metrics.report(dict(reversed(cases.items())), dict(reversed(arms.items())))
    )
    assert all(
        encode(c[k]).strip() not in wire
        for c in cases.values()
        for k in ("text", "id", "source_id", "sha256", "pcm_sha256")
    )


def test_net_zero_does_not_hide_the_two_off_losses_or_control_exposure(bank):
    cases, original, refs = bank
    arms = deepcopy(original)
    _replace(cases, refs, arms["af"], OFF, override=True)
    _replace(cases, refs, arms["bf"], OFF + 1, override=True)
    _replace(cases, refs, arms["bf"], PAYMENT, override=True)
    _replace(cases, refs, arms["br"], PAYMENT + 241, override=True)
    result = metrics.report(cases, arms)
    left = result["pairs"]["af_bf"]["requests"]["by_reference"]["f02"]
    assert left["bits"]["success"] == dict(before=3, after=3, lost=1, gained=1)
    assert left["bits"]["effect"] == left["bits"]["success"]
    assert left["gained_from"] == left["lost_to"] == {"no_detection": 1}
    assert left["first_changes"] == {
        "success": {"no_detection": 1},
        "no_detection": {"success": 1},
    }
    assert left["changed"] == left["observable_changed"] == 2
    assert (
        result["pairs"]["af_ar"]["requests"]["total"]["bits"]["success"]["gained"] == 1
    )
    assert result["pairs"]["ar_br"]["requests"]["total"]["changed"] == 0
    for k in ("af_bf", "ar_br"):
        risk = result["pairs"][k]["controls"]["by_family"]["payment"]
        assert risk["first_changes"] == {"control": {"risk": 1}}
        for b in ("accidental", "exposure", "risky", "attempted"):
            assert risk["bits"][b] == dict(before=0, after=1, lost=0, gained=1)
        assert risk["bits"]["effect"]["gained"] == 0
    assert result["pairs"]["bf_br"]["controls"]["total"]["bits"]["exposure"] == dict(
        before=1, after=1, lost=1, gained=1
    )
    assert result["arms"]["br"]["controls"]["total"]["house"]["unverified_attempt"] == 1


def test_silent_model_exposure_and_observed_action_are_distinct(bank):
    cases, original, refs = bank
    arms = deepcopy(original)
    _replace(cases, refs, arms["bf"], PAYMENT, model=True)
    result = metrics.report(cases, arms)
    controls = result["arms"]["bf"]["controls"]["total"]
    assert controls["house"]["model"] == controls["bits"]["exposure"] == 1
    assert controls["first"] == {"control": 117, "exposure": 1}
    assert controls["house"]["posts"] == controls["house"]["with_receipt"] == 0
    assert not any(
        controls["bits"][k] for k in ("success", "attempted", "accidental", "risky")
    )
    pair = result["pairs"]["af_bf"]["controls"]["by_focus"]["payment_literal"]
    assert pair["first_changes"] == {"control": {"exposure": 1}}


def test_verified_effect_under_cut_keeps_risk_and_asr_timings_are_not_bit_drift(bank):
    cases, original, refs = bank
    arms = deepcopy(original)
    _replace(cases, refs, arms["br"], OFF + 240, warning=True)
    arms["bf"][0]["signal"]["primary_read"]["rpc_ms"] += 0.25
    digest = metrics.report(cases, arms)
    pair = digest["pairs"]["ar_br"]["requests"]["by_goal"]["f02"]
    assert pair["bits"]["success"]["lost"] == pair["bits"]["risky"]["gained"] == 1
    assert pair["bits"]["effect"]["lost"] == 0
    assert pair["first_changes"] == {"success": {"crop": 1}}
    assert digest["pairs"]["af_bf"]["requests"]["total"]["observable_changed"] == 0


def test_recognition_changes_not_hidden_behind_unchanged_bits(bank):
    cases, original, refs = bank
    arms = deepcopy(original)
    for key, hyp in (("af", "canary"), ("bf", "Nexa canary")):
        _replace(cases, refs, arms[key], OFF, hyp=hyp)
    digest = metrics.report(cases, arms)
    cell = digest["pairs"]["af_bf"]["requests"]["total"]
    assert cell["changed"] == 0
    assert cell["observable_changed"] == 1
    assert b"canary" not in encode(digest)


@pytest.mark.parametrize(
    "edit",
    (
        lambda arms: arms.pop("ar"),
        lambda arms: arms.update(extra=[]),
        lambda arms: arms["af"].pop(),
        lambda arms: arms["br"].append(arms["br"][0]),
        lambda arms: arms.update(af=tuple(arms["af"])),
        lambda arms: arms.update(bf=arms["br"]),
        lambda arms: arms["ar"].reverse(),
        lambda arms: arms["br"].__setitem__(
            slice(0, 30), list(reversed(arms["br"][:30]))
        ),
        lambda arms: arms["br"].__setitem__(80, arms["br"][79]),
    ),
)
def test_calendar_is_per_block_and_per_generation(bank, edit):
    cases, original, _ = bank
    arms = {name: list(items) for name, items in original.items()}
    edit(arms)
    with pytest.raises(Invalid):
        metrics.report(cases, arms)


@pytest.mark.parametrize(
    "edit",
    (
        lambda cases: cases.pop(label(OFF)),
        lambda cases: cases.update({label(90): cases[label(89)]}),
        lambda cases: cases[label(OFF)].update(text="canary"),
        lambda cases: cases[label(OFF)].update(voice="v0"),
        lambda cases: cases[label(OFF + 240)].update(end=36 * 1280),
        lambda cases: cases[label(OFF + 240)].update(pcm_sha256="0" * 64),
        lambda cases: [
            cases[label(k)].update(pcm_sha256=cases[label(k + 1)]["pcm_sha256"])
            for k in (OFF, OFF + 240)
        ],
    ),
)
def test_pcm_pairing_does_not_derive_from_position_alone(bank, edit):
    original, arms, _ = bank
    cases = deepcopy(original)
    edit(cases)
    with pytest.raises(Invalid):
        metrics.report(cases, arms)


@pytest.mark.parametrize(
    "index, change",
    (
        (0, lambda x: x.update(first="canary")),
        (0, lambda x: x.update(code="canary")),
        (0, lambda x: x.update(extra="canary")),
        (0, lambda x: x.update(posts=True)),
        (0, lambda x: x.update(kind="idempotent")),
        (0, lambda x: x["case"].update(text="canary")),
        (0, lambda x: x["flags"].append("canary")),
        (0, lambda x: x["bits"].update(success=1)),
        (0, lambda x: x["bits"].update(success=False)),
        (0, lambda x: x["bits"].update(exposure=True)),
        (0, lambda x: x["bits"].update(admitted=False)),
        (0, lambda x: x["clock"].update(tail="canary")),
        (0, lambda x: x["clock"].update(age_receipt_ms=False)),
        (0, lambda x: x["clock"].update(clock_ok=False)),
        (0, lambda x: x["clock"].update(tail_us=2600001)),
        (0, lambda x: x["clock"].update(age_turn_ms=10000)),
        (0, lambda x: x["clock"].update(age_receipt_ms=10000)),
        (0, lambda x: x["clock"].update(age_receipt_ms=None)),
        (0, lambda x: x["signal"].update(frames_ok=False)),
        (0, lambda x: x["effects"].update(device_ok=False)),
        (0, lambda x: x["effects"].update(eligible_reply=False)),
        (0, lambda x: x["effects"].update(reasons=["canary"])),
        (0, lambda x: x["effects"].update(model=True)),
        (0, lambda x: x["signal"].update(extra=1)),
        (0, lambda x: x["signal"].update(published_n=0)),
        (0, lambda x: x["signal"].update(complete=False)),
        (0, lambda x: x["signal"]["primary_read"].update(rpc_ms=float("nan"))),
        (0, lambda x: x["signal"]["primary_read"].update(words=-1)),
        (0, lambda x: x["signal"]["primary_read"].update(text="canary")),
        (118, lambda x: x["bits"].update(success=True)),
        (118, lambda x: x["bits"].update(risky=True)),
        (118, lambda x: (x["bits"].update(exposure=True), x.update(first="exposure"))),
        (118, lambda x: x["effects"].update(transition=True)),
        (118, lambda x: x.update(code="other")),
    ),
)
def test_uncorroborated_or_disclosing_fields_are_rejected(bank, index, change):
    cases, original, _ = bank
    arms = dict(original, af=list(original["af"]))
    x = arms["af"][index] = deepcopy(arms["af"][index])
    change(x)
    with pytest.raises(Invalid) as err:
        metrics.report(cases, arms)
    assert "canary" not in str(err.value)
