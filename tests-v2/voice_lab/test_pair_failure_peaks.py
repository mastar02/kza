"""Pinned synthetic markers and adverse inputs for the positional peak reader."""

import json
from pathlib import Path
from types import SimpleNamespace

import experiment as exp
import pair_failure as cli
import pair_failure_acoustics as model
import pair_failure_peaks as peaks
import pytest
import test_experiment as fake
import test_pair_failure as prior
from test_flow_pairs_analysis import bits, clip
from paired_brain_io import lines

pair, setup, base, signed = prior.pair, prior.setup, prior.base, prior.signed
F = model.FRAME


@pytest.fixture
def evidence(signed, tmp_path, monkeypatch):
    previous = prior.replay(signed, tmp_path, monkeypatch)
    result = cli.run(previous)
    monkeypatch.setattr(peaks, "AUDIT", result["report_sha256"])
    monkeypatch.setattr(peaks, "AUDIT_GIT", fake.HEAD)
    return SimpleNamespace(
        audit=previous.output,
        bank=previous.bank,
        output=tmp_path / "peaks",
        **{
            m: Path(signed[signed.index("--" + m) + 1])
            for m in ("cache", *peaks.METHODS)
        },
    )


def args(e):
    values = [e.audit, e.bank, e.cache, e.output]
    for name in peaks.METHODS:
        values.extend(("--" + name, getattr(e, name)))
    return list(map(str, values))


def test_one_shared_measurement_per_wave_three_real_sets_of_contacts(evidence, capsys):
    result = peaks.run(evidence)
    run = exp.read_json(evidence.output / "run.json")
    assert result["report_sha256"] == exp.digest(evidence.output / "run.json")
    assert result["cases_sha256"] == exp.digest(evidence.output / "cases.jsonl")
    assert run["protocol"]["audit_sha256"] == peaks.AUDIT
    assert not run["triggers_localized"] and not run["rollout_eligible"]
    assert run["groups"]["requests"]["overall"]["waves"] == 0
    data = run["groups"]["control_last"]["overall"]
    assert data["waves"] == 5
    assert data["joint_high"] == {"ordinary_only": {"ordinary_only": 5}}
    current = data["methods"]["current"]
    assert current["first"]["high_to_geometry"] == {
        "ordinary_only": {"whole": 4, "absent": 1}
    }
    assert current["second"]["rise_to_geometry"] == {"none": {"absent": 5}}
    assert data["methods"]["h90"]["shared_clip"] == 1
    assert data["methods"]["subordinate"]["second"]["high_to_geometry"] == {
        "ordinary_only": {"whole": 1, "absent": 4}
    }
    rows = list(lines(evidence.output / "cases.jsonl"))
    assert len(rows) == 5
    assert (
        rows[0]["methods"]["h90"]["positions"]["second"]["contacts"][0]["geometry"]
        == "mixed"
    )
    assert rows[0]["signals"]["first"]["interior"]["channels"]["primary"]["rises"] == 0
    assert "Nexa," not in str(rows) and str(evidence.bank) not in str(run)
    capsys.readouterr()
    evidence.output = evidence.output.parent / "again"
    assert peaks.main(args(evidence)) == 0
    assert json.loads(capsys.readouterr().out) == result
    assert peaks.main(args(evidence)) == 2


def scores(count):
    return [dict.fromkeys(model.LIMITS, bits(0)) for _ in range(count)]


def test_float32_thresholds_no_false_rise_and_isolated_late_window():
    levels = scores(60)
    levels[1]["primary"] = levels[2]["primary"] = bits(0.4)
    levels[3]["bank"] = bits(0.55)
    levels[4]["probe"] = bits(0.90) - 1
    levels[5]["probe"] = levels[6]["probe"] = bits(0.90)
    levels[8]["primary"] = bits(0.4) - 1
    levels[9]["probe"] = bits(0.90)
    levels[12]["bank"] = bits(0.55) - 1
    levels[11 + model.TAIL]["bank"] = bits(0.55)
    zones = [dict(onset=F + 1, end=5 * F + 1), dict(onset=8 * F, end=11 * F)]
    first, second = model.signals(levels, zones).values()
    assert first["interior"]["high"] == first["interior"]["rise"] == "ordinary_only"
    channels = first["interior"]["channels"]
    assert channels["primary"]["high_frames"] == 1 and not channels["primary"]["rises"]
    assert channels["bank"]["first_rise_end_samples"] == 3 * F - 1
    assert first["edge"] == dict(frames=2, high="both")
    assert first["after"] == dict(frames=2, high="probe_only")
    assert second["interior"]["high"] == second["interior"]["rise"] == "probe_only"
    assert second["after"] == dict(frames=model.TAIL, high="none")
    assert second["edge"] == dict(frames=0, high="unobserved")


def test_short_body_and_frame_zero_are_not_silent_or_proven_rises():
    levels = scores(5)
    levels[0]["primary"] = levels[2]["primary"] = bits(1)
    zones = [dict(onset=0, end=F), dict(onset=2 * F + 5, end=2 * F + 6)]
    first, second = model.signals(levels, zones).values()
    assert first["interior"]["rise"] == "none"
    assert first["after"] == dict(frames=1, high="none")
    assert second["interior"]["high"] == "unobserved"
    assert second["edge"] == dict(frames=1, high="ordinary_only")
    levels[2]["bank"] = bits(float("nan"))
    with pytest.raises(exp.Invalid):
        model.signals(levels, zones)


def test_partial_effect_at_960_samples_cannot_clear_a_competing_contact():
    zones = [
        dict(onset=1280, end=36000, request=True),
        dict(onset=46080, end=82000, request=True),
    ]
    spans = [(0, 46081), (47040, 84000)]
    case = prior._diagnose("room_on", spans, [None, "room_on"])
    event = prior.old.EMPTY | dict(
        clips=[clip(*bounds, kind=1, shadow="") for bounds in spans],
        selected=2,
        detected=2,
    )
    result = model.delivery(event, zones, case)
    assert result["shared_clip"]
    second = result["positions"]["second"]
    assert second["status"] == "duplicate"
    assert [c["ordinal"] for c in second["contacts"]] == [0, 1]
    assert [c["effect"] for c in second["contacts"]] == [False, True]
    assert second["contacts"][1]["missing_start_samples"] == 960
    raw = scores(70)
    raw[37]["probe"] = bits(0.90)
    levels = model.signals(raw, zones)
    row = dict(signals=levels, methods=dict.fromkeys(peaks.METHODS, result))
    summary = model.summarize([row])["methods"]["current"]["second"]
    assert summary["high_to_geometry"] == {"probe_only": {"duplicate": 1}}
    assert summary["high_to_contact_edge"] == {"probe_only": {"start": 1, "end": 1}}
    assert summary["high_to_effect_edge"] == {"probe_only": {"start": 1}}


@pytest.mark.parametrize(
    "fault",
    [
        "audit",
        "cases",
        "wave",
        "cache",
        "side",
        "capture",
        "link",
        "inside",
        "swapped",
        "pcm",
        "contact",
        "ordinal",
        "during",
        "source",
    ],
)
def test_changed_inputs_cannot_publish_partial_or_echo_data(
    evidence, monkeypatch, capsys, fault
):
    e = evidence
    run = e.audit / "run.json"
    cases = e.audit / "cases.jsonl"
    marker = "reserva_sintetica"
    files = dict(
        audit=run,
        cases=cases,
        wave=next(e.bank.glob("*.wav")),
        cache=e.cache,
        side=Path(str(e.h90) + ".cache.json"),
        capture=e.current,
    )
    if fault in files:
        files[fault].write_text(marker)
    elif fault == "link":
        link = e.output.parent / marker
        link.symlink_to(e.current)
        e.current = link
    elif fault == "inside":
        e.output = e.bank / marker
    elif fault == "swapped":
        e.h90, e.current = e.current, e.h90
    elif fault in ("pcm", "contact", "ordinal"):
        rows = list(lines(cases))
        row = next(
            r
            for r in rows
            if r["profile"] == "silent" and r["arm"] == "paced" and r["clips"]
        )
        if fault == "pcm":
            row["clips"][0]["pcm_sha256"] = "a" * 64
        elif fault == "ordinal":
            row["clips"][0]["ordinal"] = False
        else:
            row["positions"]["first"]["contacts"] = []
        fake.write(cases, *rows)
        fake.write(run, exp.read_json(run) | dict(cases_sha256=exp.digest(cases)))
        monkeypatch.setattr(peaks, "AUDIT", exp.digest(run))
    elif fault == "during":
        original = peaks.write_rows

        def corrupt(path, rows):
            original(path, rows)
            e.subordinate.write_text(marker)

        monkeypatch.setattr(peaks, "write_rows", corrupt)
    else:
        original = peaks.inputs.source
        versions = iter([original(), original() | dict(git="b" * 40)])
        monkeypatch.setattr(peaks.inputs, "source", lambda: next(versions))
    capsys.readouterr()
    assert peaks.main(args(e)) == 2
    out, err = capsys.readouterr()
    assert not e.output.exists() and not out
    assert marker not in err and str(e.bank.parent) not in err
