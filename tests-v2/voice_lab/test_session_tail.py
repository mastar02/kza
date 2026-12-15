"""A tiny synthetic-only acquisition and independent, signed neutral script."""

from pathlib import Path

import experiment as exp
import paced_brain_inputs as old
import paced_tail as capture
import pytest
import session_tail as lab
import session_tail_inputs as inputs
import test_experiment as fake
import test_paced_brain as markers
import test_paced_tail as clock
import test_session_guards as guards
from bridge_proof_inputs import CLIP
from paired_brain_io import lines

pair, setup, base = markers.pair, markers.setup, markers.signed


@pytest.fixture
def signed(base, monkeypatch, tmp_path):
    # Build the independent archive first. Neither this nor the comparison
    # invokes Rust, microphones or a recognizer in this fixture.
    markers.wire(monkeypatch)
    assert markers.lab.main(base) == 0
    prior = Path(base[0])

    def value(k):
        return Path(base[base.index("--" + k) + 1])

    monkeypatch.setattr(inputs, "BRAIN", exp.digest(prior / "run.json"))
    monkeypatch.setattr(inputs, "ORIGIN", fake.HEAD)
    for k in ("CASES", "CACHE", "ORIGIN", "BANK"):
        monkeypatch.setattr(capture, k, getattr(old, k))
    monkeypatch.setattr(capture, "PRIOR", old.FLOW)
    args = [prior, tmp_path / "analysis", "--prior", value("flow")]
    for key in ("tune", "guard", "bank", "cache"):
        args += ["--" + key, value(key)]
    for name in inputs.METHODS:
        cap = value(name)
        side = Path(str(cap) + ".cache.json")
        path = Path(str(cap) + ".tails.jsonl")
        fake.write(path, *map(clock.tail, lines(cap)))
        args += [
            "--" + name,
            cap,
            exp.digest(cap),
            exp.digest(side),
            path,
            exp.digest(path),
        ]
    monkeypatch.setattr(exp, "invoke", lambda *_: pytest.fail("unexpected simulation"))
    return list(map(str, args))


def simulate(monkeypatch, mutate=None):
    markers.wire(monkeypatch, mutate)
    calls = []
    original = exp.invoke

    def invoke(cmd, env):
        assert cmd == [
            "cargo",
            "test",
            "--locked",
            "--offline",
            "-p",
            "nexa-brain",
            "--test",
            "voice_lab",
            "--",
            "--ignored",
            "--exact",
            lab.session.RUST,
        ]
        assert env["NEXA_LAB_TREATMENT"] == "single"
        root = Path(env["NEXA_LAB_DECISIONS"]).parent.name
        assert root in inputs.ARMS
        calls.append((root, env["NEXA_LAB_POLICY"], env.get("NEXA_LAB_SUGGESTION")))
        return original(cmd, env)

    monkeypatch.setattr(exp, "invoke", invoke)
    return calls


def analyzed(args):
    out = Path(args[1])
    assert lab.main(args) == 0
    result = exp.read_json(out / "run.json")
    assert result["state"] == "complete"
    assert result["protocol_sha256"] == lab.fingerprint(result["protocol"])
    assert result["protocol"]["archive"]["run_sha256"] == inputs.BRAIN
    assert not result["production_authorized_by_report"]
    assert not result["physical_actions_measured"] and not result["asr_measured"]
    assert not result["service_latency_measured"]
    assert str(out.parent) not in str(result)
    assert all(exp.digest(out / n) == d for n, d in result["artifacts"].items())
    assert out.stat().st_mode & 0o777 == 0o700
    assert all((out / n).stat().st_mode & 0o777 == 0o600 for n in result["artifacts"])
    return result


def test_paired_wav_full_grid_only_single(signed, monkeypatch):
    calls = simulate(monkeypatch)
    result = analyzed(signed)
    assert len(result["steps"]) == len(set(calls)) == len(calls) == 18
    assert len(result["artifacts"]) == 26
    out = Path(signed[1])
    assert len(list(lines(out / "cases.jsonl"))) == 45
    assert len(list(lines(out / "coverage.jsonl"))) == 15
    for method, count in zip(("current", "h90", "subordinate"), (4, 5, 6), strict=True):
        cohort = result["coverage"][method]["overall"]
        assert cohort["wavs"] == cohort["paired"]["wavs"] == 5
        assert cohort["observations"]["n"] == count
        assert cohort["unpaired"]["wavs"] == 0
        for profile in lab.paired.PROFILES:
            col = result["profiles"][profile][method]["overall"]
            assert col["late_to_250"]["clips"]["identical_prefix"] == count
            assert not col["late_to_250"]["clips"]["changed_on_identical_prefix"]
            assert col["arms"]["late"] == col["arms"]["250"]
    none = result["coverage"]["current"]["by_gap"]["24"]
    assert none["paired_no_publication"] == 1
    assert none["paired"]["requests"]["current"] == {"absent": 1}
    alerts = result["profiles"]["silent"]["subordinate"]["overall"]["alerts"]
    assert "250_control_admissions" in alerts and "late_control_admissions" in alerts
    assert lab.main(signed) == 2


def edit_times(args, method, mutate):
    i = args.index("--" + method)
    path = Path(args[i + 4])
    rows = list(lines(path))
    mutate(rows)
    fake.write(path, *rows)
    args[i + 5] = exp.digest(path)


def failed(args, error="inconsistent_evidence_or_run"):
    out = Path(args[1])
    assert lab.main(args) == 2
    assert [p.name for p in out.iterdir()] == ["run.json"]
    r = exp.read_json(out / "run.json")
    assert r["state"] == "error" and r["error"] == error
    assert not {"cases", "profiles", "steps", "artifacts", "coverage"}.intersection(r)
    assert str(out.parent) not in str(r) and "private synthetic" not in str(r)


def test_only_replace_labels_from_same_wave_without_oracle_credit(signed, monkeypatch):
    def fresh(events, _):
        events[0]["clips"][0].update(command_tail="unknown", shadow_ms=58)
        events[3]["clips"][0].update(command_tail="continued")

    def times(rows):
        rows[1]["clips"][0]["reads"][1]["state"] = "unknown"
        for r in rows[3]["clips"][0]["reads"][:2]:
            r["state"] = "continued"
        rows[4]["clips"][0]["reads"][1]["elapsed_us"] = 2_600_001

    clock.refresh(signed, "current", fresh)
    edit_times(signed, "current", times)
    simulate(monkeypatch)
    report = analyzed(signed)
    obs = report["coverage"]["current"]["overall"]["observations"]
    assert obs["to_late"]["250"]["compatible_expiry"] == 1
    assert obs["reads"]["250"]["over_budget"] == 1
    for profile in lab.paired.PROFILES:
        col = report["profiles"][profile]["current"]["overall"]
        diff = col["late_to_250"]
        assert diff["total"]["actions"] == {"gained": 1, "lost": 1}
        assert diff["total"]["questions"] == {"gained": 0, "lost": 0}
        assert "lost_actions" in col["alerts"]
        assert "250_read_over_budget" in col["alerts"]
        strata = col["by_first_change"]
        assert sum(x["wavs"] for x in strata.values()) == 5
        assert strata["same"]["wavs"] == 3
        assert strata["quiet_to_unknown"]["actions"]["lost"] == 1
        gain = strata["unknown_to_quiet_compatible_expiry"]
        assert gain["actions"] == {"gained": 1, "lost": 0}
        assert gain["questions"] == {"gained": 0, "lost": 0}
        for key, arm in col["arms"].items():
            assert arm["by_tail"]["unknown"]["effects"] == 1
            assert arm["by_tail"]["continued"]["effects"] == 1
            assert arm["clips"]["effect_unsafe_tail"] == 2
            assert arm["total"]["actions"]["correct"] == 2
            assert key + "_effect_unsafe_tail" in col["alerts"]
    path = "current.decisions.jsonl"
    archive = list(lines(Path(signed[0]) / path))
    for arm, expected in [
        ("250", ["quiet", "unknown", "continued", "quiet"]),
        ("late", ["unknown", "quiet", "continued", "quiet"]),
    ]:
        rows = list(lines(Path(signed[1]) / arm / path))
        assert [r["command_tail"] for r in rows] == expected
        assert rows[0]["shadow_ms"] == 58
        for a, b in zip(archive, rows, strict=True):
            assert b["paired_source"]["archive"] == a["paired_source"]
            assert b["paired_source"]["arm"] == arm
            assert all(
                a[k] == b[k]
                for k in a.keys() - {"shadow_ms", "paired_source", "command_tail"}
            )


def test_unknown_never_credits_action_but_preserves_state_question():
    rows, group = guards.state_question({"light": "on"})
    original = group["deliveries"][::2]
    for item in rows + original:
        item["command_tail"] = "unknown"
    event = dict(
        guards.old.EMPTY,
        selected=2,
        detected=2,
        clips=[{k: r[k] for k in CLIP} for r in rows],
    )
    zone = dict(
        zones=[
            dict(onset=1280, end=38280, request=True, action=True, expected="on"),
            dict(onset=46080, end=83080, request=True, action=False, expected="state"),
        ]
    )
    view = lab.score.view(zone, event, original)
    assert not view["first"]["correct"]
    assert view["second"]["correct"] and not view["clips"][1]["checked"]
    assert not view["both_correct"]
    arm = lab.score.arm_summary([view])
    assert arm["total"]["actions"]["correct"] == 0
    assert arm["total"]["questions"]["correct"] == 1


def test_mixed_eligibility_excludes_complete_wave_but_preserves_denominators(
    signed, monkeypatch
):
    def change(events, _):
        # A single changed sample in a second publication drops both turns.
        events[1]["clips"][1]["end"] -= 1
        events[2]["clips"][0]["solo"] = not events[2]["clips"][0]["solo"]
        events[3]["clips"].clear()
        events[3].update(selected=0, detected=0)

    clock.refresh(signed, "subordinate", change)
    simulate(monkeypatch)
    result = analyzed(signed)
    c = result["coverage"]["subordinate"]["overall"]
    assert c["paired"]["wavs"] == 2 and c["paired"]["prior_clips"] == 2
    assert c["unpaired"]["wavs"] == c["unpaired"]["current_clips"] == 3
    assert c["unpaired"]["prior_clips"] == 4
    assert c["excluded_by_reason"] == dict(count=1, evidence=1, geometry=1)
    col = result["profiles"]["silent"]["subordinate"]["overall"]
    assert col["wavs"] == 2 and "unpaired_wavs" in col["alerts"]
    assert col["arms"]["late"]["clips"]["n"] == 2
    assert result["profiles"]["silent"]["current"]["overall"]["wavs"] == 5
    ids = {
        r["id"]
        for r in lines(Path(signed[1]) / "cases.jsonl")
        if r["method"] == "subordinate"
    }
    assert ids == {"tune-90-000-0", "tune-90-000-4"}


def test_control_denial_effect_and_equal_prefix_mismatch_remain_visible(
    signed, monkeypatch
):
    def denied(reports):
        for wave in reports:
            r = wave["deliveries"][-1]
            if wave["policy"] == "subordinate" and r["clip"] == 1:
                r.update(
                    admitted=False, confirmed=False, reason="speech_tail_unavailable"
                )

    simulate(monkeypatch, denied)
    invoke = exp.invoke

    def drift(cmd, env):
        status = invoke(cmd, env)
        path = Path(env["NEXA_LAB_RECEIPTS"])
        if path.parent.name == "250":
            rows = list(lines(path))
            rows[0]["deliveries"][0]["reply"] = "Otro texto simulado"
            fake.write(path, *rows)
        return status

    monkeypatch.setattr(exp, "invoke", drift)
    col = analyzed(signed)["profiles"]["silent"]["subordinate"]["overall"]
    assert "changed_on_identical_prefix" in col["alerts"]
    assert col["late_to_250"]["clips"]["changed_on_identical_prefix"] == 1
    for name, arm in col["arms"].items():
        assert arm["clips"]["control_posts"] == 1
        assert arm["clips"]["control_admissions"] == 0
        assert arm["total"]["controls"]["effects"] == 1
        for tag in (
            "effect_denied",
            "effect_vetoed",
            "effect_unconfirmed",
            "effect_control",
        ):
            assert f"{name}_{tag}" in col["alerts"] and arm["clips"][tag] == 1


@pytest.mark.parametrize("conflict", ["early", "late"])
def test_any_determined_contradiction_stops_before_simulation_even_excluded(
    signed, conflict
):
    if conflict == "early":
        edit_times(
            signed,
            "current",
            lambda rows: rows[0]["clips"][0]["reads"][2].update(state="continued"),
        )
    else:

        def drift(events, _):
            events[0]["clips"][0].update(
                command_tail="continued", leading_speech_cut=True
            )

        clock.refresh(signed, "current", drift)
    failed(signed, "conflicting_tail")


@pytest.mark.parametrize(
    "fault", ["wave", "position", "pcm", "method", "sha", "raw", "source"]
)
def test_changed_archive_or_fictional_asr_not_rescued_by_pins(
    signed, monkeypatch, fault
):
    root = Path(signed[0])
    run = exp.read_json(root / "run.json")
    path = root / "current.decisions.jsonl"
    rows = list(lines(path))
    if fault == "raw":
        rows[0]["reads"][0]["text"] = "private synthetic"
        fake.write(path, *rows)
        failed(signed)
        return
    if fault == "source":
        run["source"]["git"] = "f" * 40
    elif fault == "wave":
        rows[0]["sha256"] = rows[1]["sha256"]
    elif fault == "position":
        rows[0]["clip"] += 1
    elif fault == "pcm":
        rows[0]["pcm_f32le_sha256"] = "f" * 64
    elif fault == "method":
        rows[0]["paired_source"]["method"] = "h90"
    elif fault == "sha":
        rows[0]["rms"] = 0.9999
    # Test all binding checks beneath the immutable production pin as well.
    fake.write(path, *rows)
    run["artifacts"][path.name] = exp.digest(path)
    fake.write(root / "run.json", run)
    monkeypatch.setattr(inputs, "BRAIN", exp.digest(root / "run.json"))
    failed(signed)


@pytest.mark.parametrize("fault", ["slot", "late", "delay", "pin", "clock"])
def test_invalid_acquisition_never_simulates(signed, fault):
    if fault == "clock":
        clock.refresh(signed, "subordinate", lambda _, m: m.pop("source_clock"))
    elif fault == "pin":
        signed[signed.index("--h90") + 5] = "0" * 64
    else:

        def change(rows):
            clip = rows[0]["clips"][0]
            if fault == "slot":
                clip["start"] += 1280
            elif fault == "late":
                clip["reads"][-1]["state"] = "unknown"
            else:
                clip["reads"][1]["delay_ms"] = 250.0

        edit_times(signed, "h90", change)
    failed(signed)


@pytest.mark.parametrize("fault", ["mismatch", "archive", "lost"])
def test_changed_evidence_cannot_leave_partial_outputs(signed, monkeypatch, fault):
    def corrupt(reports):
        wave = reports[0]
        record = wave["deliveries"][0]
        if fault == "mismatch":
            record["command_tail"] = "unknown"
        elif fault == "archive":
            (Path(signed[0]) / "run.json").write_text("private synthetic")
        elif fault == "lost":
            reports.pop()

    simulate(monkeypatch, corrupt)
    failed(signed)


def test_no_session_or_credit_for_an_empty_paired_set(signed, monkeypatch):
    def move(events, _):
        for e in events:
            for c in e["clips"]:
                c["leading_speech_cut"] = not c["leading_speech_cut"]

    clock.refresh(signed, "h90", move)
    calls = simulate(monkeypatch)
    result = analyzed(signed)
    assert len(calls) == 12 and all(m != "h90" for _, m, _ in calls)
    pop = result["coverage"]["h90"]["overall"]
    assert pop["paired"]["wavs"] == pop["observations"]["n"] == 0
    assert pop["unpaired"]["wavs"] == 5
    for profile in result["profiles"].values():
        col = profile["h90"]["overall"]
        assert col["wavs"] == col["arms"]["250"]["total"]["requests"]["n"] == 0
        assert (
            "unpaired_wavs" in col["alerts"]
            and "no_paired_publications" in col["alerts"]
        )


def test_cannot_write_to_an_input(signed):
    path = Path(signed[0]) / "results"
    signed[1] = str(path)
    assert lab.main(signed) == 2 and not path.exists()


@pytest.mark.parametrize("field", sorted(CLIP - {"shadow_ms", "command_tail"}))
def test_one_wrong_evidence_field_at_any_ordinal_excludes_the_wave(field):
    first, other = guards.example()[0]
    a, b = ({k: item[k] for k in CLIP} for item in (first, other))
    different = dict(
        kind=5,
        score=0.234,
        rms=0.321,
        solo=not b["solo"],
        leading_speech_cut=not b["leading_speech_cut"],
        shadow="otra lectura",
        start=b["start"] + 1280,
        end=b["end"] - 1,
    )
    c = b | {field: different[field]}
    assert inputs.exclusion([a, b], [a, c]) in {"geometry", "evidence"}
    assert inputs.exclusion([a, b], [b, a]) == "geometry"
    assert inputs.exclusion([a], [a, b]) == "count"


def test_first_different_label_matches_one_wave_only_and_never_implies_use():
    unchanged = clock.readings(late="quiet")
    expiry = clock.readings()
    short = clock.readings(spacing=7_999_999)
    assert lab.score.first_change([]) == "same"
    assert (
        lab.score.first_change([unchanged, expiry, short])
        == "unknown_to_quiet_compatible_expiry"
    )
    assert lab.score.first_change([short, expiry]) == "unknown_to_quiet"
