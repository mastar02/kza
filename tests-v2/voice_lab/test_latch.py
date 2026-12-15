"""Same pair of synthetic signed proof fixtures as the acoustic baseline."""

import json

import carryover
import experiment as exp
import latch as lab
import pytest
import test_carryover as fixture

inputs = fixture.inputs


def anchored(inputs):
    output, original = inputs()
    assert carryover.main(original) == 0
    old = output / "run.json"
    target = output.parent / "trial"
    return (
        old,
        target,
        [str(target), *original[1:], "--reference", str(old), exp.digest(old)],
    )


def test_two_pinned_schedules_all_trials_and_exact_baseline(inputs):
    old, output, argv = anchored(inputs)
    status = lab.main(argv)
    run = exp.read_json(output / "run.json")
    base = exp.read_json(old)
    assert status == 0 and run["state"] == "complete", run
    assert run["protocol"]["baseline_run_sha256"] == exp.digest(old)
    assert run["protocol"]["baseline_cases_sha256"] == base["cases_sha256"]
    assert [p["baseline"] for p in run["profiles"]] == base["profiles"]
    assert run["protocol_sha256"] == lab.fingerprint(run["protocol"])
    assert len(run["profiles"]) == 12 and len(run["counterexamples"]) == 4
    assert all(
        [(a["policy"], a["verification_ms"]) for a in p["trials"]]
        == [("oracle", 0), ("oracle", 640), ("oracle", 1800), ("fixed", 1800)]
        for p in run["profiles"]
    )
    assert all(
        not run[k]
        for k in (
            "production_authorized_by_report",
            "continuous_inference",
            "actions_measured",
            "publications_measured",
            "verification_measured",
        )
    )
    detail = output / "cases.jsonl"
    assert run["cases_sha256"] == exp.digest(detail)
    rows = [json.loads(line) for line in detail.read_text().splitlines()]
    assert len(rows) == 24 and all(len(row["trials"]) == 4 for row in rows)
    assert output.stat().st_mode & 0o777 == 0o700
    for p in output.iterdir():
        assert p.stat().st_mode & 0o777 == 0o600
        assert (
            "sensitive" not in p.read_text()
            and "private synthetic" not in p.read_text()
        )
        assert str(output.parent) not in p.read_text()
    assert lab.main(argv) == 2
    other = output.parent / "next"
    assert lab.main([str(other), *argv[1:-3]]) == 0
    rerun = exp.read_json(other / "run.json")
    assert rerun["profiles"] == run["profiles"]
    assert rerun["cases_sha256"] == run["cases_sha256"]


@pytest.mark.parametrize("mutate", ["sha", "rows", "summary", "inputs", "recipe"])
def test_reject_unbound_or_tampered_baseline_even_if_repinned(inputs, mutate):
    old, output, argv = anchored(inputs)
    run = exp.read_json(old)
    if mutate == "sha":
        argv[-1] = "a" * 64
    elif mutate == "rows":
        p = old.with_name("cases.jsonl")
        p.write_bytes(p.read_bytes() + b"\n")
    else:
        if mutate == "summary":
            run["profiles"][1]["checks"]["early_rearms"] += 1
        else:
            if mutate == "recipe":
                run["protocol"]["probe"] = 0.65
            else:
                run["protocol"]["inputs"]["guard"]["cache_sha256"] = "0" * 64
            run["protocol_sha256"] = lab.fingerprint(run["protocol"])
        old.write_text(json.dumps(run))
        argv[-1] = exp.digest(old)
    assert lab.main(argv) == 2
    assert [x.name for x in output.iterdir()] == ["run.json"]
    final = exp.read_json(output / "run.json")
    assert final["state"] == "error" and "profiles" not in final
    assert final["error"] in ("different_reference", "invalid_pin")


@pytest.mark.parametrize(
    "fault",
    [
        "blocked",
        "frame",
        "mixed_model",
        "hidden_probe",
        "replaced_capture",
        "wrong_pin",
    ],
)
def test_never_skip_native_archive_validation(inputs, fault):
    output, argv = inputs(fault)
    assert lab.main(argv) == 2
    assert [x.name for x in output.iterdir()] == ["run.json"]
    assert exp.read_json(output / "run.json")["state"] == "error"
