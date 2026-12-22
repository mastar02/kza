"""WK501. Replay all 26 silent control pages without any speech processes."""

import json

import pytest

from experiment import Invalid
from hybrid_run import sha
import journey_crops
import native_p12_pair as report
import test_native_p12_series as fixtures
import test_prompt_pair as demo


@pytest.fixture
def control_site(tmp_path, monkeypatch):
    # Use PJ87's full grid without materializing request ramps or control WAVs.
    cases, info = demo.fj._matrix(
        [row for split in demo.fj.SPLITS for row in demo._manifest(split)]
    )
    s = fixtures._workspace(cases, tmp_path, monkeypatch)
    monkeypatch.setattr(report.inputs, "MATRIX", info["matrix_sha256"])
    monkeypatch.setattr(report.run, "source", demo.source)

    def no_tracks(root, case, scene):
        assert root == s.root and case["cohort"] == "control" and scene == "solo"
        return {}

    monkeypatch.setattr(journey_crops, "_tracks", no_tracks)
    return s


def _controls(s):
    cases = s.cases
    native = dict(
        wall_ns=10,
        clock="monotonic",
        cpu_user_s=0.5,
        cpu_sys_s=0.2,
        child_peak_rss_kib=1000,
    )
    specs = []
    for policy in ("ordinary", "probe"):
        for batch in range(13):
            opts = report.wk._options(policy, "control", "forward", batch)
            rows = [
                demo._batch((cases, {}), c["id"], kind=None)[0][0]
                for c in report.inputs.schedule(cases, opts)
            ]
            # Separate feed_end from the clock bracket to isolate missing commands.
            for row in rows:
                end = (row["end_ms"] - row["origin_ms"]) * 1000
                row["events"].append(
                    dict(
                        event="feed_end",
                        us=end - 1,
                        body=dict(end_before_us=end, end_after_us=end),
                    )
                )
            specs.append(
                fixtures._store(
                    s, policy, rows, demo.server(), dict(options=opts, native=native)
                )
            )
    return specs


def test_cli_controls_rebinds_all_pages_without_any_added_exposure(
    control_site, capsys
):
    s = control_site
    specs = _controls(s)
    keys = [k for k, case in s.cases.items() if case["cohort"] == "control"]
    pins = [spec.split("=")[1] for spec in specs]
    assert len(keys) == 982 and len(set(pins)) == 26
    for i, policy in enumerate(("ordinary", "probe")):
        _, rows, _, _ = fixtures._read(
            s, specs[i * 13 + 12], policy, "forward", "control", 12
        )
        assert [row["case"]["id"] for row in rows] == keys[960:]

    args = [
        str(s.root),
        "controls",
        "--wt",
        str(s.wt),
        "--binary",
        str(s.binary),
        "--control",
    ]
    out = s.root / "wk475-score-controls"
    duplicate = specs.copy()
    duplicate[-1] = duplicate[-1].split("=")[0] + "=" + pins[0]
    swapped = specs.copy()
    swapped[0], swapped[1] = swapped[1], swapped[0]
    for invalid, reason in (
        (duplicate, "wk497_unique"),
        (swapped, "wt136_origin"),
        (specs[:-1], "wk497_count"),
    ):
        with pytest.raises(Invalid, match=f"^{reason}$"):
            report.build(s.root, s.wt, s.binary, dict(control=invalid))
        assert report.main([*args, *invalid]) == 1
        assert capsys.readouterr() == ("", "wk497_failure\n")
        assert not out.exists()

    assert report.main([*args, *specs]) == 0
    raw = (out / report.REPORT).read_bytes()
    assert capsys.readouterr() == (sha(raw) + "\n", "")
    data = json.loads(raw)
    assert data["schema"] == report.SCHEMA and data["synthetic_only"] is True
    for flag in (
        "independent_validation",
        "physical_actions_measured",
        "production_authorized_by_report",
        "permission_check_instants_observed",
        "follow_up_openings_observed",
        "audible_latency_measured",
        "may_measure_controls",
    ):
        assert data[flag] is False
    assert data["cohorts"].keys() == {"control"}
    panel = data["cohorts"]["control"]
    assert panel["runs"].keys() == {"ordinary", "probe"}
    clock_errors = {}
    for i, policy in enumerate(("ordinary", "probe")):
        assert panel["runs"][policy].keys() == {"forward"}
        run = panel["runs"][policy]["forward"]
        audit = run["observation"]
        assert audit["uncertified"] == audit["withheld"] == audit["added_risk"] == 0
        clock_errors[policy] = audit["clock_invalid"]
        pages = run["acquisitions"]
        assert [x["pin"] for x in pages] == pins[13 * i : 13 * (i + 1)]
        assert {x["native"]["stdout_sha256"] for x in pages} == {sha(fixtures.STDOUT)}
        assert run["counts"]["total"]["waves"] == run["performance"]["waves"] == 982
        assert run["counts"]["total"]["conditional_asr"]["reads"] == 0
        assert run["counts"]["total"]["bits"]["success"] == 0
    for kind in ("routes", "crops"):
        check = panel[kind]
        assert check["n"] == 982 and check["orders"].keys() == {"forward"}
        assert check["repetitions"] == check["veto"] == {}
    expansion = panel["routes"]["control_expansion"]
    assert expansion["veto"] == {}
    assert expansion["total"]["n"] == 982
    assert expansion["total"]["expanded"] == 0
    dimensions = expansion["total"]["dimensions"]
    assert dimensions.keys() == {
        "exposure",
        "admitted",
        "model_calls",
        "voice",
        "played",
        "contact",
    }
    for counts in dimensions.values():
        assert counts.keys() == {
            "before",
            "after",
            "gained",
            "lost",
            "increased_multiple",
        }
        assert all(type(n) is int and n == 0 for n in counts.values())
    paired = panel["crops"]["orders"]["forward"]["groups"]["all"]
    for side in ("before", "after"):
        assert paired[side]["no_command"] == 982
        assert paired[side]["publications"] == 0

    # No command means there is no command clock to certify. All observation
    # brackets were strictly ordered and there was no work after the deadline.
    assert clock_errors == {"ordinary": 0, "probe": 0}
    for leg in panel["runs"].values():
        audit = leg["forward"]["observation"]
        assert audit["no_delivery"] == 982 and audit["no_reference_receipt"] == 0
    assert data["blockers"] == [] and data["discard"] is False


def test_absent_control_command_only_excuses_a_clean_observation(control_site):
    # Keep the same silent row. A one-microsecond shift can cross WT307's
    # bracket while remaining in the same admissible FJ2 millisecond.
    s = control_site
    key = next(k for k, c in s.cases.items() if c["cohort"] == "control")
    rows, calls = demo._batch((s.cases, {}), key, kind=None)
    (row,) = rows
    end = (row["end_ms"] - row["origin_ms"]) * 1000
    event = dict(event="excluded_mode", body=2, us=end - 1)
    row["events"].extend(
        [
            dict(
                event="feed_end",
                us=end - 2,
                body=dict(end_before_us=end, end_after_us=end),
            ),
            event,
        ]
    )
    for offset, fault in ((-1, None), (0, "observation_tie"), (1, "observation_late")):
        event["us"] = end + offset
        (item,) = report.prompt.analyze(s.root, s.cases, rows, calls)
        assert item["clock"]["reasons"] == ["no_command"]
        assert item["clock"]["session_ok"] is True
        reading = report.pj._reading(s.cases[key], row, item, report._guides(s.cases))
        bracket = report.wk.driver.adapted_bracket.check(row)
        assert bracket["historical_excess"] == 0
        assert bracket["has_after"] is (offset > 0)
        assert bracket["has_uncertain"] is (offset == 0)
        checked, _ = report.pair._bounded(row, item, reading, bracket)
        assert checked["clock"]["reasons"] == (
            ["no_command", fault] if fault else ["no_command"]
        )
        assert checked["clock"]["clock_ok"] is False
        assert not any(
            checked["bits"][k] for k in ("command", "exposure", "success", "risky")
        )
        assert report._clock_absent(row, checked) is (fault is None)
