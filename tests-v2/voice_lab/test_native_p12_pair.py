"""WK497. Exercise the native comparison independently of recognition quality."""

import json
from pathlib import Path
import pytest
from experiment import Invalid
from hybrid_run import sha
import native_p12_pair as report
import test_native_p12_series as fixtures

series = fixtures.series
series_native = fixtures.series_native


def _labels(count, prefix="tag"):
    return [f"{prefix}-{i}=" + sha(f"{prefix}{i}".encode()) for i in range(count)]


def _private(tmp_path):
    root = tmp_path.resolve()
    root.chmod(0o700)
    return root


def test_all_pages_follow_plan_and_control_never_reverses(tmp_path):
    root = _private(tmp_path)
    cases = dict(variant=_labels(8, "v"), reference=_labels(4, "r"))
    planned = report._plan(root, cases)
    assert len(planned) == 12
    assert list(planned) == [
        (cohort, policy, order, i)
        for cohort, n in (("reference", 1), ("variant", 2))
        for policy, order in fixtures.RUNS
        for i in range(n)
    ]
    controls = report._plan(root, dict(control=_labels(26)))
    assert len(controls) == 26
    assert list(controls) == [
        ("control", policy, "forward", i)
        for policy in ("ordinary", "probe")
        for i in range(13)
    ]
    assert list(controls.values())[-1][0] == root / "wk475-tag-25"


@pytest.mark.parametrize(
    "issue",
    [
        "mixed",
        "reference",
        "empty",
        "short",
        "extra",
        "alias",
        "same_pin",
        "same_folder",
        "score",
        "path",
    ],
)
def test_no_selection_or_reuse_in_plan(tmp_path, issue):
    specs = dict(reference=_labels(4, "r"), variant=_labels(8, "v"))
    if issue == "mixed":
        specs["control"] = _labels(26)
    elif issue == "reference":
        del specs["variant"]
    elif issue == "empty":
        specs = {}
    elif issue == "short":
        specs["variant"].pop()
    elif issue == "extra":
        specs["variant"].append(_labels(1)[0])
    elif issue == "alias":
        specs["variant"][-1] = specs["reference"][0]
    elif issue == "same_pin":
        specs["variant"][-1] = "distinct=" + specs["reference"][0].split("=")[1]
    else:
        label = {"same_folder": "r-0", "score": "score-r", "path": "../r"}[issue]
        specs["variant"][-1] = label + "=" + "9" * 64
    with pytest.raises(Invalid):
        report._plan(_private(tmp_path), specs)


def _panel(hits, desk, *veto):
    return dict(
        routes=dict(groups=dict(all=dict(recovered=hits), f02=dict(recovered=desk))),
        blockers=list(veto),
    )


@pytest.mark.parametrize(
    "a,b,f02,veto,decision",
    [
        (1, 4, 1, (), True),
        (5, 0, 1, (), True),
        (3, 1, 1, (), False),
        (2, 7, 0, (), False),
        (1, 5, 1, ("repeat_correction",), False),
        (5, 10, 2, ("clock_invalid", "route_risky"), False),
    ],
)
def test_two_cohorts_and_one_reference_f02_are_indispensable(a, b, f02, veto, decision):
    result = report._decision(
        dict(reference=_panel(a, f02), variant=_panel(b, b, *veto))
    )
    assert result["may_measure_controls"] is decision
    assert result["discard"] is not decision
    assert bool(result["blockers"]) is not decision
    assert all("variant_" + k in result["blockers"] for k in veto)


@pytest.mark.parametrize(
    "blockers", [[], ["route_control_contact"], ["crop_new_control_command"]]
)
def test_no_second_control_campaign_or_promotion(blockers):
    result = report._decision(dict(control=dict(blockers=blockers)))
    assert result == dict(
        discard=bool(blockers),
        may_measure_controls=False,
        blockers=["control_" + v for v in blockers],
    )


@pytest.mark.parametrize("name", ["sherpa_score", "sherpa_inputs", "wk"])
def test_reader_must_use_the_file_being_reported(name, monkeypatch, tmp_path):
    module = getattr(report, name)
    alt = tmp_path / Path(module.__file__).name
    alt.write_bytes(Path(module.__file__).read_bytes())
    monkeypatch.setattr(module, "__file__", str(alt))
    with pytest.raises(Invalid, match="^wk497_source$"):
        report._sources()


@pytest.mark.parametrize(
    "name", ["_freeze", "_location", "_options", "verified", "check"]
)
def test_reader_entry_cannot_come_from_unmeasured_code(name, monkeypatch):
    owner = report.wk if name != "check" else report.wk.driver.adapted_bracket
    actual = getattr(owner, name)

    def alternate(*args, **kwargs):
        return actual(*args, **kwargs)

    monkeypatch.setattr(owner, name, alternate)
    with pytest.raises(Invalid, match="^wk497_source$"):
        report._sources()


@pytest.mark.parametrize(
    "one,two,three,valid",
    [
        ("a", "a", "b", True),
        ("a", "b", "b", False),
        ("a", "b", "c", False),
        ("a", "a", "a", False),
        (" ", " ", "b", False),
    ],
)
def test_guide_collision_does_not_depend_on_last_write(
    monkeypatch, one, two, three, valid
):
    cases = {
        n: dict(expected=kind, reply=value)
        for n, (kind, value) in enumerate(
            (("ask_climate", one), ("ask_climate", two), ("ask_scene", three))
        )
    }
    monkeypatch.setattr(report.prompt, "oracle", lambda x: x)
    for values in (cases, dict(reversed(list(cases.items())))):
        if valid:
            assert report._guides(values) == {one: "climate", three: "scene"}
        else:
            with pytest.raises(Invalid, match="^wk497_guides$"):
                report._guides(values)


@pytest.mark.parametrize(
    "cohort,hits,local",
    [
        ("reference", 5, -1),
        ("reference", 5, True),
        ("reference", 5.0, 1),
        ("reference", 0, 1),
        ("reference", 81, 2),
        ("variant", 143, 1),
        ("variant", -1, 0),
    ],
)
def test_invalid_recovery_counts_never_open_controls(cohort, hits, local):
    panels = dict(reference=_panel(4, 1), variant=_panel(3, 0))
    panels[cohort] = _panel(hits, local)
    with pytest.raises(Invalid, match="^wk497_recoveries$"):
        report._decision(panels)


@pytest.mark.parametrize(
    "key",
    [
        "production_authorized_by_report",
        "physical_actions_measured",
        "independent_validation",
        "synthetic_only",
    ],
)
def test_broader_claims_are_rejected_before_publication(monkeypatch, key):
    original = report._scopes()
    for value in (None, int(original[key]), not original[key]):
        monkeypatch.setitem(report.score._SCOPES, key, value)
        with pytest.raises(Invalid, match="^wk497_scopes$"):
            report._scopes()


def _subset(s):
    # Exercise the reference cohort directly without enabling partial reports.
    paths = report._plan(s.root, dict(reference=s.specs, variant=_labels(8, "dummy")))
    return {k: v for k, v in paths.items() if k[0] == "reference"}


def test_import_without_location_or_executable_entry_is_not_a_scorer(monkeypatch):
    with monkeypatch.context() as m:
        m.setattr(report.score, "__file__", None)
        with pytest.raises(Invalid, match="^wk497_source$"):
            report._sources()
    with monkeypatch.context() as m:
        m.setattr(report.crops, "_grid", iter)
        m.setattr(report.sherpa_score, "_grid", iter)
        with pytest.raises(Invalid, match="^wk497_source$"):
            report._sources()


@pytest.mark.parametrize("value", [[], {}, True, 1, " "])
def test_guide_reply_must_be_nonempty_text(value, monkeypatch):
    cases = {1: dict(expected="ask_scene"), 2: dict(expected="ask_climate")}
    monkeypatch.setattr(
        report.prompt,
        "oracle",
        lambda c: dict(reply=value if c is cases[1] else "temperature?"),
    )
    with pytest.raises(Invalid, match="^wk497_guides$"):
        report._guides(cases)


@pytest.mark.parametrize(
    "key", ["production_authorized", "header", "cohorts", "new_scope"]
)
def test_scopes_cannot_inject_claims_or_overwrite_reports(monkeypatch, key):
    monkeypatch.setitem(report.score._SCOPES, key, True)
    with pytest.raises(Invalid, match="^wk497_scopes$"):
        report._scopes()


def _absent(delivered):
    row = dict(
        history=dict(roots=[], receipts=[]),
        house=dict(posts=[]),
        speech=[],
        chunks=[],
        events=[],
    )
    bits = dict.fromkeys(
        ("admitted", "attempted", "effect", "success", "risky", "exposure"), False
    )
    bits["command"] = delivered
    clock = dict(
        clock_ok=False,
        session_ok=True,
        tail_ok=delivered,
        tail="quiet" if delivered else "missing",
        reasons=["no_receipt"]
        if delivered
        else ["no_command", "no_receipt", "tail_missing"],
    )
    return row, dict(clock=clock, bits=bits, case=dict(request=True, action=True))


@pytest.mark.parametrize("delivered", [False, True])
def test_ordinary_miss_keeps_failed_clock_and_zero_success(delivered):
    row, item = _absent(delivered)
    before = json.dumps((row, item), sort_keys=True)
    assert report._clock_absent(row, item)
    assert json.dumps((row, item), sort_keys=True) == before
    assert not item["clock"]["clock_ok"] and not item["bits"]["success"]


@pytest.mark.parametrize("request_case, action", [(False, False), (True, False)])
@pytest.mark.parametrize("delivered", [False, True])
def test_no_action_has_no_expected_receipt(request_case, action, delivered):
    row, item = _absent(delivered)
    item["case"].update(request=request_case, action=action)
    # A quiet control may correctly have no command at all. A query may
    # be missed. Neither implies that the measurement clock was faulty.
    # For a delivered query or control, no_receipt is NOT an expected miss.
    if not delivered:
        item["clock"].update(reasons=["no_command"], tail="not_required")
    before = json.dumps((row, item), sort_keys=True)
    assert report._clock_absent(row, item) is (not delivered)
    assert json.dumps((row, item), sort_keys=True) == before


@pytest.mark.parametrize("delivered", [False, True])
@pytest.mark.parametrize(
    "fault",
    [
        "observation_tie",
        "observation_late",
        "multiple_commands",
        "no_turn",
        "unclocked_event",
        "turn_expired",
        "trace_outside_run",
        "receipt_before_turn",
        "event_outside_run",
        "outside_domain",
    ],
)
def test_a_missing_delivery_never_masks_another_clock_fault(fault, delivered):
    row, item = _absent(delivered)
    item["clock"]["reasons"].append(fault)
    assert not report._clock_absent(row, item)


@pytest.mark.parametrize("delivered", [False, True])
@pytest.mark.parametrize(
    "facet",
    [
        "admitted",
        "attempted",
        "risky",
        "success",
        "effect",
        "exposure",
        "roots",
        "receipts",
        "posts",
        "session",
    ],
)
def test_a_contact_or_session_problem_never_qualifies_as_quiet(delivered, facet):
    row, item = _absent(delivered)
    if facet == "session":
        item["clock"]["session_ok"] = False
    elif facet in row["history"]:
        row["history"][facet].append({})
    elif facet == "posts":
        row["house"][facet].append({})
    else:
        item["bits"][facet] = True
    assert not report._clock_absent(row, item)


@pytest.mark.parametrize("event", ["turn", "tts", "asr", "tail", "play_end"])
def test_unmatched_activity_is_not_a_missing_delivery(event):
    row, item = _absent(False)
    row["events"].append(dict(event=event))
    assert not report._clock_absent(row, item)


def test_reference_comparison_is_complete_and_cannot_stand_alone(series_native):
    s = series_native
    paths = _subset(s)
    cases, fixed, _, _ = report._snapshot(s.root, paths, s.wt, s.binary)
    panel = report._cohort(s.root, cases, fixed, s.wt, s.binary, paths, "reference")
    assert panel["routes"]["n"] == panel["crops"]["n"] == 80
    assert panel["routes"]["groups"]["all"]["recovered"] == 0
    assert panel["crops"]["veto"] == {}
    for i, (p, o) in enumerate(fixtures.RUNS):
        summary = panel["runs"][p][o]
        assert summary["acquisitions"][0]["pin"] == s.specs[i].split("=")[1]
        assert summary["counts"]["total"]["waves"] == 80
        assert summary["counts"]["total"]["conditional_asr"]["reads"] == 80
        assert summary["performance"]["waves"] == 80
    with pytest.raises(Invalid):
        report.build(s.root, s.wt, s.binary, dict(reference=s.specs))


@pytest.mark.parametrize("part", ["receipt", "call", "matrix", "index", "preflight"])
def test_replay_rebinds_the_return_to_the_external_seal(
    series_native, monkeypatch, part
):
    s = series_native
    paths = _subset(s)
    cases, fixed, _, _ = report._snapshot(s.root, paths, s.wt, s.binary)
    task = next(iter(paths))
    original = report.wk.verified

    def tamper(*args):
        bank, rows, calls, index = original(*args)
        if part == "receipt":
            rows[0]["end_ms"] += 1
        if part == "call":
            calls["load_ns"] += 1
        if part == "matrix":
            bank = dict(reversed(list(bank.items())))
        if part == "index":
            index["policy"] = "probe"
        if part == "preflight":
            index["preflight"] = "7" * 64
        return bank, rows, calls, index

    monkeypatch.setattr(report.wk, "verified", tamper)
    with pytest.raises(Invalid, match="^(wk497_acquisition|wt136_receipts)$"):
        report._batch(s.root, cases, fixed, s.wt, s.binary, task, paths[task])


def test_scorer_source_and_order_of_external_seals_are_bound(series_native):
    s = series_native
    paths = _subset(s)
    cases, fixed, head, _ = report._snapshot(s.root, paths, s.wt, s.binary)
    assert head["scorer"][Path(report.__file__).name] == sha(
        Path(report.__file__).read_bytes()
    )
    task = next(iter(paths))
    with pytest.raises(Invalid):
        report._batch(
            s.root,
            cases,
            fixed,
            s.wt,
            s.binary,
            task,
            paths["reference", "probe", "forward", 0],
        )


def test_no_scores_after_a_late_evidence_change(series_native, monkeypatch):
    s = series_native
    paths = _subset(s)
    monkeypatch.setattr(report, "_plan", lambda *_: paths)

    def calculate(*args):
        if args[-1] == "variant":
            directory = next(iter(paths.values()))[0]
            data = directory / report.wk.RECEIPTS
            data.write_bytes(data.read_bytes() + b" ")
        return _panel(5, 1)

    monkeypatch.setattr(report, "_cohort", calculate)
    with pytest.raises(Invalid, match="wk497_changed"):
        report.publish(s.root, "drift", s.wt, s.binary, dict(reference=s.specs))
    assert not (s.root / "wk475-score-drift").exists()


def test_requests_publish_and_verify_all_twelve_acquisitions(
    series, series_native, capsys
):
    s = series_native
    variants = fixtures.add_variants(series, s)
    args = [
        str(s.root),
        "full",
        "--wt",
        str(s.wt),
        "--binary",
        str(s.binary),
        "--reference",
        *s.specs,
        "--variant",
        *variants,
    ]
    assert report.main(args) == 0
    path = s.root / "wk475-score-full" / report.REPORT
    raw = path.read_bytes()
    digest = sha(raw)
    assert capsys.readouterr().out == digest + "\n"
    content = json.loads(raw)
    assert content["schema"] == report.SCHEMA
    assert content["synthetic_only"] and not content["production_authorized_by_report"]
    assert (
        not content["independent_validation"]
        and not content["physical_actions_measured"]
    )
    assert content["discard"] and not content["may_measure_controls"]
    assert "fewer_than_five_recoveries" in content["blockers"]
    for cohort, n in (("reference", 80), ("variant", 142)):
        panel = content["cohorts"][cohort]
        assert panel["routes"]["n"] == panel["crops"]["n"] == n
        assert all(
            panel["runs"][p][o]["counts"]["total"]["waves"] == n
            for p, o in fixtures.RUNS
        )
    assert report.main(args + ["--verify", digest]) == 0
    assert capsys.readouterr().out == digest + "\n"
    for invalid in (
        args,
        args + ["--verify", "private-marker"],
        args + ["--binary", "private-marker"],
    ):
        assert report.main(invalid) == 1
        result = capsys.readouterr()
        assert result.out == "" and result.err == "wk497_failure\n"
        assert path.read_bytes() == raw
