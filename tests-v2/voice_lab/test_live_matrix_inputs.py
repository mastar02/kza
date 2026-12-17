"""BA14-M. Synthetic input binding, with the actual BA1 and BA14 validators."""

from copy import deepcopy
from types import SimpleNamespace

import pytest

from experiment import Invalid
import live_matrix as trial
import test_live_choices as choices

# These fixtures write only toy BA1 rows. No historical bank or WAV is read.
banks = choices.banks
acquisition = choices.fixture


def test_matrix_plan_is_checked_before_reading_the_checkout(tmp_path, monkeypatch):
    origin = dict(git="a" * 40, lab_python_sha256="b" * 64, dirty=False)
    calls = []

    def source():
        calls.append(True)
        return origin

    monkeypatch.setattr(trial.stage.tape, "source", source)
    digest = trial.exp.digest(trial.exp.LAB / "LIVE_MATRIX.md")
    assert trial._source() == origin | dict(matrix_plan=digest)
    assert "matrix_plan" not in origin
    monkeypatch.setattr(trial.exp, "LAB", tmp_path)
    (tmp_path / "LIVE_MATRIX.md").write_bytes(b"amended")
    with pytest.raises(Invalid, match="^matrix_plan$"):
        trial._source()
    assert calls == [True]


@pytest.fixture
def evidence(acquisition, monkeypatch):
    root, streams, pins = acquisition
    root.chmod(0o700)
    bound = dict(
        source=dict(git="f" * 40, dirty=False, runners={"adapter": "2" * 64}),
        native={"passes": 1},
        cache_parity={"guard": 1},
        replay={"probe": 1},
    )
    stats = {"holdout": {"repeated": True}}
    counts = {
        split: {
            a: sum(len(e["clips"]) for e in events.values())
            for a, events in arms.items()
        }
        for split, arms in streams.items()
    }
    audit = dict(
        **deepcopy(bound),
        synthetic_only=True,
        independent_validation=False,
        production_authorized_by_report=False,
        replay_seal=trial.report.SEAL,
        capture=deepcopy(stats),
        mapped_inputs=deepcopy(pins),
        mapped_asr=counts,
        blockers={"union": ["synthetic_control"]},
    )
    audit["source"]["git"] = trial.READER

    def seal():
        raw = trial.encode(audit)
        trial.publish(root / trial.AUDIT, raw)
        monkeypatch.setattr(trial, "PIN", trial.sha(raw))

    def captured(location, basis):
        assert location == root and basis is bound
        # A switch to the aligned streams here must fail the positive case.
        return stats, streams, None

    monkeypatch.setattr(trial.report, "sources", lambda location: bound)
    monkeypatch.setattr(trial.report, "streams", captured)
    monkeypatch.setattr(trial.stage.tape, "source", lambda: bound["source"])
    monkeypatch.setattr(trial, "_brain", lambda *_: None)
    monkeypatch.setattr(trial, "_stage", lambda *_: pytest.fail("unexpected dispatch"))
    return SimpleNamespace(root=root, streams=streams, audit=audit, seal=seal)


def test_columns_authenticate_all_arms_and_bind_only_the_verified_clock(
    evidence, banks
):
    evidence.seal()
    before = deepcopy(evidence.streams)
    batches, blockers = trial.columns(evidence.root)
    assert blockers == ["synthetic_control"]
    assert list(batches) == ["tune", "guard", "holdout"]
    for split, (cases, streams, actual) in batches.items():
        bank = banks[split]
        assert cases == bank["manifest"]
        assert set(actual) == set(streams) == {"current", "observe", "veto"}
        for arm, events in streams.items():
            assert list(events) == list(cases)
            assert any(not e["clips"] for e in events.values())
            history = bank["current" if arm == "current" else "subordinate"]["reads"]
            rows = []
            for key, event in events.items():
                if not event["clips"]:
                    continue
                old = history[key, 0]
                duration = event["clips"][0]["shadow_ms"]
                assert duration == old["shadow_ms"] + 99
                rows.append(old | dict(shadow_ms=duration))
            assert trial._content(actual[arm]) == trial._content(rows)
    assert evidence.streams == before


@pytest.mark.parametrize(
    "path,replacement,reason",
    [
        (("source", "git"), "f" * 40, "matrix_inputs"),
        (("source", "runners", "adapter"), "3" * 64, "matrix_inputs"),
        (("source", "dirty"), 0, "matrix_inputs"),
        (("synthetic_only",), 1, "matrix_inputs"),
        (("independent_validation",), 0, "matrix_inputs"),
        (("production_authorized_by_report",), 0, "matrix_inputs"),
        (("replay_seal",), "e" * 64, "matrix_inputs"),
        (("native", "passes"), True, "matrix_inputs"),
        (("cache_parity", "guard"), 1.0, "matrix_inputs"),
        (("replay", "probe"), True, "matrix_inputs"),
        (("capture", "holdout", "repeated"), 1, "matrix_capture"),
        (("mapped_inputs", "rc26asr2-holdout/reads.jsonl"), "4" * 64, "matrix_reads"),
        (("mapped_asr", "holdout", "veto"), True, "matrix_count"),
        (("mapped_asr", "guard", "observe"), 0, "matrix_count"),
    ],
)
def test_one_resealed_disagreement_in_any_bank_stops_all_dispatch(
    evidence, path, replacement, reason
):
    target = evidence.audit
    for key in path[:-1]:
        target = target[key]
    assert not trial.same(target[path[-1]], replacement)
    target[path[-1]] = replacement
    evidence.seal()  # Do not let the outer hash hide a missing inner check.
    with pytest.raises(Invalid, match=f"^{reason}$"):
        trial.run(evidence.root, "50", "tune", brain=evidence.root)
    assert not (evidence.root / "ba14-house-50-tune").exists()


@pytest.mark.parametrize(
    "fault,reason",
    [
        ("unsealed", "ac7_seal"),
        ("mode", "ac7_private"),
        ("syntax", "matrix_audit"),
        ("text", "identity"),
        ("shift", "live_choices_clip"),
    ],
)
def test_only_authenticated_artifacts_can_be_rebound(
    evidence, monkeypatch, fault, reason
):
    evidence.seal()
    audit = evidence.root / trial.AUDIT
    if fault == "unsealed":
        audit.write_bytes(audit.read_bytes() + b" ")
    elif fault == "mode":
        audit.chmod(0o644)
    elif fault == "syntax":
        raw = b'{"duplicate":true,"duplicate":true}\n'
        audit.write_bytes(raw)
        monkeypatch.setattr(trial, "PIN", trial.sha(raw))
    elif fault == "text":
        # A well-typed but different text is rejected by the historical pin.
        path = evidence.root / "rc26asr2-holdout/reads.jsonl"
        lines = path.read_bytes().splitlines(keepends=True)
        row = trial.stage.record(lines[-1], "test")
        row["reads"][1]["text"] += " changed"
        lines[-1] = trial.encode(row)
        path.write_bytes(b"".join(lines))
    else:
        clip = next(iter(evidence.streams["guard"]["veto"].values()))["clips"][0]
        clip["start"] += 1280
        clip["end"] += 1280
    with pytest.raises(Invalid, match=f"^{reason}$"):
        trial.run(evidence.root, "49", "tune", brain=evidence.root)


@pytest.mark.parametrize("side", ["historical", "live"])
@pytest.mark.parametrize("bad", [-1, 2**32, False])
def test_both_clocks_must_be_valid_before_the_column_is_copied(
    acquisition, banks, monkeypatch, side, bad
):
    root, streams, _ = acquisition
    key = next(iter(streams["tune"]["current"]))
    if side == "live":
        streams["tune"]["current"][key]["clips"][0]["shadow_ms"] = bad
    else:
        arm = banks["tune"]["current"]
        arm["capture"][key]["clips"][0]["shadow_ms"] = bad
        arm["reads"][key, 0]["shadow_ms"] = bad
        choices._seal(root, banks, monkeypatch)
    with pytest.raises(Invalid, match="^bad_clip$"):
        trial.live_choices.load(root, streams)


@pytest.fixture
def column():
    # Move an unpublished wave into the middle. It must not consume a read.
    arm = choices.ba1.bundle("tune")["subordinate"]
    records = list(arm["capture"].items())
    records.insert(1, records.pop())
    assert not records[1][1]["clips"]
    events = dict(records)
    rows = list(arm["reads"].values())
    for i, row in enumerate(rows):
        events[row["id"]]["clips"][0]["shadow_ms"] = i
        row["reads"][1].update(text="", latency_ms=100 + i)
    return rows, events


def test_multiple_clocks_change_without_mutating_either_input(column):
    rows, events = column
    frozen = deepcopy(column)
    out = trial._column(rows, events)
    assert trial._content(out) == trial._content(
        [row | dict(shadow_ms=i) for i, row in enumerate(rows)]
    )
    assert all(result is not old for old, result in zip(rows, out, strict=True))
    assert column == frozen


@pytest.mark.parametrize(
    "path,bad,reason",
    [
        (("clip",), 0.0, "matrix_slot"),
        (("shadow_ms",), 0.0, "matrix_slot"),
        (("samples",), 1280, "wrong_turbo_clip"),
        (("command_tail",), "continued", "wrong_turbo_clip"),
        (("solo",), 1, "wrong_turbo_clip"),
        (("sha256",), "a" * 64, "wrong_turbo_clip"),
        (("reread_ms",), False, "wrong_turbo_clip"),
        (("reread_padding_ms",), 320.0, "wrong_turbo_clip"),
        (("reads",), [], "wrong_turbo_clip"),
        (("reads", 0, "model_id"), "other", "bad_turbo_read"),
        (("reads", 1, "text"), 0, "bad_turbo_read"),
        (("reads", 1, "no_speech_prob"), 1.5, "bad_turbo_read"),
        (("reads", 1, "compression_ratio"), float("inf"), "bad_turbo_read"),
        (("reads", 1, "latency_ms"), -1, "bad_turbo_read"),
    ],
)
def test_retiming_preserves_the_complete_ba1_read_contract(column, path, bad, reason):
    rows, events = column
    target = rows[-1]
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = bad
    with pytest.raises(Invalid, match=f"^{reason}$"):
        trial._column(rows, events)


@pytest.mark.parametrize("fault", ["order", "repeat", "negative", "boolean"])
def test_the_last_publication_cannot_reuse_another_slot_or_invalid_time(column, fault):
    rows, events = column
    if fault == "order":
        rows[-2:] = reversed(rows[-2:])
    elif fault == "repeat":
        rows[-1] = rows[0]
    else:
        events[rows[-1]["id"]]["clips"][0]["shadow_ms"] = (
            -1 if fault == "negative" else False
        )
    with pytest.raises(Invalid, match="^matrix_slot$"):
        trial._column(rows, events)


@pytest.mark.parametrize("location", ["alias", "nested"])
def test_the_checkout_must_be_the_canonical_toplevel(tmp_path, monkeypatch, location):
    top = tmp_path.resolve()
    child = top / "brain"
    if location == "alias":
        child.symlink_to(top, target_is_directory=True)
    else:
        child.mkdir()
    calls = []

    def git(command, **kwargs):
        calls.append(command)
        assert kwargs["cwd"] == child
        return SimpleNamespace(stdout=str(top).encode() + b"\n")

    monkeypatch.setattr(trial.subprocess, "run", git)
    with pytest.raises(Invalid, match="^matrix_brain$"):
        trial._brain(child, trial.BRAIN["50"])
    assert calls == (
        [] if location == "alias" else [("git", "rev-parse", "--show-toplevel")]
    )


def test_missing_evidence_is_closed_at_the_cli_without_disclosing_details(
    evidence, monkeypatch, capsys
):
    del evidence.audit["mapped_asr"]["holdout"]
    evidence.seal()
    monkeypatch.setattr(trial.resource, "setrlimit", lambda *_: None)
    root = str(evidence.root)
    assert trial.main([root, "49", "guard", "--brain", root]) == 1
    assert capsys.readouterr() == ("", "ba14_matrix_failed\n")
    assert not (evidence.root / "ba14-house-49-guard").exists()
