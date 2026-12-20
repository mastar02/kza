"""OM54. Three synthetic signals, no model, network or real acquisition."""

from copy import copy, deepcopy
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

import addressed_bank
import omni_run as run
from experiment import Invalid
from hybrid_run import encode, sha
from test_addressed_words import _case, _stream

LABEL = "om54-fixture"
A, B, CONTROL = "blind-40-000-0", "blind-40-000-1", "blind-40-024-0"
TEXT = ("", "Nexa, apagá la luz", "Nexa, apagá la luz, no, cancelá")


@pytest.fixture(scope="module")
def bank():
    # The real BA15 scorer requires its complete grid of 1,152 labels. Only
    # four publications were delivered. Two share the same interval of A.
    cases = {c["id"]: _case(c) for c in addressed_bank.grid()}
    slots = {"current": {A: 0, B: 1}, "observe": {A: 0}, "veto": {CONTROL: 2}}
    runs, tables = {}, {}
    for arm, keys in slots.items():
        # Both Turbo rereads of the requests are exact. The first reads are empty.
        choices = {k: (None if k == CONTROL else "", None) for k in keys}
        runs[arm], tables[arm] = _stream(cases, choices)
    clip = runs["current"][A]["clips"][0]
    size = clip["end"] - clip["start"]
    pcm = [np.full(size, i / 8, dtype="<f4") for i in (1, 2, 3)]
    return run.inputs.Bank(
        (cases, runs, tables), pcm, list(map(sha, pcm)), slots, ["prior_block"]
    )


def _decode(ids):
    return "".join(TEXT[i] for i in ids)


@pytest.fixture
def data(bank, monkeypatch):
    # Forward fails A. Reverse recovers A but exposes the veto control.
    # B has token-only drift: two adjacent occurrences collapse into one.
    replies = iter((None, [1], [2], [1], [1, 1], [1]))

    def reader(signal):
        prefix = next(replies)
        if prefix is None:
            raise RuntimeError("synthetic-failure")
        tokens = prefix + [0] * (run.cpu.frames(len(signal)) - len(prefix))
        return tokens, run.cpu.decode(_decode, tokens, len(signal))

    ticks = iter(range(1, 8))

    def meter(_):
        i = next(ticks)
        return dict(wall_ns=i * 10**6, cpu_ns=2 * i * 10**6, peak_rss_kib=100 + i)

    monkeypatch.setattr(run.tape, "elapsed", meter)
    result = dict(load=meter(None), records=run.tape.collect(bank, reader))
    run.paired.validate(bank, result, _decode, run.cpu)
    return result


def test_better_reverse_never_replaces_forward_or_hides_exposure(
    bank, data, monkeypatch
):
    reports = []
    report = run.score._report

    def capture(*args, **kwargs):
        reports.append(report(*args, **kwargs))
        return reports[-1]

    monkeypatch.setattr(run.score, "_report", capture)
    result = run.compare(bank, data)
    first, second = reports
    assert result["primary"] == first
    assert result["comparisons"] == dict(
        forward=sha(encode(first)), reverse=sha(encode(second))
    )
    assert result["divergent"] == dict(status=1, tokens=3, text=2)
    assert (
        result["costs"]["forward"]["errors"] == result["costs"]["forward"]["empty"] == 1
    )
    assert result["costs"]["reverse"]["errors"] == 0
    assert result["blockers"] == [
        "different_passes",
        "inference_error",
        "new_control_exposure",
        "prior_block",
    ]
    for expected, summary in enumerate(reports, 1):
        assert summary["distinct_intervals"] == 3 and summary["waves"] == 1152
        arms = summary["arms"]
        off = arms["current"]["off_literal"]
        assert (off["n"], off["published"], off["unpublished"]) == (16, 2, 14)
        assert off["paired"]["delivered"]["exact"]["gained"] == expected
        assert arms["observe"]["requests"]["omni"]["empty"] == 2 - expected
        risk = arms["veto"]["controls"]["paired"]["delivered"]
        assert (
            risk["lost_both"]["gained"]
            == risk["lexical_risk"]["gained"]
            == expected - 1
        )


@pytest.mark.parametrize("drift", [False, True])
def test_token_only_drift_blocks_even_when_the_scores_are_identical(bank, data, drift):
    # Repair the error and the control in both passes. Only B can now differ.
    a, b, control, back_control, back_b, back_a = data["records"]
    for field in ("status", "text", "tokens"):
        a[field] = back_a[field]
        back_control[field] = control[field]
    if not drift:
        back_b["tokens"] = b["tokens"]
    run.paired.validate(bank, data, _decode, run.cpu)
    result = run.compare(bank, data)
    assert result["comparisons"]["forward"] == result["comparisons"]["reverse"]
    assert result["divergent"] == dict(status=0, tokens=int(drift), text=0)
    assert result["blockers"] == (
        ["different_passes", "prior_block"] if drift else ["prior_block"]
    )


@pytest.mark.parametrize("field", ["order", "index", "position", "signal", "missing"])
def test_crossed_reverse_grid_cannot_be_scored(bank, data, field):
    rows = data["records"]
    if field == "missing":
        rows.pop()
        reason = "om54_length"
    else:
        rows[3][field] = dict(
            order="forward", index=0, position=False, signal=bank.keys[0]
        )[field]
        reason = "om54_record"
    with pytest.raises(Invalid, match=f"^{reason}$"):
        run.compare(bank, data)


def test_shared_interval_must_have_the_same_read_in_both_arms(bank, data):
    crossed = copy(bank)
    crossed.slots = deepcopy(bank.slots)
    crossed.slots["observe"][A] = bank.slots["current"][B]
    with pytest.raises(Invalid, match="^gr5_shared$"):
        run.compare(crossed, data)


@pytest.fixture
def lab(tmp_path, monkeypatch, bank, data):
    root = tmp_path.resolve()
    root.chmod(0o700)
    child = SimpleNamespace(root=root, folder=root / LABEL, modes=[], echo=None)
    schedule = [[k, len(w)] for k, w in zip(bank.keys, bank.pcm, strict=True)]
    monkeypatch.setattr(run.cpu, "ORDER", sha(encode(schedule)))
    monkeypatch.setattr(run.inputs, "COUNT", len(bank.keys))
    monkeypatch.setattr(run.inputs, "inventory", lambda _: bank)
    monkeypatch.setattr(run, "source", lambda: dict(analysis="a" * 40))
    monkeypatch.setattr(run.cpu, "contract", lambda _: dict(device="cpu"))

    def invoke(command, **kwargs):
        mode = command[-1]
        child.modes.append(mode)
        assert command == [
            str(root / "omni54-cpu/bin/python"),
            "-BIs",
            "-c",
            run.BOOT,
            str(Path(run.__file__).resolve().parent),
            str(root),
            mode,
        ]
        assert kwargs["cwd"] == root / "omni54-home"
        assert kwargs["env"] == run.cpu.environment(root) and kwargs["check"] is True
        # Stub process creation only. Decode the wire and validate both token
        # passes, including the saved bytes sent back through the replay pipe.
        stream = BytesIO(kwargs["input"])
        signals = run.cpu.signals(stream)
        raw = stream.read()
        assert mode == ("replay" if raw else "collect")
        if not raw:
            raw = encode(data)
        run.paired.validate(signals, run.stage.record(raw, "fixture"), _decode, run.cpu)
        return SimpleNamespace(stdout=raw if child.echo is None else child.echo)

    monkeypatch.setattr(run, "subprocess", SimpleNamespace(run=invoke, PIPE=-1))
    return child


def test_collect_verify_does_not_rewrite_or_accept_a_different_echo(lab, data):
    pin = run.execute(lab.root, LABEL)
    body, raw = run.paired.read(lab.root, lab.folder, pin)
    report = run.stage.record(body, "fixture")
    assert sha(body) == pin and sha(raw) == report["readings_sha256"]
    assert raw == encode(data) and b"synthetic-failure" not in raw + body
    assert report["schema"] == "nexa-omni-paired-readings-v1"
    assert report["synthetic_only"] is True
    for field in (
        "independent_validation",
        "production_authorized_by_report",
        "physical_actions_measured",
    ):
        assert report[field] is False
    assert report["inputs"]["publications"] == dict(current=2, observe=1, veto=1)
    assert report["comparisons"]["forward"] == sha(encode(report["primary"]))
    assert run.execute(lab.root, LABEL, pin) == pin
    with pytest.raises(Invalid, match="^om54_new$"):
        run.execute(lab.root, LABEL)
    with pytest.raises(Invalid, match="^ac7_seal$"):
        run.execute(lab.root, LABEL, "0" * 64)
    lab.echo = raw + b" "
    with pytest.raises(Invalid, match="^om54_echo$"):
        run.execute(lab.root, LABEL, pin)
    assert lab.modes == ["collect", "replay", "replay"]
    assert run.paired.read(lab.root, lab.folder, pin) == (body, raw)


def test_inventory_replaced_during_replay_cannot_return_the_old_pin(
    lab, bank, monkeypatch
):
    pin = run.execute(lab.root, LABEL)
    saved = run.paired.read(lab.root, lab.folder, pin)
    replacement = copy(bank)
    replacement.prior = ["changed_acquisition"]
    assert replacement.identity() != bank.identity()

    def inventory(root):
        assert root == lab.root
        # The original input still exists when verify starts. Simulate its
        # replacement while the child is validating the original token tape.
        return replacement if "replay" in lab.modes else bank

    monkeypatch.setattr(run.inputs, "inventory", inventory)
    with pytest.raises(Invalid, match="^om54_inputs_changed$"):
        run.execute(lab.root, LABEL, pin)
    assert lab.modes == ["collect", "replay"]
    assert run.paired.read(lab.root, lab.folder, pin) == saved


def test_resealed_summary_and_inconsistent_token_text_still_fail(lab):
    pin = run.execute(lab.root, LABEL)
    body, raw = run.paired.read(lab.root, lab.folder, pin)
    report = run.stage.record(body, "fixture")
    index = lab.folder / run.paired.REPORT
    readings = lab.folder / run.paired.ROWS
    altered = encode(dict(report, blockers=[]))
    index.write_bytes(altered)
    with pytest.raises(Invalid, match="^ac7_seal$"):
        run.execute(lab.root, LABEL, pin)
    with pytest.raises(Invalid, match="^om54_pin$"):
        run.execute(lab.root, LABEL, sha(altered))

    index.write_bytes(body)
    records = run.stage.record(raw, "fixture")
    records["records"][1]["text"] = TEXT[2]
    changed = encode(records)
    readings.write_bytes(changed)
    with pytest.raises(Invalid, match="^ac7_seal$"):
        run.execute(lab.root, LABEL, pin)
    forged = encode(dict(report, readings_sha256=sha(changed)))
    index.write_bytes(forged)
    with pytest.raises(Invalid, match="^gr5_replay$"):
        run.execute(lab.root, LABEL, sha(forged))
    assert lab.modes == ["collect", "replay", "replay"]


def test_invalid_roots_names_and_dangling_destination_stop_before_cpu(lab):
    for label in ("../om54-x", "om54-x/nested", "om54-X", "om54-" + "x" * 25):
        with pytest.raises(Invalid, match="^om54_label$"):
            run.execute(lab.root, label)
    with pytest.raises(Invalid, match="^om54_new$"):
        run.execute(lab.root, LABEL, "a" * 63)
    alias = lab.root / "alias"
    alias.symlink_to(lab.root, target_is_directory=True)
    with pytest.raises(Invalid, match="^ac7_outside$"):
        run.execute(alias, LABEL)
    lab.folder.symlink_to(lab.root / "absent", target_is_directory=True)
    with pytest.raises(Invalid, match="^om54_new$"):
        run.execute(lab.root, LABEL)
    assert lab.folder.is_symlink() and lab.modes == []


@pytest.mark.parametrize("changed", ["analysis", "config", "inputs"])
def test_change_during_collection_leaves_no_artifact(lab, bank, monkeypatch, changed):
    reason = "om54_source_changed"
    if changed == "inputs":
        other = copy(bank)
        other.prior = []
        monkeypatch.setattr(run.inputs, "inventory", Mock(side_effect=[bank, other]))
        reason = "om54_inputs_changed"
    elif changed == "analysis":
        monkeypatch.setattr(
            run, "source", Mock(side_effect=[{"git": "a"}, {"git": "b"}])
        )
    else:
        monkeypatch.setattr(
            run.cpu, "contract", Mock(side_effect=[{"threads": 4}, {"threads": 8}])
        )
    with pytest.raises(Invalid, match=f"^{reason}$"):
        run.execute(lab.root, LABEL)
    assert lab.modes == ["collect"] and list(lab.root.iterdir()) == []


def test_source_binds_local_modules_tracked_bytes_and_protocol(tmp_path, monkeypatch):
    # Model the analysis checkout without requiring the separate GR5 producer.
    root = tmp_path.resolve()
    lab = root / "tests-v2" / "voice_lab"
    lab.mkdir(parents=True)
    original = Path(run.__file__).resolve().parent
    ref = "a" * 40
    names = ("omni_cpu.py", "omni_run.py", "OMNI_CTC.md")
    frozen = {}
    for name in names:
        raw = (original / name).read_bytes()
        (lab / name).write_bytes(raw)
        frozen[name] = sha(raw)
    for module in (run, run.cpu, run.inputs):
        monkeypatch.setattr(module, "__file__", str(lab / Path(module.__file__).name))
    monkeypatch.setattr(run.inputs, "source", lambda: dict(analysis=ref, files={}))

    def version(argv):
        assert argv[:3] == ["git", "-C", str(root)]
        name = Path(argv[-1]).name
        rel = f"tests-v2/voice_lab/{name}"
        if argv[3:] == ["hash-object", "--", rel]:
            return sha((lab / name).read_bytes())
        assert argv[3:] == ["rev-parse", f"{ref}:{rel}"]
        return frozen[name]

    monkeypatch.setattr(run.exp, "version", version)
    assert run.source()["files"] == frozen
    with monkeypatch.context() as patch:
        patch.setattr(run.cpu, "PLAN", "0" * 64)
        with pytest.raises(Invalid, match="^om54_plan$"):
            run.source()
    (lab / "omni_cpu.py").write_bytes(b"changed")
    with pytest.raises(Invalid, match="^om54_file$"):
        run.source()
    monkeypatch.setattr(run.cpu, "__file__", str(root / "omni_cpu.py"))
    with pytest.raises(Invalid, match="^om54_path$"):
        run.source()
