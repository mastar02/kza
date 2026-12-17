"""GR5. Symbolic buffers and in-memory tokenizer doubles, without models."""

import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

import granite_cli as cli
import granite_cpu as cpu
import granite_inputs as inputs
import granite_run as run
from experiment import Invalid
from hybrid_run import encode, sha

CANARY = "synthetic-gr5-canary"
LABEL = "gr5-fixture"
ARMS = ("current", "observe", "veto")
RISKS = (
    "initial_nexa_without_address",
    "lexical_risk",
    "lost_no",
    "lost_cancela",
    "lost_both",
)


class Tokens:
    """Independent state machine: a blank resets the previous symbol."""

    def __init__(self):
        self.tokenizer = Mock()
        self.tokenizer.decode.side_effect = self.spell

    @staticmethod
    def spell(ids, *, skip_special_tokens, group_tokens):
        assert skip_special_tokens is True and group_tokens is False
        return "".join(chr(64 + token) for token in ids)

    def batch_decode(self, rows, *, skip_special_tokens):
        assert skip_special_tokens is True
        (ids,) = rows
        before, result = 0, ""
        for token in ids:
            if token and token != before:
                result += chr(64 + token)
            before = token
        return [result]


def test_blank_separates_identical_symbols_before_removal():
    proc = Tokens()
    assert cpu.decode(proc, [0, 1, 1, 0, 0, 1, 2, 2, 0], 9 * 1280) == "AAB"
    proc.tokenizer.decode.assert_called_once_with(
        [1, 1, 2], skip_special_tokens=True, group_tokens=False
    )
    assert cpu.decode(proc, [0] * 250, 250 * 1280) == ""
    assert cpu.decode(proc, [16383], 1280) == chr(64 + 16383)


@pytest.mark.parametrize("ids", [(), [], [True], [1.0], [-1], [16384], [0] * 251])
def test_invalid_ids_never_reach_tokenizer(ids):
    proc = Mock()
    with pytest.raises(Invalid, match="^gr5_ids$"):
        cpu.decode(proc, ids, len(ids) * 1280)
    proc.batch_decode.assert_not_called()


@pytest.mark.parametrize(
    "text,manual",
    [("A", "AA"), ("x\0", "x\0"), ("é" * 2049, "é" * 2049), (None, None)],
    ids=["disagree", "nul", "bytes", "type"],
)
def test_decode_requires_independent_agreement_and_bounded_text(text, manual):
    proc = Mock()
    proc.batch_decode.return_value = [text]
    proc.tokenizer.decode.return_value = manual
    with pytest.raises(Invalid, match="^gr5_decode$"):
        cpu.decode(proc, [1, 0, 1], 3840)


def _signal(i):
    return bytearray([i]) * (3 * cpu.STEP)


def _bank():
    buffers = [_signal(i) for i in range(4)]
    return inputs.Bank(
        ("cases", "runs", "tables"),
        buffers,
        list(map(sha, buffers)),
        dict(current=dict(a=0, b=1), observe=dict(a=0, c=2), veto=dict(d=3)),
        ["prior_block"],
    )


def _meter(n):
    return dict(wall_ns=n * 10**6, cpu_ns=n * 2 * 10**6, peak_rss_kib=500 + n)


def _summary(which):
    return dict(
        distinct_intervals=4,
        pass_number=which,
        arms={
            arm: {
                **{
                    group: dict(
                        paired=dict(
                            delivered=dict(
                                exact=dict(lost=0, gained=1 if arm == "current" else 0)
                            )
                        )
                    )
                    for group in ("requests", "off_literal")
                },
                "controls": dict(
                    paired=dict(delivered={flag: dict(gained=0) for flag in RISKS})
                ),
            }
            for arm in ARMS
        },
    )


@pytest.fixture
def lab(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    root.chmod(0o700)
    bank = _bank()
    proc = Tokens()
    reader = Mock(
        processor=proc,
        side_effect=[
            ([1, 1, 0], "A"),
            RuntimeError(CANARY),
            ([0, 0, 0], ""),
            ([2, 2, 2], "B"),
            ([3, 3, 3], "C"),
            ([0, 0, 0], ""),
            ([0, 0, 0], ""),
            ([1, 0, 0], "A"),
        ],
    )
    reports = [_summary(0), _summary(1)]

    def score(cases, runs, tables, text, *, kind):
        assert kind == "ctc"
        assert (cases, runs, tables) == bank.batch
        assert text["current"] == dict(a="A", b="") and text["observe"] == dict(
            a="A", c=""
        )
        assert set(text) == set(ARMS) and set(text["veto"]) == {"d"}
        return reports[("B", "C").index(text["veto"]["d"])]

    monkeypatch.setattr(run.score, "summarize", score)
    monkeypatch.setattr(inputs, "inventory", Mock(return_value=bank))
    monkeypatch.setattr(inputs, "source", Mock(return_value=dict(git="fixture")))
    monkeypatch.setattr(cpu, "contract", Mock(return_value=dict(device="cpu")))
    monkeypatch.setattr(cpu, "Reader", Mock(return_value=reader))
    monkeypatch.setattr(cpu, "processor", Mock(return_value=proc))
    ticks = iter(range(10, 19))
    monkeypatch.setattr(run.tape, "elapsed", lambda _: _meter(next(ticks)))
    return SimpleNamespace(
        bank=bank, reports=reports, reader=reader, root=root, folder=root / LABEL
    )


def test_forward_stays_primary_on_errors_and_token_only_drift(lab, capsys):
    pin = run.execute(lab.root, LABEL)
    assert capsys.readouterr() == ("", "forward 4 4\nreverse 4 4\n")
    body, raw = run.read(lab.root, lab.folder, pin)
    record = run.stage.record(body, "report")
    readings = run.stage.record(raw, "readings")
    assert pin == sha(body) and record["readings_sha256"] == sha(raw)
    assert CANARY.encode() not in raw + body
    assert record["load"] == _meter(10)
    assert record["production_authorized_by_report"] is False
    assert (
        record["independent_validation"] is record["physical_actions_measured"] is False
    )
    assert record["primary"] == lab.reports[0]
    assert record["comparisons"] == {
        k: sha(encode(r))
        for k, r in zip(("forward", "reverse"), lab.reports, strict=True)
    }
    assert record["divergent"] == dict(status=1, tokens=3, text=1)
    assert record["blockers"] == ["different_passes", "inference_error", "prior_block"]
    assert record["costs"]["forward"] == dict(
        latency_ms=dict(n=4, p50=12, p95=14, p99=14),
        cpu_ms=dict(n=4, p50=24, p95=28, p99=28),
        peak_rss_kib=514,
        errors=1,
        empty=2,
    )
    assert record["costs"]["reverse"] == dict(
        latency_ms=dict(n=4, p50=16, p95=18, p99=18),
        cpu_ms=dict(n=4, p50=32, p95=36, p99=36),
        peak_rss_kib=518,
        errors=0,
        empty=2,
    )
    rows = readings["records"]
    assert [r["index"] for r in rows] == [0, 1, 2, 3, 3, 2, 1, 0]
    assert [r["position"] for r in rows] == [0, 1, 2, 3] * 2
    assert [(r["status"], r["text"], r["tokens"]) for r in rows[1:3]] == [
        ("error", "", []),
        ("ok", "", [0] * 3),
    ]
    assert run.execute(lab.root, LABEL, pin) == pin
    cpu.processor.assert_called_once()
    cpu.Reader.assert_called_once()
    assert [id(c.args[0]) for c in lab.reader.call_args_list] == list(
        map(id, lab.bank.pcm + lab.bank.pcm[::-1])
    )
    assert capsys.readouterr() == ("", "")
    assert run.read(lab.root, lab.folder, pin) == (body, raw)


@pytest.mark.parametrize(
    "index,edit,reason",
    [
        (-1, {"signal": "0" * 64}, "gr5_schedule"),
        (-1, {"index": False}, "gr5_schedule"),
        (-1, {"index": 1}, "gr5_schedule"),
        (4, {"position": False}, "gr5_schedule"),
        (-1, {"order": "forward"}, "gr5_schedule"),
        (-1, {"samples": 3840.0}, "gr5_schedule"),
        (-1, {"samples": 2560}, "gr5_schedule"),
        (-1, {"payload": CANARY}, "gr5_schedule"),
        (-1, {"peak_rss_kib": 516}, "q17_timing"),
        (-1, {"wall_ns": 0}, "q17_timing"),
        (-1, {"cpu_ns": True}, "q17_timing"),
        (-1, {"tokens": [1, 1]}, "gr5_ids"),
        (-1, {"status": "skip"}, "gr5_replay"),
        (-1, {"text": CANARY}, "gr5_replay"),
        (1, {"tokens": [0, 0, 0]}, "gr5_replay"),
        (1, {"text": CANARY}, "gr5_replay"),
        (1, {"status": "ok"}, "gr5_ids"),
    ],
)
def test_resealed_data_still_has_to_replay(lab, index, edit, reason):
    pin = run.execute(lab.root, LABEL)
    body, raw = run.read(lab.root, lab.folder, pin)
    report = run.stage.record(body, "report")
    rows = run.stage.record(raw, "rows")
    rows["records"][index].update(edit)
    changed = encode(rows)
    body = encode(report | dict(readings_sha256=sha(changed)))
    (lab.folder / run.ROWS).write_bytes(changed)
    (lab.folder / run.REPORT).write_bytes(body)
    assert run.read(lab.root, lab.folder, sha(body)) == (body, changed)
    with pytest.raises(Invalid, match=f"^{reason}$"):
        run.execute(lab.root, LABEL, sha(body))
    cpu.processor.assert_called_once()
    assert lab.reader.call_count == 8


def test_resealed_summary_cannot_erase_blockers(lab):
    pin = run.execute(lab.root, LABEL)
    body, raw = run.read(lab.root, lab.folder, pin)
    report = run.stage.record(body, "report")
    assert report["blockers"]
    forged = encode(report | dict(blockers=[]))
    (lab.folder / run.REPORT).write_bytes(forged)
    assert run.read(lab.root, lab.folder, sha(forged)) == (forged, raw)
    with pytest.raises(Invalid, match="^gr5_pin$"):
        run.execute(lab.root, LABEL, sha(forged))
    assert lab.reader.call_count == 8


def _passes(lab):
    data = dict(load=_meter(9), records=run.tape.collect(lab.bank, lab.reader))
    return run.validate(lab.bank, data, lab.reader.processor)


@pytest.mark.parametrize("risk", RISKS)
def test_each_control_regression_on_reverse_or_secondary_arm_blocks(lab, risk):
    passes = _passes(lab)
    clean = run.compare(lab.bank, passes)
    assert "new_control_exposure" not in clean["blockers"]
    lab.reports[1]["arms"]["veto"]["controls"]["paired"]["delivered"][risk][
        "gained"
    ] = 1
    after = run.compare(lab.bank, passes)
    assert after["blockers"] == sorted(clean["blockers"] + ["new_control_exposure"])
    assert after["primary"] == clean["primary"]


@pytest.mark.parametrize("group", ["off_literal", "requests"])
def test_only_current_requires_strict_gain_and_loss_anywhere_is_an_objection(
    lab, group
):
    passes = _passes(lab)
    reasons = run.compare(lab.bank, passes)["blockers"]
    assert reasons == ["different_passes", "inference_error", "prior_block"]
    other = lab.reports[1]["arms"]["observe"][group]["paired"]["delivered"]["exact"]
    other.update(gained=2, lost=1)
    assert run.compare(lab.bank, passes)["blockers"] == sorted(
        reasons + ["lost_request"]
    )
    other.update(lost=0)
    current = lab.reports[0]["arms"]["current"][group]["paired"]["delivered"]["exact"]
    current.update(gained=0)
    assert run.compare(lab.bank, passes)["blockers"] == sorted(
        reasons + ["no_gain_" + group]
    )
    current.update(gained=1, lost=1)
    assert run.compare(lab.bank, passes)["blockers"] == sorted(
        reasons + ["lost_request", "no_gain_" + group]
    )


def test_token_disagreement_alone_blocks_even_if_text_is_unchanged(lab):
    passes = _passes(lab)
    forward, reverse = passes["forward"], passes["reverse"]
    for i in forward:
        source = reverse[i] if i == 1 else forward[i]
        for k in ("status", "tokens", "text"):
            forward[i][k] = reverse[i][k] = source[k]
    assert run.compare(lab.bank, passes)["blockers"] == ["prior_block"]
    reverse[0]["tokens"] = [1, 0, 0]
    result = run.compare(lab.bank, passes)
    assert result["divergent"] == dict(tokens=1, status=0, text=0)
    assert result["blockers"] == ["different_passes", "prior_block"]
    reverse[0]["tokens"] = forward[0]["tokens"]
    for rows in (forward, reverse):
        rows[1].update(status="error", tokens=[], text="")
    result = run.compare(lab.bank, passes)
    assert result["divergent"] == dict(tokens=0, status=0, text=0)
    assert result["blockers"] == ["inference_error", "prior_block"]
    lab.reports[0]["distinct_intervals"] = 3
    with pytest.raises(Invalid, match="^gr5_index$"):
        run.compare(lab.bank, passes)


@pytest.mark.parametrize("when", ["before", "during"])
def test_signal_change_aborts_before_publication(lab, when):
    if when == "before":
        lab.bank.pcm[0][0] ^= 1
    else:

        def change(signal):
            signal[0] ^= 1
            raise RuntimeError(CANARY)

        lab.reader.side_effect = change
    reason = "q17_signal" if when == "before" else "q17_changed"
    with pytest.raises(Invalid, match=f"^{reason}$"):
        run.execute(lab.root, LABEL)
    assert lab.reader.call_count == int(when == "during")
    assert not lab.folder.exists()


@pytest.mark.parametrize(
    "change,reason",
    [
        ("none", None),
        ("move", "gr5_inventory"),
        ("short", "gr5_bounds"),
        ("bytes", "gr5_inventory"),
        ("same", "gr5_inventory"),
    ],
)
def test_shared_signal_uses_wave_both_limits_and_digest(
    tmp_path, monkeypatch, change, reason
):
    root = tmp_path.resolve()
    root.chmod(0o700)
    cases = {k: dict(sha256=sha(k.encode())) for k in ("a", "b", "empty")}
    step = cpu.STEP
    parts = [bytearray([i]) * step for i in (1, 2, 3)]
    blocks = {"a": parts[0] + parts[1] + parts[2], "b": parts[2]}
    runs = {arm: {k: dict(clips=[]) for k in cases} for arm in ARMS}
    for arm in ARMS:
        a = step if arm == "veto" else 0
        runs[arm]["a"]["clips"] = [dict(start=a, end=a + step)]
    runs["observe"]["b"]["clips"] = [dict(start=0, end=step)]
    body = b"synthetic-index"
    monkeypatch.setattr(
        inputs.acquisition, "_score", lambda _: ((cases, runs, {}), body, ["prior"])
    )
    bound = Mock()
    monkeypatch.setattr(inputs.acquisition, "_bound", bound)
    monkeypatch.setattr(inputs, "SUMMARY", sha(body))
    monkeypatch.setattr(inputs, "COUNT", 3)
    manifest = [
        ["a", 0, step, sha(parts[0])],
        ["a", step, step * 2, sha(parts[1])],
        ["b", 0, step, sha(parts[2])],
    ]

    def obtain(path, pin):
        assert path.parent == root / inputs.inputs.BANK
        assert pin == cases[path.stem]["sha256"]
        return path.stem

    fetch = Mock(side_effect=obtain)
    monkeypatch.setattr(inputs.stage, "locked", fetch)
    monkeypatch.setattr(inputs.ep, "pcm", lambda k, c: blocks[k])
    clip = runs["veto"]["a"]["clips"][0]
    if change == "move":
        # The bytes at both positions are identical. Only the bounds change.
        blocks["a"] = parts[0] + parts[1] + parts[1]
        clip.update(start=step * 2, end=step * 3)
    elif change == "short":
        clip["end"] -= 1
    elif change == "bytes":
        blocks["a"][step] ^= 1
    elif change == "same":
        # Recompute the manifest. Only the duplicated signal hash can fail.
        blocks["b"] = parts[0]
        manifest[2][-1] = sha(parts[0])
    monkeypatch.setattr(inputs, "INTERVALS", sha(encode(manifest)))
    if reason:
        with pytest.raises(Invalid, match=f"^{reason}$"):
            inputs.inventory(root)
    else:
        bank = inputs.inventory(root)
        assert bank.keys == list(map(sha, parts))
        assert bank.slots == dict(
            current=dict(a=0), observe=dict(a=0, b=2), veto=dict(a=1)
        )
        assert bank.identity()["frames"] == 3
        assert fetch.call_count == 2
    bound.assert_called_once_with(root, body, sha(body))


@pytest.mark.parametrize("outcome", ["valid", "short", "wrong_pin", "error"])
def test_cli_only_emits_a_full_pin_and_never_exposes_errors(
    monkeypatch, outcome, capsys
):
    root = Path("/synthetic-root")
    pin = "c" * 64
    call = Mock(return_value=pin if outcome != "wrong_pin" else pin.upper())
    if outcome == "error":
        call.side_effect = RuntimeError(CANARY)
    io = SimpleNamespace(
        umask=Mock(),
        write=Mock(return_value=64 if outcome == "short" else 65),
        close=Mock(),
    )
    limit = SimpleNamespace(RLIMIT_CORE=1, setrlimit=Mock())
    monkeypatch.setattr(cli, "os", io)
    monkeypatch.setattr(cli, "resource", limit)
    monkeypatch.setattr(run, "execute", call)
    monkeypatch.setattr(sys, "argv", ["granite", str(root), LABEL, "--verify", pin])
    assert cli.main(42) == int(outcome != "valid")
    call.assert_called_once_with(root, LABEL, pin, seq=False)
    if outcome in ("valid", "short"):
        io.write.assert_called_once_with(42, (pin + "\n").encode())
    else:
        io.write.assert_not_called()
    io.close.assert_called_once_with(42)
    assert capsys.readouterr() == ("", "")
