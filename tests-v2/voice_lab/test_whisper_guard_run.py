"""WLA7 frozen manifests, blinded router retries and fail-closed storage."""

from copy import deepcopy
import logging

import pytest

from experiment import Invalid
from hybrid_run import encode, sha
import test_whisper_guard_votes as synthetic
from test_transfer_router import _row
import whisper_guard_run as run

data = synthetic.data


@pytest.fixture
def plan(data, monkeypatch):
    obs, _ = data
    view = run.table.Window(
        True, dict.fromkeys(run.table.SCHEDULE, (True, True)), (obs, deepcopy(obs))
    )
    bound = {"ba1": [view]}
    monkeypatch.setattr(run.router, "_BATCH", 4)
    return bound


def test_native_batches_require_identical_ordered_replies(plan, monkeypatch):
    scheduled = []

    def route(binary, stamp, texts, order):
        assert (binary, stamp) == ("test", 11)
        with pytest.raises(TypeError):
            texts["spurious"] = "x"
        scheduled.append(order)
        return [(k, _row(k)) for k in order]

    monkeypatch.setattr(run.router, "_run", route)
    typed = run._inspect("test", 11, plan)
    expected = tuple(sorted(run.table.texts(plan)))
    assert len(expected) == 6
    assert scheduled == [
        expected[:4],
        expected[4:],
        expected[::-1][:4],
        expected[::-1][4:],
    ]
    assert typed == {k: _row(k) for k in expected}


@pytest.mark.parametrize(
    "corrupt", ["disagree", "mismatch", "order", "missing", "changed"]
)
def test_a_second_pass_cannot_override_a_bad_receipt(plan, monkeypatch, corrupt):
    calls = []

    def route(binary, stamp, texts, order):
        calls.append(order)
        rows = [(k, _row(k)) for k in order]
        if len(calls) == 3:
            if corrupt == "disagree":
                rows[0][1]["intent"] = "light_on"
            elif corrupt == "mismatch":
                rows[0][1]["key"] = "0" * 64
            elif corrupt == "order":
                rows.reverse()
            elif corrupt == "missing":
                rows.pop()
            else:
                plan["ba1"].clear()
        return rows

    monkeypatch.setattr(run.router, "_run", route)
    with pytest.raises((Invalid, ValueError)):
        run._inspect("test", 11, plan)
    assert len(calls) >= 3


@pytest.fixture
def snapshot(plan, monkeypatch):
    metadata = dict(git="0" * 40)
    parts = {"ba1": [dict(request=True)]}, {"ba1": dict(request={0})}, plan
    packet = {"aggregate": 4}
    monkeypatch.setattr(run, "_source", lambda *_: (metadata, 3))
    monkeypatch.setattr(run, "_load", lambda _: parts)
    monkeypatch.setattr(run, "_inspect", lambda *_: {"code": dict(confirmed=False)})
    monkeypatch.setattr(run.table, "report", lambda *_: packet)
    return metadata, parts, packet


@pytest.mark.parametrize(
    "where", ["sources", "material", "routes", "syntax", "membership"]
)
def test_all_inputs_and_receipts_are_rechecked_before_write(
    snapshot, monkeypatch, where
):
    metadata, parts, packet = snapshot
    result = run._files("r", "b", run.ROUTER)
    assert result[run.REPORT] == encode(packet)
    assert len(result) == 2
    assert b"Nexa" not in encode(list(map(bytes.decode, result.values())))
    if where == "sources":
        calls = iter([(metadata, 3), (metadata, 4)])
        monkeypatch.setattr(run, "_source", lambda *_: next(calls))
    elif where in ("material", "syntax", "membership"):
        changed = deepcopy(parts)
        if where == "material":
            changed[0]["ba1"][0]["request"] = False
        elif where == "syntax":
            changed[2]["ba1"][0].observations[1]["q17"] = ("", False)
        else:
            changed[1]["ba1"]["request"].clear()
        calls = iter((parts, changed))
        monkeypatch.setattr(run, "_load", lambda _: next(calls))
    else:

        def mutate(*args):
            args[-1].clear()
            return packet

        monkeypatch.setattr(run.table, "report", mutate)
    with pytest.raises(Invalid, match="wla7_drift"):
        run._files("r", "b", run.ROUTER)


def test_seal_cannot_be_guessed_after_editing_report(snapshot, tmp_path, monkeypatch):
    tmp_path.chmod(0o700)
    args = tmp_path, "binary", run.ROUTER
    pin = run.run(*args)
    folder = tmp_path / run.FOLDER
    assert set(p.name for p in folder.iterdir()) == {run.INDEX, run.REPORT}
    assert sha((folder / run.INDEX).read_bytes()) == pin
    assert run.run(*args, verify=pin) == pin
    with pytest.raises(Invalid, match="wla7_new"):
        run.run(*args)
    snapshot[-1]["aggregate"] = 3
    with pytest.raises(Invalid, match="wla7_replay"):
        run.run(*args, verify=pin)
    monkeypatch.setattr(run, "_files", lambda *_: pytest.fail("seal must precede work"))
    with pytest.raises(Invalid):
        run.run(*args, verify="1" * 64)
    (folder / run.REPORT).write_bytes(b"{}\n")
    with pytest.raises(Invalid):
        run.run(*args, verify=pin)


@pytest.mark.parametrize(
    "args", [["x", "y", "0" * 64], ["x", "y", run.ROUTER, "--verify", "garbage"]]
)
def test_bad_pins_rejected_before_storage(args, monkeypatch, capsys):
    monkeypatch.setattr(
        run.stage, "private", lambda *_a, **_k: pytest.fail("unexpected access")
    )
    assert run.main(args) == 1
    assert capsys.readouterr() == ("", "wla7_invalid\n")


@pytest.mark.parametrize(
    "error,rc", [(RuntimeError("sensitive"), 1), (KeyboardInterrupt(), 130)]
)
def test_no_raw_errors_and_logging_restored(error, rc, monkeypatch, capsys):
    old = logging.root.manager.disable

    def fail(*args, **kw):
        assert logging.root.manager.disable == logging.CRITICAL
        raise error

    monkeypatch.setattr(run, "run", fail)
    assert run.main(["x", "y", run.ROUTER]) == rc
    assert logging.root.manager.disable == old
    assert capsys.readouterr() == ("", "wla7_failed\n" if rc == 1 else "")
