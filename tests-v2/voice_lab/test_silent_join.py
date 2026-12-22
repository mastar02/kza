"""CP290-R. Synthetic fixtures, no model files, services or physical actions."""

from copy import deepcopy
import json
from pathlib import Path

import pytest

from experiment import Invalid
from hybrid_run import encode, sha
import silent_join as study
import test_decoder_budget as baseline
import test_silent_outcomes as matrix

trial = baseline.trial
data = matrix.data
lp = study.lp
cp = study.short


@pytest.fixture
def lab(trial, data, monkeypatch):
    root, loads, *_ = trial
    binary = Path("router")
    groups, eligible, columns, receipts = data
    complete = {}
    for items in groups.values():
        for _, (_, wave, _), _, parts in items:
            for part in parts.values():
                complete[part["key"]] = wave[part["start"] : part["end"]]
    grid = lp.bank.fingerprint(groups, complete)
    monkeypatch.setattr(lp.bank, "inventory", lambda r: (groups, complete, grid))
    monkeypatch.setattr(lp, "GRID", sha(encode(grid)))
    monkeypatch.setattr(study, "RUNNER", "a" * 40)
    monkeypatch.setattr(cp, "CONTROL", "a" * 40)
    matrix._replace(data, 500, 0, "", order="reverse", arm="base")

    def read(pcm, order, width):
        assert list(pcm) == list(eligible)
        folder = loads[-1][0]
        arm = folder.name if folder.name in ("wla1", "wla2") else "base"
        col = columns[width][order][arm]
        return [matrix._read(k, pcm, t) for k, (t, _) in col.items()]

    calls = []

    def inspect(r, b, target, batch, tapes):
        assert (r, b, target) == (root, binary, study.fixture.BINARY)
        assert list(batch) == list(eligible)
        calls.append(1)
        return {
            matrix.key(row["text"]): deepcopy(receipts[matrix.key(row["text"])])
            for tape in tapes.values()
            for rows in tape.values()
            for row in rows
        }

    monkeypatch.setattr(study.fixture.prior.link, "inspect", inspect)
    monkeypatch.setattr(cp.worker, "acquire", cp.worker._measure)
    monkeypatch.setattr(cp.worker.encoder, "read", lambda m, p, o, w: read(p, o, w))
    monkeypatch.setattr(cp.cpu.cpu, "read", lambda m, p, o, c: read(p, o, 3000))

    args = [root, binary]
    for arm in lp.reader.ARMS:
        pins = [cp.ref.run(root, binary, arm, 4, o) for o in lp.reader.ORDERS]
        args.append(cp.run(root, binary, arm, *pins))
    assert len(loads) == 24

    def no_load(*a, **kw):
        pytest.fail("CP290 cannot invoke a recognizer")

    monkeypatch.setattr(cp.cpu.cpu, "open_model", no_load)
    return args, calls


def test_exact_acquisition_and_replay(lab):
    args, calls = lab
    pin = study.run(*args)
    assert len(calls) == 4
    assert study.run(*args, verify=pin) == pin and len(calls) == 8
    path = args[0] / "cp290/summary.json"
    raw = path.read_bytes()
    x = json.loads(raw)
    assert sha(raw) == pin and x["cp289"] == dict(
        zip(lp.reader.ARMS, args[2:], strict=True)
    )
    assert x["synthetic_only"] is True and x["production_authorized_by_report"] is False
    assert x["report"]["distinct_pcm"] == 22
    assert x["report"]["veto"]["500"]["base"] is True
    assert x["report"]["veto"]["500"]["wla2"] is False
    assert x["cp289_cost"]["base"]["widths"]["500"]["transparent_veto"]
    assert not x["cp289_cost"]["base"]["widths"]["800"]["transparent_veto"]
    assert matrix._metrics(x["report"])
    assert all(k not in raw for k in (b'"text":', b'"rows":', b'"payload":'))
    with pytest.raises(Invalid, match="cp290_exists"):
        study.run(*args)
    x["report"]["veto_any"] = False
    path.write_bytes(encode(x))
    with pytest.raises(Invalid, match="cp290_replay"):
        study.run(*args, verify=sha(encode(x)))


@pytest.mark.parametrize(
    "bad",
    [
        "arm",
        "duplicate",
        "column",
        "extra",
        "order",
        "flags",
        "control",
        "report",
        "driver",
        "registry",
        "protocol",
        "scores",
        "snapshot",
        "during",
        "receipts",
    ],
)
def test_reject_wrong_source_order_or_report(lab, monkeypatch, bad):
    args, calls = lab
    root = args[0]
    f = root / "cp289-base/summary.json"
    if bad == "arm":
        args[2], args[3] = args[3], args[2]
    elif bad == "duplicate":
        args[4] = args[3]
    elif bad == "registry":
        monkeypatch.setattr(study, "PUBLISHED", {})
    elif bad == "protocol":
        monkeypatch.setattr(study, "PLAN", "0" * 64)
    elif bad in ("during", "snapshot", "receipts"):
        orig = study.fixture.prior.link.inspect

        def change(*a):
            result = orig(*a)
            if bad == "during":
                a[-1]["forward"]["base"][0]["worker_ms"] += 1
            elif bad == "snapshot":
                if len(calls) == 4:
                    f.write_bytes(f.read_bytes() + b" ")
            else:
                result.pop(next(iter(result)))
            return result

        monkeypatch.setattr(study.fixture.prior.link, "inspect", change)
    else:
        x = json.loads(f.read_bytes())
        col = x["columns"]
        if bad == "column":
            col["500-forward"] = col["500-reverse"]
        if bad == "extra":
            col["400-forward"] = col["500-forward"]
        if bad == "order":
            x["schedule"].reverse()
        if bad == "flags":
            x["production_authorized_by_report"] = True
        if bad == "control":
            x["controls"]["forward"] = x["controls"]["reverse"]
        if bad == "driver":
            x["source"]["replay"]["driver"] = "b" * 40
        if bad == "report":
            assert x["report"]["widths"]["500"]["cost_veto"] is True
            x["report"]["widths"]["500"]["cost_veto"] = False
        if bad == "scores":
            col["500-forward"]["rows"][0]["avg_logprob"] = -0.123
        f.write_bytes(encode(x))
        args[2] = sha(encode(x))
    with pytest.raises(Invalid):
        study.run(*args)
    assert not (root / "cp290").exists()


@pytest.mark.parametrize(
    "err",
    [
        RuntimeError("private-fixture"),
        Invalid("bad-path"),
        Invalid([], 2),
        Invalid("cp290_scope"),
    ],
)
def test_only_public_error_codes(capfd, monkeypatch, err):
    def raised(**kwargs):
        raise err

    monkeypatch.setattr(study, "run", raised)
    assert study.main(["/", "router", *(["x"] * 3)]) == 2
    assert capfd.readouterr() == (
        "",
        "cp290_scope\n" if err.args == ("cp290_scope",) else "cp290_invalid\n",
    )
