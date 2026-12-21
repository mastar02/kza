"""End-to-end LP206 verification on synthetic tapes, without starting any model."""

import json
from pathlib import Path

import pytest

import edge_compare as cmp
from experiment import Invalid
from hybrid_run import encode, sha
import test_ct2_outcome as ct
import test_edge_reads as original

lp = cmp.lp
acq = cmp.acquisition
study = original.study
DRIVER = "9" * 40


@pytest.fixture
def contrast(study, monkeypatch, request):
    call, _, _, calls, _, receipts, _ = study
    root = call[0]
    outer = lp.bank.inventory(root)
    inner = acq.crop.middle(*outer)
    monkeypatch.setattr(acq, "GRID", sha(encode(inner[2])))
    first = lp._source
    marker = cmp.OUTER

    def source(*a):
        state, origin = first(*a)
        return state, dict(
            origin,
            runner=marker,
            replay=dict(driver=marker, files={"x.py": "u"}),
            modules={"y.py": "v"},
        )

    monkeypatch.setattr(lp, "_source", source)

    def git(wt, *args):
        assert wt == cmp.replay.DRIVER and args[:2] == ("diff", "--name-only")
        assert args[2] in (cmp.OUTER, cmp.INNER) and args[3:5] == ("HEAD", "--")
        monitored = {"x.py", "y.py"}
        if args[2] == cmp.INNER:
            monitored.update(("edge_margin.py", "edge_middle.py", "EDGE_MARGIN.md"))
        assert {Path(x).name for x in args[5:]} == monitored
        return ""

    monkeypatch.setattr(cmp.replay, "git", git)

    def inspect(where, binary, pin, pcm, tapes):
        assert where == root and binary == call[1] and pin == lp.fixture.BINARY
        assert list(pcm) in (list(outer[1]), list(inner[1]))
        return receipts.copy()

    monkeypatch.setattr(lp.fixture.prior.link, "inspect", inspect)
    outer_seal = lp.run(*call)
    marker = cmp.INNER
    reads = ct._tapes(inner[1], study[4]["forward"]["base"][0]["text"])
    if getattr(request, "param", None) == "drift":
        reads["forward"]["base"][1]["avg_logprob"] = -0.625

    def read(where, pcm, precision, order, arm):
        assert where == root and list(pcm) == list(inner[1]) and precision == call[-1]
        calls.append((order, arm))
        return dict(rows=reads[order][arm], load_ns=91, rss_kib=120)

    monkeypatch.setattr(lp.cpu, "_read", read)
    inner_seal = acq.run(*call)
    assert calls == list(lp.reader.SCHEDULE) * 2

    def forbidden(*_):
        pytest.fail("Verification cannot start an inference.")

    monkeypatch.setattr(lp.cpu, "_read", forbidden)
    marker = DRIVER
    return (*call, outer_seal, inner_seal)


@pytest.mark.parametrize("contrast", ["stable", "drift"], indirect=True)
def test_projected_panels_reproduce_s3_and_preserve_all_s3_coverage(contrast, request):
    seal = cmp.run(*contrast)
    assert cmp.run(*contrast, verify=seal) == seal
    path = contrast[0] / "lp206-contrast-float32" / "summary.json"
    raw = lp.reader.store.locked(path, seal)
    assert b"apaga" not in raw and b"Otra palabra" not in raw
    data = json.loads(raw)
    assert (
        data["source"]["runner"] == DRIVER
        and data["outer_runner"] == cmp.OUTER
        and data["inner_runner"] == cmp.INNER
    )
    assert data["outer_pin"] == contrast[-2] and data["inner_pin"] == contrast[-1]
    assert (
        data["synthetic_only"]
        and not data["native_output"]
        and not data["production_authorized_by_report"]
    )
    drift = request.node.callspec.params["contrast"] == "drift"
    assert data["margin_veto"] == dict(s1=True, s2=drift, s3=False)
    for order, arm in lp.reader.SCHEDULE:
        panel = data["contrasts"]["ba1"][order][arm]
        assert panel["s1"]["missing_s3"] == [0, 1] and panel["s1"]["veto"]
        assert panel["s2"]["missing_s3"] == [] and not panel["s2"]["veto"]
        assert data["reader_veto"][arm]["s2"] == (drift and arm == "base")
        assert panel["s3"]["panel"]["groups"]["all"]["candidate"]["full"] == 2
        assert data["contrasts"]["vd54"][order][arm]["s3"]["panel"] is None
    assert data["order_changes"]["base"]["s2"]["ba1"]["any_changed"] == (
        [0, 1] if drift else []
    )
    with pytest.raises(Invalid, match="lp206_exists"):
        cmp.run(*contrast)


@pytest.mark.parametrize(
    "fault",
    (
        "inner",
        "outer",
        "swap",
        "same",
        "changed",
        "perm",
        "reader",
        "pins",
        "discard",
        "rescore",
        "router",
        "binary",
        "repeat",
        "driver",
    ),
)
def test_closed_reconstruction(contrast, monkeypatch, fault):
    root, binary, precision, a, b = contrast
    if fault in ("inner", "outer", "pins"):
        name = "lp206" if fault == "inner" else "lp200"
        path = root / (name + "-float32") / "summary.json"
        data = json.loads(path.read_bytes())
        if fault == "pins":
            del data["seals"]["reverse-base"]
        else:
            data["source"]["runner"] = DRIVER
        modified = encode(data)
        path.write_bytes(modified)
        if name == "lp206":
            b = sha(modified)
        else:
            a = sha(modified)
    elif fault == "swap":
        a, b = b, a
    elif fault == "same":
        b = a
    elif fault == "changed":
        monkeypatch.setattr(cmp.replay, "git", lambda *_: "another.py")
    elif fault == "perm":
        monkeypatch.setitem(lp.FLAGS, "production_authorized_by_report", True)
    elif fault == "reader":
        precision = "int8_float32"
    elif fault == "discard":
        (root / "lp206-float32-forward-wla1" / "summary.json").unlink()
    elif fault == "rescore":
        orig = cmp.ladder.report

        def other(*args):
            p = orig(*args)
            p["s3"]["panel"] = {}
            return p

        monkeypatch.setattr(cmp.ladder, "report", other)
    elif fault == "router":
        get = cmp._receipts

        def disagree(*args):
            result, cols = get(*args)
            return {**result, "x": 0}, cols

        monkeypatch.setattr(cmp, "_receipts", disagree)
    elif fault == "binary":
        source = lp._source

        def edited(*args):
            state, metadata = source(*args)
            return state, dict(metadata, binary="4" * 64)

        monkeypatch.setattr(lp, "_source", edited)
    elif fault == "repeat":
        old = cmp.repeat.report

        def different(*args):
            r = old(*args)
            r["wla2"]["s3"]["ba1"]["any_changed"] = [0]
            return r

        monkeypatch.setattr(cmp.repeat, "report", different)
    else:
        monkeypatch.setattr(cmp, "INNER", DRIVER)
    with pytest.raises((Invalid, OSError)):
        cmp.run(root, binary, precision, a, b)
    assert not (root / "lp206-contrast-float32").exists()


def test_rebuilt_summary_checks_even_derived_flags(contrast):
    cmp.run(*contrast)
    path = contrast[0] / "lp206-contrast-float32" / "summary.json"
    d = json.loads(path.read_bytes())
    d["margin_veto"]["s1"] = False
    modified = encode(d)
    path.write_bytes(modified)
    with pytest.raises(Invalid, match="lp206_verify"):
        cmp.run(*contrast, verify=sha(modified))


def test_opaque_errors(monkeypatch, capsys):
    def fail(*a):
        raise Invalid("invented")

    monkeypatch.setattr(cmp, "run", fail)
    assert cmp.main(["root", "binary", "float32", "x", "y"]) == 2
    assert capsys.readouterr() == ("", "lp206_compare_invalid\n")
