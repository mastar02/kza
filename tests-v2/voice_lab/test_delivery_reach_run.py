"""FT73 sealed aggregate protocol, without recordings or hardware."""

from types import SimpleNamespace
import pytest

import delivery_reach_run as r
from experiment import Invalid
from hybrid_run import encode, sha


@pytest.fixture
def lab(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    root.chmod(0o700)
    binary = root / "dummy"
    seals = {n: sha(n.encode()) for n in r.readers.NAMES}
    pin, ipa = sha(b"router"), sha(b"ipa")
    args = root, binary, pin, ipa, seals
    h = SimpleNamespace(
        root=root,
        path=root / r.FOLDER,
        args=args,
        pin=pin,
        ipa=ipa,
        seals=seals,
        seq=[],
        git="a" * 40,
        stamp=1,
        total=dict(
            schema="nexa-synthetic-ft73t-v1",
            unit="one_wave",
            profile="pause",
            synthetic_only=True,
            production_authorized_by_report=False,
            independent_validation=False,
            physical_actions_measured=False,
            repeats_are_independent=False,
        ),
        outcomes={"key": {"path": "synthetic"}},
        raise_on="none",
    )

    def target(file, seal):
        assert file == binary and seal == pin
        return h.git, h.stamp

    def source():
        return dict(git=h.git, dirty=False)

    observed = {n: object() for n in r.readers.NAMES}
    data = tuple(object() for _ in range(6)) + (observed,)

    def load(base, ip, source):
        assert (
            base == root
            and ip == ipa
            and source == seals
            and tuple(source) == r.readers.NAMES
        )
        h.seq.append("load")
        if h.raise_on == "load":
            raise ValueError("SENSITIVE")
        return data

    def inspect(base, file, digest, reads):
        assert (base, file, digest) == args[:3] and reads is observed
        h.seq.append("inspect")
        if h.raise_on == "inspect":
            h.stamp += 1
        return h.outcomes

    def score(*values):
        assert values == (*data, h.outcomes)
        h.seq.append("report")
        if h.raise_on == "report":
            h.git = "c" * 40
        return h.total

    monkeypatch.setattr(r.exp, "source", source)
    monkeypatch.setattr(r.router, "_target", target)
    monkeypatch.setattr(r.router, "inspect", inspect)
    monkeypatch.setattr(r.inputs, "load", load)
    monkeypatch.setattr(r.reach, "report", score)
    return h


def test_roundtrip_through_console(lab, capsys):
    argv = [str(s) for s in (*lab.args[:4], *lab.seals.values())]
    assert r.main(argv + ["--preflight"]) == 0
    plan = capsys.readouterr().out.strip()
    assert lab.seq == ["load"] and not lab.path.exists()
    assert r.main(argv + ["--plan", plan]) == 0
    receipt = capsys.readouterr().out.strip()
    assert sha((lab.path / r.INDEX).read_bytes()) == receipt
    ix = r.stage.record((lab.path / r.INDEX).read_bytes(), "index")
    assert sha(encode(ix["plan"])) == plan and ix["plan"]["readers"] == lab.seals
    assert ix["routes"] == sha(encode(lab.outcomes))
    assert (lab.path / r.TOTALS).read_bytes() == encode(lab.total)
    assert r.main(argv + ["--verify", receipt]) == 0
    assert capsys.readouterr().out.strip() == receipt
    assert lab.seq == ["load"] + ["load", "inspect", "report"] * 2
    with pytest.raises(Invalid):
        r.run(*lab.args, plan_pin=plan)
    with pytest.raises(Invalid):
        r.run(*lab.args, verify="f" * 64)


@pytest.mark.parametrize(
    "case", ["extra", "alter", "reseal", "rename", "route", "perms", "source"]
)
def test_report_or_run_change_rejected(lab, case):
    receipt = r.run(*lab.args, plan_pin=r.run(*lab.args, preflight=True))
    ix = lab.path / r.INDEX
    totals = lab.path / r.TOTALS
    if case == "extra":
        (lab.path / "unknown").touch()
    elif case == "alter":
        totals.write_bytes(b"{}")
    elif case == "reseal":
        raw = encode(dict(lab.total, unit="two_calls"))
        totals.write_bytes(raw)
        meta = r.stage.record(ix.read_bytes(), "index")
        meta["outputs"][r.TOTALS] = sha(raw)
        ix.write_bytes(encode(meta))
        receipt = sha(ix.read_bytes())
    elif case == "route":
        lab.outcomes.clear()
    elif case == "source":
        lab.git = "1" * 40
    elif case == "rename":
        ix.rename(lab.path / "renamed")
    else:
        totals.chmod(0o644)
    with pytest.raises((OSError, Invalid)):
        r.run(*lab.args, verify=receipt)


@pytest.mark.parametrize("at", ["inspect", "report"])
def test_checkout_or_binary_drift_aborts(lab, at):
    plan = r.run(*lab.args, preflight=True)
    lab.raise_on = at
    with pytest.raises(Invalid):
        r.run(*lab.args, plan_pin=plan)
    assert not lab.path.exists()


@pytest.mark.parametrize(
    "key",
    [
        "synthetic_only",
        "independent_validation",
        "physical_actions_measured",
        "production_authorized_by_report",
        "repeats_are_independent",
    ],
)
def test_no_inflated_claims(lab, key):
    lab.total[key] = not lab.total[key]
    with pytest.raises(Invalid):
        r.run(*lab.args, plan_pin=r.run(*lab.args, preflight=True))
    assert not lab.path.exists()


def test_no_program_on_wrong_plan_or_ambiguous_mode(lab):
    for kwargs in (
        {},
        {"plan_pin": "a" * 64},
        {"preflight": True, "verify": "1" * 64},
        {"verify": "abc"},
        {"preflight": 1},
    ):
        with pytest.raises(Invalid):
            r.run(*lab.args, **kwargs)
    assert not lab.seq and not lab.path.exists()


@pytest.mark.parametrize("change", ["extra", "alias", "missing", "ipa", "length"])
def test_fixed_engines(lab, change):
    name = r.readers.NAMES[0]
    seals = lab.seals.copy()
    if change == "extra":
        seals["unknown"] = "0" * 64
    elif change == "missing":
        del seals[name]
    elif change == "alias":
        seals[name] = seals[r.readers.NAMES[1]]
    elif change == "length":
        seals[name] = "f" * 65
    else:
        seals[name] = lab.ipa
    with pytest.raises(Invalid):
        r.run(*lab.args[:4], seals, preflight=True)
    assert not lab.seq


def test_diagnostic_drops_nested_input(lab, capsys):
    lab.raise_on = "load"
    argv = [str(s) for s in (*lab.args[:4], *lab.seals.values())]
    assert r.main(argv + ["--preflight"]) == 1
    assert capsys.readouterr() == ("", "ft73_invalid\n")
    assert lab.seq == ["load"]
