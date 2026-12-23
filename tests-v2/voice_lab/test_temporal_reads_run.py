"""HX967. Synthetic receipts, simulated commands, no acoustic models or devices."""

from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest

from experiment import Invalid
from hybrid_run import encode, sha
import temporal_reads_run as lab
from test_temporal_reads_cost import _data
from test_temporal_reads_house import _executor
import test_temporal_reads_score as rig

sample = rig.sample
trial = rig.trial


@pytest.fixture
def campaign(tmp_path, monkeypatch, trial):
    root = tmp_path.resolve()
    root.chmod(0o700)
    bank = trial[0]
    calls, tag = [], "t1"
    jobs = lab.jobs
    monkeypatch.setattr(jobs, "_SIZE", len(bank.cases))
    monkeypatch.setattr(jobs, "revision", lambda *_: "a" * 40)
    monkeypatch.setattr(jobs, "_load", lambda *_: {})
    index = jobs.publish(root, tag, bank)

    def prepare(*args, **kw):
        calls.append("prepare")
        return deepcopy(bank)

    monkeypatch.setattr(lab.source, "prepare", prepare)
    monkeypatch.setattr(lab.echo, "_target", lambda f, p: (dict(binary=p), "stamp"))
    primary, texts = {}, {}
    for key, *_, start, end in bank.rows:
        primary[key] = dict(rig._row(dict(start=start, end=end), rig.CALL), key=key)
        if (end - start) % rig.F == 0:
            texts[key] = rig.CALL
    columns = dict.fromkeys(jobs._ORDERS, (primary, texts))
    execute = _executor(bank, columns)

    def simulation(base, path, stamp, data):
        assert base == root and path == root / "ft63" and stamp == "stamp"
        calls.append("ft63")
        return execute(data)

    monkeypatch.setattr(lab.echo, "execute", simulation)
    seals, proofs = {}, {}
    for name in jobs.schedule(root, tag, index)["jobs"]:
        if name.startswith("wla-"):
            rows = list(primary.values())
            if name == "wla-reverse":
                rows.reverse()
            raw = encode(
                dict(
                    payload=dict(rows=rows, load_ns=16, rss_kib=18),
                    order=name[4:],
                    binding=index,
                    first={},
                    rest={},
                    all={},
                )
            )
            proofs[name] = f"{sha(raw)} {sha(encode(rows))}\n".encode()
        else:
            raw = encode(dict(binding=index))
        jobs.stage.store_new(root, jobs._path(root, tag, name), {"receipt.json": raw})
        seals[name] = sha(raw)

    def child(r, t, ix, name, pin, binary, anchor):
        assert (r, t, ix, pin) == (root, tag, index, seals[name])
        calls.append(name)
        return proofs[name]

    monkeypatch.setattr(lab, "_child", child)

    def check(r, pcm, binding, i, evidence):
        assert (
            r == root
            and i == 0
            and binding == index
            and evidence == dict(binding=index)
        )
        reads = [(350, t) for t in texts.values()]
        _, _, nano = _data(len(texts), readings=dict.fromkeys(jobs._ORDERS, reads))
        orders, metrics = nano[0]
        for d in orders:
            orders[d] = dict(zip(texts, orders[d].values(), strict=True))
        calls.append("nano")
        return orders, metrics

    monkeypatch.setattr(lab.nano, "verify", check)
    args = dict(
        root=root,
        tag=tag,
        campaigns={},
        pins={},
        index=index,
        seals=seals,
        reader=root / "ft58",
        anchor=root,
        binary=root / "ft63",
        pin="c" * 64,
    )
    return SimpleNamespace(
        root=root,
        args=args,
        bank=bank,
        calls=calls,
        proofs=proofs,
        folder=lab._folder(root, tag),
    )


def test_one_simulation_both_traversals_then_full_rebuild(campaign):
    c = campaign
    digest, doc = lab.evaluate(**c.args)
    assert digest == sha(encode(doc))
    assert c.calls[:4] == ["prepare", "wla-forward", "wla-reverse", "nano"]
    assert c.calls[-1] == "prepare" and c.calls.count("ft63") == len(doc["outputs"]) > 0
    assert doc["binding"] == c.bank.binding()
    assert set(doc["orders"]) == lab._COLUMNS
    assert doc["synthetic_only"] and not doc["production_authorized_by_report"]
    assert not doc["independent_validation"] and not doc["physical_actions_measured"]
    assert doc["cost"]["reads"]["n"] == len(c.bank.rows)
    for info in doc["orders"].values():
        assert info["external_veto"] == ["prior"] and info["budget_veto"]
    assert (
        doc["stability"]["reports"]["normal"]["budget"]["total"]["all"]["disagreement"]
        == 0
    )
    c.calls.clear()
    check, saved = lab.evaluate(**c.args, verify=digest)
    assert check == digest and doc == saved
    assert c.calls == ["prepare", "wla-forward", "wla-reverse", "nano", "prepare"]
    with pytest.raises(Invalid, match="^hx967_existing$"):
        lab.evaluate(**c.args)


@pytest.mark.parametrize(
    "bad", ["child", "mixed", "absence", "extra", "twice", "index", "receipt"]
)
def test_no_execution_on_wrong_evidence(campaign, bad):
    c = campaign
    seals = c.args["seals"]
    if bad == "child":
        c.proofs["wla-forward"] += b"other"
    elif bad == "mixed":
        c.proofs["wla-reverse"] = c.proofs["wla-forward"]
    elif bad == "absence":
        del seals["nano-000"]
    elif bad == "extra":
        seals["extra"] = "d" * 64
    elif bad == "twice":
        seals["wla-reverse"] = seals["wla-forward"]
    elif bad == "index":
        c.args["index"] = "d" * 64
    elif bad == "receipt":
        seals["nano-000"] = "e" * 64
    with pytest.raises(Invalid):
        lab.evaluate(**c.args)
    assert "ft63" not in c.calls and not c.folder.exists()


@pytest.mark.parametrize("bad", ["bank", "seal", "receipt", "target"])
def test_final_drift_does_not_publish_partial_results(campaign, monkeypatch, bad):
    c = campaign
    before = lab.echo.execute

    def replace(*args):
        if bad == "bank":
            c.bank.evidence["drift"] = 1
        elif bad == "seal":
            c.args["seals"]["wla-forward"] = "1" * 64
        elif bad == "receipt":
            path = lab.jobs._path(c.root, "t1", "nano-000") / "receipt.json"
            path.write_bytes(b"{}")
        elif bad == "target":
            monkeypatch.setattr(lab.echo, "_target", lambda *_: ({}, "new"))
        return before(*args)

    monkeypatch.setattr(lab.echo, "execute", replace)
    with pytest.raises(Invalid):
        lab.evaluate(**c.args)
    assert "ft63" in c.calls and not c.folder.exists()


@pytest.mark.parametrize(
    "bad", ["extra", "removed", "bytes", "cost", "absolute", "binary"]
)
def test_seal_binds_every_file_and_aggregate(campaign, bad):
    c = campaign
    digest, doc = lab.evaluate(**c.args)
    name = next(iter(doc["outputs"]))
    sample = c.folder / name
    if bad == "extra":
        (c.folder / "extra").touch()
    elif bad == "removed":
        sample.unlink()
    elif bad == "bytes":
        sample.write_bytes(b"{}\n")
    elif bad == "binary":
        c.args["pin"] = "d" * 64
    else:
        if bad == "cost":
            doc["cost"] = {}
        else:
            # Same basename, not an admissible flat FT63 stream.
            doc["outputs"][str(sample)] = doc["outputs"].pop(name)
        raw = encode(doc)
        digest = sha(raw)
        (c.folder / "report.json").write_bytes(raw)
    c.calls.clear()
    with pytest.raises(Invalid):
        lab.evaluate(**c.args, verify=digest)
    assert "ft63" not in c.calls


@pytest.mark.parametrize("failure", ["ok", "timeout", "exit", "revision"])
def test_historical_command_cannot_select_a_model_or_another_checkout(
    monkeypatch, tmp_path, failure
):
    anchor = tmp_path.resolve()
    binary = anchor / "ft58"
    binary.touch()
    monkeypatch.setattr(
        lab.jobs,
        "revision",
        lambda _: lab._READER if failure != "revision" else "a" * 40,
    )

    def child(cmd, **options):
        assert cmd[1:4] == ["-BsuP", "-m", "temporal_reads_jobs"]
        assert cmd[-4:] == ["--binary", str(binary), "--verify", "2" * 64]
        assert options["env"]["CUDA_VISIBLE_DEVICES"] == ""
        assert options["env"]["HF_HUB_OFFLINE"] == "1"
        assert "NEXA_LAB_ECHO63" not in options["env"]
        assert (
            Path(options["env"]["PYTHONPATH"].split(":")[1])
            == anchor / "tests-v2/voice_lab"
        )
        if failure == "timeout":
            raise lab.subprocess.TimeoutExpired(cmd, 3)
        return SimpleNamespace(returncode=int(failure == "exit"), stdout=b"ok")

    monkeypatch.setattr(lab.subprocess, "run", child)
    args = anchor, "t1", "1" * 64, "wla-forward", "2" * 64, binary, anchor
    if failure == "ok":
        assert lab._child(*args) == b"ok"
    else:
        with pytest.raises(Invalid):
            lab._child(*args)
