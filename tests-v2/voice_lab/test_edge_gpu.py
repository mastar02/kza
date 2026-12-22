"""LP236. Synthetic native slots and reader doubles, no CT2, router or CUDA."""

import json
import os
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest

import edge_gpu as lab
from experiment import Invalid
from hybrid_run import encode, sha
import test_edge_inventory as native
from test_transfer_router import _row

bind = lab.bind
reader = lab.reader
bank = lab.lp.bank
TEXT = "Nexa apaga la luz"


def _grid(t, monkeypatch):
    # One request and 32 controls. The first control reuses both request
    # signals in each catalog. Two 32-key blocks per acquisition.
    monkeypatch.setitem(bind.replay.ft97.COUNTS, "ba1", 33)
    suite, slots, left, right, pcm = native._data("ba1")
    for i, (case, signal, marks) in enumerate(slots):
        if i:
            case.update(text="Otra palabra", goal=None, expected="none")
        else:
            case.update(text=TEXT, expected="off")
        value = np.roll(signal, max(0, i - 1))
        value.flags.writeable = False
        slots[i] = case, value, marks
        native._earlier(right[i])
    delta = dict(candidate_vs_current=list(range(33)))
    monkeypatch.setattr(bank, "_inputs", lambda *_: (slots, left, right, delta))
    groups = dict.fromkeys(bank.BANKS, ())
    groups[suite] = bank._select(t.root, suite, pcm, {})
    t.outer = groups, pcm, bank.fingerprint(groups, pcm)
    t.inner = lab.margin.crop.middle(*t.outer)
    for module, data in ((lab.lp, t.outer), (lab.margin, t.inner)):
        assert len(data[1]) == 64
        monkeypatch.setattr(module, "GRID", sha(encode(data[2])))
    monkeypatch.setattr(bank, "inventory", lambda root: t.outer)


def _bindings(t, monkeypatch):
    fixture = bind.fixture
    router = fixture.prior.link.route.router
    t.binary.write_bytes(b"synthetic")
    t.binary.chmod(0o700)
    stamp = router._stamp(t.binary)
    stat = t.root.stat()
    target = (stat.st_dev, stat.st_ino, (fixture.READER, stamp))
    origin = dict(
        archive=fixture.READER,
        driver="a" * 40,
        files={
            p.name: sha(p.read_bytes())
            for p in (
                Path(m.__file__)
                for m in (
                    bind.replay,
                    bind.replay.frames,
                    bind.replay.wire,
                    bind.replay.effects,
                )
            )
        },
    )
    identity = dict(
        runner=origin["driver"],
        reader=fixture.READER,
        plan=fixture.PLAN,
        binary=fixture.BINARY,
    )
    t.proof = sha(encode((target, identity))).encode() + b"\n"
    monkeypatch.setattr(bind.replay, "_sources", lambda: origin)
    monkeypatch.setattr(bank, "snapshot", lambda root: t.stamp)

    def check(root, binary):
        assert os.environ["CUDA_VISIBLE_DEVICES"] == ""
        assert (root, binary) == (t.root, t.binary)
        return target, identity

    def child(argv, *, env, stdin, stdout, stderr, timeout, check):
        assert argv == [
            bind.sys.executable,
            "-BsuP",
            "-m",
            "edge_gpu_source",
            str(t.root),
            str(t.binary),
        ]
        assert os.environ["CUDA_VISIBLE_DEVICES"] == "0"
        assert env == dict(os.environ, CUDA_VISIBLE_DEVICES="")
        assert stdin == stderr == -3 and stdout == -1 and timeout > 0 and check
        t.proofs.append(len(t.loads))
        return NS(stdout=t.proof)

    monkeypatch.setattr(fixture, "_source", check)
    monkeypatch.setattr(bind, "subprocess", NS(run=child, PIPE=-1, DEVNULL=-3))

    t.meta = dict(
        suite="vd54",
        baseline=fixture.BASELINES["vd54"],
        exported=fixture.EXPORTED,
        binaries={arm: sha(arm.encode()) for arm in reader.ARMS},
        source=dict(
            checkout=fixture.READER,
            options=reader.reads._WORKER,
            engine=reader.ENGINE.copy(),
        ),
    )

    def scope(root, suite, baseline, exported):
        assert (root, suite, baseline, exported) == (
            t.root,
            "vd54",
            fixture.BASELINES["vd54"],
            fixture.EXPORTED,
        )
        return ("weights",), t.meta

    def project(binary, stat, texts, batch):
        assert os.environ["CUDA_VISIBLE_DEVICES"] == ""
        assert binary == t.binary and stat == stamp
        t.router.append(tuple(batch))
        return [(k, _row(k)) for k in batch]

    monkeypatch.setattr(reader, "_scope", scope)
    monkeypatch.setattr(router, "_target", lambda binary, pin: target[2])
    monkeypatch.setattr(router, "_run", project)


@pytest.fixture
def study(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    root.chmod(0o700)
    t = NS(
        root=root,
        binary=root / "router",
        stamp=0,
        proofs=[],
        loads=[],
        router=[],
        delays=[],
        alter=lambda *_: None,
    )
    _grid(t, monkeypatch)
    _bindings(t, monkeypatch)
    for k, v in reader.factor.ENV.items():
        monkeypatch.setenv(k, v)
    t.mask = lambda mask: monkeypatch.setenv("CUDA_VISIBLE_DEVICES", mask)
    monkeypatch.setattr(reader.factor, "sys", NS(platform="linux"))
    t.free = 4200

    def sample(argv, **kwargs):
        assert argv[:2] == ["nvidia-smi", "--id=0"]
        return f"{t.free}, 40, 0"

    monkeypatch.setattr(
        reader.factor, "subprocess", NS(check_output=sample, DEVNULL=-3)
    )
    monkeypatch.setattr(
        lab, "time", NS(sleep=lambda n: t.delays.append((len(t.loads), n)))
    )
    monkeypatch.setattr(lab, "gc", NS(collect=lambda: None))

    def opened(folder):
        assert os.environ["CUDA_VISIBLE_DEVICES"] == "0"
        arm = "base" if folder.name == reader.nbest.MODEL else folder.name
        assert arm in reader.ARMS
        t.loads.append((arm, []))
        return NS(
            model=NS(
                device="cuda",
                compute_type="float16",
                is_multilingual=True,
                device_index=[0],
            )
        )

    def decode(x):
        k = sha(x)
        t.loads[-1][1].append(k)
        row = dict(
            text=TEXT,
            avg_logprob=-0.25,
            compression_ratio=1.25,
            no_speech_prob=0.0,
            worker_ms=0,
            cpu_ns=1,
            wall_ns=4,
        )
        t.alter(len(t.loads), k, row)
        return row

    monkeypatch.setattr(reader, "_open", opened)
    monkeypatch.setattr(reader.reads, "_decoder", lambda model: decode)
    monkeypatch.setattr(lab.lp.cpu, "_read", lambda *_: pytest.fail("CPU ASR"))
    t.run = lambda args, pin=None: lab.run(root, t.binary, list(args), pin)
    t.cell = lambda i: lab._folder(root, reader.SCHEDULE[i]) / "summary.json"
    t.report = root / "lp236-results" / "summary.json"
    return t


def _all(t):
    pins = [t.run(cell) for cell in reader.SCHEDULE]
    t.mask("")
    return pins


def test_six_pairs_replay_all_positions_without_new_reads(study, capsys):
    t = study
    pins = _all(t)
    assert len(set(pins)) == 6 and not t.router
    assert t.proofs == [n for i in range(0, 12, 2) for n in (i, i + 2)]
    assert t.delays == [(i, 2) for i in range(1, 12, 2)]
    for i, (order, arm) in enumerate(reader.SCHEDULE):
        d = json.loads(t.cell(i).read_bytes())
        assert d["source"]["weights"] == t.meta and d["source"]["protocol"] == bind.PLAN
        assert d["model"] == t.meta["binaries"][arm]
        assert d["outer_grid"] == t.outer[2] and d["inner_grid"] == t.inner[2]
        seq = ["outer", "inner"] if order == "forward" else ["inner", "outer"]
        assert [p["catalog"] for p in d["parts"]] == seq
        for j, name in enumerate(seq):
            keys = list(getattr(t, name)[1])
            if order == "reverse":
                keys.reverse()
            assert t.loads[2 * i + j] == (arm, keys)
            assert [r["key"] for r in d["parts"][j]["rows"]] == keys
        assert t.run([order, arm], pins[i]) == pins[i]
    assert len(t.loads) == 12 and not t.router
    args = [str(t.root), str(t.binary), *pins]
    assert lab.main(args) == 0
    pin = capsys.readouterr().out.strip()
    raw = t.report.read_bytes()
    assert sha(raw) == pin and TEXT.encode() not in raw and b"Otra palabra" not in raw
    d = json.loads(raw)
    assert d["inputs"] == [
        dict(order=o, arm=a, tape=p)
        for (o, a), p in zip(reader.SCHEDULE, pins, strict=True)
    ]
    assert d["synthetic_only"] and not d["production_authorized_by_report"]
    assert not d["independent_validation"] and not d["authorization_measured"]
    assert d["margin_veto"] == dict(s1=True, s2=False, s3=False)
    for i, (o, a) in enumerate(reader.SCHEDULE):
        for name in lab.CATALOGS:
            cell = json.loads(t.cell(i).read_bytes())
            telemetry = next(
                p["telemetry"] for p in cell["parts"] if p["catalog"] == name
            )
            assert d["telemetry"][name][o][a] == telemetry
            assert d[name + "_cost"]["runs"][o][a]["load_ns"] == telemetry["load_ns"]
        panel = d["contrasts"]["ba1"][o][a]
        assert panel["s1"]["missing_s3"] == list(range(33))
        assert panel["s2"]["panel"]["n"] == 33 and not panel["s2"]["veto"]
        assert panel["s2"]["panel"]["groups"]["control"]["candidate"]["n"] == 32
        assert d["contrasts"]["vd54"][o][a]["s3"]["panel"] is None
    assert lab.main([*args, "--verify", pin]) == 0
    assert capsys.readouterr().out.strip() == pin
    assert len(t.loads) == 12 and t.router and t.report.read_bytes() == raw


def test_each_shared_position_vetoes_its_margins_without_pooling(study):
    t = study
    s0 = next(iter(t.outer[1]))
    s2 = list(t.inner[1])[1]

    def change(load, key, row):
        if load == 12 and key == s0:
            row["no_speech_prob"] = 0.5
        if load == 9 and key == s2:
            row["avg_logprob"] = -0.5
        if load in (6, 7) and key == s2:
            row["text"] += " por favor"

    t.alter = change
    pins = _all(t)
    seal = t.run(pins)
    data = json.loads(reader.store.locked(t.report, seal))
    assert data["margin_veto"] == dict(s1=True, s2=True, s3=True)
    changes = data["order_changes"]
    for arm, name in (("base", "s0"), ("wla1", "s2")):
        hits = changes[arm][name]["ba1"]
        assert hits["scores"] == hits["any_changed"] == [0, 1]
        assert hits["n"] == 33 and hits["text"] == hits["words"] == []
    assert not changes["wla2"]["s2"]["ba1"]["any_changed"]
    assert data["reader_veto"] == dict(
        base=dict(s1=True, s2=True, s3=True),
        wla1=dict(s1=True, s2=True, s3=False),
        wla2=dict(s1=True, s2=True, s3=False),
    )
    for order in reader.ORDERS:
        rows = data["contrasts"]["ba1"][order]["wla2"]["s2"]["panel"]
        assert rows["veto_rows"] == 2
        assert rows["groups"]["control"]["paired"]["veto_rows"] == 1
        assert rows["groups"]["request"]["paired"]["veto_rows"] == 1


@pytest.mark.parametrize(
    ("fault", "reason"),
    [
        ("receipt", "lp236_cell"),
        ("order", "lp236_cell"),
        ("arm", "lp236_cell"),
        ("model", "lp236_cell"),
        ("engine", "lp236_cell"),
        ("grid", "lp236_cell"),
        ("partial", "lp236_parts"),
        ("swapped", "lp236_catalog"),
        ("renamed", "lp236_catalog"),
        ("wrong_catalog", "wt102_row"),
        ("rows", "wt102_row"),
        ("clock", "wt102_clock"),
        ("preflight", "fa1_preflight"),
        ("batch", "fa1_gpu_budget"),
        ("missing", "wt102r_telemetry"),
        ("loader", "wt102r_telemetry"),
    ],
)
def test_resealed_cell_still_requires_both_catalogs_and_wt102_evidence(
    study, fault, reason
):
    t = study
    cell = reader.SCHEDULE[3]
    t.run(cell)
    t.mask("")
    path = t.cell(3)
    d = json.loads(path.read_bytes())
    first, last = d["parts"]
    if fault == "receipt":
        d["extra"] = False
    elif fault == "order":
        d["order"] = "forward"
    elif fault == "arm":
        d["arm"] = "base"
    elif fault == "model":
        d["model"] = t.meta["binaries"]["base"]
    elif fault == "engine":
        d["source"]["weights"]["source"]["engine"]["device"] = "cpu"
    elif fault == "grid":
        d["inner_grid"] = d["outer_grid"]
    elif fault == "partial":
        d["parts"].pop()
    elif fault == "swapped":
        d["parts"].reverse()
    elif fault == "renamed":
        last["catalog"] = first["catalog"]
    elif fault == "wrong_catalog":
        last["rows"] = first["rows"]
    elif fault == "rows":
        last["rows"].reverse()
    elif fault == "clock":
        last["rows"][-1]["wall_ns"] = 0
    elif fault == "preflight":
        last["telemetry"]["before"][0] = 4095
    elif fault == "batch":
        last["telemetry"]["samples"][-1][1] = 79
    elif fault == "missing":
        first["telemetry"]["samples"].pop()
    else:
        last["telemetry"]["load_ns"] = True
    raw = encode(d)
    path.write_bytes(raw)
    with pytest.raises(Invalid, match=f"^{reason}$"):
        t.run(cell, sha(raw))
    assert len(t.loads) == 2 and not t.router


@pytest.mark.parametrize(
    ("fault", "reason"),
    [
        ("gpu", "fa1_environment"),
        ("proof", "lp236_origin"),
        ("device", "lp236_model"),
        ("grid", "lp206_grid"),
        ("count", "lp236_count"),
        ("history", "lp236_history"),
        ("resume_cpu", "lp236_history"),
        ("policy", "lp236_files"),
        ("binding", "lp236_binding"),
        ("options", "lp236_model"),
        ("checkout", "lp236_model"),
        ("anchor", "lp236_model"),
        ("parent", "lp236_reader"),
    ],
)
def test_refuse_drift_before_any_model(study, monkeypatch, fault, reason):
    t = study
    if fault == "gpu":
        t.mask("")
    elif fault == "proof":
        t.proof = b"wrong\n"
    elif fault == "device":
        t.meta["source"]["engine"]["compute_type"] = "int8_float32"
    elif fault == "grid":
        monkeypatch.setattr(lab.margin, "GRID", "1" * 64)
    elif fault == "count":
        monkeypatch.setattr(lab, "POSITIONS", 32)
    elif fault == "history":
        monkeypatch.setattr(bind, "HISTORY", "2" * 64)
    elif fault == "resume_cpu":
        digest = bind.exp.digest
        previous = "d94707da3bb0c7f4676acb32bb7d6d430b6551e0148b82025af9c6443ead8432"
        seen = []

        def pre_cp225(path):
            if path.name == "resume_cpu.py":
                seen.append(digest(path))
                return previous
            return digest(path)

        monkeypatch.setattr(bind.exp, "digest", pre_cp225)
    elif fault == "policy":
        monkeypatch.setattr(bind, "PLAN", "3" * 64)
    elif fault == "binding":
        monkeypatch.setattr(lab.compare.ladder, "scoring", object())
    elif fault in ("options", "checkout"):
        t.meta["source"][fault] = "4" * 64
    elif fault == "anchor":
        t.meta["baseline"] = bind.fixture.BASELINES["ba1"]
    else:
        monkeypatch.setattr(bind.replay, "_sources", lambda: dict(archive="b" * 40))
    with pytest.raises(Invalid, match=f"^{reason}$"):
        t.run(reader.SCHEDULE[0])
    if fault == "resume_cpu":
        assert seen == [
            "c98810772ffcdb023a1eba3dba25ed69ba09a528fb54d269493c7a2b25450565"
        ]
    assert not t.loads and not t.router and not t.cell(0).parent.exists()


@pytest.mark.parametrize(
    ("fault", "reason"),
    [
        ("first", "fa1_preflight"),
        ("second", "fa1_preflight"),
        ("tape", "lp236_mutated"),
        ("source", "lp236_changed"),
        ("late", "lp236_origin"),
    ],
)
def test_failed_pair_is_never_published(study, monkeypatch, fault, reason):
    t = study
    acquire = reader._acquire
    rows = []

    def alter(*args):
        if (rows and fault == "second") or fault == "first":
            t.free = 4095
        if rows and fault == "tape":
            rows[0]["text"] += "!"
        if rows and fault == "source":
            t.stamp += 1
        if rows and fault == "late":
            t.proof = b"wrong\n"
        result = acquire(*args)
        rows.extend(result[0])
        return result

    monkeypatch.setattr(reader, "_acquire", alter)
    with pytest.raises(Invalid, match=f"^{reason}$"):
        t.run(reader.SCHEDULE[1])
    assert not t.cell(1).parent.exists() and not t.router
    assert len(t.loads) == {"first": 0, "second": 1}.get(fault, 2)


def test_verify_bound_to_full_cohort_and_rechecks_late_mutations(study, monkeypatch):
    t = study
    pins = _all(t)
    with pytest.raises(Invalid, match="^wt102u_duplicate$"):
        t.run(pins[:-1] + pins[:1])
    with pytest.raises(Invalid, match="^ac7_seal$"):
        t.run(pins[::-1])
    assert not t.router
    scope = bind.scope

    def tamper(*args):
        result = scope(*args)
        if t.router:
            p = t.cell(5)
            replacement = p.with_suffix(".copy")
            reader.store.publish(replacement, p.read_bytes())
            replacement.replace(p)
        return result

    monkeypatch.setattr(bind, "scope", tamper)
    with pytest.raises(Invalid, match="^lp236_drift$"):
        t.run(pins)
    assert not t.report.exists() and len(t.loads) == 12


def test_report_recomputed_without_duplicating_reads(study):
    t = study
    pins = _all(t)
    digest = t.run(pins)
    with pytest.raises(Invalid, match="^lp236_exists$"):
        t.run(pins)
    with pytest.raises(Invalid, match="^ac7_seal$"):
        t.run(pins, pins[0])
    result = json.loads(reader.store.locked(t.report, digest))
    result["margin_veto"]["s1"] = False
    raw = encode(result)
    t.report.write_bytes(raw)
    with pytest.raises(Invalid, match="^lp236_verify$"):
        t.run(pins, sha(raw))
    t.mask("0")
    with pytest.raises(Invalid, match="^lp236_cpu$"):
        t.run(pins)
    with pytest.raises(Invalid, match="^lp236_cpu$"):
        t.run(reader.SCHEDULE[0], pins[0])
    with pytest.raises(Invalid, match="^lp236_exists$"):
        t.run(reader.SCHEDULE[0])
    assert len(t.loads) == 12


def test_cli_closed_before_capture_and_errors_opaque(study, capsys, monkeypatch):
    t = study
    cli = [str(t.root), str(t.binary)]
    for args in (
        ["base", "forward"],
        ["reverse", "other"],
        ["one"],
        ["forward", "base", "--verify", "a", "--verify", "b"],
    ):
        assert lab.main(cli + args) == 2
        assert capsys.readouterr() == ("", "lp236_invalid\n")

    def abort(*args):
        raise RuntimeError("CANARY")

    monkeypatch.setattr(reader, "_acquire", abort)
    assert lab.main(cli + ["forward", "base"]) == 2
    assert capsys.readouterr() == ("", "lp236_invalid\n")
    assert not t.loads and not t.cell(0).parent.exists()
