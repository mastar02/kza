"""A private synthetic-only child boundary, batch order and external seals."""

import json
from pathlib import Path
from types import SimpleNamespace as Obj

import pytest

import delivery_tail_run as run
from experiment import Invalid
from hybrid_run import encode, sha


@pytest.fixture
def panel():
    cases, base, items, obs = {}, {}, {}, []
    for i in range(1204):
        name = f"slot-{i}"
        cohort = "reference" if i < 44 else "variant" if i < 132 else "control"
        goal = "f02" if i in run.PILOT[1:5] else "f01"
        cases[name] = dict(
            id=name, cohort=cohort, goal=goal, split="tune", samples=25600
        )
        base[name] = dict(
            condition=dict(
                id=name, scene="solo", model="silent", fault="none", initial="on_off"
            )
        )
        items[name] = dict(trace={"unrepresentable": []}) if i < 312 else None
        state = (
            "unknown" if i == 306 else "continued" if i in run.PILOT[6:-1] else "quiet"
        )
        obs.append(Obj(estimate=state))
    return cases, {}, base, items, tuple(obs)


def test_conditional_schedule_both_directions_and_challenge(panel):
    keys = list(panel[0])[:312]
    for side, order in (
        ("forward", keys),
        ("reverse", keys[::-1]),
        ("pilot", [keys[i] for i in run.PILOT]),
    ):
        selected, batches, plan = run._schedule(panel, side)
        assert order == selected
        assert [k for ids, _ in batches.values() for k in ids] == order
        assert plan["audio_ms"] == 1600 * len(order)
        assert plan["schedule"] == {n: sha(body) for n, (_, body) in batches.items()}
        assert [len(ids) for ids, _ in batches.values()] == (
            [16] if side == "pilot" else [52] * 6
        )
    panel[0][keys[0]]["split"] = "holdout"
    with pytest.raises(Invalid, match="ft68_pilot"):
        run._schedule(panel, "pilot")
    panel[2][keys[-1]]["condition"]["model"] = "turn_on"
    with pytest.raises(Invalid, match="ft68_schedule"):
        run._schedule(panel, "reverse")


@pytest.fixture()
def harness(tmp_path, monkeypatch, panel):
    h = Obj(
        root=tmp_path.resolve(),
        calls=[],
        fail=None,
        source=dict(code="source"),
        data=panel,
    )
    h.root.chmod(0o700)
    h.binary = h.root / "test-binary"
    h.binary.write_bytes(b"fixture")
    h.binary.chmod(0o700)
    h.pin = sha(b"fixture")

    def invoke(argv, **kwargs):
        assert argv == [
            str(h.binary),
            "--ignored",
            "--exact",
            run.TEST,
            "--test-threads=1",
            "--quiet",
        ]
        p = kwargs["cwd"]
        assert (
            isinstance(p, Path)
            and p.parent == Path("/tmp").resolve()
            and p.name.startswith("fj1-")
        )
        assert not (p / "asr.sock").exists()
        path = p / "input.json"
        raw = run.stage.locked(path)
        assert len(list(p.iterdir())) == 1
        batch = json.loads(raw)
        assert run.encode(batch) == raw
        assert kwargs["env"] == run.acquisition.environment(h.root, p, sha(raw))
        assert not kwargs["env"]["CUDA_VISIBLE_DEVICES"]
        assert kwargs["timeout"] >= 55 * len(batch)
        assert kwargs["start_new_session"] and kwargs["umask"] == 0o077
        assert kwargs["stdin"] == run.subprocess.DEVNULL and kwargs["capture_output"]
        h.calls.append((p, batch))
        if h.fail == "timeout":
            raise run.subprocess.TimeoutExpired("not public", 1)
        if h.fail == "change_input":
            path.write_bytes(b"changed")
        if h.fail == "change_code":
            h.source["code"] = "changed"
        if h.fail == "extra":
            (p / "unknown").touch()
        if h.fail == "order":
            batch.reverse()
        if h.fail == "metadata":
            batch[0]["model"] = "turn_on"
        if h.fail == "short":
            batch.pop()
        if h.fail == "change_executable":
            h.binary.write_bytes(b"other")
        if h.fail != "absent":
            run.stage.publish(
                p / "receipts.jsonl",
                b"".join(encode(dict(case=c, probe=1)) for c in batch),
            )
        summary = b"test result: ok. 1 passed; 0 failed; 3 ignored; 0 measured; 21 filtered out; finished in 3.14s\n"
        if h.fail == "quiet":
            summary = b""
        if h.fail == "skip":
            summary = summary.replace(b"1 passed", b"0 passed")
        if h.fail == "double":
            summary += summary
        if h.fail == "mixed":
            summary += b"test result: ignored\n"
        if h.fail == "drift":
            h.data[2]["slot-0"]["condition"]["initial"] = "replaced"
        return Obj(
            returncode=int(h.fail == "rc"),
            stderr=b"problem" if h.fail == "stderr" else b"",
            stdout=summary,
        )

    def verify(cases, ledger, baseline, items, obs, keys, rows):
        assert (cases, ledger, baseline, items, obs) == panel
        assert [row["case"]["id"] for row in rows] == keys
        return {k: dict(probe=r["probe"]) for k, r in zip(keys, rows, strict=True)}

    monkeypatch.setattr(run.scoring, "verify", verify)
    # The fake libtest does not create a child. Keep the RSS independent
    # of subprocesses started by other tests, including on Darwin.
    monkeypatch.setattr(
        run,
        "resource",
        Obj(
            RUSAGE_CHILDREN=run.resource.RUSAGE_CHILDREN,
            getrusage=lambda _: Obj(ru_stime=0.3, ru_utime=0.6, ru_maxrss=98304),
        ),
    )
    monkeypatch.setattr(
        run.scoring,
        "report",
        lambda cases, keys, verified: dict(
            n=len(verified), count=sum(v["probe"] for v in verified.values())
        ),
    )
    monkeypatch.setattr(run, "_target", lambda b, p: (run._stamp(b), dict(h.source)))
    monkeypatch.setattr(
        run,
        "subprocess",
        Obj(run=invoke, DEVNULL=-3, TimeoutExpired=run.subprocess.TimeoutExpired),
    )
    monkeypatch.setattr(run.acquisition, "native_assets", lambda root: "5" * 64)
    monkeypatch.setattr(run, "_panel", lambda root: panel)
    return h


@pytest.mark.parametrize("order", run.ORDERS)
def test_preflight_create_verify_and_sealed_tamper(harness, order, capsys):
    h = harness
    args = h.root, h.binary, h.pin, order
    plan = run.run(*args, preflight=True)
    assert run.identity.digest(plan) and not h.calls
    seal = run.run(*args)
    folder = run._folder(h.root, order)
    meta = run.stage.record(run.stage.locked(folder / run.INDEX, seal), "meta")
    files = meta.pop("outputs")
    assert sha(encode(meta)) == plan
    assert run.run(*args, verify=seal) == seal
    assert run.main([str(arg) for arg in args] + ["--verify", seal]) == 0
    assert capsys.readouterr().out == seal + "\n"
    assert len(h.calls) == (1 if order == "pilot" else 6)
    assert not any(p.exists() for p, _ in h.calls)
    with pytest.raises(Invalid, match="ft68_new"):
        run.run(*args)
    with pytest.raises(Invalid):
        run.run(*args, verify="d" * 64)
    first = folder / "block0.jsonl"
    first.write_bytes(first.read_bytes().replace(b'"probe":1', b'"probe":2'))
    files[first.name] = sha(first.read_bytes())
    index = encode(dict(meta, outputs=files))
    (folder / run.INDEX).write_bytes(index)
    with pytest.raises(Invalid, match="ft68_verify"):
        run.run(*args, verify=sha(index))


@pytest.mark.parametrize(
    "bad",
    "change_input change_code extra order metadata short change_executable absent quiet skip double rc stderr timeout".split(),
)
def test_errors_are_not_absences_and_never_publish(harness, bad, capsys):
    h = harness
    h.fail = bad
    args = [str(h.root), str(h.binary), h.pin, "pilot"]
    assert run.main(args) == 1
    out, err = capsys.readouterr()
    assert out == ""
    assert err == ("ft68_timeout\n" if bad == "timeout" else "ft68_invalid\n")
    assert len(h.calls) == 1 and not h.calls[0][0].exists()
    assert not run._folder(h.root, "pilot").exists()


@pytest.mark.parametrize(
    "raw", [b"", b"{}\r\n", b"{}", b"\n", b"{}\n{}\n", b'{"a":1,"a":0}\n']
)
def test_framing_is_exact(raw):
    with pytest.raises(Invalid):
        run._read(raw, 1)


@pytest.mark.parametrize(
    "bad,reason",
    [
        *((k, "ft68_process") for k in "quiet skip mixed double rc stderr".split()),
        ("order", "ft68_join"),
        ("metadata", "ft68_join"),
        ("short", "ft68_rows"),
        ("change_code", "ft68_drift"),
        ("change_input", "ft68_after"),
        ("extra", "ft68_after"),
        ("change_executable", "ft68_after"),
        ("drift", "ft68_input_drift"),
    ],
)
def test_failure_phase(harness, bad, reason):
    h = harness
    h.fail = bad
    with pytest.raises(Invalid, match=reason):
        run.run(h.root, h.binary, h.pin, "pilot")
    assert not run._folder(h.root, "pilot").exists()


def test_unexpected_failure_never_leaks_details(harness, monkeypatch, capsys):
    h = harness

    def unexpected(*args):
        raise OSError("sensitive")

    monkeypatch.setattr(run, "_capture", unexpected)
    assert run.main([str(h.root), str(h.binary), h.pin, "pilot"]) == 1
    assert capsys.readouterr() == ("", "ft68_failed\n")
    assert not run._folder(h.root, "pilot").exists()


def test_resealed_invalid_timing(harness):
    h = harness
    args = h.root, h.binary, h.pin, "pilot"
    seal = run.run(*args)
    folder = run._folder(h.root, "pilot")
    index = run.stage.record(run.stage.locked(folder / run.INDEX, seal), "meta")
    p = folder / "timings.json"
    meta = run.stage.record(run.stage.locked(p), "timing")
    meta["block0.jsonl"]["wall_ns"] = True
    raw = encode(meta)
    p.write_bytes(raw)
    index["outputs"][p.name] = sha(raw)
    manifest = encode(index)
    (folder / run.INDEX).write_bytes(manifest)
    with pytest.raises(Invalid, match="fj_measurement"):
        run.run(*args, verify=sha(manifest))
