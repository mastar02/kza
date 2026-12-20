"""FT69 protocol exercises from sealed fake S16 clips and deterministic workers."""

import logging
from pathlib import Path
from types import SimpleNamespace as Obj

import numpy as np
import pytest

import delivery_phase_run as run
from experiment import Invalid
from hybrid_run import encode, sha


@pytest.fixture
def lab(monkeypatch, tmp_path):
    root = tmp_path.resolve()
    root.chmod(0o700)
    binary = root / "verifier"
    binary.write_bytes(b"binary")
    binary.chmod(0o700)
    cases, ledger, base, items, views = {}, {}, {}, {}, {}
    body = bytearray()
    waves, pairs = [], []
    for i in range(5):
        k = f"tune-0-{i:03}-0"
        count = (2 + i) * 1280
        native = (np.arange(count, dtype="<f4") / np.float32(32768)).tobytes()
        body += (
            bytes([len(k)]) + k.encode("ascii") + count.to_bytes(4, "little") + native
        )
        cases[k] = dict(request=i < 2)
        ledger[k] = dict(key=sha(native))
        items[k] = dict(trace=dict(unrepresentable=[]))
        base[k] = {}
        views[k] = {
            name: np.frombuffer(bytes(4 * n) + native, dtype="<f4")
            for name, n in zip(run.phase.NAMES, (0, 80, 2560, 2640), strict=True)
        }
        waves.append([k, [(name, sha(p.base)) for name, p in views[k].items()]])
        pad = bytes(20480)
        pairs.append([k, sha(native), count, sha(pad + native + pad)])
    h = Obj(
        root=root,
        pin=sha(b"binary"),
        binary=binary,
        raw=bytes(body),
        pairs=pairs,
        cmd=[],
        cuda=[],
        calls=[],
        fault=None,
        data=(cases, ledger, base, items, views),
        revision="X",
        stamp=run.router._stamp(binary),
    )
    for name, value in dict(
        NATIVE=sha(body),
        PADDED=sha(encode(pairs)),
        PHASE=sha(encode(waves)),
        N=len(views),
        SIZE=len(body),
    ).items():
        monkeypatch.setattr(run, name, value)

    def signature(root, bin, pin):
        assert bin == binary and pin == h.pin
        return (root.stat(), {}, h.stamp), dict(
            pilot=False, identity=dict(git=h.revision)
        )

    monkeypatch.setattr(run, "_metadata", signature)
    monkeypatch.setattr(run.phase, "load", lambda root: h.data)

    def invoke(argv, **args):
        assert argv == [
            str(binary),
            "--ignored",
            "--exact",
            run.TEST,
            "--test-threads=1",
            "--quiet",
        ]
        d = args["cwd"]
        assert args["env"] == run.acquisition.environment(h.root, d, run.NATIVE)
        assert not args["env"]["CUDA_VISIBLE_DEVICES"] and args["stdin"] == -3
        assert d.parent == Path("/tmp").resolve() and d.name.startswith("fj1-")
        assert (d / "input.bin").read_bytes() == h.raw and len(list(d.iterdir())) == 1
        assert args["umask"] == 0o077 and args["start_new_session"]
        h.cmd.append(d)
        rows = []
        for reverse in (False, True):
            for i, (k, key, n, pad) in enumerate(pairs[::-1] if reverse else pairs):
                rows.append(
                    dict(
                        id=k,
                        reverse=reverse,
                        pcm_sha256=key,
                        padded_sha256=pad,
                        samples=n,
                        text="" if i == 2 else "Luz",
                        load_ns=200 + reverse,
                        warmup_ns=100,
                        elapsed_ns=5,
                    )
                )
        if h.fault == "stamp":
            (d / "input.bin").write_bytes(b"changed")
        if h.fault == "source":
            h.revision = "Y"
        if h.fault == "order":
            rows[-1], rows[-2] = rows[-2], rows[-1]
        if h.fault == "missing":
            rows.pop()
        if h.fault == "extra":
            (d / "extra").touch()
        if h.fault == "wronghash":
            rows[0]["padded_sha256"] = rows[0]["pcm_sha256"]
        if h.fault == "warmup":
            rows[2]["warmup_ns"] += 1
        if h.fault == "duration":
            rows[1]["elapsed_ns"] = True
        if h.fault == "long":
            rows[1]["elapsed_ns"] = 10**16
        if h.fault == "count":
            rows[1]["samples"] += 5120
        if h.fault == "quiet":
            rows[1]["text"] = "\x00"
        if h.fault == "side":
            rows[-1]["reverse"] = 1
        run.stage.publish(d / "receipts.jsonl", b"".join(encode(r) for r in rows))
        return Obj(
            returncode=int(h.fault == "rc"),
            stdout=b"test result: ok. 1 passed; 0 failed;\n",
            stderr=b"bad" if h.fault == "stderr" else b"",
        )

    monkeypatch.setattr(
        run,
        "subprocess",
        Obj(run=invoke, DEVNULL=-3, TimeoutExpired=run.subprocess.TimeoutExpired),
    )
    monkeypatch.setattr(
        run,
        "resource",
        Obj(
            RUSAGE_CHILDREN=-1,
            getrusage=lambda _: Obj(ru_maxrss=95000, ru_utime=1.0, ru_stime=1.0),
        ),
    )

    async def capture(root, jobs):
        h.cuda.append([(k, n) for k, n, _ in jobs])
        return dict(plan=h.cuda[-1])

    def verify(jobs, observed, identity):
        assert encode(observed) == encode(dict(plan=[(k, n) for k, n, _ in jobs]))
        assert identity == dict(git=h.revision)
        rs = {}
        for k, n, _ in jobs:
            rs.setdefault(k, {})[n] = dict(text=n if k != pairs[0][0] else "")
        return rs, dict(count=len(jobs))

    monkeypatch.setattr(run.phase, "capture", capture)
    monkeypatch.setattr(run.phase, "verify", verify)
    monkeypatch.setattr(
        run.router, "_target", lambda binary, pin: (h.revision, h.stamp)
    )

    def routing(binary, stamp, texts, sequence):
        h.calls.append(sequence)
        return [
            (q, dict(key=q, vote=h.fault == "unstable" and len(h.calls) > 1))
            for q in sequence
        ]

    def report(c, ledger, b, i, reads, outcomes):
        assert (c, ledger, b, i) == h.data[:4]
        assert list(reads) == list(run.ORDERS)
        assert all(list(s) == list(c) for s in reads.values())
        assert all(
            list(x) == [*run.phase.NAMES, "parakeet"]
            for s in reads.values()
            for x in s.values()
        )
        assert set(outcomes) == {
            run.router.key(n) for n in (*run.phase.NAMES, "", "Luz")
        }
        return dict(n=len(c))

    monkeypatch.setattr(run.router, "_run", routing)
    monkeypatch.setattr(run.scoring, "report", report)
    h.args = h.root, h.binary, h.pin
    return h


def test_preflight_both_readers_and_report(lab):
    h = lab
    seals = []
    for name in ("verifier", "turbo", "report"):
        kw = dict(join=(h.binary, h.pin, *seals)) if name == "report" else {}
        ready = run.run(*h.args, name, preflight=True, **kw)
        seal = run.run(*h.args, name, **kw)
        folder = run._folder(h.root, name)
        index = run.source._load_pass(run.stage.locked(folder / run.INDEX, seal))
        index.pop("outputs")
        assert sha(encode(index)) == ready
        assert run.run(*h.args, name, verify=seal, **kw) == seal
        with pytest.raises(Invalid, match="ft69_new"):
            run.run(*h.args, name, **kw)
        with pytest.raises(Invalid):
            run.run(*h.args, name, verify="0" * 64, **kw)
        seals.append(seal)
    assert len(set(seals)) == 3
    assert len(h.cmd) == 1 and not h.cmd[0].exists()
    assert len(h.cuda) == 2 and h.cuda[0] == h.cuda[1][::-1]
    assert h.cuda[0][:5] == [(h.pairs[0][0], s) for s in run.phase.NAMES] + [
        (h.pairs[1][0], "left5")
    ]
    assert (
        len(h.calls) == 4
        and h.calls[0] == h.calls[1][::-1] == h.calls[2] == h.calls[3][::-1]
    )


@pytest.mark.parametrize("previous", [logging.NOTSET, 17, logging.CRITICAL, 57])
@pytest.mark.parametrize(
    "error, code, stderr",
    [
        (None, 0, ""),
        (Invalid("opaque"), 1, "ft69_invalid\n"),
        (RuntimeError("opaque"), 1, "ft69_failed\n"),
        (run.subprocess.TimeoutExpired("opaque", 5), 1, "ft69_timeout\n"),
        (KeyboardInterrupt(), 130, ""),
    ],
)
def test_main_restores_logging(
    previous, error, code, stderr, monkeypatch, caplog, capsys
):
    seen = []
    pin = "a" * 64

    def invoke(*args, **kwargs):
        seen.append(logging.root.manager.disable)
        logging.getLogger(__name__).critical("opaque")
        if error is not None:
            raise error
        return pin

    monkeypatch.setattr(run, "run", invoke)
    saved = logging.root.manager.disable
    try:
        logging.disable(previous)
        assert run.main(["root", "binary", pin, "verifier"]) == code
        assert seen == [max(previous, logging.CRITICAL)]
        assert not caplog.records
        assert capsys.readouterr() == (pin + "\n" if code == 0 else "", stderr)
        assert logging.root.manager.disable == previous
    finally:
        logging.disable(saved)


@pytest.mark.parametrize(
    "fault",
    "rc stamp source order missing extra wronghash warmup duration long count quiet side stderr".split(),
)
def test_bad_response_never_publishes(lab, fault, capsys):
    h = lab
    h.fault = fault
    assert run.main([str(v) for v in h.args] + ["verifier"]) == 1
    assert capsys.readouterr() == ("", "ft69_invalid\n")
    assert len(h.cmd) == 1 and not h.cmd[0].exists()
    assert not run._folder(h.root, "verifier").exists()


@pytest.mark.parametrize("fault", "labels order ledger changed".split())
def test_changed_wave_before_either_worker(lab, fault):
    h = lab
    k = h.pairs[0][0]
    area = h.data[-1]
    if fault == "labels":
        area[k].pop("native")
    if fault == "order":
        area[k] = area.pop(k)
    if fault == "ledger":
        h.data[1][k]["key"] = "0" * 64
    if fault == "changed":
        area[k]["left5"] = area[k]["native"]
    for mode in ("turbo", "verifier"):
        with pytest.raises(Invalid):
            run.run(*h.args, mode)
    assert not h.cmd and not h.cuda


def test_cannot_swap_or_relabel_prior_passes_or_ignore_route_drift(lab):
    h = lab
    left, right = [run.run(*h.args, n) for n in ("verifier", "turbo")]
    with pytest.raises(Invalid):
        run.run(*h.args, "report", join=(h.binary, h.pin, right, left))
    with pytest.raises(Invalid):
        run.run(*h.args, "report")
    with pytest.raises(Invalid):
        run.run(*h.args, "turbo", join=(h.binary, h.pin, left, right))
    assert not h.calls
    h.fault = "unstable"
    with pytest.raises(Invalid, match="ft69_repeat"):
        run.run(*h.args, "report", join=(h.binary, h.pin, left, right))
    assert not run._folder(h.root, "report").exists()
