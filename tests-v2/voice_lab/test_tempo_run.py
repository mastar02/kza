"""AC8. Only artificial signals and doubles. Never open a model or device."""

import inspect
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import tempo_run as t
from experiment import Invalid
from hybrid_run import encode, sha

R = t.rec
N = 29 * 1280
LABEL = "ac8-synthetic-test"


def signal(i=1, samples=N):
    return np.frombuffer(np.full(samples, i / 16, "<f4").tobytes(), dtype="<f4")


@pytest.fixture
def bank(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    indices = {2: "dos", 0: "cero", 3: "tres"}
    data = SimpleNamespace(
        pcm=tuple(signal(i + 1) for i in range(4)), rows=["fixture"], keys=list(indices)
    )
    inputs, calls = {}, []

    def view(profile):
        def render(x):
            n = x.size * 9 // 8 if profile == "expand" else x.size
            y = signal(-int(x[0] * 16), n)
            return y, int(profile == "late")

        return render

    for name in ("late", "expand"):
        monkeypatch.setitem(
            sys.modules, "tempo_" + name, SimpleNamespace(render=view(name))
        )
    for i in indices:
        for p in R.PROFILES:
            y, _ = R.render(data.pcm[i], p)
            inputs[sha(y)] = (i, p)

    def recognize(y):
        key = inputs[sha(y)]
        calls.append(key)
        return indices[key[0]] if key[1] == "neutral" else key[1]

    def compare(rows, readings):
        assert rows == data.rows and list(readings) == [0, 2, 3]
        for i, expected in indices.items():
            assert readings[i] == dict(neutral=expected, expand="expand", late="late")
        return dict(
            production_authorized_by_report=False,
            synthetic_only=True,
            independent_validation=False,
            n=len(rows),
        )

    monkeypatch.setattr(t, "source", lambda _: {"test": True})
    monkeypatch.setattr(t.fa.si, "weights", lambda _: {"weights": True})
    monkeypatch.setattr(t.inputs, "evaluation", lambda _: data)
    monkeypatch.setattr(t.pcm, "inventory", lambda _: indices)
    monkeypatch.setattr(t, "decoder", lambda _: recognize)
    # No native library is loaded in this fixture. The descriptor policy
    # itself is exercised in a separate interpreter below, never in pytest.
    monkeypatch.setattr(t, "_isolated", lambda: True)
    monkeypatch.setattr(t, "comparison", compare)
    monkeypatch.setattr(t.ac5, "sample", lambda n: [n, 3000, 62, 7, 2056])
    monkeypatch.setattr(t.resource, "setrlimit", lambda *_: None)
    pin = t.run(root, LABEL, preflight=True)
    assert not calls and not list(root.iterdir())
    return SimpleNamespace(
        root=root,
        path=root / (LABEL + ".json"),
        indices=indices,
        data=data,
        calls=calls,
        pin=pin,
    )


def test_rotation_mirrored_records_and_blind_verification(bank, monkeypatch):
    f = [
        (0, "neutral"),
        (0, "expand"),
        (0, "late"),
        (2, "expand"),
        (2, "late"),
        (2, "neutral"),
        (3, "late"),
        (3, "neutral"),
        (3, "expand"),
    ]
    stamp = t.run(bank.root, LABEL, signals=bank.pin)
    assert f + f[::-1] == bank.calls
    raw = bank.path.read_bytes()
    assert sha(raw) == stamp
    record = json.loads(raw)
    assert record["signals_sha256"] == bank.pin
    assert record["production_authorized_by_report"] is False
    assert record["independent_validation"] is False
    assert record["synthetic_only"] is True
    assert record["measurements"]["gpu"]["samples"] == 3
    for order in t.tape.PASSES:
        v = record["measurements"]["passes"][order]
        assert v["late"]["limited"] == v["late"]["clips_limited"] == 3
        assert v["expand"]["samples"] == N * 3 * 9 // 8
        assert v["neutral"]["decode_ns"]["n"] == 3
    monkeypatch.setattr(
        t, "decoder", lambda _: pytest.fail("verification opened decoder")
    )
    monkeypatch.setattr(t.ac5, "sample", lambda _: pytest.fail("GPU opened"))
    assert t.run(bank.root, LABEL, signals=bank.pin, verify=stamp) == stamp
    with pytest.raises(Invalid, match="q17_existing"):
        t.run(bank.root, LABEL, signals=bank.pin)


def test_percentile_upper_rank():
    assert R._percentiles(range(103, 0, -1)) == dict(
        n=103, p50=52, p95=98, p99=102, total=5356, maximum=103
    )


def test_import_cannot_start_collection_or_change_descriptors(monkeypatch):
    monkeypatch.setattr(t, "decoder", lambda _: pytest.fail("opened engine"))
    with pytest.raises(Invalid, match="^ac8_process$"):
        t.collect(None, None, None)
    with pytest.raises(Invalid, match="^ac8_process$"):
        t._private_console(None)


@pytest.mark.parametrize("fault", ["worker", "threads", "tasks", "proc", "platform"])
def test_exclusivity_before_duplicating_any_descriptor(monkeypatch, fault):
    checked = []

    def tasks(path):
        checked.append(path)
        if fault == "proc":
            raise OSError("private-proc")
        return range(2 if fault == "tasks" else 1)

    monkeypatch.setattr(t, "__name__", "__main__")
    monkeypatch.setattr(
        t,
        "threading",
        SimpleNamespace(
            current_thread=lambda: object() if fault == "worker" else None,
            main_thread=lambda: None,
            active_count=lambda: 2 if fault == "threads" else 1,
        ),
    )
    monkeypatch.setattr(
        t, "sys", SimpleNamespace(platform="darwin" if fault == "platform" else "linux")
    )
    monkeypatch.setattr(
        t,
        "os",
        SimpleNamespace(
            listdir=tasks, dup=lambda _: pytest.fail("opened a descriptor")
        ),
    )
    with pytest.raises(Invalid, match="^ac8_process$"):
        t._private_console(None)
    if fault in ("tasks", "proc"):
        assert checked == ["/proc/self/task"]
    if fault == "platform":
        assert not checked


@pytest.mark.parametrize("channel", ["stdout", "stderr"])
@pytest.mark.parametrize("bad", ["absent", "closed", "wrapped", "wrong"])
def test_nonstandard_streams_are_rejected_before_flush(monkeypatch, channel, bad):
    def stream(name, fd):
        def number():
            if channel == name and bad == "closed":
                raise ValueError("private-error")
            return fd + int(channel == name and bad == "wrong")

        return SimpleNamespace(
            fileno=number,
            writable=lambda: True,
            flush=lambda: pytest.fail("flushed before checking both streams"),
        )

    console = SimpleNamespace()
    for name, fd in [("stdout", 1), ("stderr", 2)]:
        handle = None if channel == name and bad == "absent" else stream(name, fd)
        setattr(console, name, handle)
        setattr(
            console,
            "__" + name + "__",
            stream(name, fd) if channel == name and bad == "wrapped" else handle,
        )
    monkeypatch.setattr(t, "__name__", "__main__")
    monkeypatch.setattr(t, "_single_native_task", lambda: True)
    monkeypatch.setattr(t, "sys", console)
    with pytest.raises(Invalid, match="^ac8_process$"):
        t._private_console(None)


@pytest.mark.parametrize("bad", ["stat", "fstat", "threads", "changed"])
def test_collect_rechecks_process_before_loading(monkeypatch, bad):
    def denied(*_):
        raise OSError("private-probe")

    fake = SimpleNamespace(**vars(os))
    fake.fstat = lambda _: os.stat(os.devnull)
    console = SimpleNamespace(
        stdout=sys.__stdout__,
        stderr=sys.__stderr__,
        __stdout__=sys.__stdout__,
        __stderr__=sys.__stderr__,
    )
    monkeypatch.setattr(t, "__name__", "__main__")
    monkeypatch.setattr(t, "os", fake)
    monkeypatch.setattr(t, "sys", console)
    monkeypatch.setattr(t, "_single_native_task", lambda: True)
    assert t._isolated()
    if bad in ("stat", "fstat"):
        setattr(fake, bad, denied)
    elif bad == "changed":
        console.stderr = console.stdout
    else:
        monkeypatch.setattr(t, "_single_native_task", lambda: False)
    monkeypatch.setattr(t, "decoder", lambda _: pytest.fail("opened decoder"))
    with pytest.raises(Invalid, match="^ac8_process$"):
        t.collect(None, None, None, console.stderr)


def test_unwrapped_duplicate_is_closed_on_fdopen_failure(monkeypatch):
    closed = []

    def fail(*_, **__):
        raise OSError("private-open")

    monkeypatch.setattr(
        t,
        "os",
        SimpleNamespace(dup=lambda fd: fd + 10, fdopen=fail, close=closed.append),
    )
    with pytest.raises(OSError):
        t._save(None, 2)
    assert closed == [12]


def test_empty_verify_pin_cannot_fall_through_to_collection(bank, monkeypatch, capsys):
    monkeypatch.setattr(t, "collect", lambda *_: pytest.fail("unexpected inference"))
    assert t.main([str(bank.root), LABEL, "--signals", bank.pin, "--verify", ""]) == 1
    assert capsys.readouterr() == ("", "q17_private\n")
    assert not bank.path.exists()


def _child(*args):
    # A fresh interpreter is the only owner of these descriptors.
    return subprocess.run(
        [sys.executable, "-B", "-c", *args],
        cwd=Path(t.__file__).resolve().parent,
        env={"PYTHONNOUSERSITE": "1", **dict.fromkeys(t.THREADS, "1")},
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=30,
    )


@pytest.mark.parametrize("fd", [1, 2])
@pytest.mark.parametrize("mode", ["--preflight", "--signals=bad", "--verify="])
def test_closed_descriptor_at_interpreter_start_never_writes_to_stdout(fd, mode):
    child = _child(
        "import os, sys; os.close(int(sys.argv[1])); "
        "os.execv(sys.executable, [sys.executable, '-B', 'tempo_run.py', '.', 'invalid', sys.argv[2]])",
        str(fd),
        mode,
    )
    assert child.returncode == 1
    assert child.stdout == ""
    assert child.stderr == ("ac8_process\n" if fd == 1 else "")


def _native_double():
    """Executed only in the dedicated test process."""
    import atexit
    import logging
    import os
    import sys
    import threading
    from types import SimpleNamespace

    import tempo_run as run

    log = logging.getLogger("fixture")
    log.addHandler(logging.StreamHandler())

    def noise(tag):
        print(tag)
        print(tag, file=sys.stderr)
        log.error(tag)
        os.write(1, tag.encode())
        os.write(2, tag.encode())

    def recognize(_):
        noise("private-decode")
        if sys.argv[1] == "failure":
            raise run.Invalid("ac8_identity")

    def decoder(_):
        noise("private-load")
        if sys.argv[1] == "exit":
            raise SystemExit("private-exit")
        return recognize

    def acquire(_, __, read, progress):
        print("forward 0", file=progress, flush=True)
        read(None)
        return [], []

    def report(*_):
        noise("private-after")
        return b"synthetic"

    original = run._private_console

    def checked(stack):
        output, progress = original(stack)
        assert not os.get_inheritable(output.fileno())
        assert not os.get_inheritable(progress.fileno())
        return output, progress

    # Only this short-lived process owns its descriptors. Model successful
    # Linux task enumeration on a Mac, but exercise the real fds on both.
    if sys.platform != "linux":
        run._single_native_task = lambda: True
    run.__name__ = "__main__"
    run.decoder = decoder
    run.acquire = acquire
    run._private_console = checked
    run.source = lambda _: {}
    run.fa.si.weights = lambda _: {}
    run.inputs.evaluation = lambda _: SimpleNamespace(rows=(), keys=())
    run.pcm.inventory = lambda _: {}
    run.rec.fingerprint = lambda *_: "a" * 64
    run.report = report
    args = [sys.argv[2], "ac8-synthetic-fixture", "--signals", "a" * 64]
    if sys.argv[1] == "read_only":
        with open(os.devnull, "rb") as source:
            os.dup2(source.fileno(), 1)
        sys.exit(run.main(args))
    if sys.argv[1] == "partial_redirect":
        dup2 = os.dup2

        def partial(source, dest):
            if dest == 2:
                raise OSError("private-dup2")
            return dup2(source, dest)

        os.dup2 = partial
        sys.exit(run.main(args))
    if sys.argv[1] == "busy":
        release = threading.Event()

        def independent():
            release.wait()
            os.write(1, b"other-thread\n")

        worker = threading.Thread(target=independent)
        worker.start()
        try:
            result = run.main(args)
        finally:
            release.set()
            worker.join()
        sys.exit(result)
    atexit.register(noise, "private-shutdown")
    sys.exit(run.main(args))


@pytest.mark.parametrize(
    "case,code,output,progress",
    [
        ("warning", 0, sha(b"synthetic") + "\n", "forward 0\n"),
        ("read_only", 1, "", "ac8_process\n"),
        ("partial_redirect", 1, "", "ac8_process\n"),
        ("failure", 1, "", "forward 0\nac8_identity\n"),
        ("exit", 1, "", "ac8_failed\n"),
        ("busy", 1, "other-thread\n", "ac8_process\n"),
    ],
)
def test_native_and_cached_logging_remain_private_until_process_exit(
    case, code, output, progress, tmp_path
):
    child = _child(
        inspect.getsource(_native_double) + "\n_native_double()",
        case,
        str(tmp_path.resolve()),
    )
    assert bool(list(tmp_path.iterdir())) == (code == 0)
    assert child.returncode == code
    assert child.stdout == output
    assert child.stderr == progress


@pytest.mark.parametrize(
    "col,bad,code",
    [
        (0, False, "ac8_schedule"),
        (0, 2, "ac8_schedule"),
        (1, "peak", "ac8_schedule"),
        (2, N + 1, "ac8_length"),
        (2, float(N), "ac8_length"),
        (3, True, "ac8_length"),
        (3, -1, "ac8_length"),
        (3, 1, "ac8_length"),
        (4, "0" * 63, "ac8_digest"),
        (4, "0" * 64, "ac8_repeat"),
        (5, "otro", "ac8_identity"),
        (5, False, "ac8_text"),
        (5, "\0", "ac8_text"),
        (5, "ñ" * 2049, "ac8_text"),
        (6, 0, "ac5_measurement"),
        (7, False, "ac5_measurement"),
        (8, -3, "ac5_measurement"),
    ],
)
def test_tampered_measurement_even_after_resigning(bank, col, bad, code):
    t.run(bank.root, LABEL, signals=bank.pin)
    doc = json.loads(bank.path.read_bytes())
    doc["observations"]["forward"][0][col] = bad
    raw = encode(doc)
    bank.path.write_bytes(raw)
    with pytest.raises(Invalid, match=code):
        t.run(bank.root, LABEL, signals=bank.pin, verify=sha(raw))


@pytest.mark.parametrize(
    "fault,code",
    [
        ("reuse", "ac8_signals"),
        ("inverted", "ac8_schedule"),
        ("missing", "ac8_size"),
        ("changed", "ac8_repeat"),
        ("counts", "ac8_recompute"),
        ("report", "ac8_recompute"),
        ("wall", "ac8_usage"),
        ("cpu", "ac8_usage"),
        ("sensor", "ac5_samples"),
        ("too_hot", "fa1_gpu_budget"),
        ("pass", "ac8_passes"),
        ("row", "ac8_row"),
    ],
)
def test_anomalies(bank, fault, code):
    t.run(bank.root, LABEL, signals=bank.pin)
    d = json.loads(bank.path.read_bytes())
    f = d["observations"]["forward"]
    r = d["observations"]["reverse"]
    if fault == "reuse":
        r[-2][4] = f[1][4] = f[0][4]
    elif fault == "inverted":
        r.reverse()
    elif fault == "changed":
        r[-2][5] = "sin coincidencia"
    elif fault == "missing":
        f.pop()
    elif fault == "counts":
        d["measurements"]["passes"]["forward"]["expand"]["limited"] = 42
    elif fault == "report":
        d["production_authorized_by_report"] = True
    elif fault == "wall":
        d["usage"]["wall_ns"] = d["usage"]["load_ns"]
    elif fault == "cpu":
        d["usage"]["process_ns"] = 1
        r[0][8] = 2
    elif fault == "sensor":
        d["samples"].pop()
    elif fault == "too_hot":
        d["samples"][1][2] = 80
    elif fault == "pass":
        d["observations"]["other"] = []
    elif fault == "row":
        f[1].append("extra")
    else:
        pytest.fail()
    raw = encode(d)
    bank.path.write_bytes(raw)
    with pytest.raises(Invalid, match=code):
        t.run(bank.root, LABEL, signals=bank.pin, verify=sha(raw))


@pytest.mark.parametrize(
    "how,expected",
    [
        ("gpu", "ac8_failed"),
        ("approval", "ac8_verdict"),
        ("claims", "ac8_verdict"),
        ("profile", "ac8_profile"),
        ("suffix", "ac8_failed"),
        ("late", "ac8_copy"),
        ("error", "ac8_failed"),
        ("foreign", "ac8_target"),
        ("prior", "ac8_signals"),
        ("mode", "ac8_mode"),
        ("changed", "ac8_drift"),
        ("keys", "ac8_failed"),
    ],
)
def test_closed_and_opaque_failure(bank, monkeypatch, capsys, how, expected):
    a = [str(bank.root), LABEL, "--signals", bank.pin]

    def boom(*_):
        print("private-canary")
        print("private-canary", file=sys.stderr)
        raise SystemExit("private-canary")

    if how == "gpu":
        monkeypatch.setattr(t, "decoder", boom)
    if how == "approval":
        monkeypatch.setattr(
            t,
            "comparison",
            lambda *_: dict(
                production_authorized_by_report=True,
                synthetic_only=True,
                independent_validation=False,
            ),
        )
    if how == "claims":
        monkeypatch.setattr(
            t,
            "comparison",
            lambda *_: dict(production_authorized_by_report=False, synthetic_only=True),
        )
    if how == "profile":
        monkeypatch.setattr(R, "schedule", lambda *_: [(0, "private-canary")])
    if how == "suffix":

        def contaminated(*_):
            raise Invalid("ac8_profile/private-canary")

        monkeypatch.setattr(t, "decoder", contaminated)
    if how == "late":
        monkeypatch.setattr(sys.modules["tempo_late"], "render", lambda x: (x, 0))
    if how == "error":

        def invalid(*_):
            raise Invalid("ac8_signals", "private-canary")

        monkeypatch.setattr(t, "decoder", invalid)
    if how == "changed":
        n = iter((1, 2))
        monkeypatch.setattr(t, "source", lambda _: next(n))
    if how == "keys":

        def invalid_inventory(_):
            raise Invalid("ac5_keys")

        monkeypatch.setattr(t.pcm, "inventory", invalid_inventory)
    if how == "foreign":
        a[1] = "../" + LABEL
    if how == "prior":
        a[-1] = "0" * 64
    if how == "mode":
        a += ["--preflight"]
    assert t.main(a) == 1
    out, err = capsys.readouterr()
    lines = err.splitlines()
    assert lines[:-1] in ([], ["forward 0"])
    assert out == "" and lines[-1] == expected
    assert not list(bank.root.iterdir())
    if how in ("foreign", "mode", "prior", "late", "profile", "suffix"):
        assert not bank.calls


@pytest.mark.parametrize(
    "flag",
    ["production_authorized_by_report", "synthetic_only", "independent_validation"],
)
@pytest.mark.parametrize("fault", ["missing", "opposite", "integer"])
def test_independent_verdict_guards(bank, monkeypatch, flag, fault):
    flags = dict(
        production_authorized_by_report=False,
        synthetic_only=True,
        independent_validation=False,
    )
    if fault == "missing":
        del flags[flag]
    elif fault == "opposite":
        flags[flag] = not flags[flag]
    else:
        flags[flag] = int(flags[flag])
    monkeypatch.setattr(t, "comparison", lambda *_: flags)
    with pytest.raises(Invalid, match="^ac8_verdict$"):
        t.run(bank.root, LABEL, signals=bank.pin)
    assert not bank.path.exists()


@pytest.mark.parametrize("kind", ["missing", "lying", "subclass"])
def test_verdict_only_accepts_a_plain_dictionary(bank, monkeypatch, kind):
    class Disguised(dict):
        def get(self, key, *_):
            return key == "synthetic_only"

    value = None
    if kind == "lying":
        value = Disguised(production_authorized_by_report=True)
    elif kind == "subclass":
        value = Disguised(
            production_authorized_by_report=False,
            synthetic_only=True,
            independent_validation=False,
        )
        assert all(value[k] is value.get(k) for k in value)
    monkeypatch.setattr(t, "comparison", lambda *_: value)
    with pytest.raises(Invalid, match="^ac8_verdict$"):
        t.run(bank.root, LABEL, signals=bank.pin)
    assert not bank.path.exists()


@pytest.mark.parametrize("which", ["original", "closing"])
def test_closing_rechecks_both_pcm_inventories_with_unchanged_keys(
    bank, monkeypatch, which
):
    opening = bank.data
    opening.keys = t.inputs._keys(opening.pcm)
    closing = SimpleNamespace(**vars(opening))
    loads = iter([opening, closing])
    monkeypatch.setattr(t.inputs, "evaluation", lambda _: next(loads))
    compare = t.comparison

    def changed(*args):
        victim = opening if which == "original" else closing
        victim.pcm = (signal(9), *victim.pcm[1:])
        assert opening.keys == closing.keys
        return compare(*args)

    def inventory(data):
        if t.inputs._keys(data.pcm) != data.keys:
            raise Invalid("ac5_keys")
        return bank.indices

    monkeypatch.setattr(t, "comparison", changed)
    monkeypatch.setattr(t.pcm, "inventory", inventory)
    with pytest.raises(Invalid, match="^ac5_keys$"):
        t.run(bank.root, LABEL, signals=bank.pin)
    assert not bank.path.exists()


def test_verify_requires_recomputable_pcm(bank, monkeypatch):
    digest = t.run(bank.root, LABEL, signals=bank.pin)
    monkeypatch.setattr(sys.modules["tempo_late"], "render", lambda x: (signal(1), 0))
    with pytest.raises(Invalid, match="ac8_signals"):
        t.run(bank.root, LABEL, signals=bank.pin, verify=digest)


@pytest.mark.parametrize(
    "fault,code",
    [
        ("mutable", "ac8_pcm"),
        ("negative_zero", "ac8_pcm"),
        ("short", "ac8_length"),
        ("misaligned", "ac8_pcm"),
        ("aligned_offset", "ac8_pcm"),
        ("aligned_prefix", "ac8_pcm"),
        ("out_of_range", "invalid_input_pcm"),
        ("rounding", "not_pcm16"),
    ],
)
def test_worker_signal_is_canonical_before_any_inference(
    bank, monkeypatch, capsys, fault, code
):
    raw = signal().copy()
    if fault == "negative_zero":
        raw[0] = -0.0
    elif fault == "out_of_range":
        raw[0] = 1.0
    elif fault == "rounding":
        raw[0] = 0.1
    elif fault == "short":
        raw = raw[1:]
    if fault == "misaligned":
        raw = np.frombuffer(b"\0" + raw.tobytes(), "<f4", offset=1)
        assert not raw.flags.aligned
    elif fault in ("aligned_offset", "aligned_prefix"):
        offset = 4 if fault == "aligned_offset" else 0
        raw = np.frombuffer(
            bytes(offset) + raw.tobytes() + bytes(4 - offset),
            "<f4",
            count=N,
            offset=offset,
        )
        assert raw.flags.aligned and raw.flags.c_contiguous and not raw.flags.writeable
        assert type(raw.base) is bytes and len(raw.base) == raw.nbytes + 4
        assert raw.tobytes() == signal().tobytes()
    elif fault != "mutable":
        raw = np.frombuffer(raw.tobytes(), "<f4")
    monkeypatch.setattr(sys.modules["tempo_late"], "render", lambda x: (raw, 0))
    with pytest.raises(Invalid, match=f"^{code}$"):
        t.run(bank.root, LABEL, signals=bank.pin)
    assert t.main([str(bank.root), LABEL, "--signals", bank.pin]) == 1
    out, err = capsys.readouterr()
    # Lower-layer signal checks stay internal. Only AC8 diagnoses cross the CLI.
    expected = "ac8_failed" if fault in ("out_of_range", "rounding") else code
    assert out == "" and err == expected + "\n"
    assert not bank.calls and not bank.path.exists()
