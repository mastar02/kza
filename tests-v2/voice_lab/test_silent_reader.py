"""CP289. Synthetic handoff and opaque failures without models."""

from types import SimpleNamespace

import pytest

from experiment import Invalid
from hybrid_run import encode
import silent_reader as stage
import test_silent_cost as costs


@pytest.fixture
def scene(tmp_path, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    pcm, results = costs._batch()
    return (tmp_path.resolve(), pcm, "base", 500, "forward"), results[500, "forward"]


def test_handoff_preserves_identity_and_order(scene, monkeypatch):
    call, sample = scene

    def fresh(root, raw, arm, width, order):
        assert (root, arm, width, order) == (call[0], *call[2:])
        assert raw == tuple((k, x.tobytes()) for k, x in call[1].items())
        assert all(type(t[1]) is bytes for t in raw)
        return encode(sample)

    monkeypatch.setattr(stage, "_fresh", fresh)
    assert stage.acquire(*call) == sample


@pytest.mark.parametrize("bad", [None, [], False, "bad", b"", b"{}\n", b"0" * 1048577])
def test_invalid_worker_output_is_closed(scene, monkeypatch, bad):
    call, _ = scene
    monkeypatch.setattr(stage, "_fresh", lambda *a: bad)
    with pytest.raises(Invalid, match="^cp289_read$") as info:
        stage.acquire(*call)
    assert info.value.__context__ is None


@pytest.mark.parametrize(
    "what", ["reverse", "key", "extra", "duplicate", "newline", "missing", "crash"]
)
def test_noncanonical_and_partial_handoffs_never_score(scene, monkeypatch, what):
    call, sample = scene

    def fresh(*a):
        if what == "crash":
            raise OSError("internal")
        if what == "reverse":
            sample["rows"].reverse()
        if what == "key":
            sample["rows"][0]["key"] = "0" * 64
        if what == "extra":
            sample["other"] = 0
        if what == "duplicate":
            sample["rows"][2] = sample["rows"][0]
        if what == "missing":
            sample["rows"].pop()
        return encode(sample) + (b"\n" if what == "newline" else b"")

    monkeypatch.setattr(stage, "_fresh", fresh)
    with pytest.raises(Invalid, match="^cp289_read$") as info:
        stage.acquire(*call)
    assert info.value.__context__ is None


@pytest.mark.parametrize(
    "change", ["short", "device", "name", "threads", "width", "order", "flag"]
)
def test_reject_before_starting_worker(scene, monkeypatch, change):
    call, _ = scene
    call = list(call)

    def stop(*a):
        pytest.fail("unexpected process")

    monkeypatch.setattr(stage, "_fresh", stop)
    if change == "short":
        call[1].popitem()
    if change == "device":
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    if change == "name":
        call[2] = "../base"
    if change == "threads":
        call[3] = 4
    if change == "width":
        call[3] = 500.0
    if change == "order":
        call[-1] = "Reverse"
    if change == "flag":
        call[3] = True
    with pytest.raises(Invalid, match="^cp289_args$"):
        stage.acquire(*call)


@pytest.mark.parametrize("outcome", ["timeout", "hang", "error", "ok", "broken"])
def test_reap_a_failed_child_without_a_second_attempt(scene, monkeypatch, outcome):
    call, _ = scene
    steps = []

    class Pipe:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def close(self):
            steps.append("close")

        def poll(self, n):
            return outcome != "timeout" and n == 300

        def recv_bytes(self, n):
            if outcome == "broken":
                raise EOFError()
            return b"ok"

    class Proc:
        def __init__(self, target, args):
            assert target is stage._child and args[2] == ()
            self.exitcode = None

        def start(self):
            steps.append("start")

        def join(self, timeout=None):
            if outcome != "hang" and self.exitcode is None:
                self.exitcode = int(outcome != "ok")
            steps.append("join")

        def is_alive(self):
            return self.exitcode is None

        def kill(self):
            self.exitcode = -9
            steps.append("kill")

        def close(self):
            steps.append("process_closed")

    def create(mode):
        assert mode == "spawn"
        return SimpleNamespace(Pipe=lambda duplex: (Pipe(), Pipe()), Process=Proc)

    monkeypatch.setattr(stage, "get_context", create)
    args = call[0], (), *call[2:]
    if outcome == "ok":
        assert stage._fresh(*args) == b"ok"
    else:
        with pytest.raises(EOFError if outcome == "broken" else Invalid):
            stage._fresh(*args)
    assert steps.count("start") == 1 and steps[-1] == "process_closed"
    assert steps.count("kill") == int(outcome in ("hang", "timeout", "broken"))
    assert "join" in steps
