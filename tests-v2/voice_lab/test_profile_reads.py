"""AC7. Synthetic primary score ledger. No GPU or house services."""

from types import SimpleNamespace as NS

import pytest

import profile_reads as r
from experiment import Invalid
from hybrid_run import encode, sha
from phase_repeat_inputs import parse


@pytest.fixture
def pack(monkeypatch):
    def sample(k):
        return [k, 4096, 63, 50, 2048]

    indices = {0: "uno", 1: "dos"}
    src = (object(), object())
    data = NS(pcm=src)

    # A different byte string per clip and profile, frozen ahead of the call.
    def transform(x, level, profile):
        assert level == "native"
        key = next(i for i, y in enumerate(src) if x is y)
        return bytes([key, r.PROFILES.index(profile)])

    monkeypatch.setattr(r.pcm, "variant", transform)
    texts = {
        i: {"native": {p: f"{indices[i]} {p}" for p in r.PROFILES}} for i in indices
    }
    digests = {
        i: {"native": {p: sha(transform(x, "native", p)) for p in r.PROFILES}}
        for i, x in enumerate(src)
    }
    dataset = (data, indices, digests, {}, texts)
    monkeypatch.setattr(r.ac5, "sample", sample)
    state = []

    def invoke(x):
        state.append(x)
        i, j = x
        obs = dict(
            text=texts[i]["native"][r.PROFILES[j]],
            avg_logprob=-0.25,
            compression_ratio=1.0,
            no_speech_prob=0.0,
        )
        return obs, dict(wall_ms=1.5 + len(state), worker_ms=1, cpu_ms=1.0)

    usage = dict(
        load_ns=10**6, total_ns=200 * 10**6, process_ns=30 * 10**6, peak_rss_kib=1
    )
    return dataset, invoke, state, usage


def obtain(pack):
    dataset, call, state, usage = pack
    runs, samples = r.acquire(dataset, call)
    return dataset, runs, samples, usage


def test_forward_and_reverse_accept_timing_variance_but_return_forward_only(pack):
    args = obtain(pack)
    dataset, runs, samples, _ = args
    obs, raw = r.readout({"git": "synthetic"}, *args)
    assert len(pack[2]) == 12 and pack[2][:6] == pack[2][6:][::-1]
    assert [v[0] for v in samples] == [0, 10, 12]
    assert runs["forward"][0][-1] != runs["reverse"][-1][-1]
    assert obs[0]["neutral"]["timing"]["wall_ms"] == 2.5
    assert r.restore(raw, {"git": "synthetic"}, dataset) == obs
    assert parse(raw)["production_authorized_by_report"] is False


@pytest.mark.parametrize(
    "fault",
    [
        "order",
        "missing",
        "repeat",
        "bool",
        "profile",
        "digest",
        "length",
        "text",
        "float",
        "score",
        "negative",
        "probability",
        "type",
        "extra",
        "wall",
        "cpu",
        "worker",
        "nan",
        "arm",
    ],
)
def test_evidence_rejected_before_export(pack, fault):
    args = obtain(pack)
    rows = args[1]["reverse"]
    row = rows[-1]
    obs, t = row[-2:]
    if fault == "order":
        rows.reverse()
    if fault == "missing":
        rows.pop()
    if fault == "repeat":
        rows.append(row)
    if fault == "bool":
        row[0] = False
    if fault == "profile":
        row[1] = "other"
    if fault == "digest":
        row[2] = rows[0][2]
    if fault == "length":
        row.append("extra")
    if fault == "text":
        obs["text"] = "otro"
    if fault == "float":
        obs["avg_logprob"] = -0.2
    if fault == "score":
        obs["avg_logprob"] = -0.5
    if fault == "negative":
        obs["compression_ratio"] = -0.5
    if fault == "probability":
        obs["no_speech_prob"] = 1.25
    if fault == "type":
        obs["no_speech_prob"] = True
    if fault == "extra":
        obs["other"] = "unexpected"
    if fault == "wall":
        t["wall_ms"] = 0.0
    if fault == "cpu":
        t["cpu_ms"] = 0.0
    if fault == "worker":
        t["worker_ms"] = 100
    if fault == "nan":
        t["cpu_ms"] = float("nan")
    if fault == "arm":
        args[1]["third"] = rows
    with pytest.raises(Invalid):
        r.validate(*args)


@pytest.mark.parametrize(
    "field", ["load_ns", "total_ns", "process_ns", "peak_rss_kib", "extra"]
)
def test_inconsistent_totals(pack, field):
    args = obtain(pack)
    args[3][field] = {"load_ns": 150 * 10**6, "total_ns": 1, "process_ns": 10**6}.get(
        field, True
    )
    with pytest.raises(Invalid):
        r.validate(*args)


@pytest.mark.parametrize(
    "index,value", [(0, 1), (1, 1349), (2, 79), (3, 101), (4, True)]
)
def test_telemetry_is_not_optional(pack, index, value):
    args = obtain(pack)
    args[2][0][index] = value
    with pytest.raises(Invalid):
        r.validate(*args)


@pytest.mark.parametrize("fault", ["digest", "text", "profile"])
def test_bad_input_cannot_be_replayed_as_a_match(pack, fault):
    data, call, state, _ = pack
    if fault == "text":

        def wrong(x):
            obs, t = call(x)
            obs["text"] = "different"
            return obs, t

        with pytest.raises(Invalid, match="ac7_turbo"):
            r.acquire(data, wrong)
        assert len(state) == 1
    elif fault == "digest":
        data[2][0]["native"]["neutral"] = "bad"
        with pytest.raises(Invalid, match="ac7_pcm"):
            r.acquire(data, call)
        assert not state
    else:
        with pytest.raises(Invalid, match="ac7_order"):
            r.order({0: ""}, "unknown")


@pytest.mark.parametrize(
    "field",
    [
        "production_authorized_by_report",
        "measurements",
        "configuration",
        "source",
        "schema",
    ],
)
def test_resealed_result_is_recomputed(pack, field):
    args = obtain(pack)
    _, raw = r.readout({}, *args)
    d = parse(raw)
    d[field] = True
    with pytest.raises(Invalid, match="^ac7_recompute$"):
        r.restore(encode(d), {}, args[0])


def test_opaque_cli_failure_even_when_producer_fails(monkeypatch, capsys):
    called = []
    monkeypatch.setattr(r.resource, "setrlimit", lambda *args: called.append(args))

    def fail(*args):
        raise RuntimeError("text must not leak")

    monkeypatch.setattr(r, "run", fail)
    assert r.main(["/tmp", "ignored"]) == 2
    assert called == [(r.resource.RLIMIT_CORE, (0, 0))]
    assert capsys.readouterr() == ("", "ac7_invalid\n")


@pytest.fixture
def lab(pack, tmp_path, monkeypatch):
    """Exercise run, the real AC5 close_inputs, and publication without a model."""
    root = tmp_path.resolve()
    dataset, call, calls, _ = pack
    data, indices = dataset[:2]
    data.keys, data.rows = ("a", "b"), ()
    out = root / "ac7-turbo-fixture.json"
    predecessor = b"synthetic predecessor"
    r.publish(root / r.ac6.AC5_FILE, predecessor)
    monkeypatch.setattr(r.ac6, "AC5_PIN", sha(predecessor))
    monkeypatch.setattr(r.ac6, "evidence", lambda root: dataset)
    monkeypatch.setattr(r.ac5.inputs, "evaluation", lambda root: data)
    monkeypatch.setattr(r.pcm, "inventory", lambda data: indices)
    monkeypatch.setattr(r.ac5, "source", lambda root: dict(git="synthetic"))
    monkeypatch.setattr(r.metadata, "version", r.ac6.VERSIONS.__getitem__)
    monkeypatch.setattr(r.fa.si, "weights", lambda root: ("synthetic",))
    monkeypatch.setattr(r.fa, "_environment", lambda: None)
    worker = NS(TranscribeOptions=NS)
    model = object()
    monkeypatch.setattr(r.fa, "_worker", lambda: worker)
    monkeypatch.setattr(r.fa, "_model", lambda root: (model, {}))

    def invoke(engine, slot, x, cell):
        assert engine is model and slot is worker and cell == "000"
        return call(x)

    monkeypatch.setattr(r.fa, "_invoke", invoke)
    clock = NS(
        perf_counter_ns=iter((0, 10**6, 200 * 10**6)).__next__,
        process_time_ns=iter((0, 30 * 10**6)).__next__,
    )
    monkeypatch.setattr(r, "time", clock)
    return root, out, calls


def test_run_closes_real_inputs_and_verifies_without_inference(lab, monkeypatch):
    root, out, calls = lab
    pin = r.run(root, out)
    raw = out.read_bytes()
    assert sha(raw) == pin and len(calls) == 12
    assert parse(raw)["source"] == r.source(root)
    assert out.stat().st_mode & 0o777 == 0o600
    for name in ("_environment", "_worker", "_model", "_invoke"):
        monkeypatch.setattr(r.fa, name, lambda *args: pytest.fail("unexpected engine"))
    assert r.run(root, out, pin) == pin
    assert out.read_bytes() == raw and len(calls) == 12
