"""AC7. Synthetic primary score ledger. No GPU or house services."""

from itertools import count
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
    src = (NS(size=1280), NS(size=2560))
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
    with pytest.raises(Invalid, match="^ac7_recompute$"):
        r.restore(raw, {"git": "another"}, dataset)


@pytest.mark.parametrize(
    "fault,reason",
    [
        ("order", "ac7_binding"),
        ("missing", "ac7_grid"),
        ("repeat", "ac7_grid"),
        ("duplicate", "ac7_binding"),
        ("bool", "ac7_binding"),
        ("profile", "ac7_binding"),
        ("digest", "ac7_binding"),
        ("length", "ac7_record"),
        ("score", "ac7_reordering"),
        ("wall", "fa1_timing"),
        ("cpu", "ac5_measurement"),
        ("worker", "fa1_timing"),
        ("nan", "fa1_timing"),
        ("arm", "ac7_runs"),
    ],
)
def test_evidence_rejected_before_export(pack, fault, reason):
    args = obtain(pack)
    rows = args[1]["reverse"]
    row = rows[-1]
    obs, t = row[-2:]
    if fault == "order":
        rows.reverse()
    elif fault == "missing":
        rows.pop()
    elif fault == "repeat":
        rows.append(row)
    elif fault == "duplicate":
        rows[-1] = rows[-2]
    elif fault == "bool":
        row[0] = False
    elif fault == "profile":
        row[1] = "other"
    elif fault == "digest":
        row[2] = rows[0][2]
    elif fault == "length":
        row.append("extra")
    elif fault == "score":
        obs["avg_logprob"] = -0.5  # Valid in isolation, disagrees with forward.
    elif fault == "wall":
        t["wall_ms"] = 0.0
    elif fault == "cpu":
        t["cpu_ms"] = 0.0
    elif fault == "worker":
        t["worker_ms"] = 100
    elif fault == "nan":
        t["cpu_ms"] = float("nan")
    elif fault == "arm":
        args[1]["third"] = rows
    with pytest.raises(Invalid, match=f"^{reason}$"):
        r.validate(*args)


@pytest.mark.parametrize(
    "field,value,reason",
    [
        ("text", "otro", "ac7_turbo"),
        ("avg_logprob", -0.2, "fa1_read"),  # Not wire-exact.
        ("avg_logprob", -1001.0, "ac7_quality"),
        ("avg_logprob", 0.25, "ac7_quality"),
        ("compression_ratio", -0.5, "ac7_quality"),
        ("compression_ratio", float("inf"), "fa1_float"),
        ("no_speech_prob", -0.25, "ac7_quality"),
        ("no_speech_prob", 1.25, "ac7_quality"),
        ("no_speech_prob", True, "fa1_float"),
        ("other", 0.0, "fa1_read"),
    ],
)
def test_agreeing_passes_cannot_mask_bad_scores_or_text(pack, field, value, reason):
    args = obtain(pack)
    runs = args[1]
    for row in runs["forward"][0], runs["reverse"][-1]:
        row[3][field] = value
    with pytest.raises(Invalid, match=f"^{reason}$"):
        r.validate(*args)


@pytest.mark.parametrize("logprob,silence", [(0.0, 1.0), (-1000.0, 0.0)])
def test_quality_limits_inclusive(pack, logprob, silence):
    args = obtain(pack)
    for row in args[1]["forward"][0], args[1]["reverse"][-1]:
        row[3].update(
            avg_logprob=logprob, no_speech_prob=silence, compression_ratio=0.0
        )
    obs, _ = r.validate(*args)
    assert obs[0]["neutral"]["obs"] == row[3]


@pytest.mark.parametrize(
    "field,value,reason",
    [
        ("load_ns", 150 * 10**6, "ac7_time"),
        ("total_ns", 1, "ac7_time"),
        ("process_ns", 10**6, "ac7_time"),
        ("peak_rss_kib", True, "ac5_measurement"),
        ("extra", 1, "ac7_usage"),
    ],
)
def test_inconsistent_totals(pack, field, value, reason):
    args = obtain(pack)
    args[3][field] = value
    with pytest.raises(Invalid, match=f"^{reason}$"):
        r.validate(*args)


@pytest.mark.parametrize(
    "index,value,reason",
    [
        (0, 1, "ac5_samples"),
        (1, 1349, "fa1_gpu_budget"),
        (2, 79, "fa1_gpu_budget"),
        (3, 101, "fa1_gpu_budget"),
        (4, True, "ac5_measurement"),
    ],
)
def test_telemetry_is_not_optional(pack, index, value, reason):
    args = obtain(pack)
    args[2][0][index] = value
    with pytest.raises(Invalid, match=f"^{reason}$"):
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
        "independent_validation",
        "synthetic_only",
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
    d[field] = field != "synthetic_only"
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
    """Exercise the AC5 closure call over a stubbed inventory and model."""
    root = tmp_path.resolve()
    dataset, call, calls, _ = pack
    data, indices = dataset[:2]
    data.keys, data.rows = ("a", "b"), ()
    out = root / "ac7-turbo-fixture.json"
    previous = dict(
        source=dict(git=r.ac6.AC5_GIT, silero=r.ac5.VAD),
        synthetic_only=True,
        production_authorized_by_report=False,
        observations={},
        samples=[],
        usage={},
    )
    predecessor = encode(previous)
    r.publish(root / r.ac6.AC5_FILE, predecessor)
    monkeypatch.setattr(r.ac6, "AC5_PIN", sha(predecessor))
    # Keep AC6's predecessor seal, fixed producer and origin checks.
    monkeypatch.setattr(r.ac5, "assemble", lambda *args: previous)
    monkeypatch.setattr(r.rec, "analyze", lambda *args: (*dataset[2:], {}))
    monkeypatch.setattr(r.ac5.inputs, "evaluation", lambda root: data)
    monkeypatch.setattr(r.pcm, "inventory", lambda data: indices)
    monkeypatch.setattr(r.ac5, "source", lambda root: dict(git="synthetic"))
    monkeypatch.setattr(r.metadata, "version", r.ac6.VERSIONS.__getitem__)
    monkeypatch.setattr(r.fa.si, "weights", lambda root: ("synthetic",))
    monkeypatch.setattr(r.fa, "_environment", lambda: None)
    # Exercise FA1's actual model/configuration and invocation checks, using
    # a local toy package instead of touching any external weights or GPU.
    asset = root / "assets/silero_vad_v6.onnx"
    asset.parent.mkdir()
    asset.write_bytes(b"fixture")
    monkeypatch.setattr(r.fa, "VAD", sha(b"fixture"))
    monkeypatch.setattr(r.fa, "_sample", lambda **kwargs: [4096, 60, 0])
    engine = NS(
        device="cuda", device_index=[0], compute_type="float16", is_multilingual=True
    )

    def load(path, **options):
        assert path == str(root / "assets/models" / r.fa.nbest.MODEL)
        assert options == dict(
            device="cuda",
            device_index=0,
            compute_type="float16",
            cpu_threads=2,
            num_workers=1,
            local_files_only=True,
        )
        return NS(model=engine)

    def invoke(model, x, opts, model_id):
        assert model.model is engine and model_id == r.fa.nbest.MODEL
        assert vars(opts) == dict(
            language="es",
            beam_size=5,
            vad_filter=False,
            initial_prompt=None,
            hotwords=None,
        )
        obs, _ = call(x)
        return NS(**obs, model_id=model_id, latency_ms=0)

    fake = NS(__file__=str(root / "__init__.py"), WhisperModel=load)
    monkeypatch.setitem(r.sys.modules, "faster_whisper", fake)
    worker = NS(
        TranscribeOptions=NS,
        transcribe_blocking=invoke,
        assert_offline_effective=lambda: None,
    )
    monkeypatch.setattr(r.fa, "_worker", lambda: worker)
    monkeypatch.setattr(
        r.fa,
        "time",
        NS(
            perf_counter_ns=count(step=10**6).__next__,
            process_time_ns=count(step=10**6).__next__,
        ),
    )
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
    report = parse(raw)
    assert (
        report["source"]
        == r.source(root)
        == dict(
            git="synthetic",
            ac7=r.PLAN,
            ac5_seal=r.ac6.AC5_PIN,
        )
    )
    assert report["synthetic_only"] is True
    assert report["production_authorized_by_report"] is False
    assert report["independent_validation"] is False
    assert report["configuration"] == dict(
        language="es",
        device="cuda:0",
        precision="float16",
        beam=5,
        cell="000",
        level="native",
        profiles=list(r.PROFILES),
        model=r.fa.nbest.MODEL,
    )
    assert out.stat().st_mode & 0o777 == 0o600
    for name in ("_environment", "_worker", "_model", "_invoke"):
        monkeypatch.setattr(r.fa, name, lambda *args: pytest.fail("unexpected engine"))
    assert r.run(root, out, pin) == pin
    assert out.read_bytes() == raw and len(calls) == 12


def test_input_mutation_is_detected_even_with_correct_text(pack, monkeypatch):
    data, call, state, _ = pack
    original = r.pcm.variant
    monkeypatch.setattr(r.pcm, "variant", lambda *args: bytearray(original(*args)))

    def mutate(x):
        result = call(x)
        x[1] ^= 1
        return result

    with pytest.raises(Invalid, match="^ac7_changed$"):
        r.acquire(data, mutate)
    assert len(state) == 1


@pytest.mark.parametrize("missing", ["observations", "usage", "samples"])
def test_incomplete_envelope(pack, missing):
    args = obtain(pack)
    _, raw = r.readout({}, *args)
    doc = parse(raw)
    del doc[missing]
    with pytest.raises(Invalid, match="^ac7_record$"):
        r.restore(encode(doc), {}, args[0])


@pytest.mark.parametrize(
    "raw,reason",
    [
        (b"{}", "ac7_record"),
        (b"\xff", "ac7_record"),
        (None, "ac7_record"),
        (b"[]", "invalid_json"),
        (b'{"bad":', "ac7_record"),
        (b'{"a":1,"a":2}', "duplicate_key"),
    ],
)
def test_malformed_envelope(raw, reason):
    with pytest.raises(Invalid, match=f"^{reason}$"):
        r.restore(raw, {}, ())


@pytest.mark.parametrize(
    "fault", ["plan", "link", "no_file", "io", "profiles", "version", "absent"]
)
def test_origin_rejected_before_model(lab, monkeypatch, fault):
    root, out, calls = lab
    if fault in ("plan", "link", "no_file", "io"):
        reason = "ac7_plan"
        plan = r.exp.LAB / "PROFILE_HOME.md"
        monkeypatch.setattr(r.exp, "LAB", root)
        path = root / "PROFILE_HOME.md"
        if fault == "plan":
            path.write_bytes(b"altered")
        elif fault == "io":
            path.write_bytes(b"unreadable")

            def inaccessible(path):
                raise OSError()

            monkeypatch.setattr(r.exp, "digest", inaccessible)
        elif fault == "link":
            path.symlink_to(plan)
            assert path.is_file()
            monkeypatch.setattr(
                r.exp, "digest", lambda path: pytest.fail("read symlink")
            )
    elif fault == "profiles":
        reason = "ac7_profiles"
        monkeypatch.setattr(r.rec, "PASSES", ("reverse", "forward"))
    else:
        reason = "ac7_environment"

        def version(name):
            if fault == "absent":
                raise r.metadata.PackageNotFoundError(name)
            return "unknown"

        monkeypatch.setattr(r.metadata, "version", version)
    monkeypatch.setattr(r.fa, "_model", lambda *args: pytest.fail("opened model"))
    with pytest.raises(Invalid, match=f"^{reason}$"):
        r.run(root, out)
    assert not calls and not out.exists()


@pytest.mark.parametrize(
    "fault,reason",
    [
        ("pin", "q17_pin"),
        ("non_synthetic", "ac6_predecessor"),
        ("weight", "ac5_drift"),
        ("device", "fa1_model"),
        ("origin", "ac7_origin"),
        ("changed", "q17_pin"),
    ],
)
def test_provenance_failures_cannot_publish(lab, monkeypatch, fault, reason):
    root, out, calls = lab
    previous = root / r.ac6.AC5_FILE
    if fault == "pin":
        monkeypatch.setattr(r.ac6, "AC5_PIN", "0" * 64)
    elif fault == "non_synthetic":
        doc = parse(previous.read_bytes())
        doc["synthetic_only"] = False
        previous.write_bytes(encode(doc))
        monkeypatch.setattr(r.ac6, "AC5_PIN", sha(encode(doc)))
    elif fault == "weight":
        monkeypatch.setattr(r.fa.si, "weights", lambda root: len(calls))
    elif fault == "origin":
        origins = iter([{}, {}, {"git": "changed"}])
        monkeypatch.setattr(r.ac5, "source", lambda root: next(origins))
    elif fault == "device":
        fw = r.sys.modules["faster_whisper"]
        monkeypatch.setattr(
            fw, "WhisperModel", lambda *a, **kw: NS(model=NS(device="cpu"))
        )
    else:

        def changed():
            previous.write_bytes(b"altered")

        monkeypatch.setattr(r.fa, "_environment", changed)
    with pytest.raises(Invalid, match=f"^{reason}$"):
        r.run(root, out)
    assert len(calls) == (0 if fault in ("pin", "non_synthetic", "device") else 12)
    assert not out.exists()


def test_cli_acquire_then_verify_then_reject_forged_configuration(
    lab, monkeypatch, capsys
):
    root, out, calls = lab
    monkeypatch.setattr(r.resource, "setrlimit", lambda *_: None)
    args = [str(root), out.stem]
    assert r.main(args) == 0
    pin = sha(out.read_bytes())
    assert capsys.readouterr() == (pin + "\n", "forward 0\n")
    assert r.main([*args, "--verify", pin]) == 0
    assert capsys.readouterr() == (pin + "\n", "")
    assert r.main([*args, "--verify", "0" * 64]) == 2
    assert capsys.readouterr() == ("", "q17_pin\n")
    doc = parse(out.read_bytes())
    doc["configuration"]["beam"] = 10
    out.write_bytes(encode(doc))
    assert r.main([*args, "--verify", sha(encode(doc))]) == 2
    assert capsys.readouterr() == ("", "ac7_recompute\n")
    assert out.read_bytes() == encode(doc) and len(calls) == 12


@pytest.mark.parametrize(
    "code",
    [
        "ac7_profiles",
        "ac7_runs",
        "ac7_grid",
        "ac7_record",
        "ac7_changed",
        "ac7_output",
        "unlisted",
    ],
)
def test_cli_allows_only_closed_codes_without_engine_stdout(
    lab, monkeypatch, capsys, code
):
    root, out, calls = lab
    monkeypatch.setattr(r.resource, "setrlimit", lambda *_: None)

    def failure(root):
        print("unstructured message")
        raise Invalid(code)

    monkeypatch.setattr(r.fa, "_model", failure)
    assert r.main([str(root), out.stem]) == 2
    expected = code if code != "unlisted" else "ac7_invalid"
    assert capsys.readouterr() == ("", expected + "\n")
    assert not calls and not out.exists()


def test_only_direct_canonical_output_before_source(lab, monkeypatch):
    root, out, _ = lab
    monkeypatch.setattr(r, "source", lambda root: pytest.fail("unexpected source"))
    out.symlink_to(root / "missing")
    for path in (root.parent / out.name, root / "ac7-turbo-bad-name.json", out):
        with pytest.raises(Invalid, match="^q17_location$"):
            r.run(root, path)
    assert out.is_symlink() and not (root / "missing").exists()
