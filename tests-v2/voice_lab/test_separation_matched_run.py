"""SS140. Local fake models, sealed SS132 control, no real recording."""

import asyncio

import pytest

from experiment import Invalid
from hybrid_run import encode, sha
import separation_matched_run as runner
import test_separation_rescue_run as base

matrix, fixture, cases, book = base.matrix, base.fixture, base.cases, base.book
setup, harness, lab, session = base.setup, base.harness, base.lab, base.session
matched = runner.matched
words = runner.words


def launch(h, **opts):
    return asyncio.run(matched.process(*h.args, **opts))


@pytest.fixture
def paired(session, monkeypatch):
    h = session
    pin = runner.rescue.house(*h.args, h.pin, wt=h.wt)
    arm, anchor = h.args[1:]
    monkeypatch.setitem(matched.PREVIOUS, arm, (h.pin, pin))
    code = words.runs._load_pass(
        (h.root / "ss132-noisy-asr" / "index.json").read_bytes()
    )
    monkeypatch.setattr(matched, "BASE", code["source"]["checkout"]["git"])
    _, _, filtered, inventory = h.samples
    jobs = [
        (k, a, base.entry.tape._pcm(x.size, 0.43 + i / 24))
        for i, (k, a, x) in enumerate(filtered)
    ]
    hashes = {k: sha(x) for k, _, x in jobs}
    receipt = dict(
        schema="nexa-ss140-inputs-v1",
        arm=arm,
        anchor=anchor,
        wave_sha256=hashes,
        inventory_sha256=sha(encode(inventory)),
        schedule_sha256=sha(encode([(k, a, hashes[k], x.size) for k, a, x in jobs])),
    )
    h.bundle = h.samples, jobs, receipt
    monkeypatch.setattr(matched.inputs, "load", lambda *args: h.bundle)
    h.stop = h.loads
    h.calls.clear()
    return h


@pytest.mark.parametrize("drift", [False, True])
def test_exact_grid_and_repeat(paired, matrix, monkeypatch, capfd, drift):
    h = paired
    plan, empty = launch(h)
    assert empty is None and h.loads == h.stop
    assert runner.main(h.args_cli + ["--preflight"]) == 0
    assert capfd.readouterr().out.strip() == plan
    with pytest.raises(Invalid):
        launch(h, acquire=h.pin)
    if drift:
        # Same mock server and verified inputs, but a changed transcription
        # on the separated signal. The mixture still matches the old run.
        import test_journey_asr as backend

        original = backend.SECRET
        source = words._series

        async def varied(root, data, manifest, cache):
            changed = cache is None and data[2] is h.samples[2]
            with monkeypatch.context() as patch:
                patch.setattr(backend, "SECRET", "Nexa, mirá" if changed else original)
                return await source(root, data, manifest, cache)

        monkeypatch.setattr(words, "_series", varied)
    assert runner.main(h.args_cli + ["--acquire", plan]) == 0
    pin = capfd.readouterr().out.strip()
    assert runner.main(h.args_cli + ["--verify-asr", pin]) == 0
    assert capfd.readouterr().out.strip() == pin
    _, grid = launch(h, verify=pin)
    assert h.loads == h.stop + 8 == h.unloads
    c, clips, passes, inventory, reference = grid
    assert reference == h.grid[2] == passes["mixture"]
    assert (reference != passes["separated"]) is drift
    assert list(passes) == list(matched.SIDES)
    assert all(
        list(side[o]) == list(clips) for side in passes.values() for o in words.ORDERS
    )
    monkeypatch.setattr(words.runs.probe, "_capture_jobs", pytest.fail)
    assert launch(h, verify=pin) == (pin, grid)
    with pytest.raises(Invalid):
        launch(h, acquire=plan)
    runs = []

    def execute(root, binary, stamp, body):
        assert (root, binary, stamp) == (h.root, h.wt / "binary", 1)
        return runs[len(h.calls) // 2](body)

    for side in matched.SIDES:
        calls = []
        double, _ = base.outgoing._double(c, clips, passes[side], matrix, calls)

        def dispatch(body, op=double, side=side):
            h.calls.append(side)
            return op(body)

        runs.append(dispatch)
    monkeypatch.setattr(runner.rescue.echo, "execute", execute)
    assert runner.main(h.args_cli + ["--simulate", pin, "--wt", str(h.wt)]) == 0
    result = capfd.readouterr().out.strip()
    assert h.calls == ["separated", "separated", "mixture", "mixture"]
    monkeypatch.setattr(runner.rescue.echo, "execute", pytest.fail)
    monkeypatch.setattr(runner.rescue.prior, "_target", pytest.fail)
    assert runner.main(h.args_cli + ["--verify", pin, result]) == 0
    assert capfd.readouterr().out.strip() == result
    report = h.root / "ss140-noisy-house"
    header = words.runs._load_pass(words.store.locked(report / "index.json", result))
    assert header["production_authorized_by_report"] is False
    differences = len(clips) if drift else 0
    assert header["replication"] == dict(
        same_report=not drift,
        reads_changed=dict(forward=differences, reverse=differences),
    )
    assert header["slots"]["separated"] != header["slots"]["mixture"]
    for field in (
        "pilot",
        "physical_actions_measured",
        "deadlines_observed",
        "independent_validation",
        "initial_trial_eligible",
    ):
        assert header[field] is False
    with pytest.raises(Invalid, match="ss140_new"):
        runner.house(*h.args, pin, wt=h.wt)
    with pytest.raises(Invalid, match="ss140_mode"):
        runner.house(*h.args, pin, wt=h.wt, verify=result)
    path = report / "mixture-forward.jsonl"
    if drift:
        raw = (report / "separated-forward.jsonl").read_bytes()
        assert raw != path.read_bytes()
        idx = report / words.INDEX
        previous = idx.read_bytes()
        header["outputs"][path.name] = sha(raw)
        path.write_bytes(raw)
        idx.write_bytes(encode(header))
        with pytest.raises(Invalid):
            runner.house(*h.args, pin, verify=sha(idx.read_bytes()))
        idx.write_bytes(previous)
    path.write_bytes(b"{}\n")
    with pytest.raises(Invalid):
        runner.house(*h.args, pin, verify=result)


@pytest.mark.parametrize(
    "change",
    ["inventory", "schedule", "view", "samples", "side", "extra", "anchor", "order"],
)
def test_no_preflight_for_unpaired_tapes(fixture, change):
    h = fixture
    root, arm, anchor = h.args
    _, code, identity = matched.context(root, arm, anchor)
    data = h.samples
    _, _, base_jobs, inventory = data
    jobs = [(k, a, base.entry.tape._pcm(x.size, 0.6)) for k, a, x in base_jobs]
    hashes = {k: sha(x) for k, _, x in jobs}
    receipt = dict(
        schema="nexa-ss140-inputs-v1",
        arm=arm,
        anchor=anchor,
        wave_sha256=hashes,
        inventory_sha256=sha(encode(inventory)),
        schedule_sha256=sha(encode([(k, a, hashes[k], x.size) for k, a, x in jobs])),
    )
    bundle = data, jobs, receipt
    good = matched._views(arm, anchor, bundle, code, identity)[0]
    assert good["sides"] == ["separated", "mixture"]
    assert good["calls_per_order"] == 8 and good["inventory"] != good["mixed_inventory"]
    key, view, wave = jobs[0]
    match change:
        case "inventory":
            receipt["inventory_sha256"] = good["mixed_inventory"]
        case "schedule":
            receipt["schedule_sha256"] = inventory["schedule_sha256"]
        case "view":
            jobs[0] = (key, "clean", wave)
        case "samples":
            jobs[0] = (key, view, base.entry.tape._pcm(wave.size - 1, 0.6))
            hashes[key] = sha(jobs[0][-1])
            receipt["schedule_sha256"] = sha(
                encode([(k, a, hashes[k], x.size) for k, a, x in jobs])
            )
        case "side":
            jobs[0] = base_jobs[0]
        case "extra":
            receipt["text"] = "not a measurement"
        case "anchor":
            receipt["anchor"] = "a" * 64
        case "order":
            jobs.reverse()
    with pytest.raises(Invalid):
        matched._views(arm, anchor, bundle, code, identity)
    assert h.loads == 0


def test_reference_and_new_files_are_not_interchangeable(paired, monkeypatch):
    h = paired
    plan, _ = launch(h)
    pin, _ = launch(h, acquire=plan)
    monkeypatch.setattr(words.runs.probe, "_capture_jobs", pytest.fail)
    root = h.root / "ss140-noisy-asr"
    tape = root / "mixture-forward-0.json"
    original = tape.read_bytes()
    raw = (root / "separated-forward-0.json").read_bytes()
    assert raw != original
    tape.write_bytes(raw)
    idx = root / words.INDEX
    old = idx.read_bytes()
    manifest = words.runs._load_pass(old)
    manifest["outputs"][tape.name] = sha(raw)
    idx.write_bytes(encode(manifest))
    with pytest.raises(Invalid):
        launch(h, verify=sha(idx.read_bytes()))
    idx.write_bytes(old)
    tape.write_bytes(original)
    prior = h.root / "ss132-noisy-asr" / "forward-0.json"
    prior.write_bytes(original)
    with pytest.raises(Invalid):
        launch(h, verify=pin)


def test_drift_while_reading_second_signal_cannot_publish(paired, monkeypatch):
    h = paired
    plan, _ = launch(h)
    series = words._series

    async def corrupt(root, data, manifest, cache):
        result = await series(root, data, manifest, cache)
        if data[2] is h.bundle[1]:
            h.bundle[2]["schedule_sha256"] = "d" * 64
        return result

    monkeypatch.setattr(words, "_series", corrupt)
    with pytest.raises(Invalid):
        launch(h, acquire=plan)
    assert not (h.root / "ss140-noisy-asr").exists()
    assert h.loads == h.unloads


def test_cli_redacts_errors_and_rejects_invalid_modes(monkeypatch, capsys, tmp_path):
    argv = [str(tmp_path), "noisy", base.entry.ANCHOR]

    def fail(*args, **kwargs):
        raise RuntimeError("not-public")

    monkeypatch.setattr(matched, "context", fail)
    assert runner.main(argv + ["--preflight"]) == 1
    out = capsys.readouterr()
    assert not out.out and out.err.strip() == "ss140_failed"
    for bad in [
        ["--acquire", "a", "--verify-asr", "b"],
        ["--simulate", "b"],
        ["--preflight", "--wt", "not-public"],
        ["--preflight", "--preflight"],
        ["--acquire", "a", "--acquire", "b"],
    ]:
        with pytest.raises(SystemExit) as exc:
            runner.main(argv + bad)
        assert exc.value.code == 2
        assert "not-public" not in capsys.readouterr().err
