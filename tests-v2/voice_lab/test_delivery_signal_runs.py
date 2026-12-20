"""FT64. A real local socket, synthetic slots, both schedules and sealed replay."""

from copy import deepcopy
import logging
from types import SimpleNamespace as Obj

import pytest

import delivery_signal_runs as run
from experiment import Invalid
from hybrid_run import encode, sha
import test_delivery_signal_probe as probe
import test_delivery_signal_verify as verifier

lab = probe.lab
harness = probe.harness


@pytest.fixture
def book(monkeypatch):
    """Short deterministic inputs. The real inventory is not part of the test."""
    views = {}
    cases, ledger, baseline, items = {}, {}, {}, {}
    for key, name, pcm in probe._jobs(312):
        views.setdefault(key, {})[name] = pcm
    for i, (key, group) in enumerate(views.items()):
        cases[key] = dict(split="tune" if i < 11 else "guard", cohort=i // 2)
        ledger[key] = dict(key=sha(group["native"].tobytes()))
        items[key] = dict(
            kind=1,
            leading_speech_cut=False,
            trace=dict(live_reread="none", unrepresentable=[]),
        )
        baseline[key] = dict(i=i)
    labels = [
        [k, [(v, sha(pcm.tobytes())) for v, pcm in group.items()]]
        for k, group in views.items()
    ]
    monkeypatch.setattr(run, "WAVES", sha(encode(labels)))
    monkeypatch.setattr(run.echo, "CASES", sha(encode(cases)))
    monkeypatch.setattr(run.echo, "INVENTORY", sha(encode(list(items.items()))))
    monkeypatch.setattr(run.signals.echo.replay, "LEDGER", sha(encode(ledger)))
    monkeypatch.setattr(run.signals.offline, "BASELINE", sha(encode(baseline)))
    data = cases, ledger, baseline, items, views
    monkeypatch.setattr(run.signals, "load", lambda root: data)
    return data


@pytest.fixture
def setup(book, lab, monkeypatch):
    from nexa_ml.whisper_slot import COMMAND_SLOT_ID

    lab.root.chmod(0o700)
    # The socket harness normally measures only a single load. A second
    # worker still needs headroom after the first one has been released.
    lab.gpu = lambda n: "4608, 61, 10"
    versions = Obj(version=lambda k: run.worker.nbest.PINS.get(k, "1.0.0"))
    monkeypatch.setattr(run.worker, "metadata", versions)
    monkeypatch.setattr(run, "metadata", versions)
    settings = run.worker.config(lab.root)
    expected, _ = run.worker.inventory(lab.root)
    expected.update(
        slot=COMMAND_SLOT_ID,
        max_pending=settings.max_pending,
        vad_filter=settings.command_vad_filter,
        language=settings.stt_language,
        default_beam=settings.command_beam_size,
        max_audio_seconds=settings.max_audio_seconds,
    )
    src = run.worker.sources()
    producer = dict(
        git="1" * 40, runners=src, journey={k.split("/")[-1]: v for k, v in src.items()}
    )
    lab.source = (producer, {"module.py": "a" * 64})
    monkeypatch.setattr(run, "_source", lambda: deepcopy(lab.source))
    monkeypatch.setattr(run, "ENGINE", sha(encode(expected)))
    lab.data = book
    return lab


def test_sock_both_directions_and_canonical_replay(setup, capfd):
    h = setup
    launch = dict(pilot=True)
    assert run.provenance.digest(run.run(h.root, preflight=True, **launch))
    assert not h.decodes and not run._folder(h.root, True).exists()
    seal = run.run(h.root, **launch)
    assert h.loads == h.unloads == 2
    records = run._stored(run._folder(h.root, True), seal, True)
    header = run.stage.record(records["index.json"], "index")
    # The template default is one. COMMAND explicitly overrides it to five.
    assert header["calls"] == 121 and header["identity"]["default_beam"] == 1
    assert all(opts["beam_size"] == 5 for _, opts in h.decodes)
    assert run.stage.record(records["words.json"], "words") == dict(
        pilot=True, n=11, positions=121, different=0
    )
    keys, jobs = run._schedule(h.data, True)
    assert len(keys) == 11
    assert [name for _, name, _ in jobs[::11]] == list(run.signals.NAMES)
    warm = sha(bytes(64000))
    ordered = [sha(p.tobytes()) for _, _, p in jobs]
    assert [d[0] for d in h.decodes] == [warm, *ordered, warm, *ordered[::-1]]
    assert run.main([str(h.root), "--pilot", "--verify", seal]) == 0
    assert capfd.readouterr().out == seal + "\n"
    for options in (launch, dict(launch, verify="b" * 64), dict(verify=seal)):
        with pytest.raises(Invalid):
            run.run(h.root, **options)
    assert h.loads == h.unloads == 2


@pytest.mark.parametrize(
    "bad",
    [
        "wave",
        "key",
        "order",
        "ledger",
        "baseline",
        "items",
        "kind",
        "code",
        "weights",
        "engine",
    ],
)
def test_reject_changes_around_preflight(setup, bad):
    h = setup
    first, header, data, _, _ = run._begin(h.root, True)
    cases, ledger, baseline, items, waves = data
    key = next(iter(cases))
    if bad == "wave":
        waves[key]["hp100"] = probe._pcm(1280, 0.125)
    elif bad == "key":
        cases[key]["split"] = "guard"
    elif bad == "order":
        waves[key]["native"] = waves[key].pop("native")
    elif bad == "ledger":
        ledger[key]["key"] = "b" * 64
    elif bad == "baseline":
        baseline[key]["i"] = True
    elif bad == "items":
        items[key]["leading_speech_cut"] = True
    elif bad == "kind":
        items[key]["kind"] = True
    elif bad == "code":
        h.source[1]["module.py"] = "e" * 64
    elif bad == "weights":
        h.fail = "drift"
    else:
        header["identity"]["default_beam"] = 5
    error = "ft64_changed" if bad in ("code", "weights", "engine") else "ft64_signals"
    with pytest.raises(Invalid, match=f"^{error}$"):
        run._end(h.root, first, header, data)
    assert not h.decodes


@pytest.mark.parametrize(
    "target",
    [
        "index",
        "files",
        "record",
        "plan",
        "positions",
        "metrics",
        "score",
        "response",
        "noncanonical",
    ],
)
def test_changed_store_even_with_a_new_seal_cannot_replace_receipts(
    setup, monkeypatch, target
):
    # Start from a self-consistent mock pair to test replay independently of ASR.
    h = setup

    async def fake(root, jobs):
        return _mock(jobs, h.identity)

    h.identity = run._identity(h.root, h.source[0])[0]
    monkeypatch.setattr(run.probe, "capture", fake)
    seal = run.run(h.root, pilot=True)
    base = run._folder(h.root, True)
    files = run._stored(base, seal, True)
    header = run.stage.record(files[run.INDEX], "index")
    if target == "index":
        (base / run.INDEX).write_bytes(b"{}\n")
    elif target == "files":
        (base / "more").touch()
    elif target == "record":
        (base / "reverse.json").write_bytes(files["forward.json"])
    else:
        if target == "plan":
            header["calls"] = True
        elif target in ("score", "metrics"):
            name = "words.json" if target == "score" else "metrics.json"
            files[name] = encode({})
        else:
            name = "forward.json"
            observed = run.stage.record(files[name], "pass")
            if target == "positions":
                observed["client"][0]["id"] = observed["client"][-1]["id"]
            if target == "response":
                observed["client"][0]["read"]["text"] = "changed"
            files[name] = (b" " if target == "noncanonical" else b"") + encode(observed)
        for name in run.FILES:
            header["outputs"][name] = sha(files[name])
            (base / name).write_bytes(files[name])
        (base / run.INDEX).write_bytes(encode(header))
        seal = sha(encode(header))
    with pytest.raises(Invalid):
        run.run(h.root, pilot=True, verify=seal)
    assert not h.decodes


def _mock(jobs, identity):
    _, record, _ = verifier._record(len(jobs))
    server = record["server"]
    server["identity"] = identity
    for job, client, call in zip(jobs, record["client"], server["calls"], strict=True):
        key, name, pcm = job
        digest = sha(pcm.tobytes())
        client.update(id=key, view=name, pcm_sha256=digest, samples=pcm.size)
        call.update(pcm_sha256=digest, pcm_bytes=pcm.nbytes)
    return record


def test_full_two_pass_and_readonly_load(setup, monkeypatch):
    h = setup
    seen = []

    def table(*args):
        assert args[:4] == h.data[:4]
        passes = args[-1]
        assert list(passes) == list(run.PASSES)
        keys = list(h.data[-1])
        for per_case in passes.values():
            assert list(per_case) == keys
            assert all(tuple(v) == run.signals.NAMES for v in per_case.values())
        return dict(
            total=sum(map(len, passes["forward"].values())), ids=sha(encode(keys))
        )

    async def capture(root, jobs):
        seen.append([(k, v) for k, v, _ in jobs])
        return _mock(jobs, run._identity(h.root, h.source[0])[0])

    monkeypatch.setattr(run.probe, "capture", capture)
    monkeypatch.setattr(run.words, "report", table)
    pre = run.run(h.root, preflight=True)
    seal = run.run(h.root)
    assert seal != pre
    result = run.load(h.root, seal)
    assert table(*result)["total"] == 3432
    assert len(seen) == 2 and seen[0] == seen[1][::-1]
    assert not h.decodes


def test_interrupted_second_pass_never_publishes(setup, monkeypatch, capsys):
    h = setup
    turns = []

    async def capture(root, jobs):
        if turns:
            raise RuntimeError("private-placeholder")
        turns.append(True)
        return _mock(jobs, run._identity(h.root, h.source[0])[0])

    monkeypatch.setattr(run.probe, "capture", capture)
    level = logging.root.manager.disable
    assert run.main([str(h.root), "--pilot"]) == 1
    assert logging.root.manager.disable == level
    assert turns == [True] and not run._folder(h.root, True).exists()
    assert capsys.readouterr() == ("", "ft64_failed\n")


def test_cli_sends_only_closed_diagnostics(setup, monkeypatch, capsys):
    path = str(setup.root)
    assert run.main([path, "--pilot", "--preflight"]) == 0
    out, err = capsys.readouterr()
    assert run.provenance.digest(out.strip()) and not err
    with pytest.raises(SystemExit) as exc:
        run.main([path, "--preflight", "--verify", "not-public"])
    assert exc.value.code == 2
    assert "not-public" not in capsys.readouterr().err
    for args, expected in (
        (("ft64_signals",), "ft64_signals"),
        (("ft64_not_public",), "ft64_invalid"),
        ((), "ft64_invalid"),
        (({},), "ft64_invalid"),
        (("ft64_new", "path"), "ft64_invalid"),
    ):

        def reject(*a, **kw):
            raise Invalid(*args)

        monkeypatch.setattr(run, "run", reject)
        assert run.main([path]) == 1
        assert capsys.readouterr() == ("", expected + "\n")
    assert not setup.decodes


def test_pilot_reports_drift_and_rechecks_output_after_verifying(setup, monkeypatch):
    h = setup
    folder = run._folder(h.root, True)
    identity = run._identity(h.root, h.source[0])[0]

    async def capture(root, jobs):
        return _mock(jobs, identity)

    monkeypatch.setattr(run.probe, "capture", capture)
    seal = run.run(h.root, pilot=True)
    files = run._stored(folder, seal, True)
    assert run.stage.record(files["words.json"], "words")["different"] == 120
    complete = run._end

    def replace(*args):
        complete(*args)
        (folder / "metrics.json").write_bytes(b"{}\n")

    monkeypatch.setattr(run, "_end", replace)
    with pytest.raises(Invalid, match="^ac7_seal$"):
        run.run(h.root, pilot=True, verify=seal)
    assert not h.decodes


@pytest.mark.parametrize(
    "pilot,pre,verify",
    [(1, False, None), (False, 0, None), (False, False, ""), (True, True, "b" * 64)],
)
def test_reject_combined_modes(pilot, pre, verify):
    with pytest.raises(Invalid):
        run._mode(pilot, pre, verify)
