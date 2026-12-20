"""FT78-I. Replay sealed synthetic traces without a running service or weights."""

from copy import deepcopy
import struct
from types import SimpleNamespace

import numpy as np
import pytest

from experiment import Invalid
from hybrid_run import encode, sha
import phase_readings as reader
from test_delivery_signal_runs import _mock
from test_journey_run import registry, source

ft69 = reader.ft69


@pytest.fixture(scope="module")
def bank():
    # Short exact S16 waves with gaps in the original order. Every active
    # position carries a single initial reading that must remain untouched.
    cases, ledger, base, items, views = {}, {}, {}, {}, {}
    raw, waves, pairs, jobs = bytearray(), [], [], []
    for i in range(1204):
        k = f"guard-{i // 1000}-{i % 1000:03}-0"
        cases[k] = dict(id=k)
        base[k] = dict(i=i)
        items[k] = ledger[k] = None
        if i % 3 or len(views) == 312:
            continue
        native = struct.pack("<f", i / 32768) * 1280
        group = {
            name: np.frombuffer(bytes(4 * pad) + native, "<f4")
            for name, pad in zip(ft69.phase.NAMES, (0, 80, 2560, 2640), strict=True)
        }
        pivot = len(views) % 4
        names = list(group)
        jobs.extend((k, n, group[n]) for n in names[pivot:] + names[:pivot])
        views[k] = group
        ledger[k] = dict(key=sha(native))
        items[k] = dict(trace=dict(unrepresentable=[]), reads=[dict(text="Prueba")])
        raw += bytes([len(k)]) + k.encode() + struct.pack("<I", 1280) + native
        waves.append([k, [(n, sha(x)) for n, x in group.items()]])
        pairs.append([k, sha(native), 1280, sha(bytes(20480) + native + bytes(20480))])

    service = registry()["identity"]
    code = {"delivery_phase_run.py": "a" * 64}
    index = dict(
        schema="ft69-v1",
        synthetic_only=True,
        production_authorized_by_report=False,
        pilot=False,
        source=source(reader.PRODUCER),
        binary=dict(
            git=reader.PRODUCER,
            test=ft69.TEST,
            sha256="f" * 64,
            path="target/release/deps/voice_lab-1234567812345678",
        ),
        code=code,
        identity=service,
        assets=ft69.acquisition.ASSETS,
        geometry=dict(preprocessor=ft69.PREPROCESSOR, extractor=ft69.EXTRACTOR),
        inputs=sha(raw),
        phases=sha(encode(waves)),
        paired=sha(encode(pairs)),
        n=312,
        views=list(ft69.phase.NAMES),
        orders=["forward", "reverse"],
        schedule=sha(encode([(k, n) for k, n, _ in jobs])),
        stage="turbo",
    )
    files, metrics, receipts = {}, {}, {}
    for order, sequence in (("forward", jobs), ("reverse", jobs[::-1])):
        record = _mock(sequence, service)
        for i, (call, client) in enumerate(
            zip(record["server"]["calls"], record["client"], strict=True)
        ):
            scores = dict(
                avg_logprob=-float(i) / 2048,
                compression_ratio=1.25 if order == "forward" else 1.5,
                no_speech_prob=(i % 8) / 8,
            )
            call.update(scores)
            client["read"].update(scores)
        _, metrics[order] = ft69.phase.verify(sequence, record, service)
        files[order + ".json"] = encode(record)
        receipts[order] = record["client"]
    files["metrics.json"] = encode(metrics)
    return SimpleNamespace(
        data=(cases, ledger, base, items, views),
        files=files,
        index=index,
        size=len(raw),
        receipts=receipts,
    )


@pytest.fixture
def lab(bank, tmp_path, monkeypatch):
    root = tmp_path.resolve()
    root.chmod(0o700)
    folder = root / "ft69-turbo1"
    folder.mkdir(mode=0o700)
    index = deepcopy(bank.index)
    files = bank.files.copy()
    for name, value in dict(
        NATIVE=index["inputs"],
        SIZE=bank.size,
        PHASE=index["phases"],
        PADDED=index["paired"],
    ).items():
        monkeypatch.setattr(ft69, name, value)
    monkeypatch.setattr(reader, "CODE", sha(encode(index["code"])))
    monkeypatch.setattr(reader.source, "ENGINE", sha(encode(index["identity"])))
    monkeypatch.setattr(reader.phase, "load", lambda path: bank.data)

    def seal():
        index["outputs"] = {k: sha(v) for k, v in files.items()}
        raw = encode(index)
        for name, body in {**files, "index.json": raw}.items():
            reader.stage.publish(folder / name, body)
        monkeypatch.setattr(reader, "TURBO", sha(raw))

    return SimpleNamespace(
        root=root, folder=folder, seal=seal, files=files, index=index
    )


def test_replay_restores_original_order_scores_and_empty_reads(
    lab, bank, monkeypatch, capsys
):
    lab.seal()

    def forbidden(*args, **kwargs):
        pytest.fail("replay tried to use a live producer")

    # The evaluator can have a different CLI, revision and no GPU packages.
    monkeypatch.setattr(ft69, "__file__", str(lab.root / "new_runner.py"))
    for mod, name in [
        (ft69, "_metadata"),
        (ft69, "_cuda"),
        (ft69, "main"),
        (reader.source, "_source"),
        (reader.source, "_identity"),
        (reader.phase, "capture"),
        (ft69.acquisition, "native_assets"),
    ]:
        monkeypatch.setattr(mod, name, forbidden)
    before = encode(bank.data[:4])
    result = reader.load(lab.root)
    assert all(x is y for x, y in zip(result[:4], bank.data[:4], strict=True))
    passes = result[-1]
    assert tuple(passes) == ("forward", "reverse")
    expected = list(bank.data[-1])
    assert len(expected) == 312
    for order, grid in passes.items():
        assert list(grid) == expected
        assert all(
            tuple(g) == ("native", "left5", "left160", "left165") for g in grid.values()
        )
        for receipt in bank.receipts[order]:
            r = grid[receipt["id"]][receipt["view"]]
            assert encode(r) == encode(receipt["read"])
            assert r.keys() == {
                "text",
                "avg_logprob",
                "compression_ratio",
                "no_speech_prob",
            }
        assert (
            sum(r["text"] == "" for group in grid.values() for r in group.values()) == 1
        )
    first = passes["forward"][expected[0]]["native"]
    assert struct.pack("<f", first["avg_logprob"]) == struct.pack("<f", -0.0)
    assert first != passes["reverse"][expected[0]]["native"]
    assert encode(reader.load(lab.root)) == encode(result)
    assert before == encode(bank.data[:4]) and capsys.readouterr() == ("", "")


@pytest.mark.parametrize(
    "fault",
    [
        "git",
        "dirty",
        "binary",
        "identity",
        "code",
        "geometry",
        "stage",
        "authority",
        "views",
        "orders",
        "schedule",
        "pairs",
        "extra",
    ],
)
def test_resealed_plan_never_changes_the_historical_contract(lab, fault):
    index = lab.index
    if fault == "git":
        index["source"]["git"] = index["binary"]["git"] = "b" * 40
    elif fault == "dirty":
        index["source"]["dirty"] = True
    elif fault == "binary":
        index["binary"]["test"] = "other"
    elif fault == "identity":
        index["identity"]["default_beam"] = 3
    elif fault == "code":
        index["code"]["delivery_phase_run.py"] = "c" * 64
    elif fault == "geometry":
        index["geometry"]["extractor"] = "c" * 64
    elif fault == "stage":
        index["stage"] = "report"
    elif fault == "authority":
        index["production_authorized_by_report"] = True
    elif fault in ("orders", "views"):
        index[fault].reverse()
    elif fault in ("schedule", "pairs"):
        index["paired" if fault == "pairs" else fault] = "0" * 64
    else:
        index["unbound"] = True
    lab.seal()
    with pytest.raises(Invalid):
        reader.load(lab.root)


@pytest.mark.parametrize(
    "fault", ["seal", "missing", "changed", "extra", "mode", "symlink", "drift"]
)
def test_only_the_private_closed_file_set_can_supply_the_reads(lab, fault, monkeypatch):
    lab.seal()
    target = lab.folder / "reverse.json"
    if fault == "seal":
        monkeypatch.setattr(reader, "TURBO", "0" * 64)
    elif fault == "missing":
        target.unlink()
    elif fault == "changed":
        target.write_bytes(lab.files["forward.json"])
    elif fault == "extra":
        (lab.folder / "extra").touch()
    elif fault == "mode":
        target.chmod(0o644)
    elif fault == "symlink":
        target.unlink()
        target.symlink_to(lab.folder / "forward.json")
    else:
        verify = reader.phase.verify

        def replace(*args):
            result = verify(*args)
            target.write_bytes(b"{}")
            return result

        monkeypatch.setattr(reader.phase, "verify", replace)
    with pytest.raises(Invalid):
        reader.load(lab.root)


@pytest.mark.parametrize(
    "fault",
    ["swap", "omitted", "wire", "stats", "view", "precision", "summary", "canonical"],
)
def test_resealed_bytes_still_require_ordered_wire_and_rebuilt_metrics(lab, fault):
    name = "reverse.json"
    row = reader.source._load_pass(lab.files[name])
    client = row["client"]
    if fault == "swap":
        client[-2], client[-1] = client[-1], client[-2]
    elif fault == "omitted":
        client.pop()
    elif fault == "wire":
        row["server"]["calls"][0]["pcm_sha256"] = "b" * 64
    elif fault == "stats":
        client[0]["read"]["avg_logprob"] = 0.0  # sign of the wire zero
    elif fault == "view":
        client[0]["view"] = "parakeet"
    elif fault == "precision":
        row["server"]["calls"][0]["no_speech_prob"] = client[0]["read"][
            "no_speech_prob"
        ] = 0.1
    elif fault == "summary":
        name = "metrics.json"
        row = reader.source._load_pass(lab.files[name])
        row["reverse"]["all"]["empty"] += 1
    lab.files[name] = encode(row) + (b" " if fault == "canonical" else b"")
    lab.seal()
    with pytest.raises(Invalid):
        reader.load(lab.root)


@pytest.mark.parametrize("fault", ["prefix", "delivery", "reread"])
def test_wave_geometry_and_single_original_read_are_required(
    lab, bank, fault, monkeypatch
):
    lab.seal()
    cases, ledger, base, items, views = bank.data
    k = next(iter(views))
    items, views = items.copy(), views.copy()
    if fault == "prefix":
        p = views[k]["left5"]
        views[k] = dict(views[k], left5=np.frombuffer(b"\x01" + p.base[1:], "<f4"))
    elif fault == "delivery":
        items[k] = None
    else:
        items[k] = dict(items[k], reads=items[k]["reads"] * 2)
    monkeypatch.setattr(
        reader.phase, "load", lambda root: (cases, ledger, base, items, views)
    )
    with pytest.raises(Invalid):
        reader.load(lab.root)
