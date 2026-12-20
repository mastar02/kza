"""FT113-I. Rebuild fabricated FT93 artifacts with the real validators."""

import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from experiment import Invalid
from hybrid_run import encode, sha
import prefix_semantic_run as lab
import test_prefix_replay as history

# Keep the historical receipts, PCM ordering and model access traps of FT93-R.
build = history.build
NAMES = lab.replay.consensus.NAMES + lab.replay.consensus.OPTIONAL


def test_only_the_local_metric_can_be_sealed(monkeypatch):
    remote = SimpleNamespace(__file__=__file__, report=None)
    monkeypatch.setitem(sys.modules, "prefix_semantics", remote)
    with pytest.raises(Invalid, match="ft113_metric"):
        lab._metric()


def _score(slots, runs, readings):
    assert tuple(readings) == NAMES
    pcm = lab.replay.base.words.matrix(slots, runs)
    assert all(set(r) == set(pcm) for r in readings.values())
    first = readings["review-cpu"][next(iter(pcm))]
    hit = int(first["text"] == history.CONTROL)
    return dict(
        schema="nexa-synthetic-ft113-semantics-v1",
        synthetic_only=True,
        production_authorized_by_report=False,
        physical_actions_measured=False,
        independent_validation=False,
        functional_success_measured=False,
        families=dict(lab.replay.consensus._FAMILY),
        slots=len(slots),
        distinct_pcm=len(pcm),
        order_sha256=sha(encode(list(pcm))),
        groups={"all": {"scheduled": len(slots), "control": hit}},
        positions={"a": {"semantic": {"control": [0] if hit else []}}, "b": {}},
    )


@pytest.fixture
def sealed(build, monkeypatch):
    metric = SimpleNamespace(__file__=__file__, report=_score)
    monkeypatch.setattr(lab, "_metric", lambda: metric)

    def create(suite="vd54", difference=None):
        r = build(suite=suite, extended=True, difference=difference)
        monkeypatch.setattr(lab.exp, "source", lambda: {"git": lab.FT93})
        pin = lab.replay.run(*r.args)
        r.calls.clear()
        monkeypatch.setattr(lab.exp, "source", lambda: {"git": "a" * 40})
        r.metric = metric
        r.prior = r.out
        r.out = r.root / f"ft113-{suite}"
        r.args = (r.root, suite, r.geom, pin, r.specs)
        r.cli = [str(r.root), suite, r.geom, pin, *r.specs]
        return r

    return create


@pytest.mark.parametrize(
    ("suite", "difference", "different"),
    [("ba1", "risk", True), ("vd54", None, False), ("vd54", "tokens", False)],
)
def test_cli_rebuilds_both_orders_without_overwriting_history(
    sealed, suite, difference, different, capsys
):
    r = sealed(suite, difference)
    original = lab._snapshot(r.prior)
    assert lab.main([*r.cli[:4], *reversed(r.specs)]) == 0
    assert r.calls == [suite, suite]
    files = {p.name: lab.store.locked(p) for p in r.out.iterdir()}
    assert set(files) == {"forward.json", "reverse.json", "index.json"}
    for raw in files.values():
        assert encode(json.loads(raw)) == raw
        assert not any(
            t in raw for t in (b"Nexa", b"fictional-script-", str(r.root).encode())
        )
    pin = sha(files["index.json"])
    captured = capsys.readouterr()
    assert captured.err == "" and captured.out == pin + "\n"
    header = json.loads(files.pop("index.json"))
    prior = json.loads(lab.store.locked(r.prior / "index.json"))
    assert header["schema"] == "nexa-synthetic-ft113-v1"
    assert header["source"]["git"] == "a" * 40
    assert header["source"]["metric"] == lab.exp.digest(Path(__file__))
    assert header["source"]["driver"] == lab.exp.digest(Path(lab.__file__))
    assert header["source"]["ft93"] == prior["source"]
    assert header["ft93_sha256"] == r.args[3] != pin
    assert header["ft93_reports_differ"] == prior["reports_differ"]
    assert header["readers"] == prior["readers"]
    assert header["geometry"] == r.geom and header["bank"] == suite
    assert header["slots"] == (1204 if suite == "ba1" else 240)
    assert header["distinct_pcm"] == 3
    assert header["files"] == {k: sha(v) for k, v in files.items()}
    assert header["divergent"] is (difference is not None)
    assert header["reports_differ"] is different
    assert all(header[k] is flag for k, flag in lab.FLAGS.items())
    for i, direction in enumerate(("forward", "reverse")):
        raw = files[direction + ".json"]
        result = json.loads(raw)
        assert result["groups"]["all"]["control"] == int(i and different)
        assert result["order_sha256"] == prior["order_sha256"]
    unchanged = lab._snapshot(r.out)
    assert lab.main([*r.cli, "--verify", pin]) == 0
    assert capsys.readouterr().out == pin + "\n"
    assert r.calls == [suite] * 4
    with pytest.raises(Invalid, match="ft113_exists"):
        lab.run(*r.args)
    assert lab._snapshot(r.prior) == original and lab._snapshot(r.out) == unchanged


def test_exact_seven_reader_identity_and_pins_are_mandatory(sealed, capsys):
    r = sealed()
    head, specs = r.cli[:4], r.specs
    for bad in (
        specs[:5],
        specs[:-1],
        specs + specs[:1],
        [*specs[:-1], specs[0]],
        [*specs[:-1], "unknown=" + "1" * 64],
        [*specs[:-1], "review-cpu=" + specs[0].split("=")[1]],
        [*specs[:-1], "review-cpu=" + "F" * 64],
        [*specs[:-1], "review-cpu=" + "f" * 64],
        [*specs, "--verify", "0" * 64, "--verify", "1" * 64],
    ):
        assert lab.main([*head, *bad]) == 2
    for i in [2, 3]:
        assert lab.main([*r.cli[:i], "0" * 64, *r.cli[i + 1 :]]) == 2
    with pytest.raises(Invalid, match="ft113_bank"):
        lab.run(r.root, "../vd54", *r.args[2:])
    captured = capsys.readouterr()
    assert not captured.out and captured.err == "FT113-I invalid\n" * 11
    assert not r.out.exists()


@pytest.mark.parametrize(
    "fault",
    [
        "revision",
        "driver",
        "summary",
        "historical_report",
        "reader",
        "extra",
        "mode",
        "source",
    ],
)
def test_resealed_history_never_reaches_the_metric(sealed, monkeypatch, fault):
    r = sealed()
    r.metric.report = lambda *_: pytest.fail("unverified history")
    index = r.prior / "index.json"
    doc = json.loads(index.read_bytes())
    if fault == "revision":
        doc["source"]["git"] = "a" * 40
    elif fault == "driver":
        doc["source"]["replay"] = "f" * 64
    elif fault == "summary":
        doc["readers"]["nano"]["divergent"] += 1
    elif fault == "historical_report":
        path = r.prior / "reverse.json"
        path.write_bytes(encode({"counts": 0}))
        doc["files"][path.name] = sha(path.read_bytes())
    elif fault == "reader":
        path = r.dirs["review-cpu"] / "passes.json"
        data = json.loads(path.read_bytes())
        data["passes"][1].reverse()
        path.write_bytes(encode(data))
        reader = path.with_name("index.json")
        body = json.loads(reader.read_bytes())
        body["files"][path.name] = sha(path.read_bytes())
        reader.write_bytes(encode(body))
        r.specs[-1] = "review-cpu=" + sha(reader.read_bytes())
        doc["readers"]["review-cpu"]["index_sha256"] = sha(reader.read_bytes())
    elif fault == "extra":
        lab.store.publish(r.prior / "extra", b"{}")
    elif fault == "mode":
        (r.prior / "forward.json").chmod(0o644)
    else:
        source = lab.replay._sources(True)
        monkeypatch.setattr(
            lab.replay, "_sources", lambda _: dict(source, metric="0" * 64)
        )
    index.write_bytes(encode(doc))
    with pytest.raises(Invalid):
        lab.run(*r.args[:3], sha(index.read_bytes()), r.specs)
    assert not r.out.exists()


@pytest.mark.parametrize(
    "fault",
    [
        "digest",
        "type",
        "family",
        "flag",
        "key",
        "text",
        "position",
        "mutation",
        "unstable",
    ],
)
def test_no_forged_or_free_text_results(sealed, fault):
    r = sealed()
    calls = []

    def wrong(slots, runs, reads):
        data = _score(slots, runs, reads)
        calls.append(True)
        if fault == "digest":
            data["order_sha256"] = "f" * 64
        elif fault == "type":
            data["slots"] = float(len(slots))
        elif fault == "family":
            data["families"]["review-cpu"] = "nemo"
        elif fault == "flag":
            data["physical_actions_measured"] = 0
        elif fault == "key":
            data["groups"]["inventada"] = 1
        elif fault == "text":
            data["positions"]["a"]["semantic"]["control"] = history.OFF
        elif fault == "position":
            data["positions"]["a"]["semantic"]["control"] = [len(slots)]
        elif fault == "mutation":
            next(iter(reads["q17"].values()))["tokens"] = 9
        else:
            data["groups"]["all"]["scheduled"] += len(calls)
        return data

    r.metric.report = wrong
    with pytest.raises(Invalid, match="ft113_(report|reads|repeat)"):
        lab.run(*r.args)
    assert not r.out.exists()


@pytest.mark.parametrize("fault", ["metric", "history", "order", "reader"])
def test_drift_before_publication_is_rejected(sealed, monkeypatch, fault):
    r = sealed()
    inventory = lab.replay.base._inventory

    def changed(*args):
        slots, runs, pcm = inventory(*args)
        if len(r.calls) == 2:
            if fault == "metric":
                r.metric.__file__ = lab.__file__
            elif fault == "history":
                (r.prior / "index.json").write_bytes(b"{}")
            elif fault == "order":
                pcm = dict(reversed(list(pcm.items())))
            else:
                (r.dirs["nano"] / "forward.json").write_bytes(b"{}")
        return slots, runs, pcm

    monkeypatch.setattr(lab.replay.base, "_inventory", changed)
    with pytest.raises(Invalid, match="ft113_drift"):
        lab.run(*r.args)
    assert not r.out.exists()


@pytest.mark.parametrize(
    "fault", ["pin", "body", "extra", "late", "history", "symlink", "driver"]
)
def test_verify_is_read_only_and_authenticates_the_last_file(
    sealed, fault, monkeypatch
):
    r = sealed()
    pin = lab.run(*r.args)
    path = r.out / "reverse.json"
    if fault == "pin":
        pin = r.args[3]
    elif fault == "driver":
        monkeypatch.setattr(lab.exp, "source", lambda: {"git": "b" * 40})
    elif fault == "body":
        path.write_bytes(b"{}")
    elif fault == "extra":
        lab.store.publish(r.out / "extra", b"{}")
    elif fault == "symlink":
        path.unlink()
        path.symlink_to(r.out / "forward.json")
    else:
        verify = lab.replay.vd._verify

        def changed(folder, *args):
            verify(folder, *args)
            if folder == r.out:
                (path if fault == "late" else r.prior / "reverse.json").write_bytes(
                    b"{}"
                )

        monkeypatch.setattr(lab.replay.vd, "_verify", changed)
    before = lab._snapshot(r.out) if fault not in ("symlink", "late") else None
    with pytest.raises(Invalid):
        lab.run(*r.args, pin)
    if before:
        assert lab._snapshot(r.out) == before
