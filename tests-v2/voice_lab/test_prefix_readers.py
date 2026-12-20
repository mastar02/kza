"""FT89-R. Exercise offline receipt binding without inference or hardware."""

from copy import deepcopy
import json

import pytest

from experiment import Invalid
from hybrid_run import encode, sha
import prefix_readers as lab
from test_causal_reads import measure
from test_prefix_words import _bank


@pytest.fixture
def fixture(monkeypatch, tmp_path):
    root = tmp_path.resolve()
    root.chmod(0o700)
    dst = root / "ft85r-vd54"
    dst.mkdir(mode=0o700)
    pins = {k: sha(k.encode()) for k in lab.bank._paths("vd54")}
    summary = dict(streams=pins, synthetic_only=True)
    body = encode(summary)
    lab.store.publish(dst / "summary.json", body)
    calls = []

    def reader(base, bank, ordered):
        assert base == root and bank == "vd54" and ordered == list(pins.values())
        calls.append(ordered)
        return *_bank(dict(extra=2), {}, dict(request=False, extra=1)), summary

    context = dict(engine="numeric")
    monkeypatch.setattr(lab.bank, "_read", reader)
    monkeypatch.setattr(lab, "_source", lambda: dict(git="abc"))
    monkeypatch.setattr(lab, "CONTEXT", {"rnnte": sha(encode(context))})
    monkeypatch.setattr(lab.vd, "_runtime", lambda *args: dict(context))
    monkeypatch.setattr(lab.vd, "_infer", lambda *args: measure(args[-1]))
    return (root, "vd54", sha(body), "rnnte"), calls, root / "ft89r-vd54-rnnte"


def test_two_pass_distinct_views_and_no_inference_on_replay(
    fixture, monkeypatch, capsys
):
    args, calls, out = fixture
    root, bank, pin, name = args
    receipt = lab.run(*args)
    assert len(calls) == 2
    index = json.loads(lab.store.locked(out / "index.json", receipt))
    assert index["name"] == name and index["geometry"] == pin
    assert index["synthetic_only"] and not index["production_authorized_by_report"]
    assert not index["functional_success_measured"]
    assert index["summary"]["divergent"] == 0
    assert index["files"]["forward.json"] == index["files"]["reverse.json"]
    result = json.loads(lab.store.locked(out / "forward.json"))
    assert result["distinct_pcm"] == index["count"] == 5
    assert result["groups"]["request"]["eligible"] == 2
    assert result["groups"]["control"]["eligible"] == 1

    def forbidden(*args):
        pytest.fail("no inference")

    monkeypatch.setattr(lab.vd, "_runtime", forbidden)
    monkeypatch.setattr(lab.vd, "_infer", forbidden)
    assert lab.run(*args, receipt) == receipt
    assert (
        lab.main(
            [str(root), bank, "--name", name, "--geometry", pin, "--verify", receipt]
        )
        == 0
    )
    assert capsys.readouterr().out.strip() == receipt
    with pytest.raises(Invalid):
        lab.run(*args)


def test_reverse_disagreement_is_reported(fixture, monkeypatch):
    args, _, out = fixture

    def divergent(root, name, pcm):
        answer = measure(pcm)
        answer["passes"][1][-1]["read"].update(status="ok", text="Nexa, apagá la luz.")
        return answer

    monkeypatch.setattr(lab.vd, "_infer", divergent)
    pin = lab.run(*args)
    index = json.loads(lab.store.locked(out / "index.json", pin))
    assert index["summary"]["divergent"] == 1
    assert index["files"]["forward.json"] != index["files"]["reverse.json"]
    assert lab.run(*args, pin) == pin


@pytest.mark.parametrize(
    "change",
    [
        "index",
        "forward",
        "reverse",
        "passes",
        "pin",
        "other",
        "lost",
        "source",
        "engine",
        "links",
    ],
)
def test_every_file_and_pin_matter(fixture, monkeypatch, change):
    args, _, out = fixture
    pin = lab.run(*args)
    if change in ("index", "forward", "reverse", "passes"):
        (out / (change + ".json")).write_bytes(b"{}")
    if change == "source":
        monkeypatch.setattr(lab, "_source", lambda: dict(git="abd"))
    if change == "engine":
        monkeypatch.setattr(lab, "CONTEXT", {"rnnte": "0" * 64})
    if change == "pin":
        pin = "0" * 64
    if change == "lost":
        (out / "forward.json").unlink()
    if change == "other":
        lab.store.publish(out / "other", b"x")
    if change == "links":
        (out / "forward.json").unlink()
        (out / "forward.json").symlink_to(out / "reverse.json")
    with pytest.raises(Invalid):
        lab.run(*args, pin)


@pytest.mark.parametrize(
    "change",
    [
        "source",
        "bank",
        "geometry",
        "order",
        "missing",
        "drift",
        "engine",
        "signal",
        "peer",
    ],
)
def test_reject_before_publish(fixture, monkeypatch, change):
    args, calls, out = fixture
    if change == "engine":
        monkeypatch.setattr(lab.vd, "_runtime", lambda *args: dict(other=True))
    if change == "source":
        monkeypatch.setattr(lab, "_source", lambda: dict(count=len(calls)))
    if change == "geometry":
        args = (*args[:2], "0" * 64, args[3])
    if change == "bank":
        args = (args[0], "private", *args[2:])
    if change == "drift":
        original = lab.bank._read

        def modified(*args):
            slots, runs, report = original(*args)
            return slots, runs, dict(report, x=len(calls))

        monkeypatch.setattr(lab.bank, "_read", modified)
    if change == "peer":
        original = lab.bank._read

        def broken(*args):
            slots, runs, report = original(*args)
            runs["bf"][0] = None
            return slots, runs, report

        monkeypatch.setattr(lab.bank, "_read", broken)
    if change in ("order", "missing", "signal"):

        def broken_pass(root, name, pcm):
            run = deepcopy(measure(pcm))
            if change == "order":
                run["passes"][1].reverse()
            if change == "missing":
                run["passes"][1].pop()
            if change == "signal":
                k = next(iter(pcm))
                pcm[k] = pcm[k][::-1]
            return run

        monkeypatch.setattr(lab.vd, "_infer", broken_pass)
    with pytest.raises(Invalid):
        lab.run(*args)
    assert not out.exists()
