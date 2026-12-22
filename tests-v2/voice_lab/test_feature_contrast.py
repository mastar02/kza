"""Authenticated CP223 contrasts, with eight real producer calls on doubles."""

import copy
import json
from pathlib import Path
import pytest

import feature_budget as budget
import feature_contrast as compare
from experiment import Invalid
from hybrid_run import encode, sha
import test_feature_cost as simulated

trial, lab = simulated.trial, simulated.lab


@pytest.fixture
def series(lab, monkeypatch):
    root, calls, initial = lab
    reference = budget._reference
    source = simulated._source()
    source["runner"] = compare.PRODUCER
    monkeypatch.setattr(budget, "_scope", lambda path: (0, source))
    monkeypatch.setattr(
        budget, "_reference", lambda r, p, g, info, o: reference(r, p, g, initial, o)
    )
    pins = [budget.run(root, *cell) for cell in compare.RUNS]
    monkeypatch.setattr(
        compare, "_environment", lambda path: (5, source, dict(runner="1" * 40))
    )
    return root, pins, calls


def test_all_serialized_inputs_reconstruct_the_contrast(series, capsys):
    root, pins, calls = series
    assert compare.main([str(root), *pins]) == 0
    pin = capsys.readouterr().out.strip()
    raw = (root / compare.OUT / "summary.json").read_bytes()
    assert sha(raw) == pin
    doc = json.loads(raw)
    assert doc["source"]["runner"] == compare.PRODUCER != doc["scorer"]["runner"]
    assert set(doc["runs"].values()) == set(pins)
    assert doc["results"]["distinct_pcm"] == 22
    assert doc["results"]["runs"]["reverse"]["mixed"]["pair_ns"]["p99"] == 31
    assert compare.run(root, tuple(pins), pin) == pin
    assert len(calls) == 8
    with pytest.raises(Invalid, match="cp225_exists"):
        compare.run(root, pins)
    with pytest.raises(Invalid):
        compare.run(root, pins, "3" * 64)
    assert compare.main([str(root), *pins, "--verify", pin, "--verify", pin]) == 1
    s = capsys.readouterr()
    assert not s.out and s.err == "cp225_invalid\n"


@pytest.mark.parametrize(
    "change",
    [
        "producer",
        "engine",
        "grid",
        "score",
        "bool",
        "order",
        "encoding",
        "extra",
        "previous",
        "cross",
        "swap",
        "fewer",
        "duplicate",
        "badpin",
        "gpu",
        "threads",
        "changed",
    ],
)
def test_bad_cells_do_not_produce_an_outcome(series, monkeypatch, change):
    root, pins, calls = series
    target = root / "cp223-cpu-forward" / "summary.json"
    d = json.loads(target.read_bytes())
    if change == "previous":
        ref = root / "cp216-base-4-reverse" / "summary.json"
        ref.write_bytes(b"{}")
    elif change == "swap":
        pins[0], pins[1] = pins[1], pins[0]
    elif change == "fewer":
        pins.pop()
    elif change == "duplicate":
        pins[-1] = pins[0]
    elif change == "badpin":
        pins[0] = "a" * 63
    elif change == "gpu":
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    elif change == "threads":
        monkeypatch.setenv("OPENBLAS_NUM_THREADS", "2")
    elif change == "changed":
        old = compare._environment
        stamps = iter([1, 2])
        monkeypatch.setattr(
            compare, "_environment", lambda path: (next(stamps), *old(path)[1:])
        )
    else:
        if change == "producer":
            d["source"]["runner"] = "e" * 40
        elif change == "engine":
            d["source"]["cpu"]["num_workers"] = True
        elif change == "grid":
            d["inventory"]["order"].reverse()
        elif change == "score":
            d["result"]["vs_cpu"]["primary"]["words_changed"] += 1
        elif change == "bool":
            d["result"]["vs_cpu"]["primary"]["words_changed"] = False
        elif change == "order":
            d["order"] = "reverse"
        elif change == "extra":
            d["metadata"] = {}
        elif change == "cross":
            d = json.loads((root / "cp223-cpu-reverse" / "summary.json").read_bytes())
            d["payload"]["load_ns"] += 1
        else:
            assert change == "encoding"
        raw = encode(d) + (b" " if change == "encoding" else b"")
        target.write_bytes(raw)
        pins[0] = sha(raw)
    if change == "cross":
        assert len(set(pins)) == len(pins)
    reasons = {
        "cross": "wt102_row",
        "extra": "cp225_header",
        "order": "cp225_header",
        "producer": "cp225_origin",
        "engine": "cp225_origin",
        "grid": "cp225_origin",
        "encoding": "cp225_origin",
        "score": "cp225_result",
        "bool": "cp225_result",
        "duplicate": "cp225_unique",
        "changed": "cp225_changed",
    }
    with pytest.raises(Invalid, match=reasons.get(change)):
        compare.run(root, pins)
    assert len(calls) == 8 and not (root / compare.OUT).exists()


@pytest.mark.parametrize("mode", ["ok", "missing", "duplicate", "diverged", "changed"])
def test_only_an_unchanged_producer_can_supply_the_identity(lab, monkeypatch, mode):
    root, _, _ = lab
    info = copy.deepcopy(simulated._source())
    prior = copy.deepcopy(info)
    monkeypatch.setattr(budget, "_scope", lambda path: (12, info))

    def git(path, cmd, *args):
        assert path == Path(compare.__file__).resolve().parents[2]
        if cmd == "merge-base":
            assert args == (compare.PRODUCER, "HEAD")
            return "f" * 40 if mode == "diverged" else compare.PRODUCER
        names = sorted("tests-v2/voice_lab/" + p for p in info["modules"])
        if cmd == "ls-files":
            assert args == ("--", *names)
            if mode == "duplicate":
                return "\n".join([names[1], *names[1:]])
            return "\n".join(names[:-1] if mode == "missing" else names)
        assert (cmd, *args) == (
            "diff",
            "--name-only",
            compare.PRODUCER,
            "HEAD",
            "--",
            *names,
        )
        return "feature_budget.py" if mode == "changed" else ""

    monkeypatch.setattr(budget.edge.fixture, "git", git)
    if mode == "ok":
        state, source, scorer = compare._environment(root)
        assert (
            state[0] == 12
            and info == prior
            and source == dict(prior, runner=compare.PRODUCER)
        )
        assert scorer["runner"] == prior["runner"]
        assert set(scorer["modules"]) == {"feature_contrast.py", "feature_cost.py"}
    else:
        with pytest.raises(Invalid, match="cp225_runner|cp225_parent"):
            compare._environment(root)
