"""Check FA1 comparisons on in-memory fakes. No models, audio, network or CUDA."""

import hashlib
import json

import pytest

import factor_audit as audit
from experiment import Invalid


def test_unchanged_decoder_matches_each_real_cut_not_best_text():
    values = ["Nexa, apagá la luz", "sólo un ejemplo", "dos"]
    rows = {("k", i): dict(reads=[dict(text=t)]) for i, t in enumerate(values)}
    grid = {
        "k": [
            {"000": {"text": s}}
            for s in ("Nexa apaga la luz", "dos", "sólo un ejemplo")
        ],
        "empty": [],
    }
    assert audit.parity(rows, grid) == dict(
        n=3, raw_different=3, normalized_different=2
    )
    grid["k"].pop()
    with pytest.raises(Invalid):
        audit.parity(rows, grid)


def test_costs_do_not_invent_memory_samples_or_sum_workers_across_banks():
    times = [
        {k: dict(wall_ms=t, worker_ms=t - 1, cpu_ms=t * 2) for k in audit.fr.CELLS}
        for t in (3, 9)
    ]
    c = dict(
        calls=16,
        elapsed_ms=400,
        cpu_ms=505,
        peak_rss_kib=20,
        gpu_samples=[[3349, 64, 80], [2010, 70, 40]],
        process_gpu_mib=[None, None],
    )
    result = audit.costs(dict(timings={"x": times, "y": []}, cost=c))
    assert result["cells"]["111"]["wall_ms"] == dict(n=2, p50=3, p95=9, p99=9)
    assert result["sampled_process_mib"] is None and result["memory_samples"] == 0
    assert result["min_free_mib"] == 2010 and result["max_temperature_c"] == 70
    c["process_gpu_mib"] = [None, 512]
    assert audit.costs(dict(timings={"x": times}, cost=c))["sampled_process_mib"] == 512


def test_audit_link_has_no_partial_read_or_overwrite(tmp_path, monkeypatch):
    target = tmp_path / "fa1-test.json"
    monkeypatch.setattr(audit, "evaluate", lambda *args: {"k": 2})
    args = tmp_path, None, None, None, target
    audit.run(*args, None)
    ref = target.read_bytes()
    assert json.loads(ref) == {"k": 2}
    pin = hashlib.sha256(ref).hexdigest()
    audit.run(*args, pin)
    with pytest.raises(Invalid):
        audit.run(*args, None)
    with pytest.raises(Invalid):
        audit.run(*args, "1" * 64)
    with pytest.raises(FileExistsError):
        audit.publish(target, b"bad")
    monkeypatch.setattr(audit, "evaluate", lambda *a: {"k": 3})
    with pytest.raises(Invalid):
        audit.run(*args, pin)
    assert list(tmp_path.iterdir()) == [target] and ref == target.read_bytes()


def test_cli_does_not_echo_input_failures(tmp_path, monkeypatch, capsys):
    def caught(*args):
        raise Invalid("sensitive value")

    monkeypatch.setattr(audit, "run", caught)
    assert audit.main([str(tmp_path)] * 7) == 2
    assert capsys.readouterr() == ("invalid evidence\n", "")


@pytest.mark.parametrize(
    "bad", ["pin", "sources", "split", "counts", "cases", "interval"]
)
def test_rejects_wrong_linkages_across_stages(tmp_path, monkeypatch, bad):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    folder = tmp_path / "fa1-synthetic"
    folder.mkdir()
    si = tmp_path / "si1-data"
    si.mkdir()
    prior = dict(groups={k: {"pins": {"segments.jsonl": k}} for k in audit.fr.SPLITS})
    monkeypatch.setattr(audit.si, "bound_report", lambda p: ({}, prior))
    monkeypatch.setattr(audit.si, "restore", lambda *args: ({"k": 1}, None, None, {}))

    def load(root, out, split, pin):
        return (
            {"k": 2 if bad == "cases" else 1},
            {"k": []},
            dict(
                source={"git": "bad" if bad == "sources" else audit.ORIGIN},
                inputs={"segments_sha256": "no" if bad == "interval" else split},
            ),
        )

    monkeypatch.setattr(audit.fr, "load", load)
    monkeypatch.setattr(audit, "costs", lambda *a: {})
    monkeypatch.setattr(audit.fr, "COUNTS", dict.fromkeys(audit.fr.SPLITS, (1, 0)))
    sequence = iter(audit.fr.SPLITS)
    monkeypatch.setattr(
        audit.scorer,
        "summarize",
        lambda *args: dict(
            coverage={"all": {"cuts": int(bad == "counts")}},
            split="fake" if bad == "split" else next(sequence),
        ),
    )
    pins = []
    for s in audit.fr.SPLITS:
        (folder / (s + ".json")).write_bytes(s.encode())
        pins.append(hashlib.sha256(s.encode()).hexdigest())
    if bad == "pin":
        pins[-1] = pins[0]
    with pytest.raises(Invalid):
        audit.evaluate(tmp_path, folder, si, pins)
