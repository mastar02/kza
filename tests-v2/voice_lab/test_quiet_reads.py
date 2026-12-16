"""Synthetic QD7-shaped captures plus a worker double, with no model access."""

from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import pytest

import quiet_reads as r
from experiment import Invalid
from hybrid_run import encode, sha
from test_quiet_follow_score import traces


def lines(table):
    return b"".join(map(encode, table.values()))


def reseal(d, folder):
    data = "".join(f"{sha((folder/k).read_bytes())}  {k}\n" for k in r.FILES).encode()
    (folder / "output.pins").write_bytes(data)
    next(a for a in d.arms if a[1] == folder.name)[3] = sha(data)


@pytest.fixture
def lab(monkeypatch):
    with TemporaryDirectory(prefix="quiet-reads-") as tmp:
        root = Path(tmp).resolve()
        d = SimpleNamespace(
            root=root, out=root / "qd-reads", arms=[], calls=[], git="0" * 40
        )
        for i, k in enumerate(("a", "b", "c")):
            folder = root / f"rc{38+i}qd{7+i}r1"
            path = folder / "waves"
            path.mkdir(parents=True)
            if not i:
                cases, rms, activity, events = traces(path)
                (path / "manifest.jsonl").write_bytes(lines(cases))
                pins = {p: r.exp.digest(p) for p in path.iterdir()}
                d.ids = list(cases)
                monkeypatch.setattr(r, "MANIFEST", sha(lines(cases)))
                monkeypatch.setattr(r, "ACTIVITY", sha(lines(activity)))
                monkeypatch.setattr(r.bank, "bank", lambda args: (cases, rms, pins))
            else:
                for p in pins:
                    (path / p.name).write_bytes(p.read_bytes())
            data = deepcopy(events)
            if i == 1:
                data[d.ids[0]]["clips"][0]["leading_speech_cut"] = True
                data[d.ids[1]]["clips"][0]["command_tail"] = "continued"
            for key in d.ids:
                if i == 2 or i == 1 and key == d.ids[2]:
                    data[key].update(clips=[], selected=0)
            (folder / "capture.jsonl").write_bytes(lines(data))
            (folder / "activity.jsonl").write_bytes(lines(activity))
            (folder / "commit").write_text(k * 40 + "\n")
            d.arms.append([k, folder.name, k * 40, ""])
            reseal(d, folder)

        def invoke(model, slot, pcm, cell):
            assert (
                model == slot == "fixture" and cell == "000" and pcm.dtype == np.float32
            )
            d.calls.append(pcm.copy())
            return dict(
                text="sintético",
                avg_logprob=-0.5,
                compression_ratio=1.0,
                no_speech_prob=0.0,
            ), dict(wall_ms=2.0, worker_ms=1, cpu_ms=0.1)

        monkeypatch.setattr(r.fa, "_environment", lambda: None)
        monkeypatch.setattr(r.fa, "_source", lambda: dict(git=d.git, fixture="FA1"))
        monkeypatch.setattr(r.fa, "_packages", lambda: {})
        monkeypatch.setattr(r.audit, "source", lambda: dict(runners={}))
        monkeypatch.setattr(r.ep.br.si, "weights", lambda _: {})
        monkeypatch.setattr(
            r.fa,
            "_model",
            lambda _: (
                "fixture",
                dict(before=[5000, 60, 0], ready=[2300, 71, 34], load_ms=2.5),
            ),
        )
        monkeypatch.setattr(r.fa, "_worker", lambda: "fixture")
        monkeypatch.setattr(r.fa, "_sample", lambda: [2400, 70, 24])
        monkeypatch.setattr(r.ep.br.recognize, "gpu_mib", lambda: 400)
        monkeypatch.setattr(r.fa, "_invoke", invoke)
        yield d


def test_full_binding_uses_only_unique_intervals_and_verifies_without_gpu(
    lab, monkeypatch
):
    d = lab
    seal = r.run(d.root, d.out, d.arms)
    assert len(d.calls) == 6
    for original, padded in zip(d.calls[::2], d.calls[1::2], strict=True):
        np.testing.assert_array_equal(padded, np.pad(original, (5120, 0)))
    monkeypatch.setattr(r.fa, "_model", lambda _: pytest.fail("GPU"))
    d.git = "f" * 40
    cases, events, reads, report = r.verified(d.root, d.out, d.arms, seal)
    assert (
        report["unique_pairs"] == 3
        and report["deliveries"] == 5
        and report["signals"] == 3
    )
    assert report["files"]["c"] == sha(b"") and not reads["c"]
    assert list(events["c"]) == list(cases) == d.ids
    assert list(reads["a"]) == [(k, 0) for k in d.ids]
    a, b = reads["a"][d.ids[0], 0], reads["b"][d.ids[0], 0]
    assert a["reads"] == b["reads"] and len(a["reads"]) == 2
    assert not a["leading_speech_cut"] and b["leading_speech_cut"]
    assert reads["b"][d.ids[1], 0]["command_tail"] == "continued"
    assert r.run(d.root, d.out, d.arms, seal) == seal
    assert len(d.calls) == 6


def test_one_arm_and_no_accidental_gpu_from_verify(lab):
    d = lab
    with pytest.raises(Invalid):
        r.verified(d.root, d.out, d.arms, None)
    assert not d.calls
    seal = r.run(d.root, d.out, d.arms[:1])
    assert list(r.verified(d.root, d.out, d.arms[:1], seal)[2]) == ["a"]
    with pytest.raises(Invalid):
        r.run(d.root, d.out, d.arms[:1])


@pytest.mark.parametrize(
    "defect",
    [
        "no_arms",
        "name",
        "same_origin",
        "path",
        "sha",
        "commit",
        "grid",
        "activity",
        "audio",
        "capture",
        "primary",
    ],
)
def test_invalid_capture_aborts_before_model(lab, defect):
    d = lab
    args = d.arms
    folder = d.root / args[1][1]
    if defect == "no_arms":
        args.clear()
    if defect == "name":
        args[1][0] = "a"
    if defect == "same_origin":
        args[1][1:] = args[0][1:]
    if defect == "path":
        args[0][1] = "../rc38qd7r1"
    if defect == "sha":
        args[0][3] = "0" * 64
    if defect == "commit":
        args[0][2] = "b" * 40
    if defect in ("grid", "activity", "audio", "capture"):
        name = dict(
            grid="waves/manifest.jsonl",
            activity="activity.jsonl",
            audio=f"waves/{d.ids[0]}.wav",
            capture="capture.jsonl",
        )[defect]
        (folder / name).write_bytes(b"x")
        if defect != "capture":
            reseal(d, folder)
    if defect == "primary":
        path = folder / "capture.jsonl"
        rows = [r.ep.parse(line) for line in path.read_bytes().splitlines()]
        rows[0]["trace"][86][0] = 0.25
        path.write_bytes(b"".join(map(encode, rows)))
        reseal(d, folder)
    with pytest.raises(Invalid):
        r.run(d.root, d.out, args)
    assert not d.calls and not d.out.exists()


@pytest.mark.parametrize(
    "defect",
    ["shared", "duplicate", "extra", "metadata", "clock", "origin", "seal", "wire"],
)
def test_report_and_read_tampering_even_when_resealed(lab, defect):
    d = lab
    pin = r.run(d.root, d.out, d.arms)
    report = d.out / "report.json"
    body = r.ep.parse(report.read_bytes())
    path = d.out / "b.jsonl"
    rows = [r.ep.parse(line) for line in path.read_bytes().splitlines()]
    if defect == "shared":
        rows[0]["reads"][1]["text"] = "cambio"
    if defect == "duplicate":
        rows.append(rows[0])
    if defect == "extra":
        (d.out / "extra").touch()
    if defect == "metadata":
        rows[0]["leading_speech_cut"] = False
    if defect == "clock":
        body["samples"][0][1][1] = 79
    if defect == "origin":
        body["source"]["fixture"] = "changed"
    if defect == "wire":
        # Tamper an unshared interval in A. Metadata rebinding alone cannot
        # catch instrument values not representable as f32.
        path = d.out / "a.jsonl"
        rows = [r.ep.parse(line) for line in path.read_bytes().splitlines()]
        rows[2]["reads"][0]["avg_logprob"] = -0.123456789
    path.write_bytes(b"".join(map(encode, rows)))
    body["files"][path.stem] = r.exp.digest(path)
    report.write_bytes(encode(body))
    with pytest.raises(Invalid):
        r.verified(
            d.root,
            d.out,
            d.arms,
            "0" * 64 if defect == "seal" else r.exp.digest(report),
        )
    assert pin and len(d.calls) == 6


def test_no_completion_marker_after_meter_failure(lab, monkeypatch):
    samples = iter(([2300, 65, 10], [1299, 70, 15]))

    def meter():
        sample = next(samples)
        r.fa._budget(sample, False)
        return sample

    monkeypatch.setattr(r.fa, "_sample", meter)
    with pytest.raises(Invalid, match="budget"):
        r.run(lab.root, lab.out, lab.arms)
    assert not (lab.out / "report.json").exists()


def test_do_not_publish_after_late_input_drift(lab, monkeypatch):
    original = r.ep.compare

    def change(*args, **kwargs):
        result = original(*args, **kwargs)
        if "infer" in kwargs:
            (lab.root / lab.arms[1][1] / "activity.jsonl").write_bytes(b"changed")
        return result

    monkeypatch.setattr(r.ep, "compare", change)
    with pytest.raises(Invalid, match="changed"):
        r.run(lab.root, lab.out, lab.arms)
    assert not (lab.out / "report.json").exists()
