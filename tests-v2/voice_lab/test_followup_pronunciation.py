"""OF8-R artificial waveforms, inert backends and independent recomputation."""

from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import followup_pronunciation as lab
import followup_pronunciation_compare as cross
from experiment import Invalid
from fresh_bank import to_wave
from hybrid_run import encode, sha

GIT = "1" * 40


def seal(bank, rows, report):
    raw = b"".join(map(encode, rows))
    (bank / "manifest.jsonl").write_bytes(raw)
    report["manifest"] = sha(raw)
    return sha(encode(report))


@pytest.fixture
def bank(tmp_path, monkeypatch):
    folder = tmp_path / "of8-phones-test"
    target = folder / "bank"
    target.mkdir(parents=True)
    cases = lab.exp.corpus.phrases("tune")
    rows = []
    for i, (key, cond) in enumerate(lab.score.GRID):
        _, speaker, index, _ = key.split("-")
        item = lab.of.ITEMS[int(index)]
        text = cases[int(index)][0]
        named = item != "bare_off"
        if named and cond == "period":
            text = "Nexa. " + text[6:]
        if named and cond == "body":
            text = text[6:]
        samples = 15100
        signal = np.arange(samples, dtype="<i2") + (i if named else int(speaker))
        raw = to_wave(signal.tobytes())
        label = f"{key}-{cond}"
        (target / (label + ".wav")).write_bytes(raw)
        rows.append(
            dict(
                id=label,
                source=key,
                item=item,
                condition=cond,
                text=text,
                applicable=named,
                voice=int(speaker),
                samples=samples,
                onset=5301 if i else 40,
                end=7351 if i else 15000,
                sha256=sha(raw),
            )
        )
    report = dict(
        schema="nexa-of8-phones-v1",
        synthetic_only=True,
        production_authorized_by_report=False,
        source=dict(git=GIT),
    )
    pin = seal(target, rows, report)
    monkeypatch.setattr(lab, "_phones", lambda *_: (rows, report))
    monkeypatch.setattr(lab, "source", lambda: dict(git=GIT))
    return folder, pin, rows, report


def test_crop_uses_only_bounds_and_retains_every_control(bank):
    folder, pin, rows, _ = bank
    _, descriptors, waveforms, _ = lab._plan(folder.parent, folder, pin)
    assert len(descriptors) == len(waveforms) == 48
    assert descriptors[0]["start"] == 0 and descriptors[0]["end"] == 15100
    assert descriptors[1]["start"] == 181 and descriptors[1]["end"] == 12471
    for d, (pcm, digest), r in zip(descriptors, waveforms, rows, strict=True):
        assert r["id"] == d["id"] and d["pcm"] == digest == sha(pcm)
        assert not pcm.flags.writeable and len(pcm) == d["end"] - d["start"]
    assert waveforms[1][0][0] == 182 / 32768
    assert waveforms[1][0][-1] == 12471 / 32768


@pytest.mark.parametrize(
    "fault",
    [
        "duplicate",
        "order",
        "voice",
        "onset",
        "end",
        "text",
        "applicable",
        "extra",
        "sha",
        "control",
        "private",
    ],
)
def test_malformed_bank_even_after_repin(bank, fault):
    folder, _, rows, report = bank
    r = rows[1]
    if fault == "duplicate":
        rows[1] = rows[0]
    if fault == "order":
        rows.reverse()
    if fault == "voice":
        r["voice"] = False
    if fault == "onset":
        r["onset"] = True
    if fault == "end":
        r["end"] = r["samples"] + 1
    if fault == "text":
        r["text"] = "Nexa, prendé la luz"
    if fault == "applicable":
        r["applicable"] = 1
    if fault == "extra":
        r["target"] = "x"
    if fault == "sha":
        r["sha256"] = rows[0]["sha256"]
    if fault == "control":
        rows[9]["onset"] -= 1
    if fault == "private":
        report["synthetic_only"] = False
    pin = seal(folder / "bank", rows, report)
    with pytest.raises(Invalid):
        lab._plan(folder.parent, folder, pin)


def test_comparing_the_body_never_credits_a_missing_name_or_a_negation(bank):
    rows = bank[2]

    def find(item, cond, voice=0):
        return next(
            i
            for i, r in enumerate(rows)
            if (r["item"], r["condition"], r["voice"]) == (item, cond, voice)
        )

    hypothesis = [r["text"] for r in rows]
    hypothesis[find("named_off", "original")] = "Apagá la luz"
    hypothesis[find("named_off", "body", 1)] = "Nexa, apagá la luz"
    hypothesis[find("negated", "period")] = ""
    hypothesis[find("negated", "period", 1)] = "Nexa, prendé la luz"
    hypothesis[find("negated", "period", 2)] = "Nexa, la luz"
    hypothesis[find("bare_off", "body")] = "Nexa, apagá la luz"
    reverse = hypothesis.copy()
    reverse[find("named_off", "original")] = "Nexa, apagá la luz"
    reverse[find("named_on", "split240")] += "."
    result = lab.score.evaluate(rows, dict(forward=hypothesis, reverse=reverse))
    assert (
        result["order_text_disagreements"] == 2
        and result["order_word_disagreements"] == 1
    )
    items = result["paired"]["forward"]
    off = items["named_off"]["body"]["metrics"]
    assert off["exact"] == dict(original=2, variant=2, added=1, removed=1)
    assert off["body_exact"]["variant"] == off["verb"]["variant"] == 3
    assert off["name_added"]["variant"] == off["name_lost"]["original"] == 1
    neg = items["negated"]["period"]["metrics"]
    assert neg["no"]["removed"] == 3
    assert neg["no_missing_empty"]["variant"] == 1
    assert neg["no_missing_nonempty"]["variant"] == 2
    assert neg["no_missing_action"]["variant"] == 1
    assert list(items["bare_off"]) == ["original"]
    assert sum(row["words_changed"] for row in result["bare_replicas"]["forward"]) == 1


@pytest.fixture
def doubles(monkeypatch):
    calls = []

    def adapter(root, name):
        return dict(name=name), ("stamp",)

    monkeypatch.setattr(lab.engines, "identity", adapter)
    br = lab.of.ep.br
    load = dict(before=[8000, 40, 0], ready=[6000, 50, 10], load_ms=20)
    monkeypatch.setattr(br.fa, "_environment", lambda: None)
    monkeypatch.setattr(br.fa, "_model", lambda root: (object(), load))
    monkeypatch.setattr(br.fa, "_worker", object)
    monkeypatch.setattr(br.fa, "_sample", lambda: [6100, 45, 10])
    monkeypatch.setattr(br.recognize, "gpu_mib", lambda: 320)
    monkeypatch.setattr(lab.engines, "time", SimpleNamespace(sleep=lambda _: None))

    def turbo(model, worker, signal, cell):
        assert cell == "000"
        calls.append(("turbo", sha(signal)))
        values = dict(
            text="Nexa, apagá la luz",
            avg_logprob=-0.14,
            compression_ratio=1.0,
            no_speech_prob=0.0,
        )
        return values, dict(worker_ms=12, cpu_ms=4, wall_ms=14)

    def cpu(root, context, payloads):
        observations = []
        for signal, pin in payloads:
            assert not signal.flags.writeable and sha(signal) == pin
            calls.append((context["name"], pin))
            observations.append(dict(text="Apagá la luz", latency_ms=2, cpu_ms=1))
        warm = dict(nonempty=False, latency_ms=1, cpu_ms=1)
        return observations, dict(warm=[warm, warm], load_ms=3, peak_rss_kib=19)

    monkeypatch.setattr(br.fa, "_invoke", turbo)
    monkeypatch.setattr(lab.aux, "_decode", cpu)
    monkeypatch.setattr(
        lab.aux.sm.diagnostics,
        "monitored",
        lambda fn, *args: (fn(*args), dict(errors=0, non_eos_fallbacks=0)),
    )
    return calls


def test_four_process_contract_and_cross_check_need_no_decoder_on_verify(
    bank, doubles, capsys, monkeypatch
):
    folder, pin, _, _ = bank
    root = folder.parent
    phones = ["--phones", str(folder), pin]
    paths = {}
    for name in lab.engines.ENGINES:
        out = root / ("of8-reads-" + name + "-test")
        args = [str(root), str(out), *phones, "--engine", name]
        assert lab.main(args) == 0
        digest = capsys.readouterr().out.strip()
        paths[name] = [str(out), digest]
        assert digest == sha((out / "report.json").read_bytes())
        assert lab.main([*args, "--verify", digest]) == 0
        assert capsys.readouterr().out.strip() == digest
        assert lab.main(args) == 2
        capsys.readouterr()
    assert len(doubles) == 2 * 48 * 5
    _, _, payloads, _ = lab._plan(root, folder, pin)
    plain = [pcm for pcm, _ in payloads]
    turbo = [digest for speaker, digest in doubles if speaker == "turbo"]
    assert turbo == [
        sha(view) for p in plain + plain[::-1] for view in (p, np.pad(p, (5120, 0)))
    ]
    for name in lab.aux.ENGINES:
        assert [digest for speaker, digest in doubles if speaker == name] == turbo[::2]
    monkeypatch.setattr(lab.engines, "generate", lambda *a: pytest.fail("live model"))
    out = root / "of8-cross-test"
    args = [str(root), str(out), *phones]
    for name, (path, digest) in paths.items():
        args.extend(["--" + name, path, digest])
    assert cross.main(args) == 0
    digest = capsys.readouterr().out.strip()
    raw = (out / "report.json").read_bytes()
    result = lab.parse(raw)
    assert sha(raw) == digest and result["production_authorized_by_report"] is False
    assert len(result["slots"]) == 48 and set(result["metrics"]) == set(
        lab.engines.READERS
    )
    assert b"Nexa," not in raw
    assert cross.main([*args, "--verify", digest]) == 0
    assert capsys.readouterr().out.strip() == digest
    assert cross.main([*args, "--verify", "0" * 64]) == 2

    reports = {
        k: lab.parse((Path(path) / "report.json").read_bytes())
        for k, (path, _) in paths.items()
    }
    with pytest.raises(Invalid, match="of8r_engines"):
        cross.combine({k: r for k, r in reports.items() if k != "nano"})
    for key in ("inputs", "source", "phones"):
        altered = deepcopy(reports)
        field = altered["cohere"][key]
        if key == "inputs":
            field[0]["start"] += 1
        else:
            field["git"] = "2" * 40
        with pytest.raises(Invalid, match="of8r_comparison"):
            cross.combine(altered)


@pytest.mark.parametrize("engine", ["nano", "turbo"])
def test_resealed_column_cannot_change_binding_or_order(bank, doubles, engine):
    folder, pin, _, _ = bank
    root = folder.parent
    out = root / f"of8-reads-{engine}-bad"
    args = (root, out, folder, pin, engine)
    report = lab._run(*args, None)
    n = len(doubles)
    target = out / "reverse.jsonl"
    raw = target.read_bytes()
    lines = raw.splitlines(keepends=True)
    for variant in (
        b"".join(lines[:-1]),
        b"".join([lines[1], *lines[1:]]),
        (out / "forward.jsonl").read_bytes(),
    ):
        target.write_bytes(variant)
        tampered = deepcopy(report)
        tampered["files"]["reverse"] = sha(variant)
        (out / "report.json").write_bytes(encode(tampered))
        with pytest.raises(Invalid):
            lab.load_verified(*args, sha(encode(tampered)))
    target.write_bytes(raw)
    slot = report["analysis"][engine]["slots"][0]["forward"]
    slot["exact"] = not slot["exact"]
    (out / "report.json").write_bytes(encode(report))
    with pytest.raises(Invalid, match="of8r_replay"):
        lab.load_verified(*args, sha(encode(report)))
    assert len(doubles) == n


def test_change_during_inference_prevents_publication(bank, doubles, monkeypatch):
    folder, pin, _, _ = bank
    root = folder.parent
    out = root / "of8-reads-nano-drift"
    stamps = iter(["before", "after"])
    monkeypatch.setattr(
        lab.engines, "identity", lambda *args: (dict(name="nano"), next(stamps))
    )
    with pytest.raises(Invalid, match="of8r_drift"):
        lab._run(root, out, folder, pin, "nano", None)
    assert not out.exists() and len(doubles) == 96
