"""HF32-X. In-memory numeric worker with the real paired decode and verifier."""

from copy import deepcopy
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace as Bag
import wave

import numpy as np
import pytest

import after_cut_extended as x
from experiment import Invalid
from hybrid_run import encode, sha


def _write(path, raw):
    path.write_bytes(raw)
    path.chmod(0o600)
    return sha(raw)


def _dir(path):
    path.mkdir(mode=0o700)
    return path


def _wave(i):
    data = BytesIO()
    samples = np.arange(6 * 1280, dtype="<i2") + i
    with wave.open(data, "wb") as f:
        f.setparams((1, 2, 16000, 0, "NONE", "none"))
        f.writeframes(samples.tobytes())
    return data.getvalue(), samples.astype("<f4") / np.float32(32768)


def _seal(lab):
    files = {
        k: sha((lab.proof / k).read_bytes()) for k in ("extended.json", "later.jsonl")
    }
    lab.doc["files"] = files
    lab.pin = _write(lab.proof / "index.json", encode(lab.doc))
    return lab.pin


def _update(lab):
    _write(lab.proof / "extended.json", encode(lab.gaps))
    return _seal(lab)


@pytest.fixture
def lab(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    root.chmod(0o700)
    bank = _dir(root / x.ba.BANK)
    proof = _dir(root / "hf32t")
    keys = [f"blind-4{i//288}-{(i//4)%72:03d}-{i%4}" for i in range(1152)]
    cases = [dict(id=k, samples=6 * 1280) for k in keys]
    pcm = {}
    for i in x.prior.GAPS["b"]:
        raw, all_pcm = _wave(i)
        cases[i]["sha256"] = _write(bank / (keys[i] + ".wav"), raw)
        start = (i % 3 + 1) * 1280
        pcm[i] = all_pcm[start : start + 2560]
    manifest = _write(bank / "manifest.jsonl", b"".join(map(encode, cases)))
    monkeypatch.setattr(x.ba, "MANIFEST", manifest)
    monkeypatch.setattr(x.old, "MANIFEST", manifest)

    def verify(base, folder, pin):
        assert (base, folder, pin) == (root, bank, manifest)
        return pin

    monkeypatch.setattr(x.ba.bank, "verify", verify)
    gaps = {}
    for a, indices in x.prior.GAPS.items():
        gaps[a] = []
        for i in indices:
            h = dict(
                schema="nexa-synthetic-v1",
                id=keys[i],
                kind=1 if a == "a" else 5,
                score=0.75,
                solo=a == "a",
                parent=a == "a",
                clip=1,
                rms=0.0625,
                samples=2560,
                start=(i % 3 + 1) * 1280,
                shadow="" if a == "a" else "synthetic",
                leading_speech_cut=i == 65,
                command_tail="quiet" if a == "a" else "continued",
            )
            gaps[a].append(
                dict(
                    index=i, pcm_sha256=sha(pcm[i]), sha256=cases[i]["sha256"], header=h
                )
            )
    prior = x.prior
    source = dict(analysis=x.old.ANALYSIS, acquisition=x.old.gr.PRODUCER, files={})
    monkeypatch.setattr(x.old.gr, "source", lambda: deepcopy(source))
    _write(proof / "later.jsonl", b"".join(encode(dict(index=i)) for i in prior.LATER))
    doc = dict(
        schema="nexa-hf32t-v1",
        synthetic_only=True,
        independent_validation=False,
        production_authorized_by_report=False,
        physical_actions_measured=False,
        comparison="f" * 64,
        projection=prior.ORIGINAL,
        reference=prior.PREVIOUS,
        source=source,
        reads=x.old.gr.SUMMARY,
        proof_runs=4,
        distinct_missing=8,
        scripts={
            Path(m.__file__).name: x.exp.digest(Path(m.__file__))
            for m in (prior, prior.stamps, x.old)
        },
        drain_audit=dict(
            legacy_identical=False,
            legacy="a" * 64,
            observed="b" * 64,
            quarantined_waves=[0],
            ambient_drain_changes=[
                dict(index=0, arm="a", ordinal=2, previous=True, observed=False)
            ],
            script=x.exp.digest(Path(prior.drain.__file__)),
        ),
        arms={
            a: dict(
                reference="c" * 64,
                counts=dict(
                    no_wake=1152 - later - n - 1,
                    paired=1,
                    later=later,
                    gaps=n,
                ),
            )
            for a, later, n in (("a", 7, 3), ("b", 0, 8))
        },
    )
    state = Bag(
        root=root,
        bank=bank,
        proof=proof,
        out=root / "hf32x",
        doc=doc,
        gaps=gaps,
        pcm=pcm,
        loads=[],
        calls=[],
        drift={},
        weights={"a": 1},
    )
    _update(state)
    state.pauses = []
    monkeypatch.setattr(x, "sleep", state.pauses.append)
    fa = x.ep.br.fa
    monkeypatch.setattr(fa, "_source", lambda: dict(git=x.old.gr.PRODUCER))
    monkeypatch.setattr(fa, "_packages", lambda: {"stub": "1"})
    monkeypatch.setattr(fa, "_environment", lambda: None)
    monkeypatch.setattr(x.ep.br.si, "weights", lambda _: state.weights.copy())
    monkeypatch.setattr(fa, "_sample", lambda: [3900, 52, 13])
    monkeypatch.setattr(x.ep.br.recognize, "gpu_mib", lambda: 1350)

    def model(base):
        assert base == root
        state.loads.append(len(state.loads))
        return len(state.loads), dict(
            before=[6580, 50, 1], ready=[3900, 51, 2], load_ms=5
        )

    def transcribe(engine, view, opts, model_id):
        assert engine in (1, 2)
        assert vars(opts) == dict(
            language="es",
            beam_size=5,
            vad_filter=False,
            initial_prompt=None,
            hotwords=None,
        )
        state.calls.append(view.copy())
        assert model_id == fa.nbest.MODEL
        result = dict(
            model_id=model_id,
            latency_ms=0,
            avg_logprob=-0.2,
            no_speech_prob=0.125,
            compression_ratio=1.125,
            text="unique-" + sha(view),
        )
        result.update(state.drift.get(len(state.calls), {}))
        return Bag(**result)

    monkeypatch.setattr(fa, "_model", model)
    monkeypatch.setattr(
        fa,
        "_worker",
        lambda: Bag(TranscribeOptions=Bag, transcribe_blocking=transcribe),
    )
    return state


def _run(s, verify=None):
    return x.run(s.root, s.proof, s.pin, s.out, verify)


def _lines(path):
    return [x.stage.record(line, "test") for line in path.read_bytes().splitlines()]


def test_exact_pairs_across_both_orders_and_private_replay(lab):
    pin = _run(lab)
    assert len(lab.loads) == 2 and len(lab.calls) == 32
    order = [17, 49, 65, 89, 205, 209, 865, 913]
    for n, i in enumerate(order + order[::-1]):
        pcm = lab.pcm[i]
        assert np.array_equal(lab.calls[2 * n], pcm)
        assert np.array_equal(lab.calls[2 * n + 1], np.pad(pcm, (5120, 0)))
    index = x.stage.record(x.stage.locked(lab.out / "index.json", pin), "test")
    assert index["deliveries"] == dict(a=3, b=8) and index["distinct_pcm"] == 8
    assert index["hf32t"] == lab.pin and index["synthetic_only"]
    assert not index["production_authorized_by_report"]
    assert "unique-" not in str(index)
    for arm, n in (("a", 3), ("b", 8)):
        out = _lines(lab.out / (arm + ".jsonl"))
        observed = _lines(lab.out / f"forward-{arm}.jsonl")
        reversed_rows = _lines(lab.out / f"reverse-{arm}.jsonl")
        assert [r["id"] for r in observed] == [r["id"] for r in reversed(reversed_rows)]
        assert len(out) == len(observed) == n
        for row, g in zip(out, lab.gaps[arm], strict=True):
            reads = row.pop("reads")
            assert encode(row) == encode(g["header"])
            assert len(reads) == 2 and all(set(r) == set(x.old.COLUMNS) for r in reads)
            assert reads[0]["text"] == "unique-" + g["pcm_sha256"]
            assert reads[1]["text"] == "unique-" + sha(
                np.pad(lab.pcm[g["index"]], (5120, 0))
            )
    assert _run(lab, pin) == pin and len(lab.loads) == 2 and len(lab.calls) == 32
    assert lab.pauses == [2]
    assert {p.name for p in lab.out.iterdir()} == x.OUTPUTS
    assert all(p.stat().st_mode & 0o777 == 0o600 for p in lab.out.iterdir())
    assert lab.out.stat().st_mode & 0o777 == 0o700


@pytest.mark.parametrize(
    "step,change",
    [
        (17, dict(text="different")),
        (18, dict(avg_logprob=-0.3)),
        (19, dict(compression_ratio=1.25)),
        (20, dict(no_speech_prob=0.375)),
    ],
)
def test_disagreement_never_picks_a_favorable_order_or_partial_arm(lab, step, change):
    lab.drift[step] = change
    with pytest.raises(Invalid, match="^hf32x_disagreement_"):
        _run(lab)
    assert len(lab.calls) == 32 and not lab.out.exists()


@pytest.mark.parametrize(
    "change",
    [
        dict(start=1281),
        dict(start=1280),
        dict(start=-1280),
        dict(start=1280 * 6),
        dict(samples=1280),
        dict(samples=2561),
        dict(samples=False),
        dict(kind=True),
        dict(clip=2),
        dict(clip=True),
        dict(score=0.1),
        dict(score=1),
        dict(solo=1),
        dict(rms=-0.001),
        dict(leading_speech_cut=0),
        dict(command_tail=""),
        dict(parent=True),
        dict(shadow=""),
        dict(id="other"),
        dict(reads=[]),
    ],
)
def test_resealed_missing_interval_with_invalid_header_is_not_decoded(lab, change):
    lab.gaps["b"][0]["header"].update(change)
    _update(lab)
    with pytest.raises(Invalid):
        _run(lab)
    assert not lab.loads and not lab.out.exists()


@pytest.mark.parametrize(
    "fault",
    [
        "wrong_pcm",
        "wave",
        "pcm_alias",
        "cross_arm",
        "swap",
        "missing",
        "origin",
        "protocol",
        "quarantine",
        "population",
        "source",
        "extra",
        "later",
        "permissions",
        "manifest",
    ],
)
def test_reject_forged_inputs_before_model_load(lab, fault):
    doc = lab.doc
    first = lab.gaps["b"][0]
    if fault == "wrong_pcm":
        first["pcm_sha256"] = "f" * 64
    elif fault == "wave":
        first["sha256"] = "d" * 64
    elif fault == "pcm_alias":
        first["pcm_sha256"] = lab.gaps["b"][1]["pcm_sha256"]
    elif fault == "cross_arm":
        lab.gaps["a"][0]["header"]["start"] += 1280
    elif fault == "swap":
        lab.gaps["b"].reverse()
    elif fault == "missing":
        lab.gaps["a"].pop()
    elif fault == "origin":
        doc["reference"] = "0" * 64
    elif fault == "protocol":
        doc["synthetic_only"] = 1
    elif fault == "quarantine":
        audit = doc["drain_audit"]
        audit["ambient_drain_changes"][0]["index"] = 17
        audit["quarantined_waves"] = [17]
    elif fault == "population":
        doc["arms"]["b"]["counts"]["paired"] += 1
    elif fault == "source":
        doc["scripts"]["after_cut_bind.py"] = "a" * 64
    elif fault == "extra":
        _write(lab.proof / "unexpected", b"1")
    elif fault == "later":
        _write(lab.proof / "later.jsonl", b"{}\n")
    elif fault == "permissions":
        (lab.proof / "later.jsonl").chmod(0o644)
    elif fault == "manifest":
        _write(lab.bank / "manifest.jsonl", b"{}\n")
    _update(lab)
    with pytest.raises(Invalid):
        _run(lab)
    assert not lab.loads and not lab.out.exists()


@pytest.mark.parametrize("fault", ["wave", "proof", "weights", "occupied"])
def test_drift_or_competing_destination_never_replaces_existing_files(
    lab, monkeypatch, fault
):
    original = x.engine._decode

    def guarded(*args):
        data = original(*args)
        if len(lab.loads) == 2:
            if fault == "weights":
                lab.weights["a"] = 2
            elif fault == "occupied":
                _write(_dir(lab.out) / "keeper", b"1")
            else:
                path = (
                    lab.proof / "later.jsonl"
                    if fault == "proof"
                    else next(lab.bank.glob("*.wav"))
                )
                replacement = lab.root / "replacement"
                _write(replacement, path.read_bytes())
                replacement.replace(path)
        return data

    monkeypatch.setattr(x.engine, "_decode", guarded)
    with pytest.raises(Invalid):
        _run(lab)
    if fault == "occupied":
        assert list(lab.out.iterdir()) == [lab.out / "keeper"]
    else:
        assert not lab.out.exists()


@pytest.mark.parametrize(
    "fault", ["swap", "text", "score", "projection", "evidence", "timing", "plan"]
)
def test_even_resealed_output_must_reconstruct_and_match_both_passes(lab, fault):
    pin = _run(lab)
    index = x.stage.record(x.stage.locked(lab.out / "index.json", pin), "test")
    key = {"projection": "a.jsonl", "evidence": "b.jsonl"}.get(fault, "reverse-b.jsonl")
    rows = _lines(lab.out / key)
    if fault == "swap":
        rows.reverse()
    elif fault == "text":
        rows[0]["reads"][1]["text"] = "contradiction"
    elif fault == "score":
        rows[0]["reads"][0]["no_speech_prob"] = 0.25
    elif fault == "projection":
        rows[0]["parent"] = False
    elif fault == "evidence":
        rows[0]["reads"].pop()
    elif fault == "timing":
        index["passes"]["reverse"]["timing"]["load"]["before"][1] = 80
    elif fault == "plan":
        index["passes"]["reverse"]["order"].reverse()
    index["files"][key] = _write(lab.out / key, b"".join(map(encode, rows)))
    new = _write(lab.out / "index.json", encode(index))
    with pytest.raises(Invalid):
        _run(lab, new)
    assert len(lab.calls) == 32


def test_opaque_cli_pins_and_no_overwrite(lab, capsys):
    args = [str(lab.root), str(lab.proof), str(lab.out), "--pin", lab.pin]
    assert x.main(args[:-1] + ["0" * 64]) == 2
    assert not lab.out.exists() and not lab.loads
    assert x.main(args + ["--verify", "a" * 64]) == 2
    assert not lab.out.exists() and not lab.loads
    capsys.readouterr()
    assert x.main(args) == 0
    pin = capsys.readouterr().out.strip()
    assert pin == sha((lab.out / "index.json").read_bytes())
    assert x.main(args + ["--verify", pin]) == 0
    assert capsys.readouterr().out.strip() == pin
    assert x.main(args) == 2
    assert x.main(args + ["--verify", "0" * 64]) == 2
    assert len(lab.calls) == 32
    out, err = capsys.readouterr()
    assert not out and err == "HF32-X invalid\n" * 2
