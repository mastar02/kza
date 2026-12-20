"""VD54-N. Generated numeric arrays and deterministic decoder doubles only."""

from collections import defaultdict
from hashlib import sha256
import json
import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from experiment import Invalid
from hybrid_run import encode, sha
import sherpa_diagnostics as diag
import voice_design_nonverbal as n

PLAN = "8bd3e697de15c03aa417a18be597c705b383b4336e915150cf6eb3b8b43aee79"
F = 1280


def test_fixed_pcm_schedule_levels_and_boundaries():
    pcm, proof = n.signals()
    other, again = n.signals()
    assert proof == again and sha(encode(proof)) == PLAN
    assert list(pcm) == list(other) and len(pcm) == proof["count"] == 24
    assert proof["rate"] == 16000 and sum(x.size for x in pcm.values()) == 2545920
    grouped = defaultdict(list)
    for (key, x), row in zip(pcm.items(), proof["rows"], strict=True):
        assert type(x) is np.ndarray and x.dtype == np.dtype("<f4") and x.ndim == 1
        assert x.flags.c_contiguous and not x.flags.writeable
        with pytest.raises(ValueError):
            x.setflags(write=True)
        assert x.tobytes() == other[key].tobytes()
        assert key == row["pcm_f32le_sha256"] == sha256(x.tobytes()).hexdigest()
        assert (
            x.size == row["samples"] and 14 * F <= x.size <= 239360 and x.size % F == 0
        )
        assert np.isfinite(x).all() and np.max(abs(x)) <= 0.125
        codes = (x * 32768).astype(np.int64)
        assert np.array_equal(codes, x * 32768)
        assert row["energy_s16"] == np.sum(codes**2)
        assert row["peak_s16"] == np.max(abs(codes))
        grouped[row["family"]].append(codes)
    short, long = grouped.pop("silence")
    assert (
        (short.size, long.size) == (14 * F, 187 * F)
        and not short.any()
        and not long.any()
    )
    assert len(grouped) == 11
    for a, b in grouped.values():
        assert (np.max(abs(a)), np.max(abs(b))) == (128, 4096)
        assert a.shape == b.shape and np.max(abs(32 * a - b)) <= 16
    x = grouped["reconnect"][1]
    assert x[13 * F - 1] == 4096 and x[52 * F] == -4096
    assert not x[13 * F : 52 * F].any() and x[:F].any() and x[-F:].any()
    assert np.nonzero(grouped["clicks"][0])[0].tolist() == [0, 7 * F, 14 * F - 1]
    repeated = grouped["stuck_frame"][0].reshape(-1, F)
    assert np.all(repeated == repeated[0])
    morse = np.any(grouped["morse"][1].reshape(-1, F), axis=1)
    assert morse[:8].tolist() == [True, False, True, True, True, False, False, False]
    assert not grouped["dropouts"][1][13 * F : 20 * F].any()
    tone = grouped["tone"][1]
    assert np.array_equal(tone[16:], tone[:-16])


def _read(i, reverse):
    # Include punctuation, a non-initial name, a negated verb, a payment,
    # whitespace and a truncated hypothesis. A token-only change also counts.
    texts = [
        "Néxa, apagá la luz",
        "Jamás prendas nada, Nexa. Cancelá.",
        "...",
        "Nexia, pagá la luz. synthetic-sentinel",
        "No.",
        " ",
    ]
    text = texts[i] if i < len(texts) else ""
    if reverse:
        text = {0: "", 7: "Encendé"}.get(i, text)
    if i == 4 and not reverse:
        return dict(text=text, tokens=64, status="truncated")
    return dict(
        text=text,
        tokens=3 if reverse and i == 5 else 2,
        status="ok" if text.strip() else "empty",
    )


@pytest.fixture
def lab(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    root.chmod(0o700)
    calls, loads = [], []

    def open_reader(base, name):
        loads.append((base, name))

        def read(x):
            assert x.flags.c_contiguous and not x.flags.writeable
            i = len(calls)
            calls.append(sha(x))
            return _read(i if i < 24 else 47 - i, i >= 24)

        return read

    monkeypatch.setattr(n.reader, "_open", open_reader)
    monkeypatch.setattr(n.reader, "_code", lambda: dict(git="a" * 40))
    monkeypatch.setattr(
        n.reader, "_runtime", lambda base, name: dict(name=name, fixture=True)
    )
    out = root / "vd54n-unit"
    return SimpleNamespace(
        root=root,
        out=out,
        args=(root, out, "q17"),
        calls=calls,
        loads=loads,
        cli=[str(root), str(out), "--name", "q17"],
    )


def test_cli_two_orders_sealed_counts_no_text_or_rerun(lab, capsys):
    assert n.main(lab.cli) == 0
    stdout, stderr = capsys.readouterr()
    pin = stdout.strip()
    assert n.reader.PINS.fullmatch(pin) and "synthetic-sentinel" not in stderr
    assert lab.loads == [(lab.root, "q17")]
    keys = list(n.signals()[0])
    assert lab.calls == keys + keys[::-1]
    assert {p.name for p in lab.out.iterdir()} == {"index.json", "passes.json"}
    raw = n.stage.locked(lab.out / "index.json", pin)
    assert b"synthetic-sentinel" not in raw and b"Nexia" not in raw
    index = json.loads(raw)
    assert index["plan"] == sha(encode(index["inputs"])) == PLAN
    assert index["synthetic_only"] and not index["production_authorized_by_report"]
    assert not index["physical_actions_measured"]
    assert b"synthetic-sentinel" in n.stage.locked(
        lab.out / "passes.json", index["files"]["passes.json"]
    )
    assert index["counts"] == json.loads(stderr)
    forward = dict(
        nonempty=5,
        with_words=4,
        name=2,
        initial_nexa=1,
        verb=2,
        negation=2,
        cancellation=1,
        literal_switch=1,
        truncated=1,
    )
    assert index["counts"] == dict(
        n=24,
        divergent=4,
        differences=dict(text=2, tokens=2, status=3),
        forward=forward,
        reverse=dict(forward, name=1, initial_nexa=0, literal_switch=0, truncated=0),
    )
    assert index["summary"]["forward"]["states"]["truncated"] == 1
    assert [r["key"] for r in index["observations"]] == keys
    assert [i for i, r in enumerate(index["observations"]) if r["divergent"]] == [
        0,
        4,
        5,
        7,
    ]
    assert n.main([*lab.cli, "--verify", pin]) == 0
    assert capsys.readouterr() == (stdout, encode(index["counts"]).decode())
    assert len(lab.loads) == 1 and len(lab.calls) == 48


def test_no_overwrite_missing_output_bad_pin_or_symlink(lab):
    with pytest.raises(Invalid):
        n.run(*lab.args, verify="b" * 64)
    assert not lab.out.exists()
    for out in (lab.root / "other", lab.root.parent / "vd54n-escape"):
        with pytest.raises(Invalid):
            n.run(lab.root, out, "q17")
    lab.out.symlink_to(lab.root / "absent")
    with pytest.raises(Invalid):
        n.run(*lab.args)
    lab.out.unlink()
    assert not lab.loads
    pin = n.run(*lab.args)
    with pytest.raises(Invalid):
        n.run(*lab.args)
    for bad in (True, pin[:63], "0" * 64):
        with pytest.raises(Invalid):
            n.run(*lab.args, verify=bad)
    with pytest.raises(Invalid):
        n.run(lab.root, lab.out, "moon", verify=pin)
    (lab.out / "extra").touch()
    with pytest.raises(Invalid):
        n.run(*lab.args, verify=pin)
    assert len(lab.loads) == 1


@pytest.mark.parametrize(
    "fault",
    [
        "samples",
        "status",
        "order",
        "time",
        "diagnostics",
        "text",
        "summary",
        "wave",
        "runtime",
        "observations",
        "source",
        "plan",
        "missing",
    ],
)
def test_receipts_rejected_even_after_external_reserialization(lab, fault):
    pin = n.run(*lab.args)
    index_path, passes_path = lab.out / "index.json", lab.out / "passes.json"
    index = json.loads(index_path.read_bytes())
    measured = json.loads(passes_path.read_bytes())
    row = measured["passes"][0][0]
    if fault == "samples":
        row["samples"] += 1
    elif fault == "status":
        row["read"]["status"] = "empty"
    elif fault == "order":
        measured["passes"][1].reverse()
    elif fault == "time":
        row["cpu_ns"] = True
    elif fault == "diagnostics":
        measured["diagnostics"] = {"errors": 1}
    elif fault == "text":
        row["read"]["text"] = "Alterado"
    elif fault == "summary":
        index["counts"]["divergent"] += 1
    elif fault == "wave":
        index["inputs"]["rows"][0]["pcm_f32le_sha256"] = "a" * 64
    elif fault == "runtime":
        index["context"]["name"] = "turbo"
    elif fault == "observations":
        index["observations"][0]["forward"]["name"] = 0
    elif fault == "source":
        index["probes"]["measure"] = "0" * 64
    elif fault == "plan":
        index["plan"] = "0" * 64
    else:
        measured["passes"][1].pop()
    passes_path.write_bytes(encode(measured))
    index["files"]["passes.json"] = sha(encode(measured))
    index_path.write_bytes(encode(index))
    with pytest.raises(Invalid):
        n.run(*lab.args, verify=pin)
    with pytest.raises(Invalid):
        n.run(*lab.args, verify=sha(encode(index)))
    assert len(lab.loads) == 1


@pytest.mark.parametrize("fault", ["source", "runtime", "pcm", "order"])
def test_drift_during_run_never_published(lab, monkeypatch, fault):
    original = n.reader._infer

    def drift(root, name, pcm):
        run = original(root, name, pcm)
        if fault == "source":
            monkeypatch.setattr(n.reader, "_code", lambda: dict(git="b" * 40))
        elif fault == "runtime":
            monkeypatch.setattr(
                n.reader, "_runtime", lambda *args: dict(name=name, fixture=False)
            )
        elif fault == "pcm":
            key = next(iter(pcm))
            pcm[key] = pcm[list(pcm)[1]]
        else:
            key = next(iter(pcm))
            pcm[key] = pcm.pop(key)
        return run

    monkeypatch.setattr(n.reader, "_infer", drift)
    with pytest.raises(Invalid):
        n.run(*lab.args)
    assert not lab.out.exists()


def test_backend_failure_never_counted_as_silence_or_retried(lab, monkeypatch, capsys):
    seen = []

    def fail(x):
        seen.append(sha(x))
        print("synthetic-sentinel")
        print("synthetic-sentinel", file=sys.stderr)
        raise RuntimeError("synthetic-sentinel")

    monkeypatch.setattr(n.reader, "_open", lambda *args: fail)
    assert n.main(lab.cli) == 2
    assert capsys.readouterr() == ("", "VD54-N invalid\n")
    assert len(seen) == 1 and not lab.out.exists()


@pytest.mark.parametrize("error", [False, True])
def test_sherpa_warnings_preserved_errors_block_run(lab, monkeypatch, capsys, error):
    # Test the real native diagnostic monitor through the CLI's Python output
    # redirection. A decoder double writes the markers directly to fd 2.
    seen = []

    def read(x):
        if not seen:
            os.write(
                2, b"caught exception:\n" if error else (diag._FALLBACK + b"\n") * 3
            )
        seen.append(sha(x))
        return dict(text="", status="empty", tokens=None)

    monkeypatch.setattr(n.reader, "_open", lambda *args: read)
    code = n.main([*lab.cli[:-1], "nano"])
    assert len(seen) == 48
    stdout, stderr = capsys.readouterr()
    if error:
        assert code == 2 and not lab.out.exists()
        assert (stdout, stderr) == ("", "VD54-N invalid\n")
    else:
        assert code == 0
        result = json.loads(n.stage.locked(lab.out / "index.json", stdout.strip()))
        assert result["summary"]["diagnostics"] == dict(errors=0, non_eos_fallbacks=3)
        assert result["counts"] == json.loads(stderr)
        assert result["counts"]["forward"]["nonempty"] == 0
        assert result["counts"]["n"] == 24 and not result["counts"]["divergent"]
