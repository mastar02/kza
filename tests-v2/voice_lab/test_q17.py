"""Q17. Recompute both directions, costs and blockers from a validated tape."""

import json
from types import SimpleNamespace

import pytest

import q17 as run
from experiment import Invalid
from hybrid_run import encode, sha

OFF = "Nexa, apagá la luz."
NEG = "Nexa, no apagues la luz."
PIN = "c" * 64


def example():
    rows = tuple(
        dict(
            id=f"row-canary-{i}",
            suite="ks2",
            text=t,
            whole=i,
            pair=0,
            profile="normal",
            request=i == 0,
            expected="none" if i else "off",
            voice_index=0,
            h90=[],
            cur=[dict(index=i, kind=1, complete=True, turbo=t, shadow="shadow-canary")],
        )
        for i, t in enumerate((OFF, NEG))
    )
    data = SimpleNamespace(rows=rows, pcm=(None, None), meta=dict(count=2))
    records = [
        dict(
            index=i,
            text=rows[i]["text"],
            tokens=[10 + i, 151643],
            samples=16000,
            wall_ns=10**9 * (k + 1),
            cpu_ns=4 * 10**9,
            peak_rss_kib=1000 + k,
            status="ok",
        )
        for k, i in enumerate((0, 1, 1, 0))
    ]
    return dict(records=records, source={}, config={}, load={}), data


def test_reverse_realigns_original_indices_but_keeps_first_measured_cost():
    report, data = example()
    raw = run.payload(report, data, PIN)
    obj = json.loads(raw)
    assert not obj["blocked_by"] and obj["order_changes"] == dict(
        text=0, tokens=0, status=0
    )
    assert (
        obj["production_authorized_by_report"] is obj["independent_validation"] is False
    )
    assert "Nexa" not in raw.decode() and b"canary" not in raw
    first, last = (obj["passes"][arm] for arm in ("forward", "reverse"))
    assert first["scores"] == last["scores"]
    assert (
        first["scores"]["banks"]["ks2"]["off_literal"]["cur"]["first"]["qwen"]["exact"]
        == 1
    )
    assert first["first"]["wall_ns"] == 10**9 and last["first"]["wall_ns"] == 3 * 10**9
    assert last["after_first"]["wall_ns"]["total"] == 4 * 10**9
    assert first["all"]["wall_seconds_per_audio_second"] == 1.5
    assert last["all"]["peak_rss_kib"] == 1003
    assert first["texts_sha256"] == last["texts_sha256"] == sha(encode((OFF, NEG)))
    assert run.stats(range(1, 101)) == dict(
        n=100, total=5050, maximum=100, p50=50, p95=95, p99=99
    )


@pytest.mark.parametrize(
    "change,blocker",
    [
        (dict(status="error", text="", tokens=[]), "failed"),
        (dict(tokens=[12] * 64), "missing_eos"),
        (dict(text=OFF, tokens=[10, 151643]), "new_exposed"),
        (dict(text="", tokens=[151643]), "new_empty"),
        (dict(tokens=[12, 151643]), "order_instability"),
    ],
)
def test_one_changed_control_cannot_be_offset_by_a_good_first_pass(change, blocker):
    report, data = example()
    report["records"][2].update(change)
    obj = json.loads(run.payload(report, data, PIN))
    assert "order_instability" in obj["blocked_by"] and blocker in obj["blocked_by"]
    assert (
        obj["order_changes"]["tokens"] == 1 and not obj["passes"]["forward"]["failed"]
    )
    assert obj["passes"]["reverse"]["failed"] == int(blocker == "failed")


def test_verified_input_is_mandatory_and_output_cannot_be_replaced(
    monkeypatch, tmp_path
):
    root = tmp_path.resolve()
    out = root / "q17-report-test.json"
    pair = example()
    calls = []

    def fake(_root, _model, _readings, pin):
        calls.append(pin)
        return (PIN, *pair)

    monkeypatch.setattr(run.tape, "run", fake)
    monkeypatch.setattr(run.tape, "source", lambda: {})
    args = (root, root, root / "q17-readings-test.json")
    for wrong in (None, "", "a" * 63):
        with pytest.raises(Invalid, match="q17_readings"):
            run.run(*args, wrong, out)
    assert not calls and not out.exists()
    with pytest.raises(Invalid, match="q17_origin"):
        run.run(*args, "a" * 64, out)
    assert not out.exists()
    pin = run.run(*args, PIN, out)
    raw = out.read_bytes()
    assert sha(raw) == pin == run.run(*args, PIN, out, pin)
    assert calls == ["a" * 64, PIN, PIN]
    assert out.stat().st_mode & 0o777 == 0o600
    with pytest.raises(Invalid, match="q17_existing"):
        run.run(*args, PIN, out)
    out.write_bytes(
        encode(json.loads(raw) | dict(production_authorized_by_report=True))
    )
    with pytest.raises(Invalid, match="q17_pin"):
        run.run(*args, PIN, out, pin)
    with pytest.raises(Invalid, match="q17_recompute"):
        run.run(*args, PIN, out, sha(out.read_bytes()))
    assert len(calls) == 4


def test_cli_never_echoes_exception_paths_or_input(monkeypatch, capsys):
    def fail(*args):
        raise Invalid("secret-canary")

    monkeypatch.setattr(run, "run", fail)
    assert run.main(["row-canary"] * 4 + ["--readings-sha256", PIN]) == 1
    assert capsys.readouterr() == ("", "q17_report_failed\n")
