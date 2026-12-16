"""PR5-A. No models or external WAVs. Only the native launcher and source pins are doubles."""

import hashlib
import json
import os
import struct
from pathlib import Path

import pytest

import array_tempo as pr
import experiment as exp
from test_array_lab import grid


def bits(number):
    return struct.unpack("<I", struct.pack("<f", number))[0]


def fixture(key="a" * 64, n=12):
    def lane(rate):
        return dict(frames_sha256=f"{rate:064x}", scores=[0] * (n * rate // 10))

    return dict(
        pcm_sha256=key,
        vad=[0] * n,
        primary=lane(10),
        tempo11=lane(11),
        tempo12=lane(12),
        extra=[0] * n,
    )


def test_grid_balances_sealed_voices_and_control_families():
    cases = grid()
    plan = pr.plan(cases)
    assert plan == pr.plan(dict(reversed(cases.items())))
    assert len(plan["samples"]) == 72 and len(plan["trials"]) == 288
    for v in range(3):
        group = [
            cases[s["id"]] for s in plan["samples"] if s["id"].startswith(f"tune-{v}-")
        ]
        assert len(group) == 24 and sum(c["request"] for c in group) == 17
        assert sum(not c["request"] and c["named"] for c in group) == 2
    cases["tune-2-057-0"]["request"] = True
    with pytest.raises(exp.Invalid):
        pr.plan(cases)


def test_distinct_clocks_and_unchanged_primary_at_f32_thresholds():
    t = fixture()
    t["primary"]["scores"][3:6] = [bits(0.4) - 1, bits(0.4), bits(0.8)]
    t["tempo11"]["scores"][10] = t["extra"][9] = bits(0.55)
    t["tempo12"]["scores"][5] = t["extra"][4] = bits(0.95)
    t["tempo11"]["scores"][6] = t["extra"][6] = bits(0.55) - 1
    s = pr.analyze(t)
    assert s["primary"] == dict(first=4, rises=1, high=2)
    assert s["extra"] == dict(first=4, rises=2, high=2)
    assert s["tempo11"]["first"] == 10 and s["tempo12"]["first"] == 5


@pytest.mark.parametrize(
    "bad", ["nan", "inf", "bool", -1, 2**32, bits(-0.2), bits(1) + 1]
)
def test_invalid_unselected_tempo_is_not_ignored(bad):
    t = fixture()
    t["tempo11"]["scores"][2] = {
        "nan": bits(float("nan")),
        "inf": bits(float("inf")),
        "bool": True,
    }.get(bad, bad)
    t["tempo12"]["scores"][2] = t["extra"][2] = bits(1.0)
    with pytest.raises(exp.Invalid):
        pr.analyze(t)


@pytest.mark.parametrize("part", ["extra", "vad", "primary", "tempo11", "tempo12"])
def test_missing_tail_rejected(part):
    row = fixture()
    (row[part] if part in ("vad", "extra") else row[part]["scores"]).pop()
    with pytest.raises(exp.Invalid):
        pr.analyze(row)


def test_shift_and_primary_promotion_are_distinct():
    row = fixture()
    row["tempo12"]["scores"][5] = row["extra"][5] = bits(0.92)
    with pytest.raises(exp.Invalid, match="wrong_tempo_peak"):
        pr.analyze(row)
    row["extra"][4], row["extra"][5] = row["extra"][5], 0
    assert pr.analyze(row)["primary"]["first"] is None
    row["probe"] = [0] * 12
    with pytest.raises(exp.Invalid, match="trajectory"):
        pr.analyze(row)


def rows(plan):
    traces, links = {}, []
    for i, t in enumerate(plan["trials"]):
        n = plan["samples"][t["sample"]]["samples"] // pr.lab.FRAME
        keys = []
        for role in range(4):
            key = hashlib.sha256(
                pr.canonical(pr.engine.identity(t, role, n))
            ).hexdigest()
            if key not in traces:
                row = fixture(key, n)
                # clear/0 is byte-identical to all four tie channels.
                if t["profile"] == "clear" and role == 0:
                    row["tempo11"]["scores"][1] = row["extra"][1] = bits(0.62)
                if t["profile"] == "gain" and role == 1:
                    row["primary"]["scores"][2] = bits(0.8)
                traces[key] = row
            keys.append(key)
        links.append(dict(index=i, pcm_sha256=keys))
    return traces, links


def test_crossed_roles_unconsumed_rows_and_duplicate_indices():
    plan = pr.plan(grid())
    plan["trials"] = plan["trials"][:4]
    raw, links = rows(plan)
    traces = {k: pr.analyze(v) for k, v in raw.items()}
    summary = pr.summarize(plan, traces, links)
    assert summary["groups"]["tie_request"]["multi_tempo_no_primary"] == 1
    assert links[2]["pcm_sha256"] == [links[0]["pcm_sha256"][0]] * 4
    assert summary["groups"]["clear_request"]["scene_tempo_only"] == 1
    assert summary["groups"]["gain_request"]["scene_primary_only"] == 1
    assert summary["groups"]["quiet_request"]["channel_none"] == 4
    with pytest.raises(exp.Invalid):
        pr.summarize(plan, dict(reversed(traces.items())), links)
    with pytest.raises(exp.Invalid):
        pr.summarize(plan, traces, links[:-1] + [links[0]])
    links[2]["pcm_sha256"][1] = links[0]["pcm_sha256"][1]
    with pytest.raises(exp.Invalid, match="different_mix"):
        pr.summarize(plan, traces, links)


def _jsonl(path, rows):
    with path.open("xb") as f:
        os.fchmod(f.fileno(), 0o600)
        f.writelines(map(pr.canonical, rows))


@pytest.fixture
def local(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    out = root / "rc40pr5a1"
    calls = []

    def native(command, env):
        mode = env["NEXA_TEMPO_MODE"]
        calls.append(mode)
        assert pr.TEST in command
        assert env["CUDA_VISIBLE_DEVICES"] == ""
        assert env["NEXA_TEMPO_PLAN_SHA256"] == exp.digest(out / "plan.json")
        plan = json.loads((out / "plan.json").read_bytes())
        traces, links = rows(plan)
        if mode == "measure":
            assert "hardware,voice-lab" in command and "NEXA_ARRAY_PROBE" not in env
            _jsonl(out / "trace.jsonl", traces.values())
            _jsonl(out / "links.jsonl", links)
        else:
            assert "voice-lab" in command
            assert env["NEXA_TEMPO_TRACE_SHA256"] == exp.digest(out / "trace.jsonl")
            assert env["NEXA_TEMPO_LINKS_SHA256"] == exp.digest(out / "links.jsonl")
        proof = dict(
            plan_sha256=exp.digest(out / "plan.json"),
            trace_sha256=exp.digest(out / "trace.jsonl"),
            links_sha256=exp.digest(out / "links.jsonl"),
            scenes=len(links),
            frames=sum(
                len(traces[k]["vad"]) for row in links for k in row["pcm_sha256"]
            ),
            distinct=len(traces),
        )
        pr._write(Path(env["NEXA_TEMPO_PROOF_DIR"]) / "proof.json", proof)
        return 0

    monkeypatch.setattr(
        pr.engine, "verify", lambda *_: (grid(), {"split": "tune"}, {"vad": pr.VAD})
    )
    monkeypatch.setattr(
        pr, "_source", lambda: dict(git="1" * 40, files={"runner": "a" * 64})
    )
    monkeypatch.setattr(exp, "invoke", native)
    return root, out, calls


def test_cli_offline_and_replay_address_external_seal(local, capsys, monkeypatch):
    root, out, calls = local
    argv = [str(root), str(out)]
    assert pr.main(argv) == 0
    seal = capsys.readouterr().out.strip()
    assert seal == exp.digest(out / "run.json")
    assert pr.main(argv) == 2
    assert pr.main([*argv, "--verify", "0" * 64]) == 2
    assert pr.main([*argv, "--verify", seal]) == 0
    assert calls == ["measure"]
    assert pr.main([*argv, "--replay", seal]) == 0
    assert calls == ["measure", "replay"]
    assert list(root.iterdir()) == [out]
    report = json.loads((out / "run.json").read_bytes())
    assert report["summary"]["scenes"] == 288
    assert report["summary"]["groups"]["tie_control"]["channel_tempo_only"] == 84
    assert report["verifier"] == "empty_text" and report["rollout_eligible"] is False
    monkeypatch.setattr(
        pr, "_source", lambda: dict(git="2" * 40, files={"runner": "a" * 64})
    )
    assert pr.load_verified(root, out, seal)[3]["source"]["git"] == "1" * 40
    monkeypatch.setattr(
        pr, "_source", lambda: dict(git="3" * 40, files={"runner": "b" * 64})
    )
    with pytest.raises(exp.Invalid, match="stale_run"):
        pr.load_verified(root, out, seal)


def test_rejects_changed_inventory_plan_missing_proof_and_byte_drift(local):
    root, out, calls = local
    seal = pr.run(root, out)
    (out / "extra").touch()
    with pytest.raises(exp.Invalid, match="inventory"):
        pr.load_verified(root, out, seal)
    (out / "extra").unlink()
    for name in pr.FILES:
        path = out / name
        original = path.read_bytes()
        path.write_bytes(original + b" ")
        with pytest.raises((exp.Invalid, ValueError)):
            pr.load_verified(root, out, seal)
        path.write_bytes(original)
    (out / "proof.json").unlink()
    with pytest.raises(exp.Invalid, match="inventory"):
        pr.load_verified(root, out, seal)
    assert calls == ["measure"]


def test_missing_native_test_or_observer_cannot_seal(local, monkeypatch):
    root, out, _ = local
    monkeypatch.setattr(exp, "invoke", lambda *_: 0)
    with pytest.raises(exp.Invalid):
        pr.run(root, out)
    assert {p.name for p in out.iterdir()} == {"plan.json"}
