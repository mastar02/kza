"""PR7 with toy S16 sources, exact signed noise and deterministic network doubles."""

import hashlib
import json
import struct
import wave

import numpy as np
import pytest

import array_lab as lab
import array_noise as run
import array_noise_score as score
import array_tempo as cache
import array_tempo_matrix as matrix
import experiment as exp
import test_array_tempo as producer
import test_array_tempo_matrix as old
from array_delay_native import records

R, D = score.R, score.D


def test_selection_balances_sources_and_room_origins():
    assert [run.rotation(i) for i in range(72)].count(0) == 36
    assert all(
        {run.rotation(i + v * 24) for v in range(3)} == {0, 3} for i in range(24)
    )


def scalar(source, seed, r, profile):
    """Direct scalar reproduction, independent of the binary transpose."""

    def f(x):
        return struct.unpack("<f", struct.pack("<f", x))[0]

    gains = [0.55, 1.95, 1.1, 1.0]
    gain = f(gains[r])
    factor = f((1, 0.47, 0.27, 0.15)[r])
    offset = (0, 1, 2, 1)[r] * lab.FRAME
    amp = f(
        f(0.002)
        * f({"gain": gain, "flat": 1, "swap": [1.95, 0.55, 1.1, 1.0][r]}[profile])
    )
    pre = f(amp / gain)
    mask = 0xFFFFFFFF
    rng = max(1, (seed + r) & mask)
    pcm = bytearray()
    for i in range(len(source)):
        rng ^= (rng << 13) & mask
        rng ^= rng >> 17
        rng ^= (rng << 5) & mask
        x = float(source[i - offset]) if i >= offset else 0.0
        y = gain * f(f(x * factor) + (pre if rng & 1 == 0 else -pre))
        pcm.extend(struct.pack("<f", y))
    return hashlib.sha256(pcm).hexdigest()


@pytest.mark.parametrize("seed", [0, 1, 0xFFFFFFFF, 137141703])
def test_every_role_and_seed_matches_independent_scalar_f32(seed):
    samples = np.resize(np.array([0, 1, -1, 0.125, -0.75], np.float32), 5 * lab.FRAME)
    keys = run.channels(
        samples, seed, np.fromiter(run._masks(samples.size), dtype=np.uint32)
    )
    for name, channels in keys.items():
        assert channels == [scalar(samples, seed, r, name) for r in range(4)]
    assert keys["gain"][2:] == keys["swap"][2:]
    assert keys["flat"][3] == keys["gain"][3]


def test_detector_counts_rises_not_frames_and_keeps_both_clocks():
    t = producer.fixture()
    t["primary"]["scores"][1:4] = [producer.bits(0.4)] * 3
    t["tempo11"]["scores"][5] = producer.bits(0.55)
    t["tempo12"]["scores"][3] = producer.bits(0.55) - 1
    t["extra"][4] = producer.bits(0.55)
    t["vad"][-1] = producer.bits(0.5)
    assert score.edges(t) == dict(
        primary=[1], tempo11=[5], tempo12=[], extra=[4], vad=[11]
    )
    change = score.timing([4, 5], [3, 5, 7])
    assert change["first_earlier"] and change["added"] == 2 and change["removed"] == 1


def _old_data(grid, source):
    raw, links = producer.rows(grid)
    renamed = {}
    groups = []
    masks = np.fromiter(run._masks(source.size), dtype=np.uint32)
    for i in range(72):
        index = 4 * i + 1
        hashes = run.channels(source, grid["trials"][index]["seed"], masks)
        old_keys = links[index]["pcm_sha256"]
        raw[old_keys[0]]["primary"]["scores"][2] = producer.bits(0.8)
        renamed.update(zip(old_keys, hashes["gain"], strict=True))
        groups.extend(
            dict(index=index, noise=p, pcm_sha256=ks) for p, ks in hashes.items()
        )
    for row in links:
        row["pcm_sha256"] = [renamed.get(k, k) for k in row["pcm_sha256"]]
    for k, t in raw.items():
        t["pcm_sha256"] = renamed.get(k, k)
    return links, {t["pcm_sha256"]: t for t in raw.values()}, groups


def _measured(plan, links, raw):
    seen = {}
    for link in links:
        n = plan["samples"][link["index"] // 4]["samples"] // lab.FRAME
        for r, k in enumerate(link["pcm_sha256"]):
            if k in seen:
                continue
            if link["noise"] == "gain":
                seen[k] = raw[k]
            else:
                t = producer.fixture(k, n)
                if link["noise"] == "flat" and r == 1:
                    t["primary"]["scores"][2] = producer.bits(0.8)
                seen[k] = t
    return seen


def _rows(plan, links):
    for link in links:
        index, p = link["index"], link["noise"]
        i = index // 4
        rotation = run.rotation(i)
        for reverse in (False, True):
            for arm in (D, R) if reverse else (R, D):
                row = old.event(plan, {index: link}, index, rotation, reverse, arm)
                row.update(noise=p, vetoes=[])
                if p != "swap" and i % 24 <= 17:
                    r = rotation if p == "gain" else (rotation + 1) % 4
                    ambiguous = p == "gain" and arm == R
                    old.send(row, r, tempo=False, ambiguous=ambiguous)
                    row["vetoes"] = [
                        dict(
                            room=r,
                            tempo=False,
                            reference=p == "flat",
                            relative=True,
                            allowed=not ambiguous,
                            input="b" * 64,
                        )
                    ]
                yield row


@pytest.fixture
def bank(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    tune = root / "tune"
    tune.mkdir()
    cases = producer.grid()
    size = next(iter(cases.values()))["samples"]
    values = np.zeros(size, dtype="<i2")
    values[16 * lab.FRAME : 28 * lab.FRAME] = 12345
    for sample in cache.plan(cases)["samples"]:
        path = tune / (sample["id"] + ".wav")
        with wave.open(str(path), "wb") as f:
            f.setparams((1, 2, 16000, 0, "NONE", ""))
            f.writeframes(values.tobytes())
        cases[sample["id"]]["sha256"] = exp.digest(path)
    monkeypatch.setattr(cache.engine, "verify", lambda *_: (cases, {}, {}))
    monkeypatch.setattr(cache, "_source", lambda: dict(git="1" * 40))
    monkeypatch.setattr(matrix, "_source", lambda: dict(git="2" * 40, runners={}))
    state = cache._environment(root)
    plan = state[0]
    links, raw, groups = _old_data(plan, values.astype(np.float32) / np.float32(32768))
    a, b = root / "rc40pr5a2", root / "rc40pr5b1"
    a.mkdir(mode=0o700)
    b.mkdir(mode=0o700)
    cache._write(a / "plan.json", plan)
    producer._jsonl(a / "trace.jsonl", raw.values())
    producer._jsonl(a / "links.jsonl", links)
    cache._write(
        a / "proof.json",
        dict(
            plan_sha256=exp.digest(a / "plan.json"),
            links_sha256=exp.digest(a / "links.jsonl"),
            trace_sha256=exp.digest(a / "trace.jsonl"),
            scenes=len(links),
            distinct=len(raw),
            frames=len(links) * 4 * (size // lab.FRAME),
        ),
    )
    cache._write(a / "run.json", cache._inspect(a, state, False)[3])
    monkeypatch.setattr(run.prior, "CACHE", (a.name, exp.digest(a / "run.json")))

    def historical():
        for row in old.fake_rows(plan, links):
            if (
                row["index"] % 4 == 1
                and row["arm"] == "all_pr4"
                and row["index"] // 4 % 24 <= 17
            ):
                old.send(row, row["rotation"], tempo=False, ambiguous=True)
            yield row

    producer._jsonl(b / run.prior.OBSERVED, historical())
    parent = matrix._input(root, b, run.prior.CACHE)
    cache._write(b / "run.json", matrix._inspect(root, b, parent, False))
    monkeypatch.setattr(run.prior, "HISTORY", (b.name, exp.digest(b / "run.json")))
    out = root / "rc40pr7t1"
    calls = []

    def native(cmd, env):
        assert run.TEST in cmd and "hardware,voice-lab" in cmd and "--ignored" in cmd
        assert env["NEXA_TEMPO_CACHE"] == str(a)
        assert env["NEXA_TEMPO_OUT"] == str(out)
        assert env["ORT_DYLIB_PATH"] == str(root / "assets/lib/libonnxruntime.so")
        assert env["CUDA_VISIBLE_DEVICES"] == ""
        calls.append("onnx")
        producer._jsonl(out / "trace.jsonl", _measured(plan, groups, raw).values())
        producer._jsonl(out / "links.jsonl", groups)
        producer._jsonl(out / "observed.jsonl", _rows(plan, groups))
        return 0

    monkeypatch.setattr(exp, "invoke", native)
    return root, out, calls


def test_complete_matrix_and_fail_closed_replay(bank, capsys):
    root, out, calls = bank
    args = [str(root), str(out)]
    sample = next((root / "tune").glob("*.wav"))
    untouched = sample.read_bytes()
    sample.write_bytes(untouched[:-1])
    assert run.main(args) == 2 and not out.exists() and not calls
    sample.write_bytes(untouched)
    assert run.main(args) == 0
    seal = capsys.readouterr().out.strip()
    assert exp.digest(out / "run.json") == seal
    report = json.loads((out / "run.json").read_bytes())
    summary = report["summary"]
    assert not report["rollout_eligible"] and not report["actions_measured"]
    assert len(list(records(out / "observed.jsonl"))) == 864
    assert len(list(records(out / "paired.jsonl"))) == 72
    assert summary["detectors"]["flat"]["directed"]["0"]["primary"]["lost"] == 51
    assert summary["stability"][D]["lost_both"] == 102
    groups = summary["groups"]
    assert groups["gain"]["overall"]["delta"]["reference_drift"] == 0
    assert groups["gain"]["overall"]["delta"]["attributed_gain"] == 102
    assert groups["gain"]["control"]["delta"]["added_control"] == 6
    assert groups["flat"]["directed"]["from_gain_" + D]["loss_wrong_clear"] == 102
    assert groups["swap"]["directed"]["from_gain_" + D]["loss_no_open"] == 102
    assert "flat/all_pr6d/wrong_clear" in summary["blockers"]
    assert run.main([*args, "--verify", seal]) == 0
    assert run.main(args) == 2
    assert run.main([*args, "--verify", "0" * 64]) == 2
    state = run._input(root, out)
    for name, change in [
        ("links.jsonl", lambda lines: [lines[1], lines[0], *lines[2:]]),
        (
            "trace.jsonl",
            lambda lines: [lines[0].replace(b'"vad":[0', b'"vad":[1', 1), *lines[1:]],
        ),
        ("observed.jsonl", lambda lines: lines[1:]),
        (
            "observed.jsonl",
            lambda lines: [
                lines[0].replace(b'"noise":"gain"', b'"noise":"flat"'),
                *lines[1:],
            ],
        ),
        ("paired.jsonl", lambda lines: lines + [lines[0]]),
    ]:
        path = out / name
        original = path.read_bytes()
        mutated = b"".join(change(original.splitlines(keepends=True)))
        assert mutated != original
        path.write_bytes(mutated)
        with pytest.raises(exp.Invalid):
            run._inspect(root, out, state, True)
        path.write_bytes(original)
    assert calls == ["onnx"]
