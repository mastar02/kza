"""AR231. Identity and rotation checks on invented F32LE trajectories."""

from itertools import product
import json
from pathlib import Path

import numpy as np
import pytest

import array_reserve as a
from experiment import Invalid
from hybrid_run import encode, sha

F = 1280


def test_threshold_is_the_first_native_f32_at_point_four():
    crossing = np.float32(0.4)
    below = np.nextafter(crossing, np.float32(0))
    assert (
        a.engine.binder.THRESHOLD == a.name_cover.native_score(0.4) == float(crossing)
    )
    bits = np.array([below, crossing], dtype="<f4").view("<u4").tolist()
    key = "8" * 64
    stream = encode(dict(pcm_sha256=key, primary=bits, vad=[0, 0]))
    assert a._traces(stream)[key] == ([1], [0.0, 0.0])


def cases():
    c = {}
    for v, i, p in product(range(2), range(35), range(4)):
        key = f"holdout-{v}-{i:03}-{p}"
        c[key] = dict(
            split="holdout",
            id=key,
            profile=("near", "far", "pause", "overlap")[p],
            onset=20 * F,
            end=32 * F,
            samples=104 * F,
            sha256="6" * 64,
            request=i < 15,
        )
    return c


def test_calendar_independent_of_mapping_order_and_outcomes():
    data = cases()
    p = a.plan(dict(reversed(list(data.items()))))
    assert p == a.plan(data)
    assert len(p["samples"]) == 280 and len(p["trials"]) == 11200
    assert sum(data[k]["request"] for k in data) == 120
    assert len({r["seed"] for r in p["trials"]}) == 280
    for i, (f, b) in enumerate(zip(p["trials"][::2], p["trials"][1::2], strict=True)):
        assert b == dict(f, order=f["order"][::-1])
        assert sorted(f["order"]) == [0, 1, 2, 3]
        assert f["rotation"] == i % 4 and f["sample"] == i // 20
        assert f["profile"] == a.signals.PROFILES[i // 4 % 5]
        assert f["order"] == p["trials"][40 * (i // 20)]["order"]
        assert p["profiles"][f["profile"]] == a.lab.PROFILES["gain"]


@pytest.mark.parametrize(
    "patch",
    [
        dict(request=1),
        dict(samples=104 * F + 2),
        dict(onset=19.0 * F),
        dict(end=104 * F),
        dict(sha256="v" * 64),
        dict(profile="far"),
        dict(split="tune"),
        dict(id="holdout-0-000-1"),
    ],
)
def test_wrong_bank(patch):
    data = cases()
    data["holdout-0-000-0"].update(patch)
    with pytest.raises(Invalid):
        a.plan(data)


@pytest.fixture
def scene(monkeypatch):
    c = cases()
    g = a.plan(c)
    g["samples"] = g["samples"][:1]
    g["trials"] = g["trials"][:40]
    monkeypatch.setattr(a, "N", 40)
    monkeypatch.setattr(a, "plan", lambda _: g)
    s = g["samples"][0]
    x = np.random.default_rng(11).integers(
        -1800, 1800, s["samples"], dtype="<i2"
    ).astype("<f4") / np.float32(32768)
    x.flags.writeable = False
    seen = []

    def wave(path, sample):
        assert path.name == "holdout-0-000-0.wav" and path.parent.name == "holdout"
        assert sample == s
        seen.append(1)
        return x

    monkeypatch.setattr(a, "load", wave)
    raw, rows = {}, []
    winner = 1
    for j, t in enumerate(g["trials"]):
        if not j % 8:
            m = a.signals.mixes(s, x, t["profile"], t["seed"])
            hashes = [sha(y.tobytes()) for y in m]
            start = 19 * F
            size = 15 * F + 640
            peers = [sha(y[start : start + size].tobytes()) for y in m]
            for role, h in enumerate(hashes):
                y = np.zeros(104, dtype="<f4")
                if role == winner:
                    y[24] = np.float32(0.40)
                raw[h] = dict(
                    pcm_sha256=h, primary=y.view("<u4").tolist(), vad=[0] * 104
                )
        counts, signals = {}, {}
        rotation = t["rotation"]
        for role in range(4):
            room = a.lab.ROOMS[(rotation + role) % 4]
            row = dict.fromkeys(a.lab.COUNTERS, 0)
            if role == winner:
                row.update(published=1, detected=1, selected=1)
            counts[room] = row
            signals[room] = dict(
                frames=104,
                trigger=25 + [0, 1, 2, 1][role],
                voice_frames=10,
                peak_rms_ppm=6000,
                voice_rms_ppm=5000,
                background_rms_ppm=35,
            )
        event = dict(
            room=a.lab.ROOMS[(rotation + winner) % 4],
            solo=True,
            ambiguous=False,
            clipped=False,
            recovered=False,
            start=start,
            samples=size,
            sha256=peers[winner],
            peers=peers[:],
        )
        rows.append(
            dict(
                index=j,
                hashes=hashes[:],
                observed=dict(counts=counts, signals=signals, publications=[event]),
            )
        )
    return g, rows, list(raw.values()), seen


def trace(records):
    return a._traces(b"".join(map(encode, records)))


def read(scene):
    g, rows, data, _ = scene
    return a._population(Path("/synthetic"), g, rows, trace(data))


def test_identical_role_after_rotation_and_unique_pcm_clock(scene, monkeypatch):
    times = []
    actual = a.challenge.rule.objection

    def check(*args):
        times.append(args[-1])
        return actual(*args)

    monkeypatch.setattr(a.challenge.rule, "objection", check)
    slots = read(scene)
    assert scene[3] == [1]
    assert times == [24] * 40
    assert [x["rotation"] for x in slots] == [0, 0, 1, 1, 2, 2, 3, 3] * 5
    assert [x["order"] for x in slots] == ["forward", "reverse"] * 20
    assert all(
        x["detected"] == [False, True, False, False]
        and x["clock_ok"]
        and x["events"][0]["winner"] == 1
        and x["events"][0]["full"]
        and x["objection"]
        for x in slots
    )


@pytest.mark.parametrize(
    "bad",
    [
        "trace",
        "trace_order",
        "extra",
        "vad",
        "prob",
        "duplicate",
        "wave",
        "room",
        "interval",
        "digest",
        "peer",
        "counter",
        "trigger",
        "flags",
        "no_wake",
        "alias",
        "order",
        "missing",
    ],
)
def test_disagreement_in_one_of_eight_replays_stops_publication(scene, bad):
    _, rows, records, _ = scene
    r = rows[5]
    obs = r["observed"]
    event = obs["publications"][0]
    if bad == "trace":
        records.pop()
    elif bad == "trace_order":
        records.reverse()
    elif bad == "extra":
        records.append(dict(records[0], pcm_sha256="e" * 64))
    elif bad == "vad":
        records[0]["vad"].pop()
    elif bad == "prob":
        records[0]["primary"][0] = 0xFFFFFFFF
    elif bad == "duplicate":
        records.append(records[0])
    elif bad == "wave":
        r["hashes"].reverse()
    elif bad == "room":
        event["room"] = "escritorio"
    elif bad == "interval":
        event["start"] += 640
    elif bad == "digest":
        event["sha256"] = event["peers"][0]
    elif bad == "peer":
        event["peers"][3] = "3" * 64
    elif bad == "counter":
        obs["counts"][event["room"]]["published"] = True
    elif bad == "trigger":
        obs["signals"][event["room"]]["trigger"] -= 1
    elif bad == "flags":
        event["recovered"] = 1
    elif bad == "no_wake":
        obs["counts"][event["room"]]["detected"] = 0
    elif bad == "alias":
        r["index"] = True
    elif bad == "order":
        rows.reverse()
    else:
        rows.pop()
    with pytest.raises(Invalid):
        read(scene)


@pytest.mark.parametrize("kind", ["multiple", "absent", "early", "different"])
def test_uncertain_trigger_retains_output_and_excludes_vote(scene, kind):
    _, rows, records, _ = scene
    if kind == "multiple":
        rows[0]["observed"]["counts"]["living"]["detected"] = 2
    elif kind == "absent":
        records[1]["primary"][24] = 0
    elif kind == "early":
        records[1]["primary"][15] = records[1]["primary"][24]
    else:
        records[0]["primary"][24] = records[1]["primary"][24]
    slots = read(scene)
    assert (
        slots[0]["events"]
        and not slots[0]["clock_ok"]
        and slots[0]["objection"] is None
    )
    assert len(slots) == 40 and slots[8]["clock_ok"]


@pytest.fixture
def local(scene, tmp_path, monkeypatch):
    root = tmp_path.resolve() / "bank"
    root.mkdir(mode=0o700)
    wt = tmp_path.resolve() / "wt"
    binary = wt / "target/release/deps/array_lab-0123456789abcdef"
    binary.parent.mkdir(parents=True)
    binary.write_bytes(b"synthetic")
    binary.chmod(0o755)
    monkeypatch.setattr(a.exp, "ROOT", wt)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setattr(a, "_source", lambda _: (dict(schema="test"), {}))
    monkeypatch.setattr(a.score, "report", lambda _, rows: dict(cases=len(rows)))
    g, rows, records, _ = scene
    launched = []

    def invoke(argv, env):
        assert argv == [
            str(binary),
            "--ignored",
            "--exact",
            "synthetic_array_reserve",
            "--test-threads=1",
        ]
        assert env["NEXA_ARRAY_BANK"] == str(root / "holdout")
        assert env["CUDA_VISIBLE_DEVICES"] == ""
        assert a.store.locked(Path(env["NEXA_ARRAY_PLAN"])) == encode(g)
        a.store.publish(Path(env["NEXA_ARRAY_TRACES"]), b"".join(map(encode, records)))
        a.store.publish(Path(env["NEXA_ARRAY_RESULTS"]), b"".join(map(encode, rows)))
        launched.append(True)
        return 0

    monkeypatch.setattr(a.exp, "invoke", invoke)
    return (root, binary, sha(binary.read_bytes())), launched


def test_private_atomic_verified_with_no_second_inference(local):
    args, calls = local
    pin = a.run(*args)
    report = json.loads((args[0] / a.OUTPUT / "summary.json").read_bytes())
    assert report["stats"] == dict(cases=40)
    assert a.run(*args, pin) == pin
    assert a.main([str(k) for k in args] + ["--verify", pin]) == 0
    with pytest.raises(Invalid):
        a.run(*args)
    assert calls == [True]


@pytest.mark.parametrize("name", [*a.FILES, "summary.json", "unlisted", "binary"])
def test_verification_checks_all_artifacts_and_executable(local, name):
    args, calls = local
    pin = a.run(*args)
    path = args[1] if name == "binary" else args[0] / a.OUTPUT / name
    path.write_bytes(b"{}\n")
    with pytest.raises(Invalid):
        a.run(*args, pin)
    assert calls == [True]


def test_failed_capture_not_promoted(local, scene):
    args, calls = local
    scene[1][0]["hashes"] = []
    with pytest.raises(Invalid):
        a.run(*args)
    assert not list(args[0].iterdir()) and calls == [True]


def test_replaced_binary_never_started(local):
    (root, binary, key), calls = local
    with pytest.raises(Invalid):
        a.run(root, binary, "0" * 64)
    assert not calls and not list(root.iterdir())
