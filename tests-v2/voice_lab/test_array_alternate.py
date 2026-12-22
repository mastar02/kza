"""AR226 receipt, selection and inventory tests on generated integer samples."""

from copy import deepcopy
import json
import os
from pathlib import Path

import numpy as np
import pytest

import array_alternate as lab
from experiment import Invalid
from hybrid_run import encode, sha

F = 1280


def _row(voice, number, profile=0):
    key = f"tune-{voice}-{number:03}-{profile}"
    return dict(
        id=key,
        profile="near" if not profile else "far",
        request=number < 17,
        named=number < 17 or number >= 56,
        onset=F * 20,
        end=F * 32,
        samples=F * 104,
        sha256="c" * 64,
    )


def _cases():
    return {
        r["id"]: r
        for r in (_row(v, n, p) for v in range(3) for n in range(58) for p in range(2))
    }


def test_full_near_calendar_keeps_all_controls_and_two_orders():
    cases = _cases()
    plan = lab.plan(dict(reversed(list(cases.items()))))
    assert len(plan["samples"]) == 174 and len(plan["trials"]) == 1392
    assert [r["id"] for r in plan["samples"]] == sorted(
        k for k in cases if k.endswith("-0")
    )
    assert sum(cases[r["id"]]["request"] for r in plan["samples"]) == 51
    for i, (a, b) in enumerate(
        zip(plan["trials"][::2], plan["trials"][1::2], strict=True)
    ):
        assert a["rotation"] == 0 and a["profile"] == lab.MODES[i % 4]
        assert a["sample"] == i // 4
        assert sorted(a["order"]) == [0, 1, 2, 3] and b == dict(
            a, order=a["order"][::-1]
        )


@pytest.mark.parametrize(
    "field,value",
    [
        ("id", "tune-0-001-0"),
        ("profile", "far"),
        ("samples", 1024),
        ("request", 1),
        ("named", False),
        ("onset", F - 1),
    ],
)
def test_no_case_selection_by_name_or_outcome(field, value):
    cases = _cases()
    cases["tune-0-000-0"][field] = value
    with pytest.raises(Invalid):
        lab.plan(cases)


def _grid(profile="clear"):
    p = lab.plan(_cases())
    rows = [r for r in p["trials"] if r["sample"] == 0 and r["profile"] == profile]
    return dict(samples=p["samples"][:1], trials=rows, profiles=p["profiles"])


def _data(grid, monkeypatch):
    s = grid["samples"][0]
    profile = grid["trials"][0]["profile"]
    seed = grid["trials"][0]["seed"]
    x = np.random.default_rng(8).integers(
        -1600, 1600, s["samples"], dtype="<i2"
    ).astype("<f4") / np.float32(32768)
    x.flags.writeable = False
    monkeypatch.setattr(lab, "load_wave", lambda *_: x)
    mixes = [lab.array_rebuild.synthesize(s, x, profile, r, seed) for r in range(4)]
    hashes = [sha(m.tobytes()) for m in mixes]
    start = 18 * F
    n = 14 * F + 640
    peers = [sha(m[start : start + n].tobytes()) for m in mixes]
    streams = {}
    for i, h in enumerate(hashes):
        if h in streams:
            continue
        lane = np.zeros(104, dtype="<f4")
        lane[17] = 1
        lane[22] = [0.5, 0.8, 0.6, 0.1][i]
        lane[32] = 1
        streams[h] = dict(
            pcm_sha256=h, primary=lane.view("<u4").tolist(), vad=[0] * 104
        )
    trajectory = b"".join(map(encode, streams.values()))
    counts = {}
    signals = {}
    for role, k in enumerate(lab.lab.ROOMS):
        counts[k] = dict.fromkeys(lab.lab.COUNTERS, 0)
        counts[k]["detected"] = 1
        counts[k]["yielded"] = int(role != 0)
        counts[k]["selected"] = counts[k]["published"] = int(role == 0)
        signals[k] = dict(
            frames=104,
            trigger=25 + grid["profiles"][profile]["delay"][role],
            voice_frames=12,
            voice_rms_ppm=5000,
            peak_rms_ppm=6000,
            background_rms_ppm=30,
        )
    events = [
        dict(
            room="escritorio",
            recovered=False,
            ambiguous=profile == "tie",
            solo=False,
            samples=n,
            start=start,
            sha256=peers[0],
            clipped=False,
            peers=peers,
        )
    ]
    obs = dict(publications=events, signals=signals, counts=counts)
    rows = [
        dict(index=i, hashes=list(hashes), observed=deepcopy(obs)) for i in range(2)
    ]
    return rows, trajectory


@pytest.fixture
def data(monkeypatch):
    grid = _grid()
    rows, raw = _data(grid, monkeypatch)
    return grid, rows, lab._cache(raw)


def test_cuts_are_copied_only_once_in_appearance_order(data):
    grid, rows, cache = data
    slots, pcm = lab._population(Path("."), grid, rows, cache)
    assert (slots[0]["order"], slots[1]["order"]) == ("forward", "reverse")
    win = slots[0]["events"][0]
    assert win["peers"] == list(pcm) and len(pcm) == 4
    assert win["covered"] == [True, False, False, False]
    assert win["witness"] == 1 and win["winner"] == 0
    assert all(
        not a.flags.writeable and a.base is None and a.size == 14 * F + 640
        for a in pcm.values()
    )
    result = lab._counts(_cases(), slots)
    assert result["by_order"]["forward"]["request"]["clear"]["clear_source"] == 1
    assert result["changed"]["request"]["all"]["events"] == 0


def test_tie_has_no_invented_origin_or_second_reader(monkeypatch):
    grid = _grid("tie")
    rows, raw = _data(grid, monkeypatch)
    slots, pcm = lab._population(Path("."), grid, rows, lab._cache(raw))
    assert len(pcm) == 1 and slots[0]["events"][0]["witness"] is None
    c = lab._counts(_cases(), slots)["by_order"]["reverse"]["request"]["tie"]
    assert c["ambiguous"] == 1 and c["clear_source"] == c["winner_source"] == 0


def test_multiple_and_absent_publications_are_not_erased(data):
    grid, rows, cache = data
    a, b = [r["observed"] for r in rows]
    a["publications"].append(deepcopy(a["publications"][0]))
    a["counts"]["escritorio"].update(detected=2, selected=2, published=2)
    b["publications"].clear()
    b["counts"]["escritorio"].update(selected=0, published=0, incomplete=1)
    slots, pcm = lab._population(Path("."), grid, rows, cache)
    assert len(pcm) == 4
    result = lab._counts(_cases(), slots)
    assert result["by_order"]["forward"]["request"]["all"]["duplicate"] == 1
    assert result["by_order"]["reverse"]["request"]["all"]["published"] == 0
    assert result["changed"]["request"]["all"]["published"] == 1


@pytest.mark.parametrize(
    "bad",
    [
        "native",
        "missing",
        "traces",
        "length",
        "trace_order",
        "frame",
        "role",
        "winner",
        "pos",
        "key",
        "flags",
        "published",
        "unknown",
        "counter",
        "order",
        "detected",
        "fraction",
        "edge",
    ],
)
def test_mismatched_native_evidence_is_rejected(data, bad):
    grid, rows, cache = data
    obs = rows[0]["observed"]
    evt = obs["publications"][0]
    key = next(iter(cache))
    if bad == "native":
        rows[0]["hashes"].reverse()
    elif bad == "missing":
        rows.pop()
    elif bad == "traces":
        cache.pop(key)
    elif bad == "length":
        cache[key].pop()
    elif bad == "trace_order":
        cache = dict(reversed(list(cache.items())))
    elif bad == "frame":
        evt["samples"] -= 1
    elif bad == "role":
        evt["peers"][1:] = evt["peers"][1:][::-1]
    elif bad == "winner":
        evt["sha256"] = evt["peers"][1]
    elif bad == "pos":
        evt["start"] += F
    elif bad == "key":
        evt["peers"][-1] = "a" * 64
    elif bad == "flags":
        evt["clipped"] = 1
    elif bad == "published":
        obs["counts"]["escritorio"]["published"] = 0
    elif bad == "unknown":
        evt["words"] = "synthetic"
    elif bad == "counter":
        obs["counts"]["living"]["detected"] = True
    elif bad == "order":
        rows[0]["index"] = False
    elif bad == "detected":
        cache[key] = [0.0] * 104
    elif bad == "fraction":
        evt["start"] += 640
    else:
        evt["samples"] = 112640
    with pytest.raises(Invalid):
        lab._population(Path("."), grid, rows, cache)


def test_reject_equal_clip_at_multiple_frame_offsets(data):
    grid, rows, cache = data
    sample = grid["samples"][0]
    evt = rows[0]["observed"]["publications"][0]
    mixes = [np.zeros(sample["samples"], dtype="<f4") for _ in range(4)]
    for m in mixes:
        m.flags.writeable = False
    h = sha(mixes[0][: evt["samples"]].tobytes())
    evt.update(sha256=h, peers=[h] * 4)
    with pytest.raises(Invalid, match="ar226_nonunique"):
        lab._event(sample, "clear", evt, mixes, list(cache.values()), {})


def test_cut_before_threshold_and_tied_peaks_never_choose_a_peer():
    t = lab.engine.binder.THRESHOLD
    waves = [[1.0], [0.4], [0.4], [0.1]]
    assert lab._witness(waves, 0, 0, 1) is None
    waves[2][0] = t
    assert lab._witness(waves, 0, 0, 1) == 2
    assert lab._witness(waves, 0, 0, 0) is None
    waves[1][0] = t
    assert lab._witness(waves, 0, 0, 1) is None


@pytest.fixture
def bound(tmp_path, monkeypatch):
    root = tmp_path.resolve() / "bank"
    root.mkdir(mode=0o700)
    checkout = tmp_path.resolve() / "checkout"
    monkeypatch.setattr(lab.exp, "ROOT", checkout)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    grid = _grid()
    rows, raw = _data(grid, monkeypatch)
    cases = _cases()
    binary = checkout / "target/release/deps/array_lab-0123456789abcdef"
    binary.parent.mkdir(parents=True)
    binary.write_bytes(b"synthetic")
    binary.chmod(0o755)
    header = dict(schema="test", **lab.FLAGS)
    monkeypatch.setattr(lab, "_scope", lambda _: (header, cases))
    monkeypatch.setattr(lab, "plan", lambda _: grid)
    calls = []

    def invoke(argv, env):
        assert argv == [
            str(binary),
            "--ignored",
            "--exact",
            lab.NATIVE,
            "--test-threads=1",
        ]
        assert env["CUDA_VISIBLE_DEVICES"] == ""
        assert env["NEXA_ARRAY_BANK"] == str(root / "tune")
        assert lab.store.locked(Path(env["NEXA_ARRAY_PLAN"])) == encode(grid)
        calls.append(1)
        lab.store.publish(Path(env["NEXA_ARRAY_TRACES"]), raw)
        lab.store.publish(Path(env["NEXA_ARRAY_RESULTS"]), b"".join(map(encode, rows)))
        return 0

    monkeypatch.setattr(lab.exp, "invoke", invoke)
    return root, binary, sha(binary.read_bytes()), calls


def test_replay_without_native_or_decoder(bound, monkeypatch):
    root, path, key, calls = bound
    pin = lab.run(root, path, key)
    guard = root / lab.OUTPUT / "summary.json"
    # Same synthetic source header and output bytes as before AR227.
    assert sha(guard.read_bytes()) == pin
    assert pin == "aaba1c85c65e07712380833a283d600572ade1f38106002b2f8a8376f5fa0dff"
    with pytest.raises(Invalid):
        lab.run(root, path, key)
    path.unlink()
    cases, slots, pcm = lab.verified(root, pin)
    assert len(cases) == 348 and len(pcm) == 4 and len(slots) == 2
    assert lab.main([str(root), "--verify", pin]) == 0
    assert calls == [1]


@pytest.mark.parametrize(
    "field",
    ["slots", "bank", "files", "tape", "acoustic", "extra", "raw", "missing", "seal"],
)
def test_all_fingerprints_and_results_are_rebuilt(bound, field):
    root, path, key, calls = bound
    guard = root / lab.OUTPUT / "summary.json"
    pin = lab.run(root, path, key)
    report = json.loads(guard.read_text())
    if field == "extra":
        (root / lab.OUTPUT / "extra").write_bytes(b"")
    elif field == "seal":
        pin = "a" * 64
    elif field == "raw":
        (root / lab.OUTPUT / "trajectories.jsonl").write_bytes(b"null\n")
    elif field == "missing":
        (root / lab.OUTPUT / "observed.jsonl").unlink()
    else:
        report[field] = "changed"
        new = encode(report)
        guard.write_bytes(new)
        pin = sha(new)
    with pytest.raises(Invalid):
        lab.verified(root, pin)
    assert calls == [1]


def test_do_not_run_substituted_executable_or_disclose_errors(
    bound, monkeypatch, capsys
):
    root, path, key, calls = bound
    path.write_bytes(b"drift")
    assert lab.main([str(root), "--native", str(path), key]) == 1
    assert capsys.readouterr() == ("", "ar226_native_pin\n")
    assert calls == [] and not (root / lab.OUTPUT).exists()

    def bad(*_):
        raise RuntimeError("diagnostic of fake synthetic input")

    monkeypatch.setattr(lab, "verified", bad)
    assert lab.main([str(root), "--verify", key]) == 1
    assert capsys.readouterr() == ("", "ar226_invalid\n")


def test_private_root_before_any_inventory_or_read(bound, monkeypatch):
    root, path, key, _ = bound
    pin = lab.run(root, path, key)
    root.chmod(0o755)

    def forbidden(*_):
        pytest.fail("unvalidated root reached the receipt")

    monkeypatch.setattr(lab.bank, "_snapshot", forbidden)
    monkeypatch.setattr(lab.store, "locked", forbidden)
    with pytest.raises(Invalid, match="^ac7_private$"):
        lab.verified(root, pin)


@pytest.mark.parametrize(
    "header",
    [None, [], "runner", {}, {"runner": 1}, {"runner": None}, {"runner": "G" * 64}],
)
def test_malformed_header_stops_before_reconstruction(bound, monkeypatch, header):
    root, path, key, _ = bound
    lab.run(root, path, key)
    bad = encode(header)
    (root / lab.OUTPUT / "summary.json").write_bytes(bad)
    monkeypatch.setattr(lab, "_scope", lambda _: pytest.fail("scope reached"))
    with pytest.raises(Invalid, match="^ar226_header$"):
        lab.verified(root, sha(bad))


@pytest.mark.parametrize(
    "bad",
    [
        "parent_link",
        "link",
        "fifo",
        "folder",
        "wrong_path",
        "outside",
        "relative",
        "group_write",
        "setuid",
        "no_exec",
        "cuda",
    ],
)
def test_runner_precedes_stamping_hashing_and_launch(bound, monkeypatch, bad):
    root, path, key, calls = bound
    if bad == "parent_link":
        moved = path.parent.rename(path.parent.with_name("elsewhere"))
        path.parent.symlink_to(moved, target_is_directory=True)
    elif bad == "link":
        path.symlink_to(path.rename(path.with_name("real")))
    elif bad in ("fifo", "folder"):
        path.unlink()
        if bad == "fifo":
            os.mkfifo(path, 0o700)
        else:
            path.mkdir()
    elif bad == "wrong_path":
        path = path.rename(path.with_name("array_lab-invalid"))
    elif bad == "outside":
        path = path.rename(root / path.name)
    elif bad == "relative":
        path = path.relative_to(lab.exp.ROOT)
    elif bad == "cuda":
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    else:
        path.chmod({"group_write": 0o775, "setuid": 0o4755, "no_exec": 0o600}[bad])

    def forbidden(*_):
        pytest.fail("invalid runner reached stamp or digest")

    # Also block the old helpers so a regression cannot open the FIFO.
    monkeypatch.setattr(lab.exp, "stamps", forbidden)
    monkeypatch.setattr(lab.exp, "digest", forbidden)
    monkeypatch.setattr(lab, "_stamp", forbidden)
    monkeypatch.setattr(lab, "_digest", forbidden)
    with pytest.raises(Invalid, match="^ar226_runner$"):
        lab.run(root, path, key)
    assert not calls and not (root / lab.OUTPUT).exists()


@pytest.mark.parametrize("step", ["scope", "plan"])
def test_replacement_before_launch_never_runs(bound, monkeypatch, step):
    root, path, key, calls = bound
    module, method = (lab, "_scope") if step == "scope" else (lab.store, "publish")
    original = getattr(module, method)

    def swap(*args):
        result = original(*args)
        path.unlink()
        path.write_bytes(b"changed")
        path.chmod(0o755)
        return result

    monkeypatch.setattr(module, method, swap)
    with pytest.raises(Invalid, match="^ar226_drift$"):
        lab.run(root, path, key)
    assert not calls and not (root / lab.OUTPUT).exists()


def test_cargo_build_and_deps_can_share_the_same_regular_executable(bound):
    _, path, _, _ = bound
    alt = (
        lab.exp.ROOT
        / "target/release/build/nexa-audiod/1234567890abcdef/out"
        / path.name
    )
    alt.parent.mkdir(parents=True)
    alt.hardlink_to(path)
    assert lab._runner(alt) == lab._runner(path)


def test_fifo_swap_at_open_is_nonblocking_and_never_hashed(bound, monkeypatch):
    root, path, key, calls = bound
    original = os.open

    def replaced(file, flags):
        assert file == path and flags & os.O_NOFOLLOW and flags & os.O_NONBLOCK
        path.unlink()
        os.mkfifo(path, 0o700)
        return original(file, flags)

    with monkeypatch.context() as m:
        m.setattr(os, "open", replaced)
        m.setattr(lab.hashlib, "file_digest", lambda *_: pytest.fail("read FIFO"))
        with pytest.raises(Invalid, match="^ar226_drift$"):
            lab.run(root, path, key)
    assert not calls and not (root / lab.OUTPUT).exists()


def test_runner_rechecked_after_native_before_publishing(bound, monkeypatch):
    root, path, key, calls = bound
    invoke = lab.exp.invoke

    def changed(argv, env):
        result = invoke(argv, env)
        path.write_bytes(b"modified!")
        return result

    monkeypatch.setattr(lab.exp, "invoke", changed)
    with pytest.raises(Invalid, match="^ar226_drift$"):
        lab.run(root, path, key)
    assert calls == [1] and not (root / lab.OUTPUT).exists()


@pytest.mark.parametrize(
    "start,n,covered,witness",
    [
        (21 * F, 12 * F, [False, True, False, True], 0),
        (21 * F, 12 * F - 640, [False] * 4, 0),
        (16 * F, 112000, [True] * 4, 0),
        (103 * F, 640, [False] * 4, None),
    ],
)
def test_event_uses_simultaneous_cuts_and_only_complete_witness_frames(
    start, n, covered, witness
):
    s = _row(0, 1)
    x = np.arange(s["samples"], dtype="<f4") / np.float32(2**21)
    mixes = [x + np.float32(r / 8) for r in range(4)]
    for mix in mixes:
        mix.flags.writeable = False
    keys = [sha(m[start : start + n].tobytes()) for m in mixes]
    raw = dict(
        room="living",
        start=start,
        samples=n,
        clipped=True,
        solo=False,
        ambiguous=False,
        recovered=False,
        sha256=keys[1],
        peers=keys,
    )
    scores = [[0.0] * 104 for _ in range(4)]
    scores[0][start // F] = lab.engine.binder.THRESHOLD
    scores[1][start // F] = 1.0  # Winner excluded from witness selection.
    scores[2][start // F - 1] = scores[3][(start + n) // F] = 1.0
    pcm = {}
    event = lab._event(s, "clear", raw, mixes, scores, pcm)
    assert event["winner"] == 1 and event["clipped"]
    assert event["covered"] == covered and event["witness"] == witness
    assert list(pcm) == keys
    for crop, mix in zip(pcm.values(), mixes, strict=True):
        assert crop.tobytes() == mix[start : start + n].tobytes()


def test_counts_keep_misses_and_controls_and_compare_only_first_winners():
    cases = _cases()
    first = dict(
        ambiguous=False,
        recovered=False,
        winner=2,
        clipped=True,
        witness=0,
        covered=[True, True, False, True],
    )
    second = dict(first, winner=0, clipped=False, witness=None)
    slots = []

    def pair(number, profile, forward, reverse):
        for order, events in (("forward", forward), ("reverse", reverse)):
            slots.append(
                dict(
                    id=f"tune-0-{number:03}-0",
                    profile=profile,
                    order=order,
                    events=events,
                    detected=[bool(events), False, bool(events), False],
                )
            )

    pair(1, "gain", [first, second], [second])
    pair(2, "clear", [], [])
    pair(17, "tie", [second], [])
    pair(56, "impact", [dict(first, recovered=True)], [dict(first, ambiguous=True)])
    result = lab._counts(cases, slots)
    a, b = (result["by_order"][order] for order in lab.ORDERS)
    assert a["request"]["all"] == dict(
        cases=2,
        detected=1,
        multiple_detected=1,
        published=1,
        duplicate=1,
        publications=2,
        ambiguous=0,
        clipped=1,
        full=0,
        witness=1,
        recovered=0,
        winner_source=0,
        clear_source=0,
        clear_rival=1,
        clear_tie=0,
    )
    assert a["literal_off"]["all"] == a["request"]["gain"]
    assert a["literal_off"]["all"]["cases"] == 1
    assert (
        b["literal_off"]["all"]["full"] == b["literal_off"]["all"]["clear_source"] == 1
    )
    assert a["without_name"]["all"]["clear_tie"] == 1
    assert a["control"]["all"]["winner_source"] == 0
    assert a["negated"]["all"]["recovered"] == b["negated"]["all"]["ambiguous"] == 1
    for groups in (a, b):
        assert groups["control"]["all"]["clear_rival"] == 0
    assert result["changed"]["request"]["all"] == dict(
        cases=2, detection=0, published=0, events=1, first_room=1
    )
    assert result["changed"]["control"]["all"] == dict(
        cases=2, detection=1, published=1, events=2, first_room=0
    )
    with pytest.raises(Invalid, match="^ar226_direction$"):
        lab._counts(cases, slots[::-1])


@pytest.mark.parametrize(
    "update",
    [
        dict(start=False),
        dict(samples=640.0),
        dict(samples=0),
        dict(start=104 * F, samples=640),
        dict(peers=["1" * 64] * 3),
        dict(clipped=1),
        dict(sha256="f" * 64),
    ],
)
def test_event_rejects_invalid_interval_or_alias_before_any_cut(data, update):
    grid, rows, _ = data
    raw = dict(rows[0]["observed"]["publications"][0], **update)
    pcm = {}
    with pytest.raises(Invalid, match="^ar226_publication$"):
        lab._event(grid["samples"][0], "clear", raw, (), (), pcm)
    assert not pcm
