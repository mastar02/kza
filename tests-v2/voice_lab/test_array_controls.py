"""Synthetic traces, counts and test pins. No devices or model inference."""

import copy
import hashlib
import json
from collections import Counter
from pathlib import Path

import array_controls as controls
import array_controls_plan as grid
import array_controls_score as score
import array_lab as lab
import array_onnx as core
import array_onnx_p12 as probe
import corpus
import experiment as exp
import pytest
from test_array_onnx import number


def sha(*parts):
    return hashlib.sha256(repr(parts).encode()).hexdigest()


def inventory():
    cases = {}
    for split in ("tune", "guard"):
        for i, (text, label) in enumerate(corpus.phrases(split)):
            if label != "none":
                continue
            for v, (voice, _, _) in enumerate(corpus.VOICES[split]):
                for p, profile in ((0, "near"), (3, "overlap")):
                    if p and (split != "guard" or not 39 <= i <= 41):
                        continue
                    key = f"{split}-{v}-{i:03}-{p}"
                    cases[key] = dict(
                        id=key,
                        sha256=sha(key),
                        voice=voice,
                        text=text,
                        profile=profile,
                        request=False,
                        named=text.startswith("Nexa, "),
                        onset=30 * lab.FRAME + 320,
                        end=46 * lab.FRAME + 320,
                        samples=(113 + i % 5) * lab.FRAME,
                    )
    return cases


def test_preregistered_inventory_strata_identical_smoke_and_full():
    cases = inventory()
    plan, labels = grid.make(cases, True)
    quick, reduced = grid.make(dict(reversed(cases.items())), False)
    assert len(labels) == 196 and len(reduced) == 54
    assert plan["samples"] == quick["samples"]
    assert quick["scenes"] == plan["scenes"][:36] + plan["scenes"][-18:]
    assert reduced == labels[:36] + labels[-18:]
    paired = [r for r in labels if r["mix"] == "ab"]
    assert Counter(r["category"] for r in paired) == dict(
        unnamed=55, mentioned=8, addressed=26
    )
    assert Counter(r["tag"] for r in paired) == dict(
        no_call=26,
        phonetic=12,
        conversation=17,
        mention=8,
        negation=8,
        cancellation=2,
        other_directed=16,
    )
    assert sorted(Counter(r["group"] for r in paired).values()) == [4] + [5] * 17
    assert len({(s["b"], s["shift_b"]) for s in quick["scenes"][-18:]}) == 18
    for tag in grid.TAGS:
        values = [r for r in paired if r["tag"] == tag]
        assert abs(sum(1 if r["offset_samples"] > 0 else -1 for r in values)) <= 1
    for split in ("tune", "guard"):
        counts = Counter(
            cases[r["control"]]["voice"] for r in paired if r["split"] == split
        )
        assert len(counts) == 3 and max(counts.values()) - min(counts.values()) <= 1
    for s in plan["scenes"]:
        assert len(s["trials"]) == 8
        for t, u in zip(s["trials"][::2], s["trials"][1::2], strict=True):
            assert t == dict(u, order=u["order"][::-1])
        for key, shift in (("a", 8), ("b", s["shift_b"])):
            if s[key] is not None:
                assert (
                    s["frames"]
                    >= plan["samples"][s[key]]["samples"] // lab.FRAME + shift + 2
                )
        if s["a"] is not None and s["b"] is not None:
            a, b = [cases[plan["samples"][s[k]]["id"]] for k in ("a", "b")]
            assert a["text"] != b["text"]
            assert a["voice"] != b["voice"]
            assert (
                a["voice"]
                != corpus.VOICES["guard"][(int(b["id"].split("-")[1]) + 1) % 3][0]
            )


def mock_levels(s, role):
    def one(k, *identity):
        return dict(
            sha256=sha(k, role, s["seed"], *identity),
            rms_ppm=2000,
            peak_ppm=2000 if k == "noise" else 6000,
            saturated=0,
        )

    return dict(
        a=one("a", s["a"]) if s["a"] is not None else None,
        b=one("b", s["b"]) if s["b"] is not None else None,
        noise=one("noise"),
        mixed=one("mixed", s["a"], s["b"]),
        preclip_peak_ppm=6000,
    )


def observation(t, pcm, cache):
    arms = {}
    for name in probe.ARMS:
        counts = {room: dict.fromkeys(lab.COUNTERS, 0) for room in lab.ROOMS}
        publications = []
        digests = []
        for role, k in enumerate(pcm):
            room = lab.ROOMS[(t["rotation"] + role) % 4]
            timing = (
                cache[k]["p12"]["combined"] if probe.enabled(room, name) else cache[k]
            )
            digests.append(timing["scores_sha256"])
            if timing["primary_frames"]:
                counts[room].update(detected=1, selected=1, published=1)
                publications.append(
                    dict(room=room, ambiguous=False, solo=True, recovered=False)
                )
        arms[name] = dict(
            counts=counts, publications=publications, scores_sha256=digests
        )
    return dict(rotation=t["rotation"], order=t["order"], pcm=pcm, arms=arms)


def native(plan):
    rows = []
    records = []
    for i, s in enumerate(plan["scenes"]):
        levels = [mock_levels(s, r) for r in range(4)]
        pcm = [r["mixed"]["sha256"] for r in levels]
        signals = []
        for role, key in enumerate(pcm):
            high = role == 0 and s["a"] is not None and s["b"] is not None
            values = [number(0)] * s["frames"]
            if high:
                values[40] = number(0.90)
            signals.append(
                dict(
                    pcm_sha256=key,
                    primary=[0] * s["frames"],
                    probe=values,
                    vad=[number(0.80)] * s["frames"],
                )
            )
        records.extend(signals)
        cache = core.traces(signals, True)
        trials = [observation(t, pcm, cache) for t in s["trials"]]
        rows.append(dict(scene=i, levels=levels, trials=trials))
    return rows, records


@pytest.fixture(scope="module")
def bench():
    plan, labels = grid.make(inventory(), False)
    rows, records = native(plan)
    return plan, labels, rows, core.traces(records, True)


def test_scenes_not_rotations_and_paired_neither(bench):
    plan, labels, rows, cache = bench
    result = controls.analyze(plan, labels, rows, cache)
    summary = result["summary"]
    assert summary["scenes"] == 54 and summary["four_room_replays"] == 1296
    assert result["trace_summary"]["distinct_mixtures"] == 216
    assert sum(s["scenes"] for s in summary["strata"] if s["mix"] == "b") == 18
    assert (
        sum(
            s["arms"]["all_p12"]["published"]["neither_alone"]
            for s in summary["paired"]
        )
        == 18 * 8
    )
    assert all(s["arms"]["primary"]["published"] == 0 for s in summary["strata"])
    for s in summary["strata"]:
        if s["mix"] == "ab":
            assert (
                s["arms"]["all_p12"]["published"] == s["trials"] == s["raw_p12_trials"]
            )
            assert s["arms"]["desk_p12"]["published"] == 2 * s["scenes"]
            assert s["versus_primary"]["all_p12"]["crossed"]["new"] == s["trials"]
            assert (
                s["by_origin"]["escritorio"]["arms"]["desk_p12"]["published"]
                == 2 * s["scenes"]
            )
            assert s["by_origin"]["living"]["arms"]["desk_p12"]["published"] == 0
            assert s["arms"]["all_p12"]["published_at"]["a"] == s["trials"]
    row = copy.deepcopy(result["results"][1])
    row["label"]["frames"] = 100
    row["label"]["longest_input_frames"] = 90
    for trial in row["trials"][1::2]:
        trial["arms"]["all_p12"] = trial["arms"]["primary"]
    sample = score.exposure([row])
    assert sample["hours"] == 8 / 3600 and sample["extra_frames"] == 10
    assert sample["arms"]["all_p12"]["per_scene_hour"]["any_publication"] == 225
    assert sample["arms"]["all_p12"]["order_changed"] == 4
    assert sample["arms"]["all_p12"]["order_detection_changed"] == 4


def test_signed_scene_timing_and_half_open_boundaries(bench):
    plan, _, _, _ = bench
    samples = copy.deepcopy(plan["samples"])
    scene = plan["scenes"][1] | {"shift_b": 0}
    for key in ("a", "b"):
        samples[scene[key]].update(onset=30 * lab.FRAME, end=46 * lab.FRAME)
    assert score.window(scene, samples, 0, "b") == (32 * lab.FRAME, 48 * lab.FRAME)
    assert score.window(scene, samples, 2, "a") == (40 * lab.FRAME, 56 * lab.FRAME)
    assert score.timing(scene, samples, 0, None)["phase"] == "none"
    assert score.timing(scene, samples, 0, 31)["phase"] == "outside"
    assert score.timing(scene, samples, 0, 32) == dict(
        frame=32, phase="b", a_ms=-400, b_ms=80
    )
    assert score.timing(scene, samples, 0, 38)["phase"] == "both"
    assert score.timing(scene, samples, 0, 48)["phase"] == "a"
    assert score.timing(scene, samples, 0, 54)["phase"] == "outside"


@pytest.mark.parametrize(
    "change",
    [
        "order",
        "rotation",
        "trial",
        "pcm",
        "origin",
        "noise",
        "extra",
        "pin",
        "counter",
        "saturation",
        "length",
        "trace",
        "unused",
        "unknown",
    ],
)
def test_no_substitution_or_ambiguous_native_output(bench, change):
    plan, labels, rows, cache = bench
    rows = copy.deepcopy(rows[:2]) + rows[2:]
    cache = copy.deepcopy(cache)
    t = rows[1]["trials"][0]
    signal = rows[1]["levels"][0]
    arm = t["arms"]["all_p12"]
    if change == "order":
        t["order"] = t["order"][::-1]
    elif change == "rotation":
        t["rotation"] = True
    elif change == "trial":
        rows[1]["trials"].pop()
    elif change == "pcm":
        t["pcm"] = t["pcm"][::-1]
    elif change == "origin":
        signal["a"]["sha256"] = sha("swap")
    elif change == "noise":
        signal["noise"]["sha256"] = sha("swap")
    elif change == "extra":
        signal["mixed"]["text"] = "not a valid output"
    elif change == "pin":
        arm["scores_sha256"][0] = sha("swapped")
    elif change == "counter":
        arm["counts"]["escritorio"]["detected"] = 2
    elif change == "saturation":
        signal["preclip_peak_ppm"] = 1_000_001
    elif change == "length":
        cache[t["pcm"][0]]["frames"] -= 1
    elif change == "trace":
        cache.pop(t["pcm"][0])
    elif change == "unused":
        cache[sha("unused")] = cache[t["pcm"][0]]
    else:
        arm["text"] = "invalid"
    with pytest.raises(exp.Invalid):
        controls.analyze(plan, labels, rows, cache)


@pytest.fixture
def simulation(tmp_path, monkeypatch):
    bank = tmp_path / "tune"
    guard = tmp_path / "guard"
    models = tmp_path / "models"
    result = tmp_path / "result.json"
    for folder in (bank, guard, models / "wakeword", models / "vad"):
        folder.mkdir(parents=True)
    for folder in (bank, guard):
        manifest = folder / "manifest.jsonl"
        manifest.write_text(folder.name)
        monkeypatch.setitem(core.binder.BANKS, folder.name, exp.digest(manifest))
    vad = models / core.VAD
    ort = tmp_path / "ort.so"
    head = models / "wakeword" / "probe.onnx"
    wake = [models / "wakeword" / p for p in core.WAKE]
    for f in (vad, ort, head, *wake):
        f.write_bytes(f.name.encode())
    monkeypatch.setattr(core.binder, "PRIMARY", list(map(exp.digest, wake)))
    monkeypatch.setattr(core.binder, "PROBE", probe.pins(head))
    monkeypatch.setattr(
        exp, "source", lambda: dict(git="b" * 40, runners={}, dirty=False)
    )

    def validate(path):
        cases = {k: v for k, v in inventory().items() if k.startswith(path.name)}
        return cases, dict(
            split=path.name, manifest_sha256=exp.digest(path / "manifest.jsonl")
        )

    monkeypatch.setattr(exp, "validate_bank", validate)
    return [
        str(bank),
        str(guard),
        str(result),
        "--onnx",
        str(models),
        str(ort),
        exp.digest(vad),
        exp.digest(ort),
        "--p12",
        str(head),
    ]


@pytest.mark.parametrize("group", [False, True])
def test_cli_exclusive_frozen_private_and_ephemeral(simulation, monkeypatch, group):
    args = simulation
    path = Path(args[2])
    monkeypatch.setenv("NEXA_SECRET", "never pass")

    def invoke(cmd, env):
        assert "synthetic_array_controls" in cmd and "--offline" in cmd
        assert cmd[cmd.index("--features") + 1] == (
            "hardware,voice-lab" if group else "hardware"
        )
        assert env["NEXA_ARRAY_RECOVERY"] == ("group" if group else "pair")
        assert "NEXA_SECRET" not in env and env["CUDA_VISIBLE_DEVICES"] == ""
        assert Path(env["NEXA_ARRAY_GUARD"]) == Path(args[1]).resolve()
        assert Path(env["NEXA_ARRAY_PROBE"]) == Path(args[9]).resolve()
        plan = exp.read_json(Path(env["NEXA_ARRAY_PLAN"]))
        assert all(
            set(r) == {"id", "sha256", "samples", "onset", "end"}
            for r in plan["samples"]
        )
        rows, signals = native(plan)
        for k, items in (("RESULTS", rows), ("TRACES", signals)):
            Path(env["NEXA_ARRAY_" + k]).write_text(
                "".join(json.dumps(r) + "\n" for r in items)
            )
        return 0

    monkeypatch.setattr(exp, "invoke", invoke)
    before = set(path.parent.iterdir())
    if group:
        args.extend(["--group-recovery", "--full"])
    assert controls.main(args) == 0
    report = exp.read_json(path)
    assert report["preregistration"] == controls.PROTOCOL
    assert report["summary"]["four_room_replays"] == (4704 if group else 1296)
    assert not any(
        report[k]
        for k in [
            "actions_measured",
            "rollout_eligible",
            "asr_measured",
            "domestic_rate",
            "production_authorized_by_report",
            "service_secondary_policy",
        ]
    )
    assert set(path.parent.iterdir()) == before | {path}
    assert path.stat().st_mode & 0o777 == 0o600
    assert not any(
        x in path.read_text() for x in ["never pass", "Nexa,", str(path.parent)]
    )
    assert controls.main(args) == 2


@pytest.mark.parametrize("bad", ["tune", "guard", "head", "vad", "ort", "swap_after"])
def test_unsigned_inputs_cannot_write_report(simulation, monkeypatch, bad):
    args = simulation
    if bad in ("tune", "guard"):
        (Path(args[int(bad == "guard")]) / "manifest.jsonl").write_text("other")
    elif bad == "head":
        Path(args[9]).write_bytes(b"other")
    elif bad in ("vad", "ort"):
        args[6 if bad == "vad" else 7] = "0" * 64
    else:

        def swap(*_):
            Path(args[9]).write_bytes(b"changed")
            return {}

        monkeypatch.setattr(controls, "invoke", swap)
    monkeypatch.setattr(
        exp, "invoke", lambda *a: pytest.fail("unsigned input reached native runner")
    )
    assert controls.main(args) == 2 and not Path(args[2]).exists()
