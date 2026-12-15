"""Synthetic markers and signed dummy models, no ORT or server dependencies."""

import copy
import hashlib
import json
import struct
from pathlib import Path

import array_lab as lab
import array_onnx as replay
import array_onnx_score as score
import experiment as exp
import pytest
import test_array_lab as marker

directory = marker.directory


def number(x):
    return struct.unpack("<I", struct.pack("<f", x))[0]


def fixture(plan, *, silent=False):
    rows = []
    traces = {}
    for trial, record in zip(plan["trials"], marker.native(plan), strict=True):
        arms = {k: copy.deepcopy(record["observed"]) for k in score.ARMS}
        primary = arms["primary"]
        quiet = trial["profile"] == "quiet" or silent
        if quiet:
            primary["publications"] = []
            primary["counts"] = {
                name: dict.fromkeys(lab.COUNTERS, 0) for name in lab.ROOMS
            }
        keys = []
        for role in range(4):
            room = lab.ROOMS[(trial["rotation"] + role) % 4]
            frames = primary["signals"][room]["frames"]
            identity = replay.identity(trial, role, frames)
            key = hashlib.sha256(repr(identity).encode()).hexdigest()
            keys.append(key)
            high = [] if quiet else [18, 19, 22]
            traces[key] = dict(
                pcm_sha256=key,
                vad=[number(0.5)] * frames,
                primary=[number(0.4 if n in high else 0.0) for n in range(frames)],
            )
        rows.append(dict(index=record["index"], observed=dict(arms=arms, pcm=keys)))
    return rows, list(traces.values())


def test_paired_full_denominator_and_acoustic_crossing_not_inference_latency():
    plan = lab.make_plan(marker.grid(), False)
    native, records = fixture(plan)
    result = replay.analyze(plan, native, replay.traces(records))
    source = result["by_kind"]["source"]["arms"]["primary"]
    assert source["selection"] == dict(n=120, hits=120, pct=100)
    assert source["crossing_ms"]["first_ms"] == dict(n=120, p50=240, p95=240, p99=240)
    assert source["outcomes"]["correct_clear"] == 120
    quiet = result["by_kind"]["quiet"]["arms"]["primary"]
    assert quiet["no_mic_crossed"] == quiet["no_mic_detected"] == 24
    assert quiet["crossing_ms"]["first_ms"]["n"] == 0
    assert result["identical_primary_pairs"] == 24
    assert result["counterexamples"]["identical_signal_mismatches"] == 0
    assert result["trace_summary"]["distinct_mixtures"] == len(records) < 3 * 8 * 4
    assert result["trace_summary"]["room_replays"] == 192 * 4 * 3
    trace = result["trace_summary"]["observations"][records[0]["pcm_sha256"]]
    assert trace["crossings"] == 2 and trace["primary_frames"] == 3
    assert trace["vad_frames"] == trace["frames"]
    assert not result["substitution_refuted"]
    native, records = fixture(plan, silent=True)
    result = replay.analyze(plan, native, replay.traces(records))
    source = result["by_kind"]["source"]["arms"]["primary"]
    assert source["selection"] == dict(n=120, hits=0, pct=0)
    assert source["outcomes"]["no_crossing"] == source["no_mic_detected"] == 120
    assert result["counterexamples"]["lost_source_vs_silero"] == 120
    assert result["substitution_refuted"]


def test_distinguishes_wrong_room_ambiguity_duplicates_yields_and_order():
    plan = lab.make_plan(marker.grid(), False)
    native, records = fixture(plan)
    for i in range(5):
        data = native[i]["observed"]["arms"]["primary"]
        origin = data["publications"][0]["room"]
        target = lab.ROOMS[(lab.ROOMS.index(origin) + 1) % 4]
        if i != 2:
            data["publications"] = []
            data["counts"][origin].update(selected=0, published=0, yielded=1)
        if i in (0, 1, 2):
            data["counts"][target].update(selected=1, published=1)
            data["publications"].append(
                dict(room=target, ambiguous=i == 1, solo=False, recovered=False)
            )
        if i == 4:
            data["counts"] = {
                name: dict.fromkeys(lab.COUNTERS, 0) for name in lab.ROOMS
            }
    result = replay.analyze(plan, native, replay.traces(records))
    primary = result["by_profile"]["clear"]["arms"]["primary"]
    assert primary["outcomes"]["wrong_clear"] == 1
    assert primary["outcomes"]["wrong_ambiguous"] == 1
    assert primary["outcomes"]["no_publication_after_detection"] == 1
    assert primary["outcomes"]["unclaimed_crossing"] == 1
    assert primary["duplicate_trials"] == 1 and primary["yielded_trials"] == 3
    assert primary["order_changed"] == 2
    assert primary["order_changed_including_flags"] == 3
    assert result["counterexamples"]["identical_signal_mismatches"] == 5


@pytest.mark.parametrize("bad", [True, -1, 2**32, number(float("nan")), number(1.01)])
def test_no_implicit_missing_or_non_probability(bad):
    with pytest.raises(exp.Invalid):
        replay.probability(bad)


@pytest.mark.parametrize(
    "change",
    [
        "missing",
        "duplicate",
        "unused",
        "different_order",
        "shorter",
        "different_role",
        "inconsistent_arm",
        "extra",
        "impossible_detection",
    ],
)
def test_reject_forged_or_incomplete_output(change):
    plan = lab.make_plan(marker.grid(), False)
    rows, records = fixture(plan)
    if change == "missing":
        records.pop()
    elif change == "duplicate":
        records.append(records[0])
    elif change == "unused":
        records.append(records[0] | dict(pcm_sha256="f" * 64))
    elif change == "different_order":
        rows.reverse()
    elif change == "shorter":
        records[0]["vad"].pop()
    elif change == "different_role":
        rows[1]["observed"]["pcm"].reverse()
    elif change == "inconsistent_arm":
        rows[0]["observed"]["arms"]["primary"]["signals"]["living"]["peak_rms_ppm"] += 1
    elif change == "extra":
        rows[0]["observed"]["arms"]["primary"]["text"] = "private"
    else:
        records[0]["primary"] = [number(0.0)] * len(records[0]["vad"])
    with pytest.raises(exp.Invalid):
        replay.analyze(plan, rows, replay.traces(records))


@pytest.fixture
def simulation(directory, monkeypatch):
    bank, out = directory
    root = out.parent
    models = root / "models"
    for rel in ("wakeword", "vad"):
        (models / rel).mkdir(parents=True)
    vad = models / replay.VAD
    ort = root / "ort.so"
    primary = [models / "wakeword" / name for name in replay.WAKE]
    for f in (vad, ort, *primary):
        f.write_bytes(f.name.encode())
    monkeypatch.setattr(replay.binder, "PRIMARY", list(map(exp.digest, primary)))
    monkeypatch.setitem(
        replay.binder.BANKS, "tune", exp.digest(bank / "manifest.jsonl")
    )
    monkeypatch.setattr(
        exp, "source", lambda: dict(git="a" * 40, runners={}, dirty=False)
    )
    args = [
        str(bank),
        str(out),
        "--onnx",
        str(models),
        str(ort),
        exp.digest(vad),
        exp.digest(ort),
    ]
    return args, primary


@pytest.mark.parametrize("group", [True, False])
def test_end_to_end_opt_in_cli_validates_pins_and_drops_temporary_traces(
    simulation, monkeypatch, group
):
    args, _ = simulation
    out = Path(args[1])
    if group:
        args.append("--group-recovery")
    monkeypatch.setenv("NEXA_PRIVATE", "should_not_reach")

    def invoke(command, env):
        assert "synthetic_array_onnx" in command
        assert command[command.index("--features") + 1] == (
            "hardware,voice-lab" if group else "hardware"
        )
        assert env["NEXA_ARRAY_RECOVERY"] == ("group" if group else "pair")
        assert env["CUDA_VISIBLE_DEVICES"] == "" and "NEXA_PRIVATE" not in env
        assert Path(env["ORT_DYLIB_PATH"]) == Path(args[4]).resolve()
        plan = exp.read_json(Path(env["NEXA_ARRAY_PLAN"]))
        rows, records = fixture(plan)
        for key, items in [("RESULTS", rows), ("TRACES", records)]:
            Path(env["NEXA_ARRAY_" + key]).write_text(
                "".join(json.dumps(r) + "\n" for r in items)
            )
        return 0

    monkeypatch.setattr(exp, "invoke", invoke)
    paths = set(out.parent.iterdir())
    assert lab.main(args) == 0
    run = exp.read_json(out)
    assert run["by_kind"]["source"]["arms"]["primary"]["selection"]["hits"] == 120
    assert run["models"]["vad"] == args[5] and run["models"]["onnxruntime"] == args[6]
    assert run["recovery"] == ("experimental_group" if group else "pair")
    assert not run["actions_measured"] and not run["production_authorized_by_report"]
    assert not run["asr_measured"] and not run["service_latency_measured"]
    assert not any(
        s in out.read_text() for s in ("Nexa,", str(out.parent), "should_not_reach")
    )
    assert set(out.parent.iterdir()) == paths | {out}
    assert out.stat().st_mode & 0o777 == 0o600
    assert lab.main(args) == 2


@pytest.mark.parametrize(
    "bad", ["bank", "ort", "vad", "head", "embedding", "mel", "changed_during_run"]
)
def test_no_unsigned_inputs(simulation, monkeypatch, bad):
    args, primary = simulation
    if bad == "bank":
        (Path(args[0]) / "manifest.jsonl").write_text("invalid")
    elif bad in ("ort", "vad"):
        args[5 if bad == "vad" else 6] = "0" * 64
    elif bad == "changed_during_run":

        def swap(*a):
            primary[0].write_bytes(b"changed")
            return {}

        monkeypatch.setattr(replay, "invoke", swap)
    else:
        primary[["head", "mel", "embedding"].index(bad)].write_bytes(b"invalid")
    monkeypatch.setattr(
        exp, "invoke", lambda *args: pytest.fail("invalid input reached Rust")
    )
    assert lab.main(args) == 2 and not Path(args[1]).exists()
