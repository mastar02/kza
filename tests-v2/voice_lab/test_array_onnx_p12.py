"""Counterfactual-only P12 controls, including an incorrect desk attribution."""

import copy
import hashlib
import json
import struct
from pathlib import Path

import array_lab as lab
import array_onnx as replay
import array_onnx_p12 as probe
import experiment as exp
import pytest
import test_array_onnx as primary

directory = primary.directory
simulation = primary.simulation
number = primary.number


def digest(vad, head):
    return hashlib.sha256(
        b"".join(struct.pack("<II", v, w) for v, w in zip(vad, head, strict=True))
    ).hexdigest()


def test_counterfactual_conserves_simultaneous_local_score_and_exposes_late_interference():
    first = number(0.4)
    second = number(0.90)
    sensors = [first - 1, first, first + 1, first - 1, first - 1]
    probe_bits = [second - 1, number(1.0), second, second, second]
    vad = [number(0.70)] * 5
    key = "2" * 64
    row = dict(pcm_sha256=key, primary=sensors, probe=probe_bits, vad=vad)
    result = replay.traces([row], True)[key]["p12"]
    assert result["first_relation"] == "simultaneous"
    assert result["simultaneous_frames"] == 2
    assert result["later_probe_contributions"] == 2
    assert result["combined"]["scores_sha256"] == digest(
        vad, [*sensors[:3], second, second]
    )
    assert result["combined"]["crossings"] == 1
    assert result["combined"]["first_frame"] == 1
    with pytest.raises(exp.Invalid, match="invalid_trace"):
        replay.traces([row])
    for bad in (probe_bits[:-1], [True] * 5, [number(float("nan"))] * 5):
        with pytest.raises(exp.Invalid):
            replay.traces([row | dict(probe=bad)], True)


@pytest.mark.parametrize(
    "a,b,relation",
    [
        (None, None, "none"),
        (1, None, "primary_only"),
        (None, 0, "p12_only"),
        (0, 1, "primary_first"),
        (1, 0, "p12_first"),
        (1, 1, "simultaneous"),
    ],
)
def test_acoustic_relations_do_not_depend_on_election(a, b, relation):
    key = "1" * 64
    row = dict(
        pcm_sha256=key,
        primary=[number(float(i == a)) for i in range(2)],
        probe=[number(float(i == b)) for i in range(2)],
        vad=[0, 0],
    )
    result = replay.traces([row], True)[key]["p12"]
    assert result["first_relation"] == relation


def native(plan, with_probe):
    rows, records = primary.fixture(plan, silent=True)
    if not with_probe:
        return rows, records
    for t in records:
        t["probe"] = [number(0.9) if i == 18 else 0 for i in range(len(t["primary"]))]
    hashes = {
        t["pcm_sha256"]: (digest(t["vad"], t["primary"]), digest(t["vad"], t["probe"]))
        for t in records
    }
    for trial, row in zip(plan["trials"], rows, strict=True):
        observation = row["observed"]
        prior = observation["arms"]
        base = prior["primary"]
        all_rooms = prior["forced"]
        desk = copy.deepcopy(base)
        desk["publications"] = [
            dict(room="escritorio", ambiguous=False, solo=True, recovered=False)
        ]
        desk["counts"]["escritorio"].update(detected=1, selected=1, published=1)
        observation["arms"] = dict(primary=base, desk_p12=desk, all_p12=all_rooms)
        for name, item in observation["arms"].items():
            item["scores_sha256"] = [
                hashes[sha][
                    int(
                        name == "all_p12"
                        or (name == "desk_p12" and (trial["rotation"] + i) % 4 == 0)
                    )
                ]
                for i, sha in enumerate(observation["pcm"])
            ]
    return rows, records


@pytest.fixture
def paired(simulation, monkeypatch):
    args, _ = simulation
    before = Path(args[1])
    probe_root = before.parent / "candidate"
    probe_root.mkdir()
    files = [probe_root / name for name in ("p12.onnx", *replay.WAKE[1:])]
    for path in files:
        path.write_bytes(path.name.encode("utf8"))
    monkeypatch.setattr(replay.binder, "PROBE", list(map(exp.digest, files)))
    monkeypatch.setattr(
        exp, "source", lambda: dict(git=probe.REFERENCE, dirty=False, runners={})
    )

    def invoke(command, env):
        plan = exp.read_json(Path(env["NEXA_ARRAY_PLAN"]))
        candidate = "NEXA_ARRAY_PROBE" in env
        if candidate:
            assert env["NEXA_ARRAY_PROBE"] == str(files[0].resolve())
        rows, traces = native(plan, candidate)
        for kind, items in (("RESULTS", rows), ("TRACES", traces)):
            Path(env["NEXA_ARRAY_" + kind]).write_text(
                "".join(json.dumps(r) + "\n" for r in items)
            )
        return 0

    monkeypatch.setattr(exp, "invoke", invoke)
    assert lab.main(args) == 0
    result = before.with_name("counterfactual.json")
    args[1] = str(result)
    return [
        *args,
        "--p12",
        str(files[0]),
        "--reference",
        str(before),
        exp.digest(before),
    ]


def test_reference_bound_coverage_and_wrong_desk_are_separate(paired, capsys):
    assert lab.main(paired) == 0
    report = exp.read_json(Path(paired[1]))
    console = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert console["simulation"] == report["simulation"]
    assert (
        not console["rollout_eligible"]
        and not console["production_authorized_by_report"]
    )
    assert report["reference_sha256"] == paired[-1]
    assert report["schema"] == "nexa-synthetic-array-p12-counterfactual-v1"
    assert all(
        report[k] is False
        for k in (
            "production_authorized_by_report",
            "actions_measured",
            "service_secondary_policy",
            "asr_measured",
            "rollout_eligible",
        )
    )
    assert report["probe_min_f32"] == replay.binder.PROBE_MIN
    c = report["acoustic_coverage"]
    assert all(c[k]["primary"] == 0 and c[k]["p12_only"] == 192 for k in c)
    assert all(c[k]["all_p12"] == 192 for k in c)
    assert c["escritorio"]["desk_p12"] == 192
    assert c["escritorio"]["local_n"] == c["escritorio"]["local_desk_p12"] == 30
    assert c["escritorio"]["distant_n"] == c["escritorio"]["distant_desk_p12"] == 90
    assert c["living"]["local_desk_p12"] == c["hall"]["distant_desk_p12"] == 0
    assert c["living"]["local_all_p12"] == 30 and c["hall"]["distant_all_p12"] == 90
    assert all(c[k]["desk_p12"] == 0 for k in ("hall", "cocina", "living"))
    risk = report["overall"]["source_risk"]
    assert risk["desk_p12"]["initial_no_crossing_to"] == dict(
        correct_clear=30, wrong_clear=90
    )
    assert risk["desk_p12"]["new_single_desk_clear"] == 90
    assert risk["all_p12"]["initial_no_crossing_to"] == dict(correct_clear=120)
    assert report["counterexamples"]["desk_p12"]["quiet_publications"] == 24
    assert report["counterexamples"]["desk_p12"]["tie_without_veto"] == 24
    assert report["substitution_refuted"] == dict(desk_p12=True, all_p12=False)


@pytest.mark.parametrize(
    "change",
    [
        "pin",
        "worker",
        "head",
        "policy",
        "group",
        "base",
        "full",
        "plan",
        "trace",
        "outcome",
        "room",
    ],
)
def test_substitution_fails_with_fresh_reference_pin(paired, change):
    path = Path(paired[-2])
    report = exp.read_json(path)
    if change == "pin":
        paired[-1] = "0" * 64
    elif change == "worker":
        report["source"]["git"] = "9" * 40
    elif change == "head":
        Path(paired[paired.index("--p12") + 1]).write_bytes(b"changed")
    elif change == "policy":
        report["preregistration"] = "f" * 40
    elif change == "group":
        report["recovery"] = "experimental_group"
    elif change == "base":
        report["models"]["vad"] = "0" * 64
    elif change == "full":
        report["full"] = True
    elif change == "plan":
        report["plan"]["trials"][0]["rotation"] = 1
    elif change == "trace":
        next(iter(report["trace_summary"]["observations"].values()))[
            "scores_sha256"
        ] = "5" * 64
    elif change == "outcome":
        report["results"][0]["arms"]["primary"]["outcome"] = "lost"
    else:
        report["results"][0]["pcm_sha256"].reverse()
    if change != "pin":
        path.write_text(json.dumps(report))
        paired[-1] = exp.digest(path)
    assert lab.main(paired) == 2 and not Path(paired[1]).exists()


def test_scores_cannot_move_from_another_physical_room():
    plan = lab.make_plan(primary.marker.grid(), False)
    baseline, cache = primary.fixture(plan, silent=True)
    reference = replay.analyze(plan, baseline, replay.traces(cache))
    rows, probe_records = native(plan, True)
    row = next(
        r for t, r in zip(plan["trials"], rows, strict=True) if t["rotation"] == 1
    )
    row["observed"]["arms"]["desk_p12"]["scores_sha256"].reverse()
    with pytest.raises(exp.Invalid, match="incorrect_competition"):
        replay.analyze(plan, rows, replay.traces(probe_records, True), reference)


@pytest.mark.parametrize(
    "arg",
    [
        ["--p12", "head"],
        ["--reference", "report", "hash"],
        ["--p12", "head", "--reference", "report", "hash"],
    ],
)
def test_hypothetical_requires_explicit_onnx_probe_and_reference(arg):
    with pytest.raises(SystemExit) as exc:
        lab.main(["a", "b", *arg])
    assert exc.value.code == 2


def test_same_wrong_room_is_an_absolute_blocker_without_new_attribution():
    """A persistent clear mistake rejects replacement, even with a silent probe."""
    plan = lab.make_plan(primary.marker.grid(), False)
    baseline, records = primary.fixture(plan)
    idx = next(i for i, t in enumerate(plan["trials"]) if t["profile"] == "gain")
    observed = baseline[idx]["observed"]["arms"]["primary"]
    old = observed["publications"][0]["room"]
    other = lab.ROOMS[(lab.ROOMS.index(old) + 1) % 4]
    observed["counts"][old].update(selected=0, published=0)
    observed["counts"][other].update(selected=1, published=1)
    observed["publications"][0]["room"] = other
    cache = replay.traces(records)
    reference = replay.analyze(plan, baseline, cache)
    rows = copy.deepcopy(baseline)
    for row in rows:
        replayed = row["observed"]
        common = replayed["arms"]["primary"]
        hashes = [cache[k]["scores_sha256"] for k in replayed["pcm"]]
        replayed["arms"] = {
            arm: common | dict(scores_sha256=hashes) for arm in probe.ARMS
        }
    both = replay.traces((s | dict(probe=[0] * len(s["vad"])) for s in records), True)
    result = replay.analyze(plan, rows, both, reference)
    for name in probe.ARMS[1:]:
        assert result["overall"]["source_risk"][name]["new_wrong_clear"] == 0
        assert result["overall"]["source_risk"][name]["lost_clear"] == 0
        assert (
            result["overall"]["changes"]["primary_to_" + name]["different_publication"]
            == 0
        )
        blockers = result["counterexamples"][name]
        assert {k: v for k, v in blockers.items() if v} == dict(wrong_clear=1)
        assert result["substitution_refuted"][name]
