"""PJ87-C. Synthetic BA1 ramps, pinned ledgers and the real FJ2 scorers."""

from copy import deepcopy
import json

import numpy as np
import pytest

from experiment import Invalid
from fresh_bank import to_wave
import function_journey as fj
from hybrid_run import encode, sha
import prompt_pair as p
from test_boundary_trace import _manifest
from test_journey_join import server
from test_journey_onset import _batch
from test_journey_run import registry, source
from test_prompt_reference import NEW
import test_prompt_reference as reference

OLD = "d32e6ea456f6402a0a3a295907f4c492d6e8b526"
NEW_GIT = "96b0f0c69990ec072072ddc8bed7b7758a06dc02"
NEW_PIN = "b3a81ae61537f0e5ba9a066c6505c0e88bf275177e554e86c6fe6a1a8c684aa7"
QUIET_GIT = "609683445f465518d669a9d0d10b3ac6b3207590"
QUIET_PIN = "b276eaa4f207612f559ac4d62bebb73fc42f96082f9be05ff5cc07b5519cc6bd"


def test_only_the_exact_native_pair_can_select_the_new_guides():
    assert p._registry() == {NEW_GIT: NEW_PIN, QUIET_GIT: QUIET_PIN}
    assert not p._registry().keys() & p.pair.NATIVES.keys()


def test_an_observed_scene_guide_cannot_give_a_control_reply_credit():
    phrase = NEW["ask_scene"]
    guides = {phrase: "scene"}
    row = {"speech": [phrase]}
    w = dict(
        eligible_reply=True,
        reply_ok=False,
        model=False,
        attempted=False,
        transition=False,
        false_confirmation=False,
        reasons=["control_playback"],
    )
    turn = [dict(admitted=True, path="PATH_TYPE_FAST_DOMOTICS", reason="other")]
    for kind in ("control", "transition", "clarification"):
        assert p._response(row, w, dict(session_ok=True), turn, kind, guides) == (
            "complete",
            "clarification",
            "scene",
        )
        for change in (
            dict(attempted=True),
            dict(transition=True),
            dict(false_confirmation=True),
        ):
            assert p._response(
                row, {**w, **change}, dict(session_ok=True), turn, kind, guides
            ) == ("complete", "other", "none")


guidance_bank = reference.bank


def test_control_with_guidance_keeps_exposure_through_route_classification(
    guidance_bank,
):
    data = guidance_bank
    text = NEW["ask_scene"]
    row, asr = reference._row(data, reference.CONTROL, hyp=text)
    template, _ = reference._row(data, reference.SCENE, text)
    row["events"].extend(template["events"][-4:])
    row["speech"], row["chunks"] = template["speech"], template["chunks"]
    out = reference._item(data, row, asr)
    result = p._reading(data[1][reference.CONTROL], row, out, {text: "scene"})
    assert result["bits"]["exposure"]
    assert not any(result["bits"][k] for k in ("reply", "success", "effect"))


def _acquire(root, cases, signals, name, git, guides, order):
    target = dict(
        git=git,
        sha256=(p.pair.NATIVES | p._registry())[git],
        test=p.inputs.TEST,
        path="target/release/deps/voice_lab-" + "0" * 16,
    )
    opts = dict(p.inputs.DEFAULTS, order=order)
    schedule = p.inputs.schedule(cases, opts)
    rows, calls = [], []
    for case in schedule:
        k = case["id"]
        c = cases[k]
        [row], asr = _batch((cases, signals), k, hi=c["end"] // 1280)
        if c["expected"] == "ask_climate":
            for snapshot in row["catalog"].values():
                snapshot["entities"].append(
                    dict(
                        id="climate.aire_escritorio",
                        state="off",
                        available=True,
                        brightness_pct=None,
                        at=10,
                    )
                )
        if c["expected"] in NEW:
            phrase = guides[c["expected"]]
            row["speech"] = [phrase]
            if c["expected"] == "ask_scene":
                for event in row["events"]:
                    if event["event"] == "tts":
                        event["body"]["value"]["text"] = phrase
        rows.append(row)
        calls.extend(asr["calls"])
    native = dict(
        wall_ns=10,
        clock="monotonic",
        cpu_user_s=0.5,
        cpu_sys_s=0.2,
        child_peak_rss_kib=1000,
        stdout_sha256=sha(encode(name)),
    )
    index = p.inputs.identity(source(p.identity.PRODUCER), target, opts, schedule)
    return _seal(
        root,
        name,
        rows,
        dict(server(*calls), identity=registry()["identity"]),
        dict(index, native=native),
    )


def _seal(root, label, rows, asr, index):
    data, reads = b"".join(map(encode, rows)), encode(asr)
    index = encode(
        dict(index, files={"receipts.jsonl": sha(data), "asr.json": sha(reads)})
    )
    out = root / ("fj1-" + label)
    out.mkdir(mode=0o700)
    for key, body in zip(p.run.OUTPUTS, (data, reads, index), strict=True):
        (out / key).write_bytes(body)
        (out / key).chmod(0o600)
    return [label + "=" + sha(index)]


@pytest.fixture(scope="module")
def series(tmp_path_factory):
    root = tmp_path_factory.mktemp("pj87").resolve()
    root.chmod(0o700)
    rows = [r for split in fj.SPLITS for r in _manifest(split)]
    signals = {}
    for c in rows:
        if fj._annotation(c)["cohort"] != "reference":
            continue
        ramp = np.arange(c["samples"], dtype="<i2") + np.int16(c["seed"] % 32768)
        signals[c["id"]] = ramp.astype("<f4") / 32768
        raw = to_wave(ramp.tobytes())
        c["sha256"] = sha(raw)
        folder = root / c["split"]
        folder.mkdir(mode=0o700, exist_ok=True)
        (folder / (c["id"] + ".wav")).write_bytes(raw)
    assert len(signals) == 80
    cases, info = fj._matrix(rows)
    reader = registry()["identity"]
    with pytest.MonkeyPatch.context() as patch:
        # Only replace external anchors for the synthetic test repository.
        patch.setattr(p.identity, "SOURCE", sha(encode(source(p.identity.PRODUCER))))
        patch.setattr(p.identity, "WORKER", sha(encode(reader["sources"])))
        patch.setattr(p.pair, "READS", sha(encode(reader)))
        patch.setattr(p.inputs, "MATRIX", info["matrix_sha256"])
        patch.setattr(p.inputs, "bank", lambda _: cases)
        patch.setattr(p.run, "source", source)
        specs = {
            name: _acquire(root, cases, signals, name, git, guides, order)
            for name, git, guides, order in (
                ("old", OLD, fj._REPLIES, "forward"),
                ("candidate", NEW_GIT, NEW, "forward"),
                ("reverse", NEW_GIT, NEW, "reverse"),
                ("lp134", QUIET_GIT, NEW, "forward"),
                ("lp134-reverse", QUIET_GIT, NEW, "reverse"),
                ("stale", NEW_GIT, fj._REPLIES, "forward"),
                ("future", OLD, NEW, "forward"),
            )
        }
        yield root, cases, specs


@pytest.mark.parametrize(
    ("a", "b"),
    [
        ("old", "candidate"),
        ("candidate", "reverse"),
        ("old", "lp134"),
        ("candidate", "lp134"),
        ("lp134", "lp134-reverse"),
    ],
)
def test_cli_replay_full_arms_and_provenance(series, a, b, capsys):
    root, cases, specs = series
    registry_before = deepcopy((p.pair.NATIVES, p.CANDIDATES))
    label = f"{a}-{b}"
    args = [str(root), label, "--before", *specs[a], "--after", *specs[b]]
    assert p.main(args) == 0
    out, err = capsys.readouterr()
    pin = out.strip()
    assert not err and p.identity.digest(pin)
    assert p.main([*args, "--verify", pin]) == 0
    assert capsys.readouterr() == (out, err)
    path = root / ("fj1-score-" + label) / p.pair.REPORT
    raw = p.storage.locked(path, pin)
    result = json.loads(raw)
    assert encode(result) == raw
    assert result["schema"] == "nexa-synthetic-fj2-prompt-pair-v1"
    for filename in ("prompt_reference", "prompt_pair"):
        assert result[filename + "_sha256"] == sha(
            (p.run.ROOT / (filename + ".py")).read_bytes()
        )
    assert result["driver_sha256"] == p.identity.SOURCE
    assert result["asr_sha256"] == p.pair.READS
    repeat = b in ("reverse", "lp134-reverse")
    assert result["repetition"] is result["order_changed"] is repeat
    if b.startswith("lp134"):
        assert (result["after"]["binary"], result["after"]["sha256"]) == (
            QUIET_GIT,
            QUIET_PIN,
        )
    assert result["synthetic_only"] and not result["production_authorized_by_report"]
    assert result["delta"]["n"] == 80
    assert result["delta"]["changed"] == result["routes"]["changed"] == 0
    assert result["before"]["counts"] == result["after"]["counts"]
    for side in ("before", "after"):
        assert result["routes"]["total"][side]["prompt"]["climate"] == 8
        assert result["routes"]["total"][side]["prompt"]["scene"] == 8
        assert (
            result[side]["counts"]["by_kind"]["clarification"]["bits"]["success"] == 16
        )
    assert registry_before == (p.pair.NATIVES, p.CANDIDATES)
    assert [r["id"] for r in result["routes"]["waves"]] == [
        k for k, c in cases.items() if c["cohort"] == "reference"
    ]
    assert ("incomplete_light_correction" in result["before"]) is (a != "old")
    assert result["after"]["incomplete_light_correction"] == dict(
        turns=0, positions=[], digest=sha(encode([]))
    )
    assert all(encode(text).strip() not in raw for text in NEW.values())
    with pytest.raises(Invalid):
        p.publish(root, label, specs[a], specs[b])
    assert path.read_bytes() == raw
    if a == "old":
        edited = encode(dict(result, prompt_reference_sha256="0" * 64))
        path.write_bytes(edited)
        with pytest.raises(Invalid, match="pj_result"):
            p.publish(root, label, specs[a], specs[b], verify=sha(edited))
        assert path.read_bytes() == edited


def _loaded(series, side="candidate"):
    root, cases, specs = series
    label, pin = specs[side][0].split("=")
    return p.run.verified(root, root / ("fj1-" + label), pin, cases)[1:]


@pytest.mark.parametrize(
    ("left", "right", "stale"),
    [
        ("old", "stale", "after"),
        ("future", "candidate", "before"),
    ],
)
def test_crossed_guide_is_neither_credit_nor_an_observed_clarification(
    series, left, right, stale
):
    root, _, specs = series
    result = json.loads(p.build(root, specs[left], specs[right]))
    assert result[stale]["counts"]["by_kind"]["clarification"]["bits"]["reply"] == 0
    assert result["routes"]["total"][stale]["response"]["other"] == 16
    direction = "lost" if stale == "after" else "gained"
    for bit in ("success", "reply"):
        assert result["delta"]["bits"][bit][direction] == 16
    if stale == "after":
        assert result["discard"] and "lost_success" in result["blockers"]


def test_lp134_cannot_mix_revision_and_binary_with_prior_builds(series):
    root, cases, _ = series
    rows, asr, index = _loaded(series, "lp134")
    with pytest.raises(Invalid, match="fj_pair_source"):
        p.pair._origin(index, asr)
    for name, git, pin in (
        ("pj87", NEW_GIT, NEW_PIN),
        ("legacy", OLD, p.pair.NATIVES[OLD]),
    ):
        for field, value in (("git", git), ("sha256", pin)):
            altered = deepcopy(index)
            altered["binary"][field] = value
            spec = _seal(root, f"mixed-{name}-{field}", rows, asr, altered)
            paths = p._inputs(root, spec)
            p.run.verified(root, *paths[0], cases)
            with pytest.raises(Invalid, match="pj_origin"):
                p._candidate(root, cases, paths)


def test_exclusive_registries_and_authenticators(series, monkeypatch):
    root, cases, specs = series
    _, asr, index = _loaded(series)
    with pytest.raises(Invalid, match="fj_pair_source"):
        p.pair._origin(index, asr)
    for bad in (
        {OLD: NEW_PIN},
        {NEW_GIT: p.pair.NATIVES[OLD]},
        {NEW_GIT: NEW_PIN, "a" * 40: NEW_PIN},
        {"x": NEW_PIN},
        {NEW_GIT: "0" * 63},
    ):
        monkeypatch.setattr(p, "CANDIDATES", bad)
        with pytest.raises(Invalid, match="pj_registry"):
            p._registry()
    monkeypatch.setattr(p, "CANDIDATES", {})
    with pytest.raises(Invalid, match="pj_origin"):
        p._candidate(root, cases, p._inputs(root, specs["candidate"]))


@pytest.mark.parametrize(
    "damage",
    [
        "historical",
        "bin",
        "git",
        "source",
        "asr",
        "schedule",
        "order",
        "missing",
        "clock",
        "calls",
    ],
)
def test_resealing_does_not_repair_a_mismatch(series, damage):
    root, cases, _ = series
    rows, asr, index = _loaded(series)
    if damage == "historical":
        index["binary"].update(git=OLD, sha256=p.pair.NATIVES[OLD])
    elif damage == "bin":
        index["binary"]["sha256"] = p.pair.NATIVES[OLD]
    elif damage == "git":
        index["binary"]["git"] = "1" * 40
    elif damage == "source":
        index["source"]["git"] = "b" * 40
    elif damage == "asr":
        asr["identity"]["packages"]["numpy"] = "2.0.0"
    elif damage == "schedule":
        index["schedule"] = "0" * 64
    elif damage == "order":
        rows.reverse()
    elif damage == "missing":
        rows.pop()
    elif damage == "clock":
        rows[0]["events"][1]["body"]["test_captured_ms"] += 1
    else:
        asr["calls"][0]["text_sha256"] = "0" * 64
    spec = _seal(root, "bad-" + damage, rows, asr, index)
    with pytest.raises(Invalid):
        p._candidate(root, cases, p._inputs(root, spec))


def test_sealed_repeat_observes_expiry_and_unknown_reason_transitions(series):
    root, cases, specs = series
    rows, asr, index = _loaded(series)
    scenes = [r for r in rows if r["speech"] == [NEW["ask_scene"]]]
    row = scenes[0]
    row["end_ms"] = 11000
    for e in row["events"]:
        if e["event"] == "turn":
            e["body"]["emitted_ms"] = 10011
        if e["event"] == "tts":
            e["body"]["emitted_ms"] += 10000
    expired = _seal(root, "expired", rows, asr, index)
    data = json.loads(p.build(root, specs["candidate"], expired))
    assert data["after"]["counts"]["total"]["flags"]["turn_expired"] == 1
    assert data["delta"]["bits"]["success"]["lost"] == 1
    assert "repeat_divergence" in data["blockers"]

    def tagged(which):
        for i, r in enumerate(scenes[1:3]):
            r["speech"] = []
            r["chunks"] = []
            r["events"] = [
                e for e in r["events"] if e["event"] not in ("tts", "play_end")
            ]
            turn = p._turns(r)[0]
            turn.update(
                admitted=False,
                reason="incomplete_light_correction" if i == which else "unseen",
            )
        return _seal(root, "tag-" + str(which), rows, asr, index)

    data = json.loads(p.build(root, tagged(0), tagged(1)))
    assert data["delta"]["changed"] == data["routes"]["changed"] == 0
    assert data["repeat_correction_divergence"]
    assert data["discard"] and "repeat_divergence" in data["blockers"]
    for pos, side in enumerate(("before", "after")):
        i = list(cases).index(scenes[pos + 1]["case"]["id"])
        assert data[side]["incomplete_light_correction"] == dict(
            turns=1, positions=[i], digest=sha(encode([[i, 0]]))
        )
        assert data["routes"]["total"][side]["denial"]["other"] == 2
    assert "unseen" not in json.dumps(data)
    p._turns(scenes[2])[0]["admitted"] = True
    with pytest.raises(Invalid, match="pj_correction"):
        p._corrections(cases, rows)


def test_reject_duplicate_series_cross_order_and_extra_cli_switches(series, capsys):
    root, _, specs = series
    for a, b, code in (
        ("old", "old", "pj_unique"),
        ("old", "reverse", "fj_pair_confound"),
        ("candidate", "lp134-reverse", "fj_pair_confound"),
        ("candidate", "old", "pj_origin"),
    ):
        with pytest.raises(Invalid, match=code):
            p.build(root, specs[a], specs[b])
    for malformed in ([], ["../bad=" + "0" * 64], specs["candidate"] * 14):
        with pytest.raises(Invalid):
            p.build(root, specs["old"], malformed)
    args = [
        str(root),
        "invalid",
        "--before",
        *specs["old"],
        "--after",
        *specs["candidate"],
    ]
    for extra in (
        ["--revision", NEW_GIT],
        ["--after", *specs["candidate"]],
        ["--verify", "a" * 64, "--verify", "b" * 64],
    ):
        assert p.main([*args, *extra]) == 2
        stdout, stderr = capsys.readouterr()
        assert not stdout and stderr.endswith("pj_pair_failure\n")
        assert NEW_GIT not in stderr and str(root) not in stderr
    assert not (root / "fj1-score-invalid").exists()


def test_mutation_during_comparison_invalidates_both_sides(series, monkeypatch):
    root, _, specs = series
    original = p.pair._routes
    folder = root / "fj1-candidate"

    def mutate(*args):
        result = original(*args)
        touch = folder / "unrelated"
        touch.touch()
        touch.unlink()
        return result

    monkeypatch.setattr(p.pair, "_routes", mutate)
    with pytest.raises(Invalid, match="pj_changed"):
        p.build(root, specs["old"], specs["candidate"])


def test_pins_and_all_batches_are_required(series):
    root, cases, specs = series
    paths = p._inputs(root, specs["candidate"])
    with pytest.raises(Invalid, match="ac7_seal"):
        p._candidate(root, cases, [(paths[0][0], "0" * 64)])
    with pytest.raises(Invalid, match="pj_batches"):
        p._candidate(root, cases, paths + paths)


def test_the_correction_marker_is_event_only_and_bound_to_each_decision(series):
    _, cases, _ = series
    rows, _, _ = _loaded(series)
    a, b = rows[:2]
    turn = next(e for e in a["events"] if e["event"] == "turn")
    denied = deepcopy(turn)
    denied["body"]["value"].update(admitted=False, reason="incomplete_light_correction")
    a["speech"] = ["incomplete_light_correction"]
    assert p._corrections(cases, [a, b])["turns"] == 0
    a["events"].append(denied)
    expected = p._corrections(cases, [a, b])
    assert expected["turns"] == 1 and p._corrections(cases, [b, a]) == expected
    a["events"].insert(0, a["events"].pop())
    changed = p._corrections(cases, [a, b])
    assert (
        changed["positions"] == expected["positions"]
        and changed["digest"] != expected["digest"]
    )
