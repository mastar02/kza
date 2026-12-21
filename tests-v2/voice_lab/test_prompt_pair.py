"""PJ87-C. Synthetic BA1 ramps, pinned ledgers and the real FJ2 scorers."""

from copy import deepcopy
from itertools import permutations
import json

import numpy as np
import pytest

import design_release as design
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
RISE_GIT = "5a6aee49158b896b54dac5cdc4af841f3e0e1c26"
RISE_PIN = "d44320dd0fb886aa513df37f720bb5f74e1502959d847bd8a4a5380810dc1687"
PJ65_GIT = "553d6dc3a9717a5e1351289b455dae7f23b57b74"
PJ65_PIN = "642f8c13760533da406254d088746ed0e9e47f43b55e9896fcde7265d7837226"
PJ66_GIT = "f0163b1617379464cccf6c6c9e673d3cba31d431"
PJ66_PIN = "7442d1ea58f8d0f0214d3fa849f6e75c474424524e73da472280193558b4b26b"
PJ67_GIT = "e621f686a1ba7efd2f876273fa87f845d45a4835"
PJ67_PIN = "95f11c5a5231aa78f5003fe350aa2be4b48df0c93e91ad87e3e9c35122086a6c"
PJ68_GIT = "8733d94b10ed843a4ac43f19be375b5f7f79bd44"
PJ68_PIN = "afe6b9f2a79340251f8d2da9dbdeb855d4c2c825630d6aa4479c844218ba526d"


def _recent_pairs(prefix):
    # Compare different binaries only in like order. Swap the order only
    # when repeating the same binary, with either acquisition on the left.
    names = [prefix + version for version in ("66", "67", "68")]
    for suffix in ("", "-reverse"):
        yield from permutations((name + suffix for name in names), 2)
    for name in names:
        yield name, name + "-reverse"
        yield name + "-reverse", name


def test_journey_and_design_select_the_same_pinned_reply_policies():
    # Cross-check the two independent readers. The artifacts themselves
    # are verified on the native host, never by a simulated receipt.
    assert design.TARGETS["60"] == dict(git=OLD, sha256=p.pair.NATIVES[OLD])
    assert design._ORACLES == {
        "60": "FJ1",
        "61": "PJ87",
        "134": "PJ87",
        "138": "PJ87",
        "65": "PJ87",
        "66": "PJ87",
        "67": "PJ87",
        "68": "PJ87",
    }
    assert design.TARGETS["61"] == dict(git=NEW_GIT, sha256=NEW_PIN)
    assert design.TARGETS["134"] == dict(git=QUIET_GIT, sha256=QUIET_PIN)
    assert design.TARGETS["138"] == dict(git=RISE_GIT, sha256=RISE_PIN)
    assert design.TARGETS["65"] == dict(git=PJ65_GIT, sha256=PJ65_PIN)
    assert design.TARGETS["66"] == dict(git=PJ66_GIT, sha256=PJ66_PIN)
    assert design.TARGETS["67"] == dict(git=PJ67_GIT, sha256=PJ67_PIN)
    assert design.TARGETS["68"] == dict(git=PJ68_GIT, sha256=PJ68_PIN)
    assert p._registry() == {
        target["git"]: target["sha256"]
        for version, target in design.TARGETS.items()
        if design._ORACLES[version] == "PJ87"
    }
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


def _acquire(
    root,
    cases,
    signals,
    name,
    git,
    guides,
    order,
    *,
    arm="reference",
    batch=0,
    model="silent",
):
    # Freeze the simulated producer independently of the registry under test.
    builds = {
        NEW_GIT: NEW_PIN,
        QUIET_GIT: QUIET_PIN,
        RISE_GIT: RISE_PIN,
        PJ65_GIT: PJ65_PIN,
        PJ66_GIT: PJ66_PIN,
        PJ67_GIT: PJ67_PIN,
        PJ68_GIT: PJ68_PIN,
    }
    target = dict(
        git=git,
        sha256=(p.pair.NATIVES | builds)[git],
        test=p.inputs.TEST,
        path="target/release/deps/voice_lab-" + "0" * 16,
    )
    opts = dict(p.inputs.DEFAULTS, order=order, arm=arm, batch=batch, model=model)
    schedule = p.inputs.schedule(cases, opts)
    rows, calls = [], []
    for case in schedule:
        k = case["id"]
        c = cases[k]
        [row], asr = _batch((cases, signals), k, hi=c["end"] // 1280)
        if model != "silent":
            row["case"]["model"] = row["house"]["suggestion"] = model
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
        if fj._annotation(c)["cohort"] not in ("reference", "variant"):
            continue
        ramp = np.arange(c["samples"], dtype="<i2") + np.int16(c["seed"] % 32768)
        signals[c["id"]] = ramp.astype("<f4") / 32768
        raw = to_wave(ramp.tobytes())
        c["sha256"] = sha(raw)
        folder = root / c["split"]
        folder.mkdir(mode=0o700, exist_ok=True)
        (folder / (c["id"] + ".wav")).write_bytes(raw)
    assert len(signals) == 80 + 142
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
                ("lp138", RISE_GIT, NEW, "forward"),
                ("lp138-reverse", RISE_GIT, NEW, "reverse"),
                ("lp138-stale", RISE_GIT, fj._REPLIES, "forward"),
                ("pj65", PJ65_GIT, NEW, "forward"),
                ("pj65-reverse", PJ65_GIT, NEW, "reverse"),
                ("pj65-stale", PJ65_GIT, fj._REPLIES, "forward"),
                ("pj66", PJ66_GIT, NEW, "forward"),
                ("pj66-reverse", PJ66_GIT, NEW, "reverse"),
                ("pj66-stale", PJ66_GIT, fj._REPLIES, "forward"),
                ("pj67", PJ67_GIT, NEW, "forward"),
                ("pj67-reverse", PJ67_GIT, NEW, "reverse"),
                ("pj67-stale", PJ67_GIT, fj._REPLIES, "forward"),
                ("pj68", PJ68_GIT, NEW, "forward"),
                ("pj68-reverse", PJ68_GIT, NEW, "reverse"),
                ("pj68-stale", PJ68_GIT, fj._REPLIES, "forward"),
                ("stale", NEW_GIT, fj._REPLIES, "forward"),
                ("lp134-stale", QUIET_GIT, fj._REPLIES, "forward"),
                ("future", OLD, NEW, "forward"),
            )
        }
        for name, git, order, model in (
            ("variant61", NEW_GIT, "forward", "silent"),
            ("variant61-reverse", NEW_GIT, "reverse", "silent"),
            ("variant134", QUIET_GIT, "forward", "silent"),
            ("variant134-reverse", QUIET_GIT, "reverse", "silent"),
            ("variant134-repeat", QUIET_GIT, "reverse", "silent"),
            ("variant134-other", QUIET_GIT, "forward", "turn_off"),
            ("variant138", RISE_GIT, "forward", "silent"),
            ("variant138-reverse", RISE_GIT, "reverse", "silent"),
            ("variant65", PJ65_GIT, "forward", "silent"),
            ("variant65-reverse", PJ65_GIT, "reverse", "silent"),
            ("variant66", PJ66_GIT, "forward", "silent"),
            ("variant66-reverse", PJ66_GIT, "reverse", "silent"),
            ("variant67", PJ67_GIT, "forward", "silent"),
            ("variant67-reverse", PJ67_GIT, "reverse", "silent"),
            ("variant68", PJ68_GIT, "forward", "silent"),
            ("variant68-reverse", PJ68_GIT, "reverse", "silent"),
        ):
            specs[name] = []
            for i in range(2):
                specs[name].extend(
                    _acquire(
                        root,
                        cases,
                        signals,
                        f"{name}-{i}",
                        git,
                        NEW,
                        order,
                        arm="variant",
                        batch=i,
                        model=model,
                    )
                )
        del signals
        yield root, cases, specs


@pytest.mark.parametrize(
    ("a", "b"),
    [
        ("old", "candidate"),
        ("candidate", "reverse"),
        ("old", "lp134"),
        ("candidate", "lp134"),
        ("lp134", "candidate"),
        ("lp134", "lp134-reverse"),
        ("old", "lp138"),
        ("candidate", "lp138"),
        ("lp138", "candidate"),
        ("lp134", "lp138"),
        ("lp138", "lp134"),
        ("lp134-reverse", "lp138-reverse"),
        ("lp138-reverse", "lp134-reverse"),
        ("lp138", "lp138-reverse"),
        ("old", "pj65"),
        ("candidate", "pj65"),
        ("pj65", "candidate"),
        ("lp134-reverse", "pj65-reverse"),
        ("pj65-reverse", "lp134-reverse"),
        ("lp138", "pj65"),
        ("pj65", "lp138"),
        ("pj65", "pj65-reverse"),
        ("old", "pj66"),
        ("pj65", "pj66"),
        ("pj66", "pj65"),
        ("pj65-reverse", "pj66-reverse"),
        ("old", "pj67"),
        ("candidate", "pj67"),
        ("lp134-reverse", "pj67-reverse"),
        ("lp138", "pj67"),
        ("pj65", "pj67"),
        ("old", "pj68"),
        ("candidate", "pj68"),
        *_recent_pairs("pj"),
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
    repeat = (a, b) == ("candidate", "reverse") or a.removesuffix(
        "-reverse"
    ) == b.removesuffix("-reverse")
    assert result["repetition"] is result["order_changed"] is repeat
    for side, name in (("before", a), ("after", b)):
        git, digest = {
            "old": (OLD, p.pair.NATIVES[OLD]),
            "candidate": (NEW_GIT, NEW_PIN),
            "reverse": (NEW_GIT, NEW_PIN),
            "lp134": (QUIET_GIT, QUIET_PIN),
            "lp138": (RISE_GIT, RISE_PIN),
            "pj65": (PJ65_GIT, PJ65_PIN),
            "pj66": (PJ66_GIT, PJ66_PIN),
            "pj67": (PJ67_GIT, PJ67_PIN),
            "pj68": (PJ68_GIT, PJ68_PIN),
        }[name.removesuffix("-reverse")]
        assert (result[side]["binary"], result[side]["sha256"]) == (git, digest)
        assert result[side]["options"]["order"] == (
            "reverse" if name.endswith("reverse") else "forward"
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
    assert not _exposes_phrase(result, _phrases(cases.values()))
    with pytest.raises(Invalid):
        p.publish(root, label, specs[a], specs[b])
    assert path.read_bytes() == raw
    edited = encode(dict(result, prompt_reference_sha256="0" * 64))
    path.write_bytes(edited)
    with pytest.raises(Invalid, match="pj_result"):
        p.publish(root, label, specs[a], specs[b], verify=sha(edited))
    assert path.read_bytes() == edited


def _phrases(cases):
    # Compare whole utterances from every cohort, not individual words that
    # can also be legitimate labels such as "scene" or "control".
    phrases = set(NEW.values()) | set(fj._REPLIES.values())
    cohorts = set()
    for case in cases:
        cohorts.add(case["cohort"])
        phrases.add(case["text"])
    assert cohorts == {"reference", "variant", "control"}
    assert all(len(text.split()) > 1 for text in phrases)
    return phrases


def _exposes_phrase(data, phrases):
    # Walk decoded keys and values separately: JSON quotes/backslashes can
    # hide a string on re-encoding. Also catch embedded ASCII-escaped JSON.
    needles = phrases | {json.dumps(text)[1:-1] for text in phrases}

    def exposed(value):
        if isinstance(value, dict):
            return any(exposed(k) or exposed(v) for k, v in value.items())
        if isinstance(value, list):
            return any(map(exposed, value))
        return (
            isinstance(value, str)
            and " " in value
            and any(text in value for text in needles)
        )

    return exposed(data)


def test_phrase_guard_checks_escaped_nested_keys_and_values_but_not_labels(series):
    _, cases, _ = series
    phrases = _phrases(cases.values())
    assert {c["text"] for c in cases.values()} <= phrases
    assert set(NEW.values()) | set(fj._REPLIES.values()) <= phrases
    assert not _exposes_phrase(
        {"control": ["variant", "scene", "luz", "escritorio", "la", "Nexa"]}, phrases
    )
    guide = NEW["ask_climate"]
    assert rb"\u" in encode(guide)
    phrases.add('Se dijo "apagá la luz".')
    for text in phrases:
        raw = encode({"rows": [None, {"body": "prefix " + text}]})
        assert _exposes_phrase(json.loads(raw), phrases)
    assert _exposes_phrase({"rows": [{guide: 0}]}, phrases)
    assert _exposes_phrase({"rows": [json.dumps({"reply": guide})]}, phrases)


def _loaded(series, side="candidate"):
    root, cases, specs = series
    label, pin = specs[side][0].split("=")
    return p.run.verified(root, root / ("fj1-" + label), pin, cases)[1:]


@pytest.mark.parametrize(
    ("left", "right", "stale"),
    [
        ("old", "stale", "after"),
        ("candidate", "lp134-stale", "after"),
        ("lp134", "lp138-stale", "after"),
        ("lp138", "pj65-stale", "after"),
        ("pj65", "pj66-stale", "after"),
        ("pj66-stale", "pj65", "before"),
        ("pj66", "pj67-stale", "after"),
        ("pj67-stale", "pj66", "before"),
        ("pj67", "pj68-stale", "after"),
        ("pj68-stale", "pj67", "before"),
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


def test_variant_batches_must_share_build_order_and_calendar(series):
    root, cases, specs = series
    forward = [k for k, c in cases.items() if c["cohort"] == "variant"]
    # Each complete pair passes full reconstruction, including both schedules.
    for name in ("variant61", "variant134", "variant134-reverse"):
        paths = p._inputs(root, specs[name])
        meta, _, readings = p._candidate(root, cases, paths)
        assert [len(p.run.verified(root, *path, cases)[1]) for path in paths] == [
            80,
            62,
        ]
        assert list(readings) == (
            forward[::-1] if name.endswith("-reverse") else forward
        )
        assert meta["binary"] == (NEW_GIT if name == "variant61" else QUIET_GIT)

    first, second = specs["variant134"]
    before, after = specs["variant61"]
    rev_first, rev_last = specs["variant134-reverse"]
    for mixed in (
        [before, second],
        [first, after],
        [first, rev_last],
        [rev_first, second],
        [second, first],
        [first, first],
        [first],
        [first, specs["variant134-other"][1]],
    ):
        with pytest.raises(Invalid, match="^pj_batches$"):
            p._candidate(root, cases, p._inputs(root, mixed))


@pytest.mark.parametrize(
    "right, repeat, changed_order",
    [
        ("variant134", True, True),
        ("variant134-repeat", True, False),
        ("variant61-reverse", False, False),
    ],
)
def test_reverse_left_variant_pairs_keep_all_waves_in_canonical_order(
    series, right, repeat, changed_order
):
    root, cases, specs = series
    left = "variant134-reverse"
    data = json.loads(p.build(root, specs[left], specs[right]))
    assert data["repetition"] is repeat
    assert data["order_changed"] is changed_order
    assert data["delta"]["n"] == data["routes"]["total"]["n"] == 142
    assert data["delta"]["changed"] == data["routes"]["changed"] == 0
    assert [r["id"] for r in data["routes"]["waves"]] == [
        key for key, c in cases.items() if c["cohort"] == "variant"
    ]
    for side, name in (("before", left), ("after", right)):
        assert data[side]["options"]["order"] == (
            "forward" if name == "variant134" else "reverse"
        )
        assert [r["pin"] for r in data[side]["acquisitions"]] == [
            entry.split("=")[1] for entry in specs[name]
        ]
    assert not _exposes_phrase(data, _phrases(cases.values()))


def test_valid_variant_schedules_with_different_model_conditions_cannot_pair(series):
    root, cases, specs = series
    original, changed = specs["variant134"], specs["variant134-other"]
    for left, right in zip(original, changed, strict=True):
        a, b = [
            p.run.verified(root, *path, cases)[-1]
            for path in p._inputs(root, [left, right])
        ]
        assert a["binary"] == b["binary"]
        assert b["options"] == dict(a["options"], model="turn_off")
        assert a["schedule"] != b["schedule"]
    with pytest.raises(Invalid, match="^fj_pair_condition$"):
        p.build(root, original, changed)


@pytest.mark.parametrize("build", ["lp134", "lp138", "pj65", "pj66", "pj67", "pj68"])
def test_candidate_cannot_mix_revision_and_binary_with_prior_builds(series, build):
    root, cases, _ = series
    rows, asr, index = _loaded(series, build)
    with pytest.raises(Invalid, match="fj_pair_source"):
        p.pair._origin(index, asr)
    for name, git, pin in (
        ("pj87", NEW_GIT, NEW_PIN),
        ("legacy", OLD, p.pair.NATIVES[OLD]),
        ("lp134", QUIET_GIT, QUIET_PIN),
        ("lp138", RISE_GIT, RISE_PIN),
        ("pj65", PJ65_GIT, PJ65_PIN),
        ("pj66", PJ66_GIT, PJ66_PIN),
        ("pj67", PJ67_GIT, PJ67_PIN),
        ("pj68", PJ68_GIT, PJ68_PIN),
    ):
        if name == build:
            continue
        for field, value in (("git", git), ("sha256", pin)):
            altered = deepcopy(index)
            altered["binary"][field] = value
            spec = _seal(root, f"mixed-{build}-{name}-{field}", rows, asr, altered)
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
        ("lp134", "lp134", "pj_unique"),
        ("lp138", "lp138", "pj_unique"),
        ("pj65", "pj65", "pj_unique"),
        ("pj65", "old", "pj_origin"),
        ("pj66", "pj66", "pj_unique"),
        ("pj66", "old", "pj_origin"),
        ("pj67", "pj67", "pj_unique"),
        ("pj67", "old", "pj_origin"),
        ("pj68", "pj68", "pj_unique"),
        ("pj68", "old", "pj_origin"),
        ("pj67", "pj68-reverse", "fj_pair_confound"),
        ("variant68-reverse", "variant66", "fj_pair_confound"),
        ("pj66", "pj67-reverse", "fj_pair_confound"),
        ("variant67-reverse", "variant66", "fj_pair_confound"),
        ("variant66-reverse", "variant65", "fj_pair_confound"),
        ("variant65-reverse", "variant138", "fj_pair_confound"),
        ("lp138", "old", "pj_origin"),
        ("lp134", "lp138-reverse", "fj_pair_confound"),
        ("lp138-reverse", "lp134", "fj_pair_confound"),
        ("lp134", "old", "pj_origin"),
        ("old", "lp134-reverse", "fj_pair_confound"),
        ("lp134", "reverse", "fj_pair_confound"),
        ("old", "reverse", "fj_pair_confound"),
        ("candidate", "lp134-reverse", "fj_pair_confound"),
        ("variant134-reverse", "variant61", "fj_pair_confound"),
        ("variant138-reverse", "variant134", "fj_pair_confound"),
        ("variant134", "variant138-reverse", "fj_pair_confound"),
        ("candidate", "old", "pj_origin"),
    ):
        with pytest.raises(Invalid, match=f"^{code}$"):
            p.build(root, specs[a], specs[b])
    for malformed, reason in (
        ([], "pj_length"),
        (["../bad=" + "0" * 64], "pj_pin"),
        (specs["candidate"] * 14, "pj_length"),
        (specs["variant134"][:1] * 2, "pj_unique"),
        (specs["variant65"][:1] * 2, "pj_unique"),
        (specs["variant66"][:1] * 2, "pj_unique"),
        (specs["variant67"][:1] * 2, "pj_unique"),
    ):
        with pytest.raises(Invalid, match=f"^{reason}$"):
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


@pytest.mark.parametrize(
    "left,right",
    [
        ("variant134", "variant138"),
        ("variant138", "variant134"),
        ("variant134-reverse", "variant138-reverse"),
        ("variant138-reverse", "variant134-reverse"),
        ("variant138", "variant138-reverse"),
        ("variant138", "variant65"),
        ("variant65", "variant138"),
        ("variant138-reverse", "variant65-reverse"),
        ("variant65-reverse", "variant138-reverse"),
        ("variant65", "variant65-reverse"),
        ("variant65", "variant66"),
        ("variant66", "variant65"),
        ("variant65-reverse", "variant66-reverse"),
        ("variant66-reverse", "variant65-reverse"),
        *_recent_pairs("variant"),
    ],
)
def test_rise_pairs_rebuild_both_variant_pages_in_their_recorded_order(
    series, left, right
):
    root, cases, specs = series
    data = json.loads(p.build(root, specs[left], specs[right]))
    repeat = left.removesuffix("-reverse") == right.removesuffix("-reverse")
    assert data["repetition"] is data["order_changed"] is repeat
    assert data["delta"]["n"] == data["routes"]["total"]["n"] == 142
    assert data["delta"]["changed"] == data["routes"]["changed"] == 0
    assert [row["id"] for row in data["routes"]["waves"]] == [
        key for key, case in cases.items() if case["cohort"] == "variant"
    ]
    for side, name in (("before", left), ("after", right)):
        expected = {
            "variant134": (QUIET_GIT, QUIET_PIN),
            "variant138": (RISE_GIT, RISE_PIN),
            "variant65": (PJ65_GIT, PJ65_PIN),
            "variant66": (PJ66_GIT, PJ66_PIN),
            "variant67": (PJ67_GIT, PJ67_PIN),
            "variant68": (PJ68_GIT, PJ68_PIN),
        }[name.removesuffix("-reverse")]
        assert (data[side]["binary"], data[side]["sha256"]) == expected
        assert data[side]["options"]["model"] == "silent"
        assert data[side]["options"]["order"] == (
            "reverse" if name.endswith("-reverse") else "forward"
        )
        assert [r["pin"] for r in data[side]["acquisitions"]] == [
            spec.split("=")[1] for spec in specs[name]
        ]
    assert not _exposes_phrase(data, _phrases(cases.values()))


@pytest.mark.parametrize(
    "older,newer",
    [
        ("variant134", "variant138"),
        ("variant138", "variant65"),
        ("variant65", "variant66"),
        ("variant66", "variant65"),
        *permutations(("variant66", "variant67", "variant68"), 2),
    ],
)
def test_rise_rejects_cross_build_or_cross_order_variant_pages(series, older, newer):
    root, cases, specs = series
    first, second = specs[newer]
    old_first, old_second = specs[older]
    _, reverse = specs[newer + "-reverse"]
    for pages in ([old_first, second], [first, old_second], [first, reverse]):
        with pytest.raises(Invalid, match="^pj_batches$"):
            p._candidate(root, cases, p._inputs(root, pages))


@pytest.mark.parametrize(
    "version", ["65", "66", "67", "67-reverse", "68", "68-reverse"]
)
def test_copied_variant_pages_do_not_count_as_a_second_acquisition(series, version):
    root, cases, specs = series
    first = specs["variant" + version]
    copies = []
    for i, (folder, pin) in enumerate(p._inputs(root, first)):
        _, rows, asr, index = p.run.verified(root, folder, pin, cases)
        assert len(rows) == (80, 62)[i]
        copy = _seal(root, f"copy{version}-{i}", rows, asr, index)
        assert copy[0].split("=")[1] == pin
        copies.extend(copy)
    with pytest.raises(Invalid, match="^fj_pair_unique$"):
        p.build(root, first, copies)
