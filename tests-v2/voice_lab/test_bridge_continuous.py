"""BA8-C. Invented manifests, events and interval geometry only."""

from copy import deepcopy
from itertools import combinations, product
import json

import pytest

import bridge_continuous as lab
import bridge_continuous_inputs as inputs
from experiment import Invalid
from rebind_reads import CACHE, PRIMARY, PROBE, PROBE_MIN, THRESHOLD

F = inputs.FRAME
OFF = "Nexa, por favor apagá la luz"


def clip(start=F, end=3 * F, *, kind=5, text=OFF):
    return dict(
        start=start,
        end=end,
        kind=kind,
        score=0.99,
        rms=0.03,
        solo=True,
        shadow=text,
        shadow_ms=17,
        leading_speech_cut=False,
        command_tail="quiet",
    )


def event(clips):
    counters = dict.fromkeys(lab.pairs.COUNTERS, 0)
    counters.update(detected=len(clips), selected=len(clips))
    return dict(clips=clips, **counters)


def inspect(cur, sub):
    label = dict(
        id="tune-90-000-0",
        pair=0,
        kind="control_last",
        gap_frames=4,
        zones=[
            dict(
                source="tune-0-001-0", request=True, expected="off", onset=F, end=3 * F
            ),
            dict(
                source="guard-0-001-0",
                request=False,
                expected="none",
                onset=7 * F,
                end=9 * F,
            ),
        ],
    )
    return lab.record(label, event(cur), event(sub), lab.freeze(cur, sub))


def test_extremal_matching_against_every_ordered_embedding_with_repeats():
    for m in range(4):
        for n in range(5):
            for old in product("AB", repeat=m):
                for new in product("AB", repeat=n):
                    alignments = [
                        list(idx)
                        for idx in combinations(range(n), m)
                        if tuple(new[i] for i in idx) == old
                    ]
                    assert lab._alignment(old, new) == (
                        alignments[0] if alignments else None
                    )
                    assert lab._alignment(old, new, True) == (
                        alignments[-1] if alignments else None
                    )


def test_exact_ordinary_subsequence_and_only_shadow_ms_excluded():
    a, b = clip(kind=1), clip(7 * F, 9 * F)
    old = [a, b]
    candidate = [
        clip(0, F),
        a | {"shadow_ms": 88},
        clip(4 * F, 6 * F),
        b,
        clip(9 * F, 10 * F),
    ]
    assert lab.freeze(old, candidate) == ("paired", {0: "off", 2: "off", 4: "off"})
    assert lab.freeze(old, [b, a])[0] == "ordinary_not_preserved"
    assert lab.freeze(old, [a, b, b])[0] == "ambiguous_extra"
    assert (
        lab.freeze(old, [a, b, clip(4 * F, 5 * F, kind=1)])[0] == "unexpected_primary"
    )
    for field, value in [
        ("solo", False),
        ("leading_speech_cut", True),
        ("command_tail", "unknown"),
        ("shadow", OFF + "."),
        ("score", 0.91),
        ("rms", 0.11),
        ("end", 3 * F + 1),
    ]:
        row = inspect([a], [a | {field: value}])
        assert row["state"] == "ordinary_not_preserved"
        assert "ba7" not in row["methods"]
        assert lab.summarize([row])["paired"] == 0


def test_one_sample_of_a_control_counts_even_if_the_formula_discards_it():
    edge = inspect([], [clip(F, 7 * F)])
    assert not edge["blockers"]
    assert edge["methods"]["ba7"]["positions"]["first"]["whole"]
    row = inspect([], [clip(F, 7 * F + 1, text="Nexa, no apagues la luz")])
    assert row["blockers"] == ["sub_control", "sub_mixed"]
    result = lab.summarize([row])
    assert result["extras"]["discarded"]["control_contacts"] == 1
    assert result["methods"]["sub"]["shapes"]["mixed"] == 1
    assert not result["methods"]["ba7"]["published"]
    assert not result["differences"]["sub_vs_cur"]["first"]["gained"]
    assert result["differences"]["sub_vs_cur"]["second"]["new_exposure"] == 1


def test_partial_repeat_loses_whole_even_when_first_ordinary_is_unchanged():
    ordinary = clip(kind=1)
    row = inspect([ordinary], [ordinary, clip(F, F + 1)])
    assert {
        "ba7_duplicate",
        "sub_duplicate",
        "ba7_lost_vs_cur",
        "retained_partial",
    } <= set(row["blockers"])
    result = lab.summarize([row])
    literal = result["differences"]["ba7_vs_cur"]["literal_off"]
    assert literal["lost"] == literal["new_duplicate"] == 1
    assert result["methods"]["ba7"]["first"]["miss_reasons"]["duplicate"] == 1
    assert (
        inspect([], [clip(), clip()])["methods"]["ba7"]["positions"]["first"][
            "contacts"
        ]
        == 2
    )


def test_keep_prior_control_exposure_separate_from_extra_contacts():
    old = clip(7 * F, 9 * F, kind=1)
    row = inspect([old], [old, clip(7 * F, 7 * F + 1)])
    result = lab.summarize([row])
    change = result["differences"]["ba7_vs_cur"]["second"]
    assert not change["new_exposure"] and change["extra_control_contacts"] == 1
    assert result["methods"]["ba7"]["second"]["control_contacts"] == 2
    assert result["extras"]["observed"]["control_contacts"] == 1


def test_flags_unmatched_categories_and_silence_never_filter_the_rule():
    row = inspect(
        [],
        [
            clip(text="Nexa, prendé la luz") | {"command_tail": "unknown"},
            clip(4 * F, 6 * F),
        ],
    )
    assert set(row["blockers"]) == {
        "retained_flagged",
        "retained_mismatch",
        "retained_outside",
    }
    arm = row["methods"]["ba7"]
    assert len(arm["clips"]) == 2
    assert arm["positions"]["first"]["whole"]
    assert not arm["positions"]["first"]["unflagged_whole"]
    loss = inspect([], [clip(text="Nexa, apagá la luz, mejor no")])
    assert loss["blockers"] == ["ba7_lost_vs_sub"]


@pytest.fixture(scope="module")
def files():
    bank = inputs.bank
    sources = {
        f"{split}-{v}-{n:03}-{p}": dict(request=label != "none")
        for split in ("tune", "guard")
        for v in range(3)
        for p in range(3)
        for n, (_, label) in enumerate(inputs.corpus.phrases(split))
    }
    phrases = dict(
        on="prendé la luz",
        off="por favor apagá la luz",
        room_on="prendé el escritorio",
        room_off="apagá el escritorio",
        yellow="poné amarilla la luz",
        state="cómo está la luz",
        time="¿me decís la hora?",
        none="no prendas la luz",
    )
    cases, labels, cur, sub = [], [], [], []
    for pair, (kind, left, right) in enumerate(bank.plan(sources)):
        for i, gap in enumerate(bank.GAPS):
            key = f"tune-90-{pair:03}-{i}"
            base = dict(id=key, sha256=lab.sha(key.encode()))
            frames = 8 + gap
            cases.append(
                dict(
                    **base, schema="nexa-synthetic-v1", split="tune", samples=frames * F
                )
            )
            zones, a, b = [], [], []
            for j, (source, start) in enumerate(((left, 2), (right, 4 + gap))):
                split, _, index, profile = source.split("-")
                expected = inputs.corpus.phrases(split)[int(index)][1]
                z = dict(
                    source=source,
                    source_sha256=lab.sha(source.encode()),
                    body_sha256=lab.sha((source + "body").encode()),
                    request=expected != "none",
                    expected=expected,
                    action=expected in inputs.corpus.EFFECTS,
                    onset=start * F,
                    end=(start + 2) * F,
                    pause_ms=0,
                    profile=("near", "far", "pause")[int(profile)],
                )
                zones.append(z)
                ordinary = not j and z["request"]
                fresh = clip(
                    z["onset"],
                    z["end"],
                    kind=1 if ordinary else 5,
                    text="Nexa, " + phrases[expected],
                )
                if ordinary:
                    a.append(fresh)
                b.append(fresh | {"shadow_ms": 23})
            labels.append(
                dict(
                    **base,
                    zones=zones,
                    split=bank.SPLIT,
                    pair=pair,
                    kind=kind,
                    gap_frames=gap,
                    separation_samples=gap * F,
                )
            )
            for seq, clips in ((cur, a), (sub, b)):
                seq.append(
                    dict(
                        **base,
                        **event(clips),
                        frames=frames,
                        peak=0.9,
                        secondary=0.4,
                        threshold=THRESHOLD,
                        max_wake_ms=1.0,
                        trace=[[0.9, 0.4, 1.0] for _ in range(frames)],
                    )
                )
    return dict(cases=cases, labels=labels, cur=cur, sub=sub)


def write(root, data, monkeypatch, fault=None):
    def put(name, content):
        path = root / name
        path.parent.mkdir(exist_ok=True)
        raw = (
            b"".join(map(lab.encode, content))
            if type(content) is list
            else lab.encode(content)
        )
        path.write_bytes(raw)
        monkeypatch.setitem(inputs.PINS, name, lab.sha(raw))
        return inputs.PINS[name]

    manifest = put(inputs.MANIFEST, data["cases"])
    monkeypatch.setitem(inputs.archived.MANIFEST, inputs.archived.PAIRS, manifest)
    put(inputs.ZONES, data["labels"])
    key = dict(
        format=CACHE,
        manifest=manifest,
        adapter=inputs.ADAPTERS,
        ort="a" * 64,
        arch="x86_64",
        rate=16000,
        frame=F,
        vad="b" * 64,
        primary=PRIMARY,
        bank=True,
        probe=PROBE,
    )
    for method in ("cur", "sub"):
        name = f"rc27flow1/{method}.jsonl"
        events = data[method]
        digest = put(name, events)
        total = sum(r["frames"] for r in events)
        policy = dict(
            threshold=THRESHOLD, probe_min=None, settle_ms=0, probe_delay_ms=0
        )
        if method == "sub":
            policy.update(probe_min=PROBE_MIN, probe_subordinate=True)
        side = dict(
            schema=CACHE,
            mode="read",
            cases=len(events),
            frames=total,
            cache_sha256=inputs.archived.CACHE[inputs.archived.PAIRS],
            capture_sha256=digest,
            stored=key,
            requested=key if method == "sub" else key | {"probe": None},
            recorded_wake_sum_ms=total,
            pipeline_wall_sum_ms=5,
            trace_wake_timing="recorded_native_ms",
            replay_lookup_sum_ms=1.5,
            parakeet="live",
            policy=policy,
        )
        if fault == "policy":
            policy.pop("probe_subordinate", None)
        if fault == "adapter":
            side["stored"] = key | {"adapter": ["c" * 64] * 3}
        if fault == "binding":
            side["capture_sha256"] = "0" * 64
        put(name + ".cache.json", side)


@pytest.mark.parametrize(
    "fault",
    [
        "order",
        "duplicate",
        "geometry",
        "label",
        "clip",
        "trace",
        "pin",
        "policy",
        "adapter",
        "binding",
    ],
)
def test_mutated_evidence_never_publishes(tmp_path, files, monkeypatch, fault):
    data = deepcopy(files)
    if fault == "order":
        data["sub"].reverse()
    if fault == "duplicate":
        data["labels"][1] = data["labels"][0]
    if fault == "geometry":
        data["labels"][0]["zones"][1]["onset"] += 1
    if fault == "label":
        data["labels"][0]["zones"][0]["request"] = False
    if fault == "clip":
        data["sub"][0]["clips"][0]["start"] = True
    if fault == "trace":
        data["sub"][0]["trace"][0][0] = 0.4
    write(tmp_path, data, monkeypatch, fault)
    if fault == "pin":
        (tmp_path / inputs.MANIFEST).write_bytes(b"")
    with pytest.raises(Invalid):
        lab.report(tmp_path)


def test_cli_reconstructs_all_arms_before_zones_without_text_or_wav(
    tmp_path, files, monkeypatch, capsys
):
    write(tmp_path, files, monkeypatch)
    monkeypatch.setattr(lab.exp, "source", lambda: dict(git="f" * 40, dirty=False))
    select, load = lab.freeze, inputs.labels
    order = []

    def freeze(a, b):
        order.append("select")
        return select(a, b)

    def zones(root, cases):
        order.append("zones")
        return load(root, cases)

    monkeypatch.setattr(lab, "freeze", freeze)
    monkeypatch.setattr(inputs, "labels", zones)
    args = [str(tmp_path), "ba8c-synthetic"]
    assert lab.main(args) == 0
    pin = capsys.readouterr().out.strip()
    path = tmp_path / "ba8c-synthetic.json"
    raw = path.read_bytes()
    assert lab.sha(raw) == pin and b"Nexa" not in raw and b"shadow" not in raw
    assert lab.main(args + ["--verify", pin]) == 0
    assert capsys.readouterr().out.strip() == pin
    assert order == (["select"] * 360 + ["zones"]) * 4
    report = json.loads(raw)
    totals = report["overall"]
    assert totals["waves"] == totals["paired"] == 360
    assert report["counterexample"] and not report["production_authorized_by_report"]
    assert totals["extras"]["observed"]["control_contacts"] == 240
    assert not totals["extras"]["retained"]["control_contacts"]
    assert totals["differences"]["ba7_vs_cur"]["second"]["gained"] == 240
    assert totals["methods"]["ba7"]["literal_off"]["whole"] == 30
    assert totals["methods"]["ba7"]["both_whole"] == 120
    assert (
        report["by_kind"]["control_last"]["overall"]["differences"]["ba7_vs_cur"][
            "first"
        ]["retained"]
        == 120
    )
    assert lab.main(args) == 2
    path.write_bytes(b"{}\n")
    assert lab.main(args + ["--verify", lab.sha(path.read_bytes())]) == 2
    assert capsys.readouterr().out == "BA8-C rejected\n" * 2
