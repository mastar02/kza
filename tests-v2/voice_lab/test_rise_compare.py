"""Synthetic-only acquisition markers. No native binaries, ASR or external services."""

import copy
import json
from pathlib import Path
from types import SimpleNamespace

import experiment as exp
import pytest
import rise_compare as cli
import rise_compare_inputs as inputs
import test_bridge_proof as ticks
import test_experiment as fake
import test_flow_clock as clock
import test_flow_pairs as bank
import test_flow_pairs_analysis as events
import test_paced_tail as early
from paired_brain_io import lines


pair, setup = clock.pair, clock.setup
F = inputs.native.FRAME


def publish(root, split, group, side, tails=None):
    paths = [root / (split + ".jsonl"), root / (split + ".jsonl.cache.json")]
    fake.write(paths[0], *group)
    fake.write(paths[1], side | dict(capture_sha256=exp.digest(paths[0])))
    if tails is not None:
        paths.append(root / (split + ".jsonl.tails.jsonl"))
        fake.write(paths[-1], *tails)
    manifest = root / (split + ".pins")
    manifest.write_text("".join(f"{exp.digest(p)}  {p}\n" for p in paths))
    return exp.digest(manifest)


@pytest.fixture
def sample(tmp_path, setup, monkeypatch):
    original = setup(fault=clock.paced)

    def file(k):
        return Path(original[original.index("--" + k) + 1])

    bank.source(tmp_path, "holdout", monkeypatch)
    monkeypatch.setattr(inputs.tail, "BANK", exp.digest(file("bank") / "run.json"))
    monkeypatch.setattr(inputs, "ARCH", "cpu")
    monkeypatch.setattr(
        inputs,
        "MODELS",
        dict(vad=dict(sha256="3" * 64), onnxruntime=dict(sha256="2" * 64)),
    )
    monkeypatch.setattr(exp, "invoke", lambda *_: pytest.fail("unexpected runner"))
    args = SimpleNamespace(output=tmp_path / "report", reference=tmp_path / "reference")
    args.reference.mkdir()
    for split in inputs.SPLITS:
        setattr(args, split, file("bank") if split == "pairs" else tmp_path / split)
    base_rows = list(lines(file("current")))
    base_side = exp.read_json(Path(str(file("current")) + ".cache.json"))
    ref = args.reference / "cur.jsonl"
    ref_side = args.reference / "cur.jsonl.cache.json"
    fake.write(ref, *base_rows)
    fake.write(ref_side, base_side | dict(capture_sha256=exp.digest(ref)))
    monkeypatch.setattr(
        inputs, "REFERENCE", {p.name: exp.digest(p) for p in (ref, ref_side)}
    )
    for arm, git in inputs.REVISIONS.items():
        root = tmp_path / arm
        root.mkdir()
        (root / "commit").write_text(git + "\n")
        setattr(args, arm, root)
        pins = []
        for split in inputs.SPLITS:
            if split == "pairs":
                group = copy.deepcopy(base_rows)
                side = copy.deepcopy(base_side)
                group[0]["clips"][0]["start"] = (31 if arm == "base" else 30) * F
                tails = [early.tail(e) for e in group]
            else:
                folder = getattr(args, split)
                manifest = exp.digest(folder / "manifest.jsonl")
                c = exp.read_json(folder / "manifest.jsonl")
                e = events.native(c, dict(gap_frames=0, zones=[c, c]), "current")
                if split == "tune":
                    e["clips"][0].update(start=(31 if arm == "base" else 30) * F)
                else:
                    e.update(clips=[], selected=0, detected=0)
                group = [e]
                side = ticks.sidecar("current", manifest, e["frames"])
                side.update(recorded_wake_sum_ms=1.5 * e["frames"])
                tails = None
            monkeypatch.setitem(inputs.CACHE, split, side["cache_sha256"])
            pins.append(publish(root, split, group, side, tails))
        setattr(args, arm + "_pins", pins)
    return args


def command(a):
    args = [a.base, a.variant, a.output]
    for split in inputs.SPLITS:
        args.extend(("--" + split, getattr(a, split)))
    args.extend(("--base-pins", *a.base_pins, "--var-pins", *a.variant_pins))
    if a.reference:
        args.extend(("--reference", a.reference))
    return list(map(str, args))


def test_pinned_report_includes_no_transcript_and_two_exact_pairs(sample, capsys):
    result = cli.run(sample)
    summary = exp.read_json(sample.output / "run.json")
    assert result["report_sha256"] == exp.digest(sample.output / "run.json")
    for name in ("changes", "cases"):
        assert (
            result[name + "_sha256"]
            == summary[name + "_sha256"]
            == exp.digest(sample.output / (name + ".jsonl"))
        )
    assert summary["changes"] == 2 and summary["waves_with_blockers"] == 0
    assert not summary["rollout_eligible"] and not summary["asr_measured"]
    changes = list(lines(sample.output / "changes.jsonl"))
    assert [row["split"] for row in changes] == ["tune", "pairs"]
    assert all(
        c["ordinal"] == 0 and c["attributable"] and not c["blockers"] for c in changes
    )
    assert all(c["base"]["start"] - c["variant"]["start"] == F for c in changes)
    assert all(
        c["base"]["pcm_f32le_sha256"] != c["variant"]["pcm_f32le_sha256"]
        for c in changes
    )
    cases = list(lines(sample.output / "cases.jsonl"))
    assert len(cases) == 8
    for row in [cases[0], cases[3]]:
        name = "first" if row["split"] == "pairs" else "only"
        meta = row["arms"]["base"]["positions"][name]
        assert (
            meta["status"] == "partial"
            and meta["edges"][0]["missing_start_samples"] == 960
        )
        assert row["arms"]["variant"]["positions"][name]["whole"]
    groups = summary["splits"]["pairs"]
    assert groups["overall"]["positions"]["first"]["requests"]["new_whole"] == 1
    assert groups["reference_to_base"]["changed"] == 1
    assert groups["arms"]["base"]["tail"]["n"] == 4
    assert "Nexa," not in str(cases) and str(sample.base) not in str(summary)
    sample.output = sample.output.parent / "again"
    capsys.readouterr()
    assert cli.main(command(sample)) == 0
    assert json.loads(capsys.readouterr().out) == result
    assert cli.main(command(sample)) == 2


def mutate(sample, split, apply, *, arm="variant"):
    root = getattr(sample, arm)
    group = list(lines(root / (split + ".jsonl")))
    side = exp.read_json(root / (split + ".jsonl.cache.json"))
    tails = (
        list(lines(root / (split + ".jsonl.tails.jsonl"))) if split == "pairs" else None
    )
    apply(group, side, tails)
    getattr(sample, arm + "_pins")[inputs.SPLITS.index(split)] = publish(
        root, split, group, side, tails
    )


def test_times_are_not_identity_and_clock_changes_remain_visible(sample):
    def alter(group, side, tails):
        first = group[0]
        first["trace"][0][2] = 1.0
        side["recorded_wake_sum_ms"] -= 0.5
        first["clips"][0].update(shadow_ms=14, command_tail="unknown")
        reads = tails[0]["clips"][0]["reads"]
        reads[1].update(started_us=251000, elapsed_us=250, state="unknown")
        reads[-1]["state"] = "unknown"

    mutate(sample, "pairs", alter)
    sample.reference = None
    cli.run(sample)
    group = exp.read_json(sample.output / "run.json")["splits"]["pairs"]
    result = group["overall"]
    assert "reference_to_base" not in group
    assert result["attributable_changes"] == 1 and not result["blockers"]
    assert result["changed_verifier_times"] == result["changed_trace_times"] == 1
    assert result["clock_changes_by_ordinal"] == {"early": 1, "late": 1}
    assert result["tail"]["early"]["quiet"]["unknown"] == 1
    assert result["tail"]["late"]["quiet"]["unknown"] == 1


def test_opposite_tail_is_blocking_but_not_erased_from_the_matrix(sample):
    def alter(_, side, tails):
        tails[0]["clips"][0]["reads"][1]["state"] = "continued"

    mutate(sample, "pairs", alter)
    cli.run(sample)
    result = exp.read_json(sample.output / "run.json")["splits"]["pairs"]["overall"]
    assert result["blockers"] == dict(tail_conflict=1, opposite_early=1)
    assert result["tail"]["early"]["quiet"]["continued"] == 1
    assert not result["attributable_changes"]


@pytest.mark.parametrize(
    ("field", "value", "issue"),
    [
        ("start", 29 * F, "unexpected_start"),
        ("start", 32 * F, "unexpected_start"),
        ("end", 36 * F, "changed_end"),
        ("kind", 5, "nonprimary_extension"),
        ("leading_speech_cut", True, "cut_boundary"),
        ("score", 0.5, "changed_score"),
        ("rms", 0.07, "changed_rms"),
        ("solo", False, "changed_solo"),
        ("shadow", "sentinel with no name", "changed_shadow"),
        ("detected", 2, "counter_detected"),
        ("remove", None, "lost_clip"),
        ("add", None, "added_clip"),
    ],
)
def test_well_formed_but_uncontrolled_change_is_retained_with_blocker(
    sample, field, value, issue
):
    def alter(group, side, tails):
        event = group[0]
        if field == "remove":
            event.update(clips=[], selected=0, detected=0)
        elif field == "add":
            event["clips"] *= 2
            event.update(selected=2, detected=2)
        elif field == "detected":
            event[field] = value
        else:
            event["clips"][0][field] = value

    mutate(sample, "tune", alter)
    cli.run(sample)
    summary = exp.read_json(sample.output / "run.json")
    assert summary["waves_with_blockers"] == 1
    assert summary["splits"]["tune"]["overall"]["blockers"][issue] == 1
    changes = [
        r for r in lines(sample.output / "changes.jsonl") if r["split"] == "tune"
    ]
    assert changes and all(not row["attributable"] for row in changes)
    if field == "remove":
        assert changes[0]["variant"] is None
    if field == "add":
        assert changes[1]["base"] is None
    assert (
        "sentinel"
        not in str(changes) + str(summary) + (sample.output / "cases.jsonl").read_text()
    )


def test_new_mix_control_contact_and_removed_cut_are_all_blocking():
    zones = [
        dict(onset=F, end=4 * F + 320, request=False),
        dict(onset=5 * F + 320, end=9 * F, request=True),
    ]
    data = b"".join(i.to_bytes(2, "little") * F for i in range(12))
    event = dict.fromkeys(inputs.native.COUNTERS, 0) | dict(
        trace=[[0.5, 0.1, 0]], detected=1, selected=1
    )
    old = event | dict(
        clips=[events.clip(5 * F, 10 * F, kind=1, leading_speech_cut=True)]
    )
    new = event | dict(
        clips=[events.clip(4 * F, 10 * F, kind=1, leading_speech_cut=False)]
    )
    a, b = (cli.score.observe(e, zones, None, data) for e in (old, new))
    result = cli.score.compare(old, new, a, b, allow_extension=True)
    assert {"new_mix", "new_control_contact", "lost_whole", "cut_removed"} <= set(
        result["blockers"]
    )
    assert not result["aligned"]


@pytest.mark.parametrize(
    "fault",
    [
        "prefix",
        "commit",
        "pin",
        "order",
        "extra",
        "link",
        "inside",
        "reference",
        "wave",
        "swapped",
        "clock",
        "key",
        "trace",
        "policy",
        "cache",
        "label",
        "tails",
        "payload",
        "during",
        "sources",
    ],
)
def test_reject_invalid_evidence_no_path_echo_or_partial_output(
    sample, fault, monkeypatch, capsys
):
    root = sample.variant
    sentinel = "synthetic_marker"
    if fault in ("prefix", "order", "extra"):
        path = root / "pairs.pins"
        raw = path.read_text()
        if fault == "prefix":
            raw = raw.replace(str(root), "/other/" + sentinel)
        elif fault == "order":
            raw = "".join(reversed(raw.splitlines(keepends=True)))
        else:
            raw += raw
        path.write_text(raw)
        sample.variant_pins[-1] = exp.digest(path)
    elif fault == "commit":
        (root / "commit").write_text(inputs.REVISIONS["base"] + "\n")
    elif fault == "pin":
        sample.variant_pins[0] = "f" * 64
    elif fault == "link":
        path = root / "guard.jsonl"
        actual = path.with_name(sentinel)
        path.rename(actual)
        path.symlink_to(actual)
    elif fault == "inside":
        sample.output = sample.pairs / sentinel
    elif fault == "reference":
        (sample.reference / "cur.jsonl").write_text(sentinel)
    elif fault == "wave":
        next(sample.pairs.glob("*.wav")).write_text(sentinel)
    elif fault == "swapped":
        sample.guard, sample.tune = sample.tune, sample.guard
    elif fault == "during":
        write = cli.write_rows

        def alter(path, rows):
            write(path, rows)
            (sample.base / "commit").write_text(sentinel)

        monkeypatch.setattr(cli, "write_rows", alter)
    elif fault == "sources":
        state = inputs.source()
        sequence = iter([state, state | dict(dirty=True)])
        monkeypatch.setattr(inputs, "source", lambda: next(sequence))
    else:

        def corrupt(group, side, tails):
            if fault == "clock":
                side["source_clock"]["cases"][0]["late_us"][0] = -1
            elif fault == "key":
                side["stored"]["manifest"] = "0" * 64
            elif fault == "trace":
                group[0]["trace"][0][0] = 0.5
            elif fault == "policy":
                side["policy"]["probe_min"] = 0.9
            elif fault == "cache":
                side["cache_sha256"] = "0" * 64
            elif fault == "label":
                tails[0]["clips"][0]["reads"][-1]["state"] = "continued"
            elif fault == "tails":
                tails[0]["clips"][0]["reads"][1]["started_us"] = 249999
            else:
                group[0]["id"] = sentinel

        mutate(sample, "pairs", corrupt)
    capsys.readouterr()
    assert cli.main(command(sample)) == 2
    out, err = capsys.readouterr()
    assert not out and not sample.output.exists()
    assert sentinel not in err and str(root.parent) not in err
