"""SS132-I. Fabricated VD86 slots and SS98 receipts, no speech models."""

import json

import numpy as np
import pytest

from experiment import Invalid
from fresh_detection import label
from hybrid_run import encode, sha
import separation_rescue_inputs as lab
import test_separation_cross as fixture
import test_separation_measure as receipt
from test_dual_phase_events import F, cross

vd86 = fixture.vd86
EXTRA = (7, 12, 13, 516, 640, 641, 642)


@pytest.fixture
def trial(vd86, monkeypatch):
    slots, native, views, rows = fixture._trial(vd86)
    # Keep all 1536 ordered slots, with fewer readable sources in this fixture.
    missing = tuple(i for i, x in enumerate(views) if x is None)
    monkeypatch.setattr(lab, "HOLES", missing)
    native[640].update(guard=2)
    native[641].update(detected=1, incomplete=1)
    native[642].update(detected=1, selected=1, dropped=1)
    cross(native[641], 1)
    cross(native[642], 5)

    for i in (4, *EXTRA):
        units = np.rint(views[i] * 16384).astype("<i2")
        y = np.frombuffer((units.astype("<f4") / np.float32(32768)).tobytes(), "<f4")
        views[i] = y
        row = fixture._reset(rows, views, i)
        if i == 4:  # Two native deliveries lost, never a new job.
            continue
        if i == 7:
            first = fixture._clip(row, y, 5)
            first.update(leading_speech_cut=True, command_tail="continued")
            fixture._clip(row, y, 1, first=70, last=94)
        elif i == 12:
            clip = fixture._clip(row, y)
            clip.update(end=clip["start"] + 112000, command_tail="unknown")
            region = y[clip["start"] : clip["end"]].astype("<f8")
            clip["rms"] = float(np.float32(np.sqrt(np.mean(region**2))))
        elif i == 13:
            fixture._clip(row, y, first=24, last=38)
        else:
            fixture._clip(row, y)
    return slots, native, views, rows


@pytest.fixture
def study(tmp_path, monkeypatch, trial):
    root = tmp_path.resolve()
    monkeypatch.setattr(receipt, "A", lab.BASE)
    pins = receipt._setup(root, monkeypatch, "vd86", *trial)
    seal = lab.s.evaluate(root, "vd86", "clean", lab.BASE, receipt.B, pins)
    return root, "clean", seal


def test_fixed_grid_and_authority():
    assert lab.HOLES == (160, 161, 162, 163, 504, 505, 506, 507)
    assert lab.fresh.SLOTS - len(lab.HOLES) == 1528
    assert (
        lab.BASE == "68d6b8a8a48585de048e2fe28f491358ec4cf994e8b95b9847aaa50bcb3aa253"
    )


def test_additions_only_in_slot_order_with_native_protections(study, trial):
    slots, native, views, rows = trial
    cases, clips, jobs, inv = lab.load(*study)
    assert list(cases) == [label(i) for i in sorted(rows)]
    assert list(clips) == inv["additional"] == list(map(label, EXTRA))
    assert [k for k, _, _ in jobs] == list(clips)
    assert inv["native"] == list(map(label, (4, 5, 60, 517, 518, 643)))
    assert inv["native_multiple"] == [label(4)]
    assert inv["multiple"] == inv["filtered_multiple"] == [label(7)]
    assert inv["vetoed"] == list(map(label, (516, 640, 641, 642)))
    assert inv["no_crossing"] == list(map(label, (12, 13, 640)))
    assert inv["no_crossing_unmarked"] == [label(12), label(13)]
    assert inv["counts"] == dict(
        scheduled=1536,
        readable=25,
        missing=1511,
        native=6,
        filtered=12,
        native_multiple=1,
        filtered_multiple=1,
        multiple=1,
        additional=7,
        no_crossing=3,
        vetoed=4,
        no_crossing_unmarked=2,
    )
    assert inv["baseline_flags"][label(640)]["guard"] == 2
    assert inv["baseline_flags"][label(516)]["no_speech"] == 1
    assert inv["baseline_flags"][label(641)]["incomplete"] == 1
    assert inv["baseline_flags"][label(642)]["dropped"] == 1
    assert inv["baseline_flags"][label(7)]["secondary_crossing"]
    assert inv["baseline_flags"][label(516)]["primary_crossing"]
    assert inv["baseline_flags"][label(4)]["publications"] == 2
    assert list(inv["baseline_flags"]) == list(cases)
    assert clips[label(7)]["leading_speech_cut"]
    assert clips[label(7)]["command_tail"] == "continued"
    assert jobs[1][2].size == 112000
    assert jobs[2][2].size == 14 * F
    for i, (key, name, x) in zip(EXTRA, jobs, strict=True):
        clip = rows[i]["clips"][0]
        assert not native[i]["clips"] and clips[key] == clip and name == "clean"
        assert x.dtype == np.dtype("<f4") and not x.flags.writeable
        assert x.tobytes() == views[i][clip["start"] : clip["end"]].tobytes()
        assert not np.shares_memory(x, views[i])
        assert sha(x) == inv["wave_sha256"][key]
        with pytest.raises(ValueError):
            x.setflags(write=True)
    assert jobs[0][2].tobytes() != slots[7][1][16 * F : 64 * F].tobytes()
    assert not cases[label(640)]["request"]
    assert cases[label(640)]["control"] == cases[label(640)]["family"]
    assert inv["schedule_sha256"] == sha(
        encode([(k, a, sha(x), x.size) for k, a, x in jobs])
    )
    assert inv["cases_sha256"] == sha(encode(list(cases.items())))
    assert inv["first_clips_sha256"] == sha(encode(list(clips.items())))
    assert inv["production_authorized_by_report"] is False
    raw = encode(inv)
    assert b"synthetic-sentinel" not in raw and b'"text"' not in raw
    assert str(study[0]).encode() not in raw
    assert encode(lab.load(*study)[-1]) == raw


def test_labels_use_original_sources_and_marks_without_synthesis_order(study, trial):
    cases = lab.load(*study)[0]
    for i in trial[3]:
        source, _, marks = trial[0][i]
        item = cases[label(i)]
        assert item["slot"] == i and item["id"] == label(i)
        assert item["source_id"] == source["id"]
        assert item["room"] == "escritorio" and "native_order" not in item
        assert item["schema"] == "nexa-synthetic-v1"
        assert item["initial"] == lab._policy(source)["initial"]
        assert item["named"] == (lab.measure.words(source["text"])[:1] == ["nexa"])
        assert item["action"] == bool(lab.measure.expected_posts(source["expected"]))
        for field in (
            "split",
            "voice",
            "family",
            "expected",
            "text",
            "request",
            "cohort",
            "goal",
            "seed",
        ):
            assert item[field] == source[field]
        for field in (
            "samples",
            "profile",
            "onset",
            "end",
            "active_onset",
            "active_end",
        ):
            assert item[field] == marks[field]


@pytest.mark.parametrize("arm", ["noisy", "enhance"])
def test_rebind_arm_and_preserve_job_keys(study, monkeypatch, arm):
    root, clean, _ = study
    original = lab.s.adapter.verified

    def verified(path, suite, name, baseline, filtered):
        assert name == arm
        return original(path, suite, clean, baseline, filtered)

    monkeypatch.setattr(lab.s.adapter, "verified", verified)
    for ending in ("", "-capture"):
        (root / ("ss98-vd86-clean" + ending)).rename(
            root / (f"ss98-vd86-{arm}" + ending)
        )
    pins = [
        sha((root / f"ss98-vd86-{arm}-capture/{k}.jsonl").read_bytes())
        for k in ("forward", "reverse")
    ]
    pin = lab.s.evaluate(root, "vd86", arm, lab.BASE, receipt.B, pins)
    _, clips, jobs, inv = lab.load(root, arm, pin)
    assert inv["arm"] == arm and inv["anchor"] == pin
    assert [(k, a) for k, a, _ in jobs] == [(k, arm) for k in clips]


@pytest.mark.parametrize("arm", ["native", "Clean", None, True, "../clean"])
def test_reject_noncanonical_arm_without_opening_files(tmp_path, arm):
    with pytest.raises(Invalid, match="^ss132i_arm$"):
        lab.load(tmp_path, arm, receipt.B)


@pytest.mark.parametrize(
    "mutation",
    [
        "baseline",
        "arm",
        "suite",
        "swapped",
        "duplicate",
        "added",
        "production",
        "omitted",
        "miscounted",
        "off_grid",
        "pin",
        "invalid",
    ],
)
def test_tampered_summary_even_with_recomputed_hash(study, mutation):
    root, name, pin = study
    path = root / "ss98-vd86-clean-measure/summary.json"
    obj = json.loads(path.read_bytes())
    changes = obj["result"]["groups"]["all"]["transitions"]["published"]
    streams = obj["inputs"]["streams"]
    if mutation == "baseline":
        obj["inputs"]["baseline"] = receipt.B
    elif mutation == "arm":
        obj["arm"] = "noisy"
    elif mutation == "suite":
        obj["suite"] = "ba1"
    elif mutation == "swapped":
        streams["forward"], streams["reverse"] = streams["reverse"], streams["forward"]
    elif mutation == "duplicate":
        streams["reverse"] = streams["forward"]
    elif mutation == "added":
        streams["other"] = receipt.C
    elif mutation == "production":
        obj["production_authorized_by_report"] = 0
    elif mutation == "omitted":
        del obj["inputs"]
    elif mutation == "miscounted":
        changes["gained"] -= 1
    elif mutation == "off_grid":
        changes["gained_positions"][0] = 0
    raw = encode(obj)
    path.write_bytes(raw)
    seal = {"pin": receipt.C, "invalid": pin.upper()}.get(mutation, sha(raw))
    with pytest.raises(Invalid):
        lab.load(root, name, seal)


def test_replaced_summary_between_checks_is_rejected(study, monkeypatch):
    path = study[0] / "ss98-vd86-clean-measure/summary.json"
    verified = lab.s.verified

    def swap(*args, **kwargs):
        result = verified(*args, **kwargs)
        data = path.read_bytes()
        path.rename(path.parent.parent / "previous")
        lab.s.store.publish(path, data)
        return result

    monkeypatch.setattr(lab.s, "verified", swap)
    with pytest.raises(Invalid, match="^ss132i_changed$"):
        lab.load(*study)


@pytest.mark.parametrize(
    "bad",
    [
        "native_order",
        "source",
        "view",
        "mutable",
        "hole",
        "missing",
        "second",
        "lower",
        "upper",
        "filtered_order",
        "reverse",
        "identity",
    ],
)
def test_reject_mismatch_between_waves_and_both_orders(study, trial, bad):
    root, name, seal = study
    slots, events, views, _ = trial
    if bad == "native_order":
        events[12], events[13] = events[13], events[12]
    elif bad == "source":
        slots[12], slots[13] = slots[13], slots[12]
    elif bad == "view":
        views[12], views[13] = views[13], views[12]
    elif bad == "mutable":
        views[12] = views[12].copy()
    elif bad == "hole":
        events[0] = events[7]
    elif bad == "missing":
        views[7] = None
    else:
        path = root / "ss98-vd86-clean-capture"
        path /= "reverse.jsonl" if bad == "reverse" else "forward.jsonl"
        lines = [json.loads(x) for x in path.read_bytes().splitlines()]
        indexed = {e["id"]: e for e in lines}
        if bad == "second":
            indexed[lab.s.cross.label(7)]["clips"][1]["rms"] = 0.3
        elif bad == "lower":
            indexed[lab.s.cross.label(13)]["clips"][0]["end"] -= F
        elif bad == "upper":
            indexed[lab.s.cross.label(12)]["clips"][0]["end"] += 1
        elif bad == "filtered_order":
            lines[0], lines[1] = lines[1], lines[0]
        elif bad == "reverse":
            indexed[lab.s.cross.label(516)]["clips"][0]["leading_speech_cut"] = True
        elif bad == "identity":
            indexed[lab.s.cross.label(12)]["sha256"] = events[12]["sha256"]
        raw = b"".join(encode(x) for x in lines)
        path.write_bytes(raw)
        # Also update both public digests so the event validator must run.
        proof = root / "ss98-vd86-clean-measure/summary.json"
        obj = json.loads(proof.read_bytes())
        obj["inputs"]["streams"][path.stem] = sha(raw)
        proof.write_bytes(encode(obj))
        seal = sha(encode(obj))
    with pytest.raises(Invalid):
        lab.load(root, name, seal)


def test_wrong_fixed_hole_mask_preserving_total(study, monkeypatch):
    holes = set(lab.HOLES)
    monkeypatch.setattr(lab, "HOLES", tuple(sorted((holes - {0}) | {4})))
    with pytest.raises(Invalid, match="^ss132i_position$"):
        lab.load(*study)


def test_all_policy_sources_and_eight_holes_with_no_extra_delivery(vd86):
    # Test the selection step at the actual grid size. Share one immutable
    # placeholder at this layer instead of allocating 1528 independent signals.
    (template, events) = vd86
    _, marks, x = template[12]
    slots, native, views, rows = [], [], [], []
    for source in lab.fresh.matrix.cases():
        for profile in ("near", "far", "overlap", "music"):
            i = len(slots)
            available = i not in lab.HOLES
            view = x if available else None
            slots.append((source, view, dict(marks, slot=i, profile=profile)))
            views.append(view)
            native.append(dict(events[12], id=label(i)) if available else None)
            rows.append(
                dict(events[12], id=lab.s.cross.label(i)) if available else None
            )
    cases, clips, jobs, flags, publications = lab._select(
        "noisy", slots, native, views, rows
    )
    assert list(cases) == [label(i) for i in range(1536) if i not in lab.HOLES]
    assert len(cases) == len(flags) == len(publications) == 1528
    assert sum(c["request"] for c in cases.values()) == 768
    assert not clips and not jobs and not any(publications.values())
    assert cases[label(1535)]["profile"] == "music"
