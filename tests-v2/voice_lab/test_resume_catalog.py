"""Small label-free CR195 inventory doubles, no checkpoint or audio files."""

from dataclasses import replace

import numpy as np
import pytest

from experiment import Invalid
from hybrid_run import encode
import resume_catalog as lab
import resume_counts
from test_resume_run import record


def batch(roles):
    result = []
    for i, (request, published) in enumerate(roles):
        slot, event, activity = record()
        case, wave, marks = slot
        case.update(
            text="Nexa apaga la luz" if request else "no",
            expected="test",
            goal="f02" if request else None,
            cohort="reference" if request else "control",
            request=request,
        )
        marks["profile"] = ("near", "far")[i % 2]
        wave.flags.writeable = False
        if published:
            event["clips"].append({})
        result.append((slot, event, activity))
    return tuple(list(rows) for rows in zip(*result, strict=True))


@pytest.fixture
def grid(monkeypatch):
    data = batch(((True, False), (False, False), (True, True)))
    monkeypatch.setattr(lab, "EXPECTED", {"vd54": (1, 1, 0)})
    monkeypatch.setattr(lab, "PINS", {"vd54": "0" * 64})
    monkeypatch.setattr(lab.base.ft97, "COUNTS", {"vd54": 3})
    pcm = {}
    records = lab._population("vd54", data, pcm)
    return data, pcm, records


def test_positions_share_pcm_without_sharing_labels(grid):
    _, pcm, items = grid
    sig = lab.fingerprint({"vd54": items}, pcm)
    assert sig["selected"] == {"vd54": [0, 1]} and sig["unique"] == len(pcm) == 2
    assert sig["samples"] == 14 * lab.base.voice.FRAME
    assert "off_literal" in items[0].groups and "control" in items[1].groups
    assert items[0].parts == items[1].parts
    assert items[0].parts["retain"] == items[0].parts["resume"]
    assert items[0].parts["retain"]["end"] - items[0].parts["pause"]["end"] == 2560
    assert all(not wave.flags.writeable for wave in pcm.values())


def test_empty_read_and_absent_cut_keep_all_reference_words(grid):
    _, pcm, items = grid
    column = {key: ("", True) for key in pcm}
    observed = tuple(lab.observe(item, column, {}) for item in items)
    out = resume_counts.report(observed)["groups"]["all"]
    assert out["pause"]["empty"] == 2 and out["pause"]["partial"] == 2
    assert out["retain"]["full"] == 2
    assert out["resume"]["reference_words"] == out["resume"]["word_errors"] == 5
    absent = replace(items[0], parts=dict.fromkeys(lab.VIEWS))
    missed = resume_counts.report((lab.observe(absent, {}, {}),))["groups"]["request"]
    assert missed["pause"]["missing"] == 1
    assert missed["retain"]["unpublished"] == 1
    assert missed["resume"]["word_errors"] == 4


@pytest.mark.parametrize("suite", ["vd54", "ba1", "vd86"])
def test_published_never_included_and_transfer_requires_change(suite):
    for published in (False, True):
        for changed in (False, True):
            assert not lab._eligible(suite, False, published, changed)
            assert lab._eligible(suite, True, published, changed) is (
                not published and (suite == "vd54" or changed)
            )


@pytest.mark.parametrize(
    "bad", ["part", "slot", "order", "count", "dict", "groups", "views", "wave"]
)
def test_mismatched_slots_or_dictionary(grid, bad):
    _, pcm, rows = grid
    x, y = rows
    if bad == "part":
        y.parts["retain"]["end"] -= 1
    if bad == "slot":
        rows = x, replace(y, slot=True)
    if bad == "order":
        rows = y, x
    if bad == "count":
        rows = (x,)
    if bad == "dict":
        pcm = dict(reversed(pcm.items()))
    if bad == "groups":
        rows = x, replace(y, groups=x.groups)
    if bad == "views":
        y.parts["extra"] = None
    if bad == "wave":
        y.source[1].flags.writeable = True
    with pytest.raises(Invalid):
        lab.fingerprint({"vd54": rows}, pcm)


def test_same_pcm_does_not_hide_a_published_case(grid):
    data, _, _ = grid
    data[1][0]["clips"] = [{}]
    with pytest.raises(Invalid, match="^cr195_population$"):
        lab._population("vd54", data, {})


@pytest.mark.parametrize(
    "bad", [None, "reader", "geometry", "suite", "mode", "baseline"]
)
def test_rebuild_rejects_modified_synthetic_control(grid, tmp_path, monkeypatch, bad):
    data, pcm, items = grid
    source = dict(reader=lab.base.cs.READER, runner=lab.ORIGINAL, plan=lab.base.PLAN)
    monkeypatch.setattr(lab.base, "_inventory", lambda root, suite: data)
    original = lab.base._report(tmp_path, "vd54", source)
    row = lab.base.store.record(original, "bad")
    if bad == "reader":
        row["source"]["reader"] = "f" * 40
    if bad == "geometry":
        row["geometry"]["groups"]["all"]["pause"]["delivered"] += 1
    if bad == "suite":
        row["suite"] = "vd86"
    if bad == "mode":
        row["production_authorized_by_report"] = True
    if bad == "baseline":
        row["baseline"] = "b" * 64
    monkeypatch.setattr(lab.base.ft97, "_sealed", lambda path, pin: (None, encode(row)))
    if bad:
        with pytest.raises(Invalid, match="^cr195_geometry$"):
            lab.inventory(tmp_path)
    else:
        _, _, sig = lab.inventory(tmp_path)
        assert sig == lab.fingerprint({"vd54": items}, pcm)


@pytest.mark.parametrize(
    "bad",
    [
        "off_grid",
        "float",
        "not_named",
        "reshape",
        "mutable",
        "uint8",
        "control",
        "delivered",
        "disjoint",
    ],
)
def test_non_overlapping_or_unbound_reference_is_never_counted(grid, bad):
    data, pcm, items = grid
    case, wave, marks = items[0].source
    k = next(iter(pcm))
    if bad == "float":
        marks["samples"] = float(wave.size)
    if bad == "off_grid":
        marks["end"] = True
    if bad == "not_named":
        case["text"] = "Otra palabra"
    if bad == "control":
        case["request"] = False
    if bad == "reshape":
        pcm[k] = pcm[k].reshape(1, -1)
    if bad == "mutable":
        pcm[k] = pcm[k].copy()
    if bad == "uint8":
        pcm[k] = pcm[k].view("|u1")
    if bad == "disjoint":
        marks["onset"], marks["end"] = (
            6 * lab.base.voice.FRAME,
            7 * lab.base.voice.FRAME,
        )
    if bad == "delivered":
        del data[1][0]["clips"]
    with pytest.raises(Invalid):
        if bad == "delivered":
            lab._population("vd54", data, {})
        else:
            lab.fingerprint({"vd54": items}, pcm)


@pytest.mark.parametrize(
    "source,code", [(True, "cr195_interval"), (False, "wt102_pcm")]
)
@pytest.mark.parametrize("metadata", [{}, {"synthetic": True}])
def test_fingerprint_rejects_dtype_metadata_alone(grid, source, code, metadata):
    data, pcm, items = grid
    baseline = lab.fingerprint({"vd54": items}, pcm)
    case, wave, marks = items[0].source
    key = next(iter(pcm))
    original = wave if source else pcm[key]
    plain = original.view(np.dtype("<f4"))
    tagged = original.view(np.dtype("<f4", metadata=metadata))
    assert plain.base is tagged.base and not plain.flags.owndata
    assert not tagged.flags.owndata and plain.dtype.metadata is None
    if source:
        data[0][0] = (case, plain, marks)
        lab._population("vd54", data, {})
        items = (replace(items[0], source=data[0][0]), *items[1:])
    else:
        pcm[key] = plain
    assert lab.fingerprint({"vd54": items}, pcm) == baseline
    # NumPy dtype equality ignores metadata. Keep even the sample bytes unchanged.
    assert tagged.dtype.str == original.dtype.str == "<f4"
    assert original.dtype.metadata is None and tagged.dtype.metadata == metadata
    assert tagged.shape == original.shape and tagged.strides == original.strides
    assert not tagged.flags.writeable and np.shares_memory(original, tagged)
    assert tagged.tobytes() == original.tobytes()
    if source:
        data[0][0] = (case, tagged, marks)
        with pytest.raises(Invalid, match="^cr195_immutable$"):
            lab._population("vd54", data, {})
        items = (replace(items[0], source=data[0][0]), *items[1:])
    else:
        pcm[key] = tagged
    with pytest.raises(Invalid, match=f"^{code}$"):
        lab.fingerprint({"vd54": items}, pcm)
