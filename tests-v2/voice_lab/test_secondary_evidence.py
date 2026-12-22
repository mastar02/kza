"""WK366-V. Invented BA1 waves and sealed historical shapes, without inference."""

from copy import deepcopy

import pytest

from experiment import Invalid
from hybrid_run import sha
import secondary_evidence as lab
import test_lost_archive as old

banks = old.banks
batch = old.batch
archive = old.archive


def _readings(data):
    for _, _, _, columns in data.inputs.values():
        for i, (key, reads) in enumerate(columns.items()):
            reads["base"].update(name="base", left_ms=320, right_ms=320, latency_ms=0)
            reads["cohere"].update(latency_ms=1800.125 + i, cpu_ms=1)
            reads["nano"].update(latency_ms=0.25, cpu_ms=0.125, text="")
            data.expected[key]["nano"] = ""


def _load(data):
    return lab.load(data.root, data.entries, data.pcm)


def test_all_banks_preserve_slots_cancellations_metadata_and_unrounded_times(
    tmp_path, monkeypatch
):
    data = {s: old.live.ba1.bundle(s, small=False) for s in lab.live.ba1.GRID}
    b = old._setup(tmp_path.resolve(), data, monkeypatch)
    _readings(b)
    before = deepcopy(b.entries)
    digests = list(b.pcm)
    result = _load(b)
    assert len(b.entries) == 1204 and len(result) == 117
    assert list(result) == [e["key"] for e in b.entries if e["origin"] == "new"]
    assert sum(e["key"] in result and e["cohort"] == "control" for e in b.entries) == 60
    assert any(e["outcome"] == "cancelled" and e["clip"] in b.pcm for e in b.entries)
    for _, events, _, columns in b.inputs.values():
        for i, (key, reads) in enumerate(columns.items()):
            original = next(e for e in events if e["id"] == key)["clips"][0]
            row = result[key]
            assert row.keys() == {"clip", "witnesses"}
            assert row["clip"] == original and row["clip"] is not original
            assert (
                row["clip"].keys() == lab.live.native.CLIP
                and original["shadow_ms"] != 0
            )
            assert list(row["witnesses"]) == ["parakeet", "cohere", "nano"]
            assert row["witnesses"] == dict(
                parakeet=dict(text=original["shadow"], latency_ms=0),
                cohere=dict(text=reads["cohere"]["text"], latency_ms=1800.125 + i),
                nano=dict(text="", latency_ms=0.25),
            )
            row["clip"]["shadow"] = "changed"
            row["witnesses"]["cohere"]["text"] = "changed"
            assert original["shadow"] == reads["base"]["text"]
            assert reads["cohere"]["text"] == b.expected[key]["cohere"]
    assert b.entries == before and digests == list(b.pcm)
    assert all(not x.flags.writeable and sha(x) == k for k, x in b.pcm.items())


def test_real_sv1_reader_with_synthetic_vp2_receipt(archive):
    _, events, _, cols = lab.sv.load(archive.root, archive.split)
    clip = events[-1]["clips"][0]
    reads = cols[archive.key]
    archived = {k: reads[k]["text"] for k in lab.sv.ENGINES}
    result = lab._witnesses(clip, reads, archived)
    assert result["parakeet"] == dict(
        text=clip["shadow"], latency_ms=reads["base"]["latency_ms"]
    )
    assert result["nano"] == dict(text="", latency_ms=2.5)
    assert result["cohere"] == dict(text=" ¡cohere! ", latency_ms=2.5)


@pytest.fixture
def reopened(batch, monkeypatch):
    """The verified WK314 pass sees unmodified SV1 data. Change only the reopen."""
    _readings(batch)
    altered = deepcopy(batch.inputs["tune"])
    original = lab.sv.load
    seen = set()

    def reopen(root, split):
        if split == "tune" and split in seen:
            return altered
        seen.add(split)
        return original(root, split)

    monkeypatch.setattr(lab.sv, "load", reopen)
    return altered


@pytest.mark.parametrize(
    "fault,code",
    [
        ("missing", "wk366_order"),
        ("duplicate", "wk366_order"),
        ("order", "wk366_order"),
        ("variants", "wk366_order"),
        ("reference", "wk366_position"),
        ("wave", "bad_capture"),
        ("dropped", "wk366_dispatch"),
        ("multiple", "wk366_dispatch"),
        ("changed_rms", "wk366_clip"),
        ("end", "wk366_clip"),
        ("shadow_ms", "bad_clip"),
        ("cut", "wk366_clip"),
        ("missing_column", "wk366_columns"),
        ("swapped", "wk366_columns"),
        ("substituted", "wk366_base"),
        ("other_path", "wk366_base"),
        ("padding", "wk366_base"),
        ("absent", "wk366_evidence"),
    ],
)
def test_crossed_reopen_does_not_bypass_archive(batch, reopened, fault, code):
    cases, events, _, columns = reopened
    key, other = list(columns)[:2]
    event = events[1]
    assert event["id"] == key
    clip = event["clips"][0]
    reads = columns[key]
    if fault == "missing":
        events.pop()
    elif fault == "duplicate":
        events[2] = events[1]
    elif fault == "order":
        events.reverse()
    elif fault == "variants":
        columns[key] = columns.pop(key)
    elif fault == "reference":
        cases[key]["text"] = "changed"
    elif fault == "wave":
        event["sha256"] = "0" * 64
    elif fault == "dropped":
        event["dropped"] = 1
    elif fault == "multiple":
        event.update(selected=2, detected=2, clips=[clip, clip])
    elif fault == "changed_rms":
        clip["rms"] += 0.01
    elif fault == "end":
        clip["end"] -= 1280
    elif fault == "shadow_ms":
        clip["shadow_ms"] = 2**32
    elif fault == "cut":
        clip["leading_speech_cut"] = True
    elif fault == "missing_column":
        del reads["nano"]
    elif fault == "swapped":
        reads["cohere"] = columns[other]["cohere"]
    elif fault == "substituted":
        reads["base"]["text"] += "!"
    elif fault == "other_path":
        reads["base"]["name"] = "repeat"
    elif fault == "padding":
        reads["base"]["right_ms"] = 360
    else:
        del reads["nano"]["latency_ms"]
    with pytest.raises(Invalid, match=f"^{code}$"):
        _load(batch)


@pytest.mark.parametrize("name", ["base", "cohere", "nano"])
@pytest.mark.parametrize("ms", [False, None, -0.1, float("nan"), float("inf"), "0.1"])
def test_witness_clock_is_required_per_reader(batch, reopened, name, ms):
    next(iter(reopened[3].values()))[name]["latency_ms"] = ms
    with pytest.raises(Invalid, match="^wk366_read$"):
        _load(batch)


@pytest.mark.parametrize("name", ["cohere", "nano"])
def test_zero_is_only_a_legal_parakeet_latency(batch, reopened, name):
    next(iter(reopened[3].values()))[name]["latency_ms"] = 0
    with pytest.raises(Invalid, match="^wk366_read$"):
        _load(batch)


def test_cancelled_cannot_be_promoted_from_a_kind_five_clip(batch, reopened):
    next(r for r in batch.entries if r["origin"] == "new")["outcome"] = "cancelled"
    with pytest.raises(Invalid, match="^wk366_dispatch$"):
        _load(batch)


def test_partial_test_banks_are_not_a_complete_panel(batch):
    _readings(batch)
    with pytest.raises(Invalid, match="^wk366_inventory$"):
        _load(batch)


def test_h90_alone_cannot_fill_a_cancellation_but_late_extras_remain(batch):
    _readings(batch)
    _, events, _, columns = batch.inputs["tune"]
    rows = [r for r in batch.entries if r["split"] == "tune"]
    prior = batch.summary["result"]["rows"]["tune"]
    assert rows[-1]["outcome"] == "cancelled"
    # H90 finds a valid-looking secondary interval even on that final WAV.
    last = rows[-1]
    events[-1] = deepcopy(events[1]) | dict(id=last["key"], sha256=last["wave"])
    columns[last["key"]] = deepcopy(columns[rows[1]["key"]])
    rows[1]["outcome"] = "late"
    rows[2]["outcome"] = "missing_start"
    panel = lab._bank(batch.root, "tune", rows, prior, batch.expected)
    assert list(panel) == [r["key"] for r in rows if r["origin"] == "new"]
    assert last["key"] not in panel


def test_sv1_byte_limit_and_whitespace_are_preserved(batch):
    _readings(batch)
    _, events, _, columns = batch.inputs["tune"]
    key = events[1]["id"]
    clip, reads, archived = events[1]["clips"][0], columns[key], batch.expected[key]
    limit = "á" * 8191 + "  "
    reads["nano"]["text"] = archived["nano"] = limit
    assert lab._witnesses(clip, reads, archived)["nano"]["text"] == limit
    reads["nano"]["text"] = archived["nano"] = limit + "!"
    with pytest.raises(Invalid, match="^wk366_read$"):
        lab._witnesses(clip, reads, archived)
