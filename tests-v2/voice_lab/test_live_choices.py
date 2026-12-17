"""BA14-M. File seals, causal attribution and crop identity without ASR or Brain."""

from copy import deepcopy

import pytest

import live_choices as lab
import test_bridge_admission as ba1
from experiment import Invalid
from hybrid_run import encode
from test_bridge_preflight import put

banks = ba1.banks


def _seal(root, banks, monkeypatch):
    """Only the six BA1 input files per bank exist. Never write receipts."""
    inputs, pins = {}, {}
    for split, bank in banks.items():
        name = f"{split}/manifest.jsonl"
        pins[name] = put(root, name, b"".join(map(encode, bank["manifest"].values())))
        monkeypatch.setitem(lab.native.binder.BANKS, split, pins[name])
        for name, rows in (
            (f"rc26proof1-{split}/cases.jsonl", bank["cases"]),
            (f"rc25pre2-h90-{split}/capture.jsonl", bank["h90"]),
            (f"rc25pre2-cur-{split}/capture.jsonl", bank["current"]["capture"]),
            (f"rc26br2-{split}/capture.jsonl", bank["subordinate"]["capture"]),
            (f"rc26rb1/cur-{split}/reads.jsonl", bank["current"]["reads"]),
            (f"rc26asr2-{split}/reads.jsonl", bank["subordinate"]["reads"]),
        ):
            inputs[name] = put(root, name, b"".join(map(encode, rows.values())))

    result = dict(
        schema="nexa-synthetic-bridge-admission-v1",
        production_authorized_by_report=False,
    )
    pins.update(inputs)
    inputs["must-not-open/receipts.jsonl"] = "0" * 64
    pins[lab.SUMMARY] = put(
        root, lab.SUMMARY, encode(dict(inputs=inputs, result=result))
    )
    monkeypatch.setattr(lab.front, "SUMMARY", pins[lab.SUMMARY])

    # The production bank validator checks WAV files too. This fixture has
    # only miniature manifests. Keep the real manifest pin and all BA1 checks.
    def validate(folder):
        path = folder / "manifest.jsonl"
        return lab.src.mapping(path.read_bytes()), dict(
            split=folder.name, manifest_sha256=lab.exp.digest(path)
        )

    monkeypatch.setattr(lab.exp, "validate_bank", validate)
    return pins


@pytest.fixture
def fixture(tmp_path, banks, monkeypatch):
    root = tmp_path.resolve()
    streams = {}
    for split, bank in banks.items():
        original = bank["current"]["capture"]
        observed = bank["subordinate"]["capture"]
        streams[split] = {
            "current": deepcopy(original),
            "observe": deepcopy(observed),
            "veto": deepcopy(observed),
        }
        for arm, events in streams[split].items():
            for key, event in events.items():
                if arm == "veto" and bank["cases"][key]["verified_extra"]:
                    event.update(clips=[], dropped=1)
                for clip in event["clips"]:
                    clip["shadow_ms"] += 99
    return root, streams, _seal(root, banks, monkeypatch)


def test_keeps_exact_asr_rows_in_order_without_sharing_retimed_copies(fixture, banks):
    root, streams, expected = fixture
    # Acquisition drift is accounted for by BA14. It must not forge a new
    # reading or change historical clocks on an otherwise identical crop.
    event = next(iter(streams["tune"]["observe"].values()))
    event["guard"] += 1
    event["trace"][0][2] = event["max_wake_ms"] = 8
    snapshot = deepcopy(streams)
    cases, reads, pins = lab.load(root, streams)
    assert pins == expected and len(pins) == 22
    assert streams == snapshot
    for split, bank in banks.items():
        assert cases[split] == bank["manifest"]
        current = list(bank["current"]["reads"].values())
        sub = list(bank["subordinate"]["reads"].values())
        assert reads[split]["current"] == current
        assert reads[split]["observe"] == sub
        assert reads[split]["veto"] == sub[:1]
        assert current[0]["shadow_ms"] != sub[0]["shadow_ms"]
        reads[split]["observe"][0]["reads"][0]["text"] = "changed copy"
        assert reads[split]["veto"] == sub[:1]


def test_full_synthetic_grid_never_shifts_readings_over_withdrawn_slots(
    tmp_path, monkeypatch
):
    root = tmp_path.resolve()
    data = {split: ba1.bundle(split, small=False) for split in lab.ba1.GRID}
    _seal(root, data, monkeypatch)
    streams, expected = {}, {}
    proposals = 0
    for split, bank in data.items():
        observe = bank["subordinate"]["capture"]
        veto = observe.copy()
        expected[split] = []
        for key, event in observe.items():
            # Alternate omissions across banks, unrelated to transcript or label.
            if bank["cases"][key]["verified_extra"]:
                proposals += 1
                if proposals % 2:
                    veto[key] = event | dict(clips=[], dropped=1)
                    continue
            if event["clips"]:
                expected[split].append(bank["subordinate"]["reads"][key, 0])
        streams[split] = dict(
            current=bank["current"]["capture"], observe=observe, veto=veto
        )
    cases, reads, _ = lab.load(root, streams)
    assert sum(map(len, cases.values())) == 1204
    assert proposals == 117
    assert [
        sum(len(group[arm]) for group in reads.values())
        for arm in ("current", "observe", "veto")
    ] == [312, 429, 370]
    assert all(reads[split]["veto"] == expected[split] for split in cases)


def test_keep_a_partial_crop_and_empty_read_exactly(fixture, banks, monkeypatch):
    root, streams, _ = fixture
    bank = banks["tune"]
    key = next(iter(bank["manifest"]))
    bank["manifest"][key]["onset"] = 1
    for arm in lab.ba1.ARMS:
        bank[arm]["reads"][key, 0]["reads"][0]["text"] = ""
    _seal(root, banks, monkeypatch)
    cases, reads, _ = lab.load(root, streams)
    for arm, events in streams["tune"].items():
        assert events[key]["clips"][0]["start"] > cases["tune"][key]["onset"]
        assert reads["tune"][arm][0]["reads"][0]["text"] == ""


@pytest.mark.parametrize(
    "change",
    [
        {"command_tail": "continued"},
        {"solo": False},
        {"kind": 5},
        {"score": 0.7},
        {"rms": 0.11},
        {"leading_speech_cut": True},
        {"shadow": "different"},
        {"shadow_ms": False},
        {"shadow_ms": 2**32},
        {"end": 54 * 1280},
        {"start": 9 * 1280, "end": 56 * 1280},
    ],
)
def test_one_changed_clip_even_at_equal_length_rejects_the_whole_batch(fixture, change):
    root, streams, _ = fixture
    event = next(iter(streams["holdout"]["veto"].values()))
    event["clips"][0].update(change)
    with pytest.raises(Invalid, match="^(bad_clip|live_choices_clip)$"):
        lab.load(root, streams)


@pytest.mark.parametrize(
    "fault",
    [
        "new",
        "wrong_arm",
        "duplicate",
        "identity",
        "sha",
        "order",
        "missing",
        "incomplete",
        "arm",
        "bank",
    ],
)
def test_no_matching_by_text_duration_or_position_alone(fixture, fault):
    root, streams, _ = fixture
    group = streams["holdout"]
    events = group["current"]
    first, second, *_, last = events
    if fault == "new":
        events[last].update(selected=1, detected=1, clips=events[first]["clips"])
    elif fault == "wrong_arm":
        events[second] = group["observe"][second]
    elif fault == "duplicate":
        events[first].update(selected=2, detected=2, clips=events[first]["clips"] * 2)
    elif fault == "identity":
        events[last]["id"] = first
    elif fault == "sha":
        events[first]["sha256"] = events[last]["sha256"]
    elif fault == "order":
        events[first] = events.pop(first)
    elif fault == "missing":
        del events[last]
    elif fault == "incomplete":
        del events[first]["clips"][0]["command_tail"]
    elif fault == "arm":
        del group["veto"]
    else:
        del streams["guard"]
    with pytest.raises(Invalid):
        lab.load(root, streams)


@pytest.mark.parametrize(
    "name",
    [
        lab.SUMMARY,
        "guard/manifest.jsonl",
        "rc26proof1-holdout/cases.jsonl",
        "rc25pre2-h90-tune/capture.jsonl",
        "rc25pre2-cur-guard/capture.jsonl",
        "rc26br2-tune/capture.jsonl",
        "rc26rb1/cur-guard/reads.jsonl",
        "rc26asr2-holdout/reads.jsonl",
    ],
)
def test_frozen_files_cannot_be_reencoded_even_if_the_content_matches(fixture, name):
    root, streams, _ = fixture
    path = root / name
    path.write_bytes(b" " + path.read_bytes())
    with pytest.raises(Invalid, match="^(identity|unregistered_bank)$"):
        lab.load(root, streams)


@pytest.mark.parametrize(
    ("fault", "code"),
    [
        ("proof", "unproved_publication"),
        ("missing", "wrong_clip_order"),
        ("samples", "wrong_turbo_clip"),
        ("shadow", "wrong_turbo_clip"),
        ("model", "bad_turbo_read"),
        ("reread", "ordinary_read_changed"),
    ],
)
def test_even_authenticated_sources_must_pass_ba1_before_any_selection(
    fixture, banks, monkeypatch, fault, code
):
    root, streams, _ = fixture
    bank = banks["tune"]
    reads = bank["subordinate"]["reads"]
    first, second, *_ = reads
    if fault == "proof":
        bank["cases"][second[0]]["verified_extra"] = False
    elif fault == "missing":
        del reads[second]
    elif fault == "samples":
        reads[second]["samples"] -= 1
    elif fault == "shadow":
        reads[second]["shadow"] += " "
    elif fault == "model":
        reads[second]["reads"][1]["model_id"] = "unregistered"
    else:
        reads[first]["reads"][1]["avg_logprob"] -= 0.01
    _seal(root, banks, monkeypatch)
    with pytest.raises(Invalid, match=f"^{code}$"):
        lab.load(root, streams)
