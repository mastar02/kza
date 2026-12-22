"""HF212-B. Exercise HF211 provenance through the last gate before decoding."""

import numpy as np
import pytest

import dsp_speech as run
from experiment import Invalid
from hybrid_run import encode, sha
import test_dsp_windows as windows
import voice_design_matrix as matrix

grid = windows.grid
trial = windows.trial
INDEX = "hf204-dsp/index.json"
SELECTION = "hf208-dsp-recovery/summary.json"
REFERENCE = "ft97-vd54/summary.json"
FLAGS = dict(
    synthetic_only=True,
    independent_validation=False,
    physical_actions_measured=False,
    production_authorized_by_report=False,
)


def _publish(path, body):
    path.parent.mkdir(mode=0o700, exist_ok=True)
    path.write_bytes(body)
    path.chmod(0o600)
    return sha(body)


@pytest.fixture
def selection(trial, monkeypatch):
    root, rows, entries, expected = trial
    # Reuse one actual synthetic native wave across VD54. Only the two
    # offered positions need the other files from the HF211-B fixture.
    wav = (root / "hf204-dsp/forward/blind-hf204-0000.wav").read_bytes()
    wave = np.frombuffer(windows.vd._decode(wav[44:]).tobytes(), dtype="<f4")
    wav_pin, pcm_pin = sha(wav), sha(wav[44:])
    for j, row in enumerate(rows):
        if row["source"] == "native":
            row["waves"]["raw"] = wav_pin
            entries[j * 5].update(sha256=wav_pin, pcm_sha256=pcm_pin)
    cases = matrix.cases()
    slots = []
    for i in range(240):
        marks = dict(
            rows[0]["marks"],
            profile=("near", "far")[i % 2],
            sha256=wav_pin,
            pcm_sha256=pcm_pin,
        )
        absent = i in (90, 91, 144, 145)
        slots.append(
            (cases[i // 2], None if absent else wave, None if absent else marks)
        )

    activity = {
        f"vd54-adapter-{o}.jsonl": sha(o.encode()) for o in ("forward", "reverse")
    }
    reference = dict(seal=sha(b"vd54"), activity=activity)
    pin = _publish(root / REFERENCE, encode(reference))
    monkeypatch.setitem(run.resume.cs.BASELINES, "vd54", pin)

    def verified(where, suite, seal, files, verify):
        assert (where, suite, seal, files, verify) == (
            root,
            "vd54",
            reference["seal"],
            list(activity.values()),
            pin,
        )
        return slots, [None] * 240, [None] * 240, reference

    def forbidden(*args, **kwargs):
        pytest.fail("unexpected decode or router")

    monkeypatch.setattr(run.resume.ft97, "verified", verified)
    monkeypatch.setattr(run.lp, "_source", lambda *_: (1, {}))
    monkeypatch.setattr(run.lp.cpu, "_traverse", forbidden)
    monkeypatch.setattr(run.lp.cpu, "_read", forbidden)
    monkeypatch.setattr(run.lp.fixture.prior.link, "inspect", forbidden)
    lengths = [(k, len(raw) // 4) for k, raw in expected.items()]
    bank = dict(recipe=FLAGS.copy(), rows=entries)
    source = dict(
        schema="nexa-synthetic-hf208-v1",
        source=sha(b"synthetic HF204 measurement"),
        views=["raw", "web1", "sp12"],
        policies=["web1", "sp12", "both"],
        repeated=True,
        native_output=False,
        asr_measured=False,
        distinct=len(expected),
        samples=sum(n for _, n in lengths),
        sequence_sha256=sha(encode(lengths)),
        rows=rows,
        **FLAGS,
    )
    monkeypatch.setattr(run, "MEASURE", source["source"])
    monkeypatch.setattr(run, "INDEX", _publish(root / INDEX, encode(bank)))
    monkeypatch.setattr(run, "SELECTION", _publish(root / SELECTION, encode(source)))
    return root, source, bank, slots, expected


def _oracle(source, slots):
    positions = []
    for row, i, profile, split, kinds in (
        (source["rows"][0], 0, "near", "design", ("all", "request", "variant")),
        (source["rows"][-1], 217, "far", "evaluation", ("all", "control")),
    ):
        case, wave, marks = slots[i]
        tags = [
            tag
            for k in kinds
            for tag in (k, f"profile/{profile}/{k}", f"split/{split}/{k}")
        ]
        for policy in ("web1", "sp12", "both"):
            positions.append(
                (
                    row["source"],
                    policy,
                    i,
                    tags,
                    sha(encode(case)),
                    sha(wave.tobytes()),
                    sha(encode(marks)),
                    row["views"][policy],
                )
            )
    return dict(
        offers=6,
        distinct=12,
        positions_sha256=sha(encode(positions)),
        sequence_sha256=source["sequence_sha256"],
    )


def test_closed_grid_retains_reused_windows_and_reference_positions(selection):
    root, source, _, slots, expected = selection
    before = run._snapshot(root, root / "unused", "float32")
    groups, pcm = run._load(root)
    assert list(pcm) == list(expected)
    assert all(
        not x.flags.writeable and x.tobytes() == expected[k] for k, x in pcm.items()
    )
    assert run._grid(groups, pcm) == _oracle(source, slots)
    assert all(not items for items in groups["bed"].values())
    assert before == run._snapshot(root, root / "unused", "float32")


@pytest.mark.parametrize(
    "path",
    [
        INDEX,
        SELECTION,
        REFERENCE,
        "hf204-dsp/forward/blind-hf204-1078.wav",
        "hf204-dsp/reverse/blind-hf204-1078.wav",
    ],
)
def test_intact_external_seals_reject_replacement(selection, path):
    root = selection[0]
    target = root / path
    _publish(target, target.read_bytes() + b" ")
    with pytest.raises(Invalid, match="^ac7_seal$"):
        run._load(root)


@pytest.mark.parametrize(
    "path,field,value",
    [
        (SELECTION, "source", sha(b"other measurement")),
        (SELECTION, "schema", "other"),
        (SELECTION, "views", ["raw", "sp12", "web1"]),
        (SELECTION, "policies", ["sp12", "web1", "both"]),
        (SELECTION, "repeated", 1),
        (SELECTION, "native_output", True),
        (SELECTION, "asr_measured", True),
        *((p, k, not v) for p in (INDEX, SELECTION) for k, v in FLAGS.items()),
        (INDEX, "synthetic_only", 1),
        (SELECTION, "production_authorized_by_report", 0),
    ],
)
def test_resealed_provenance_still_required(selection, monkeypatch, path, field, value):
    root, source, bank, _, _ = selection
    if path == INDEX:
        bank["recipe"][field] = value
        monkeypatch.setattr(run, "INDEX", _publish(root / path, encode(bank)))
    else:
        source[field] = value
        monkeypatch.setattr(run, "SELECTION", _publish(root / path, encode(source)))
    with pytest.raises(Invalid, match="^hf211_provenance$"):
        run._load(root)


@pytest.mark.parametrize("field", ["distinct", "samples", "sequence_sha256"])
def test_resealed_inventory_counts_order_and_duration(selection, monkeypatch, field):
    root, source, _, _, expected = selection
    if field == "sequence_sha256":
        source[field] = sha(
            encode([(k, len(expected[k]) // 4) for k in reversed(expected)])
        )
    else:
        source[field] += 1
    monkeypatch.setattr(run, "SELECTION", _publish(root / SELECTION, encode(source)))
    with pytest.raises(Invalid, match="^hf211_inventory$"):
        run._load(root)


@pytest.mark.parametrize(
    "field,code",
    [
        ("count", "cr192_replay"),
        ("wave", "hf211_reference"),
        ("sha256", "hf211_reference"),
        ("onset", "hf211_reference"),
        ("profile", "ft97_group"),
    ],
)
def test_reference_checks_even_unoffered_slot(selection, field, code):
    root, _, _, slots, _ = selection
    case, _, marks = slots[216]
    if field == "count":
        slots.pop()
    elif field == "wave":
        slots[216] = case, None, marks
    else:
        marks[field] = {
            "sha256": sha(b"other"),
            "onset": marks["onset"] + 1,
            "profile": "far",
        }[field]
    with pytest.raises(Invalid, match=f"^{code}$"):
        run._load(root)


@pytest.mark.parametrize(
    "change,code",
    [
        ("extra", "hf211_distinct"),
        ("missing", "hf211_pcm"),
        ("writable", "wt102_pcm"),
        ("nan", "wt102_pcm"),
        ("alignment", "hf211_alignment"),
        ("duplicate", "hf211_slot"),
    ],
)
def test_grid_rechecks_signal_and_join(selection, change, code):
    groups, pcm = run._load(selection[0])
    key = next(reversed(pcm))
    if change == "extra":
        pcm[sha(bytes(4))] = np.frombuffer(bytes(4), dtype="<f4")
    elif change == "missing":
        del pcm[key]
    elif change == "writable":
        pcm[key] = pcm[key].copy()
    elif change == "nan":
        raw = np.full(pcm.pop(key).size, np.nan, dtype="<f4").tobytes()
        # Keep the digest and every reference consistent to isolate sample quality.
        replacement = sha(raw)
        pcm[replacement] = np.frombuffer(raw, dtype="<f4")
        for items in groups["fan"].values():
            part = items[0][-1]["sp12"]
            assert part["key"] == key
            part["key"] = replacement
    elif change == "alignment":
        part = groups["fan"]["both"][0][-1]["sp12"]
        part["start"] -= 1280
        part["end"] -= 1280
    else:
        groups["fan"]["both"] *= 2
    with pytest.raises(Invalid, match=f"^{code}$"):
        run._grid(groups, pcm)


@pytest.mark.parametrize("field", ["case", "wave", "marks"])
def test_grid_pin_blocks_reference_drift_before_any_decoder(
    selection, monkeypatch, field
):
    root, source, _, slots, _ = selection
    monkeypatch.setattr(run, "GRID", sha(encode(_oracle(source, slots))))
    case, wave, marks = slots[217]
    if field == "case":
        case["text"] = "synthetic label change"
    elif field == "wave":
        slots[217] = case, np.frombuffer(wave[::-1].tobytes(), dtype="<f4"), marks
    else:
        marks["pcm_sha256"] = sha(b"other reference")
    with pytest.raises(Invalid, match="^hf211_grid$"):
        run.run(root, root / "unused", "float32")
    assert not (root / "hf211-float32").exists()


@pytest.mark.parametrize(
    "path,name,code",
    [(INDEX, "INDEX", "hf211_bank"), (SELECTION, "SELECTION", "hf211_selection")],
)
def test_resealed_duplicate_key_is_not_canonical(
    selection, monkeypatch, path, name, code
):
    target = selection[0] / path
    body = target.read_bytes().replace(b"{", b'{"rows":[],', 1)
    monkeypatch.setattr(run, name, _publish(target, body))
    with pytest.raises(Invalid, match=f"^{code}$"):
        run._load(selection[0])
