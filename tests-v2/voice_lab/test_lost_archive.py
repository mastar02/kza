"""WK314-A. Synthetic BA1 cases, literal first reads and independent H90 checks."""

import json
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

import lost_archive as lab
import test_live_choices as live
import test_shadow_inputs as shadow
from experiment import Invalid
from fresh_bank import to_wave
from hybrid_run import encode, sha

banks = live.banks
archive = shadow.archive


def _seal_summary(root, summary, patch):
    pin = live.put(root, lab.live.SUMMARY, encode(summary))
    patch.setattr(lab.live.front, "SUMMARY", pin)


def _setup(root, data, patch):
    """Run the BA1 proof and WAV decoder. Double only SV1's verified return here."""
    rng = np.random.default_rng(314)
    entries, pcm, rows, inputs, expected = [], {}, {}, {}, {}
    for split, bank in data.items():
        rows[split] = []
        variants = {}
        cancelled = False
        sub = bank["subordinate"]
        for key, case in bank["manifest"].items():
            extra = bank["cases"][key]["verified_extra"]
            clips = sub["capture"][key]["clips"]
            origin = "new" if extra else "ordinary" if clips else "unpublished"
            lo = hi = pin = None
            if extra or (origin == "unpublished" and not cancelled):
                cancelled |= not extra
                # Include a P12 closure that never published in each bank.
                lo, hi = 8 * 1280, 55 * 1280
                units = rng.integers(-32768, 32768, case["samples"], dtype="<i2")
                units[lo] = 0
                wave = live.put(root, f"{split}/{key}.wav", to_wave(units.tobytes()))
                for item in (
                    case,
                    bank["cases"][key],
                    bank["h90"][key],
                    bank["current"]["capture"][key],
                    sub["capture"][key],
                ):
                    item["sha256"] = wave
                floats = (units[lo:hi].astype("<f4") * (1 / 32768)).tobytes()
                pin = sha(floats)
                pcm[pin] = np.frombuffer(floats, "<f4")
            if extra:
                read = sub["reads"][key, 0]
                read["sha256"] = case["sha256"]
                first = "" if not expected else f"  {key} sin relleno  "
                read["reads"][0]["text"] = first
                read["reads"][1]["text"] = "con relleno"
                vals = {
                    n: "" if n == "moon" else f" {key} {n} " for n in lab.sv.ENGINES
                }
                variants[key] = {n: dict(text=t) for n, t in vals.items()}
                variants[key]["base"] = dict(text=clips[0]["shadow"])
                expected[key] = dict(turbo=first, **vals)
            cohort = (
                "control"
                if not case["request"]
                else "action"
                if case["action"]
                else "query"
            )
            rows[split].append(
                dict(
                    id=key,
                    bank=split,
                    sha256=case["sha256"],
                    expected=case["expected"],
                    cohort=cohort,
                    origin=origin,
                    clip_sha256=lab.live.proof.signature(clips[0]) if clips else None,
                )
            )
            entries.append(
                dict(
                    key=key,
                    split=split,
                    cohort=cohort,
                    origin=origin,
                    goal=None,
                    missed=False,
                    eligible=False,
                    outcome={
                        "new": "timely",
                        "ordinary": "no_close",
                        "unpublished": "cancelled",
                    }[origin]
                    if pin
                    else "no_close",
                    reference=case["text"],
                    wave=case["sha256"],
                    start=lo,
                    end=hi,
                    clip=pin,
                )
            )
        # This unrelated Turbo is neither the source of 'turbo' nor a vote.
        inputs[split] = deepcopy(
            (
                bank["manifest"],
                list(bank["h90"].values()),
                [dict(text="otra lectura")],
                variants,
            )
        )
    live._seal(root, data, patch)
    summary = json.loads((root / lab.live.SUMMARY).read_bytes())
    summary["result"]["rows"] = rows
    _seal_summary(root, summary, patch)
    patch.setattr(lab.sv, "load", lambda folder, split: inputs[split])
    return SimpleNamespace(
        root=root,
        entries=entries,
        pcm=pcm,
        inputs=inputs,
        summary=summary,
        expected=expected,
    )


@pytest.fixture
def batch(tmp_path, banks, monkeypatch):
    return _setup(tmp_path.resolve(), banks, monkeypatch)


def _run(batch):
    return lab.load(batch.root, batch.entries, batch.pcm)


def test_all_slots_without_substituting_a_padded_or_later_read(tmp_path, monkeypatch):
    data = {split: live.ba1.bundle(split, small=False) for split in lab.live.ba1.GRID}
    b = _setup(tmp_path.resolve(), data, monkeypatch)
    assert len(b.entries) == 1204
    before = deepcopy(b.entries)
    result = _run(b)
    assert len(result) == 117
    assert list(result) == list(b.expected) and result == b.expected
    assert all(list(v) == ["turbo", *lab.sv.ENGINES] for v in result.values())
    assert next(iter(result.values()))["turbo"] == ""
    assert sum(r["cohort"] == "control" and r["key"] in result for r in b.entries) == 60
    assert before == b.entries


def test_real_sv1_binding_including_empty_and_whitespace(archive):
    a = archive
    cases, events, _, variants = lab.sv.load(a.root, a.split)
    key = a.key
    clip = events[-1]["clips"][0]
    read = live.ba1.turbo(cases[key], clip)
    sub = dict(
        capture={key: dict(clips=[clip | dict(shadow_ms=clip["shadow_ms"] + 1)])},
        reads={(key, 0): read},
    )
    row = dict(key=key, start=clip["start"], end=clip["end"], wave=cases[key]["sha256"])
    result = lab._texts(row, sub, events[-1], variants[key])
    assert result == dict(
        turbo=cases[key]["text"],
        **{k: "" if k == "nano" else f" ¡{k}! " for k in lab.sv.ENGINES},
    )
    k, signal, pin = a.basis[2][-1]
    assert k == key and pin == a.phase["pcm_f32le_sha256"]
    lab._crop(a.root, cases[key], row | dict(clip=pin, origin="new"), {pin: signal})


@pytest.mark.parametrize(
    "field,value",
    [
        ("extra", "must not leak"),
        ("wave", "0" * 64),
        ("reference", "other"),
        ("origin", "ordinary"),
        ("cohort", "control"),
        ("eligible", 0),
        ("missed", 1),
        ("key", "other"),
        ("split", "guard"),
        ("goal", "other"),
    ],
)
def test_wrong_position_even_for_ineligible_rows(batch, field, value):
    batch.entries[1][field] = value
    with pytest.raises(Invalid, match="^wk314_position$"):
        _run(batch)


@pytest.mark.parametrize(
    "fault,reason",
    [
        ("missing", "grid"),
        ("swapped", "position"),
        ("duplicate", "position"),
        ("no_pcm", "interval"),
        ("stray_pcm", "inventory"),
        ("no_close", "missing"),
        ("no_clip", "missing"),
        ("float_start", "interval"),
        ("half_frame", "interval"),
        ("boolean", "interval"),
    ],
)
def test_no_partial_inventory(batch, fault, reason):
    rows = batch.entries
    last = rows[-2]
    assert last["origin"] == "new"
    if fault == "missing":
        rows.pop()
    elif fault == "swapped":
        rows[-2], rows[-3] = rows[-3], rows[-2]
    elif fault == "duplicate":
        rows[-1] = last
    elif fault == "no_pcm":
        batch.pcm.pop(last["clip"])
    elif fault == "stray_pcm":
        batch.pcm["a" * 64] = batch.pcm[last["clip"]]
    elif fault == "no_close":
        rows[0].update(start=0)
    elif fault == "no_clip":
        last.update(clip=None, start=None, end=None)
    elif fault == "float_start":
        last["start"] = float(last["start"])
    elif fault == "half_frame":
        last["end"] -= 640
    else:
        last["start"] = False
    with pytest.raises(Invalid, match=f"^wk314_{reason}$"):
        _run(batch)


@pytest.mark.parametrize(
    "fault", ["dtype", "metadata", "shape", "writable", "wrong_hash", "short", "stride"]
)
def test_pcm_contract(batch, fault):
    pin = batch.entries[1]["clip"]
    x = batch.pcm[pin]
    batch.pcm[pin] = {
        "dtype": x.view("<i4"),
        "metadata": x.view(np.dtype("<f4", metadata={"origin": "changed"})),
        "shape": x[:, None],
        "writable": x.copy(),
        "wrong_hash": batch.pcm[batch.entries[2]["clip"]],
        "short": x[:-1],
        "stride": x[::-1],
    }[fault]
    with pytest.raises(Invalid, match="^wk314_float$"):
        _run(batch)


@pytest.mark.parametrize("index", [1, -1], ids=["published", "cancelled"])
@pytest.mark.parametrize("value", [-0.0, 0.5 / 32768])
def test_resealed_samples_are_bound_by_bytes_not_an_s16_round_trip(batch, index, value):
    row = batch.entries[index]
    x = batch.pcm.pop(row["clip"]).copy()
    assert x[0] == 0
    x[0] = value
    raw = x.tobytes()
    assert sha(raw) != row["clip"]
    row["clip"] = sha(raw)
    batch.pcm[row["clip"]] = np.frombuffer(raw, "<f4")
    with pytest.raises(Invalid, match="^wk314_samples$"):
        _run(batch)


def test_a_real_shift_even_with_matching_pcm_is_not_the_first_clip(batch):
    row = batch.entries[1]
    raw = lab.wk.pcm(batch.root, row["split"], row["key"], row["wave"])
    row["start"] += 1280
    row["end"] += 1280
    x = np.frombuffer(raw, "<i2")[row["start"] : row["end"]].astype("<f4") / 32768
    batch.pcm.pop(row["clip"])
    row["clip"] = sha(x)
    batch.pcm[row["clip"]] = np.frombuffer(x.tobytes(), "<f4")
    with pytest.raises(Invalid, match="^wk314_delivery$"):
        _run(batch)


@pytest.mark.parametrize(
    "fault,reason",
    [
        ("missing", "columns"),
        ("no_variant", "columns"),
        ("extra", "columns"),
        ("base", "columns"),
        ("not_text", "text"),
        ("order", "h90"),
        ("kind", "h90"),
        ("boundary", "h90"),
        ("manifest", "manifest"),
    ],
)
def test_sv1_is_bound_to_the_same_first_h90_event(batch, fault, reason):
    key = batch.entries[1]["key"]
    corpus, events, _, variants = batch.inputs["tune"]
    if fault == "missing":
        del variants[key]
    elif fault == "no_variant":
        del variants[key]["adapted"]
    elif fault == "extra":
        variants[key]["other"] = dict(text="")
    elif fault == "base":
        variants[key]["base"]["text"] += "!"
    elif fault == "not_text":
        variants[key]["moon"]["text"] = None
    elif fault == "order":
        events[1], events[2] = events[2], events[1]
    elif fault == "kind":
        events[1]["clips"][0]["kind"] = 1
    elif fault == "boundary":
        events[1]["clips"][0]["end"] -= 1280
    else:
        corpus[key]["sha256"] = "0" * 64
    with pytest.raises(Invalid, match=f"^wk314_{reason}$"):
        _run(batch)


@pytest.mark.parametrize(
    "fault,reason",
    [
        ("stamp", "identity"),
        ("clip", "wk314_position"),
        ("eligibility", "wk314_source"),
        ("model", "bad_turbo_read"),
        ("slot", "wrong_clip_order"),
        ("padding", "wrong_turbo_clip"),
        ("absent", "wrong_turbo_clip"),
    ],
)
def test_ba1_identity_and_decoder_precede_any_text(batch, monkeypatch, fault, reason):
    name = "rc26asr2-tune/reads.jsonl"
    rows = [json.loads(s) for s in (batch.root / name).read_bytes().splitlines()]
    if fault == "stamp":
        rows[1]["reads"][0]["text"] = "changed"
    elif fault == "clip":
        batch.summary["result"]["rows"]["tune"][1]["clip_sha256"] = "0" * 64
    elif fault == "eligibility":
        batch.summary["result"]["production_authorized_by_report"] = 0
    elif fault == "model":
        rows[1]["reads"][0]["model_id"] = "other"
    elif fault == "slot":
        rows[1]["clip"] = False
    elif fault == "padding":
        rows[1]["reread_padding_ms"] = 0
    else:
        rows[1]["reads"].pop(0)
    pin = live.put(batch.root, name, b"".join(map(encode, rows)))
    if fault != "stamp":
        batch.summary["inputs"][name] = pin
        _seal_summary(batch.root, batch.summary, monkeypatch)
    with pytest.raises(Invalid, match=f"^{reason}$"):
        _run(batch)


def test_last_split_cannot_change_an_earlier_archive(batch, monkeypatch):
    original = lab.sv.load

    def changed(root, split):
        if split == "holdout":
            (root / "rc26asr2-tune/reads.jsonl").write_bytes(b"")
        return original(root, split)

    monkeypatch.setattr(lab.sv, "load", changed)
    with pytest.raises(Invalid, match="^identity$"):
        _run(batch)
