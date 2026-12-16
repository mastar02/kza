"""QD7. Deterministic synthetic witnesses and adverse provenance checks."""

import io
from pathlib import Path
from tempfile import TemporaryDirectory
import wave

import numpy as np
import pytest

import quiet_follow as f
from experiment import Invalid
from recognize import ID

q = f.q
F = f.FRAME


def fixture_rows():
    records = {}
    floors = q.backgrounds()
    for i, (hz, profile, bg) in enumerate(f.STRATA):
        tone = q.t.Scene(hz, 22, profile, 0)
        for kind in ("seen", "shift", "background"):
            case = (
                q.Case(kind, bg, "step", tone)
                if kind != "background"
                else q.Case(kind, bg, "none", None)
            )
            scores = {k: np.zeros(q.N, dtype="<f4") for k in q.PENDING}
            if kind == "seen":
                scores["primary"][82 + i] = 0.5
            raw = q.mixture(case, floors)
            events = q.events(
                case, raw, raw.astype("<f4") / 32768, scores, {"primary": np.zeros(q.N)}
            )
            trace = {k: v[q.PENDING[k] :].tobytes().hex() for k, v in scores.items()}
            records[case] = dict(events=events, s16=q.t.q.qf._sha(raw), trace=trace)
    return records


def source(key="tune-0-001-0"):
    n = list(f.CLIPS).index(key)
    x = np.resize(np.arange(-203, 205, dtype="<i2"), 108 * F)
    return f.Voice(
        dict(
            id=key,
            split=key.split("-")[0],
            request=key.startswith("tune"),
            sha256="f" * 64,
            onset=30 * F + 320 * (n % 4),
            end=42 * F,
            samples=len(x),
            profile="near",
            expected=f.CLIPS[key],
        ),
        x,
    )


@pytest.fixture(scope="module")
def witnesses():
    return list(f.witnesses(fixture_rows()))


def test_first_witness_per_stratum_and_no_invented_peak(witnesses):
    assert [w.p for w in witnesses] == [82, 83, 84, 85]
    assert [
        (w.case.tone.hz, w.case.tone.profile, w.case.background) for w in witnesses
    ] == list(f.STRATA)
    for w in witnesses:
        for prefix, _ in w.prefixes.values():
            assert prefix.size == (w.p + 1) * F
            assert np.array_equal(prefix[: q.START], w.floor[: q.START])
        assert len({x[0].tobytes() for x in w.prefixes.values()}) == 3


@pytest.mark.parametrize("corruption", ["missing", "prior", "shift", "pcm"])
def test_do_not_replace_missing_or_unmatched_witness(corruption):
    fixtures = fixture_rows()
    case = next(iter(fixtures))
    row = fixtures[case]
    if corruption == "missing":
        row["events"]["new_low26"] = False
    if corruption == "prior":
        row["events"]["primary"]["rises_after32"] = []
    if corruption == "shift":
        high = np.ones(q.N - q.PENDING["primary"], dtype="<f4")
        fixtures[case._replace(kind="shift")]["trace"]["primary"] = high.tobytes().hex()
    if corruption == "pcm":
        row["s16"] = "a" * 64
    with pytest.raises(Invalid):
        list(f.witnesses(fixtures))


@pytest.mark.parametrize("gap", f.GAPS)
def test_offsets_nonzero_phase_and_identity_through_last_sample(witnesses, gap):
    witness = witnesses[0]
    for key in list(f.CLIPS)[:4]:
        v = source(key)
        tail, marks = f.suffix(witness, v, gap)
        start = (witness.p + 1) * F
        assert divmod(marks["onset"], F) == (witness.p + gap, v.row["onset"] % F)
        assert marks["trim"] == (3 * F if gap == 28 else 0)
        assert marks["end"] - marks["onset"] == v.row["end"] - v.row["onset"]
        assert (
            tail[marks["onset"] - start :].tobytes()
            == v.samples[v.row["onset"] :].tobytes()
        )
        if gap >= 31:
            assert tail[-len(v.samples) :].tobytes() == v.samples.tobytes()
        else:
            assert tail.tobytes() == v.samples[3 * F :].tobytes()


def test_whole_wave_and_rust_contract(witnesses):
    rows = list(f.grid(witnesses[:1], [source()]))
    assert len(rows) == 18 and len({r["id"] for r, _, _ in rows}) == 18
    for i in range(0, len(rows), 3):
        group = rows[i : i + 3]
        assert [v["arm"] for v, _, _ in group] == list(f.ARMS)
        suffixes = set()
        for row, data, rms in group:
            assert row["schema"] == "nexa-synthetic-v1" and ID.fullmatch(row["id"])
            assert row["id"].startswith(row["split"] + "-")
            assert row["sha256"] == f.sha(data) and row["samples"] == len(rms) * F
            with wave.open(io.BytesIO(data)) as h:
                assert (h.getnchannels(), h.getframerate(), h.getsampwidth()) == (
                    1,
                    16000,
                    2,
                )
                assert h.getnframes() == row["samples"]
                x = h.readframes(row["samples"])
            suffixes.add(f.sha(x[2 * (row["p"] + 1) * F :]))
            if not i:
                assert row["samples"] == (row["p"] + 97) * F
                assert row["onset"] is None and row["group"] == "empty"
        assert suffixes == {group[0][0]["suffix_s16_sha256"]}


def test_reconstruct_every_byte_reject_manifest_extra_wav_rewrite_and_repin(
    witnesses, monkeypatch
):
    monkeypatch.setattr(f, "ROWS", 18)
    with TemporaryDirectory(prefix="qd7-") as tmp:
        folder = Path(tmp).resolve() / "waves"

        def build(pin=None):
            return f.material(folder, witnesses[:1], [source()], pin)

        cases, _, pins = build()
        manifest = folder / "manifest.jsonl"
        sm = pins[manifest]
        assert build(sm)[0] == cases
        with pytest.raises(FileExistsError):
            build()
        raw = manifest.read_bytes()
        manifest.write_bytes(raw + b"\n")
        with pytest.raises(Invalid, match="invalid_pin"):
            build(sm)
        with pytest.raises(Invalid, match="manifest"):
            build(f.exp.digest(manifest))
        manifest.write_bytes(raw)
        extra = folder / "unexpected"
        extra.write_bytes(b"X")
        with pytest.raises(Invalid, match="unexpected_files"):
            build(sm)
        extra.unlink()
        payload = folder / (next(iter(cases)) + ".wav")
        payload.write_bytes(payload.read_bytes()[:-1])
        with pytest.raises(Invalid, match="invalid_pin"):
            build(sm)
