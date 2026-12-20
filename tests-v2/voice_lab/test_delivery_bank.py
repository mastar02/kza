"""FT59-A. In-memory FJ1 recordings, client events and synthetic engine doubles."""

from collections import Counter
from copy import deepcopy
import io
from pathlib import Path
import wave

import numpy as np
import pytest

import delivery_bank as bank
from experiment import Invalid
import function_journey as fj
from hybrid_run import encode, sha
import journey_identity as identity
from test_boundary_trace import _manifest
from test_journey_join import server
from test_journey_onset import F, _batch

ROOT = Path("/synthetic")
ORDERS = dict(reference=44, variant=88, control=180)


def _signal(i):
    # Distinct WAVs, but the first two have the same published samples.
    x = np.arange(12 * F, dtype="<i2") - 5000 + max(i, 1)
    x[0] = i
    buf = io.BytesIO()
    with wave.open(buf, "wb") as out:
        out.setparams((1, 2, 16000, 0, "NONE", "NONE"))
        out.writeframes(x.tobytes())
    return buf.getvalue(), x.astype("<f4") / 32768


@pytest.fixture(scope="module")
def campaign():
    # The real _series path (including join, geometry and FJ2 labeling) runs
    # with sealed-batch and file reads replaced by synthetic in-memory inputs.
    original = [c for split in fj.SPLITS for c in _manifest(split)]
    positions = {c["id"]: i for i, c in enumerate(original)}
    for i, case in enumerate(original):
        case.update(sha256=sha(_signal(i)[0]), samples=12 * F, onset=4 * F, end=8 * F)
    cases, _ = fj._matrix(original)
    producer = dict(git=identity.PRODUCER)
    reader = dict(model_id="whisper-v3-turbo")
    target = dict(
        git=bank.BINARY, sha256=bank.pair.NATIVES[bank.BINARY], test=bank.inputs.TEST
    )
    batches = {}
    specs = []
    for arm, prefix in zip(ORDERS, ("ref53f", "var53f", "ctl53f"), strict=True):
        group = []
        for n in range(bank.pair.BATCHES[arm]):
            opts = dict(bank.inputs.DEFAULTS, arm=arm, batch=n)
            rows, calls = [], []
            for i, cfg in enumerate(bank.inputs.schedule(cases, opts), start=n * 80):
                key = cfg["id"]
                kind = (1, 5)[i % 2] if i < ORDERS[arm] else (2, None)[i % 2]
                _, signal = _signal(positions[key])
                (row,), asr = _batch(
                    (cases, {key: signal}),
                    key,
                    kind=kind,
                    earlier=i == 1,
                    lo=5 if i == 2 else 4,
                    hi=8,
                    ambiguity=i == 1,
                    warning=i == 0,
                )
                if i == 1:
                    # Select by absolute event index, even if the earlier
                    # ambient clip has a different aligned interval.
                    row["events"][1]["body"].update(
                        pcm_sha256=sha(signal[: 2 * F]), samples=2 * F
                    )
                rows.append(row)
                calls.extend(asr["calls"])
            name = prefix if arm == "reference" else prefix + str(n)
            pin = sha(encode(rows))
            group.append(f"{name}={pin}")
            idx = dict(source=producer, binary=target, options=opts, native={})
            batches[name] = pin, rows, dict(server(*calls), identity=reader), idx
        specs.append(group)

    def read(files, path, expected):
        raw, _ = _signal(positions[path.stem])
        assert path.parent == ROOT / cases[path.stem]["split"] and sha(raw) == expected
        return raw

    def verified(root, folder, pin, supplied):
        assert root == ROOT and supplied is cases and folder.parent == root
        assert folder.name.startswith("fj1-")
        required, rows, calls, idx = batches[folder.name[4:]]
        if pin != required:
            raise Invalid("test_pin")
        return cases, rows, calls, idx

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(identity, "SOURCE", sha(encode(producer)))
        patch.setattr(bank.pair, "READS", sha(encode(reader)))
        patch.setattr(bank.inputs, "bank", lambda root: cases)
        patch.setattr(bank.crops._Files, "read", read)
        patch.setattr(bank.run, "verified", verified)
        groups = {tuple(s): bank.pair._series(ROOT, cases, s) for s in specs}
        baseline = {k: v for _, _, group in groups.values() for k, v in group.items()}
        patch.setattr(bank, "BASELINE", sha(encode(baseline)))
        yield specs, groups


@pytest.fixture
def cached(campaign, monkeypatch):
    specs, groups = campaign

    def lookup(root, cases, group):
        return groups[tuple(group)]

    monkeypatch.setattr(bank.pair, "_series", lookup)
    return deepcopy(specs)


def test_all_batches_recover_exact_pcm_even_after_ambient(campaign, capsys):
    specs, _ = campaign
    cases, pcm, ledger, baseline = bank.load(ROOT, specs)
    assert list(cases) == list(ledger) == list(baseline)
    assert sha(encode(baseline)) == bank.BASELINE
    assert len(ledger) == 1204 and sum(e is None for e in ledger.values()) == 892
    assert Counter(cases[k]["cohort"] for k, e in ledger.items() if e) == ORDERS
    assert list(pcm) == list(dict.fromkeys(e["key"] for e in ledger.values() if e))
    assert len(pcm) == 311
    first, second, third = list(ledger.values())[:3]
    expected = _signal(0)[1][4 * F : 8 * F].tobytes()
    assert first == dict(
        key=sha(expected),
        kind=1,
        begin=4 * F,
        end=8 * F,
        complete=True,
        leading_cut=True,
        ambiguous=False,
    )
    assert second == dict(first, kind=5, leading_cut=False, ambiguous=True)
    assert (
        third["begin"] == 5 * F and not third["complete"] and not third["leading_cut"]
    )
    view = pcm[first["key"]]
    assert view.dtype == np.dtype("<f4") and view.base == expected
    assert all(sha(v) == k and not v.flags.writeable for k, v in pcm.items())
    with pytest.raises(ValueError):
        view.flags.writeable = True
    assert capsys.readouterr() == ("", "")


@pytest.mark.parametrize(
    "problem", ["short", "extra", "order", "label", "alias", "pin", "type"]
)
def test_specs_before_io(cached, problem):
    if problem == "short":
        cached[-1].pop()
    elif problem == "extra":
        cached.append([])
    elif problem == "order":
        cached[1].reverse()
    elif problem == "label":
        cached[0][0] = "fj1-" + cached[0][0]
    elif problem == "alias":
        cached[2][0] = "ctl53f0=" + cached[0][0].split("=")[1]
    elif problem == "pin":
        cached[1][1] += "0"
    else:
        cached[2][1] = False
    with pytest.raises(Invalid, match="^ft59a_"):
        bank.load(ROOT, cached)


def test_well_formed_but_wrong_digest(campaign):
    specs = deepcopy(campaign[0])
    specs[0][0] = "ref53f=" + "1" * 64
    with pytest.raises(Invalid, match="test_pin"):
        bank.load(ROOT, specs)


def test_baseline_covers_absent_controls(cached, campaign, monkeypatch):
    readings = campaign[1][tuple(cached[-1])][2]
    last = readings[next(reversed(readings))]
    assert not last["bits"]["command"]
    monkeypatch.setitem(last["bits"], "detected", not last["bits"]["detected"])
    with pytest.raises(Invalid, match="ft59a_baseline"):
        bank.load(ROOT, cached)


@pytest.mark.parametrize("problem", ["binary", "model", "order", "missing", "inverted"])
def test_all_series_must_have_the_same_provenance_and_order(
    cached, campaign, monkeypatch, problem
):
    meta, _, readings = campaign[1][tuple(cached[-1])]
    if problem == "binary":
        monkeypatch.setitem(meta, "binary", next(iter(bank.pair.NATIVES)))
    elif problem == "model":
        monkeypatch.setitem(meta["options"], "model", "turn_on")
    elif problem == "order":
        monkeypatch.setitem(meta["options"], "order", "reverse")
    else:
        altered = dict(reversed(readings.items()))
        if problem == "missing":
            altered = dict(readings)
            altered.popitem()
        monkeypatch.setitem(campaign[1], tuple(cached[-1]), (meta, {}, altered))
    with pytest.raises(Invalid, match="ft59a_series"):
        bank.load(ROOT, cached)


@pytest.mark.parametrize(
    "problem, reason",
    [
        ("native", "ft59a_schedule"),
        ("margin", "ft59a_schedule"),
        ("model", "ft59a_schedule"),
        ("batch", "ft59a_schedule"),
        ("case", "ft59a_schedule"),
        ("extra", "ft59a_count"),
        ("missing", "ft59a_count"),
        ("room", "ft59a_location"),
        ("warning", "ft59a_location"),
        ("ambiguous", "ft59a_location"),
        ("coverage", "ft59a_location"),
        ("rate", "fj_crop_publication"),
        ("digest", "ft59a_location"),
        ("unaligned", "ft59a_location"),
        ("recovered", "ft59a_kind"),
        ("bool", "ft59a_kind"),
    ],
)
def test_second_open_never_repairs_bad_evidence(cached, monkeypatch, problem, reason):
    verified = bank.run.verified

    def altered(*args):
        cases, rows, calls, idx = verified(*args)
        idx = deepcopy(idx)
        rows = [deepcopy(rows[0]), *rows[1:]]
        events = rows[0]["events"]
        pub = events[1]["body"]
        if problem == "native":
            idx["binary"]["git"] = next(iter(bank.pair.NATIVES))
        elif problem == "margin":
            idx["binary"]["test"] = bank.inputs.MARGIN_TEST
        elif problem == "model":
            idx["options"]["model"] = "turn_off"
        elif problem == "batch":
            idx["options"]["batch"] = False
        elif problem == "case":
            rows[0]["case"] = rows[1]["case"]
        elif problem == "extra":
            events.append(events[1])
        elif problem == "missing":
            events.pop(1)
        else:
            pub.update(
                {
                    "room": dict(room="living"),
                    "warning": dict(leading_speech_cut=1),
                    "ambiguous": dict(ambiguous=True),
                    "coverage": dict(pcm_sha256=sha(_signal(0)[1][5 * F : 9 * F])),
                    "rate": dict(rate=16000.0),
                    "digest": dict(pcm_sha256="0" * 64),
                    "unaligned": dict(samples=4 * F - 1),
                    "recovered": dict(kind=4),
                    "bool": dict(kind=True),
                }[problem]
            )
        return cases, rows, calls, idx

    monkeypatch.setattr(bank.run, "verified", altered)
    with pytest.raises(Invalid, match=reason):
        bank.load(ROOT, cached)


def test_nonunique_geometry_is_not_source_ambiguity(cached, monkeypatch):
    def repeated(root, case, scene):
        clip = _signal(0)[1][4 * F : 8 * F]
        return {"escritorio": (np.tile(clip, 3), 0)}

    monkeypatch.setattr(bank.crops, "_tracks", repeated)
    with pytest.raises(Invalid, match="ft59a_location"):
        bank.load(ROOT, cached)
