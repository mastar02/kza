"""VN99-I. Build the complete sparse VD86 fixture and score invented VAD pairs."""

from copy import deepcopy
import json
from unittest.mock import Mock

import numpy as np
import pytest

from experiment import Invalid
import fresh_intervals as lab
from hybrid_run import encode, sha
from test_dual_phase_events import idle, publish
from test_fresh_detection import _streams
from test_fresh_measure import _install
from test_onset_evidence import _activity, _activity_files

F = 1280
FT = lab.ft97


def _inventory(root):
    pins = _install(root)
    events, activity = {}, []
    for i, (_, marks, x) in enumerate(FT.fresh.audio.load(root, *pins[:3])):
        if x is None:
            continue
        name = FT.fresh.audio.label(i)
        event = events[i] = idle(dict(marks, id=name))
        row = _activity(x, name, marks["sha256"])
        activity.append(row)
        levels = row["activity"]
        hits = {0: (8, 9, 17, 18), 2: (-2, -1), 508: range(80), 509: (2, 3, 4)}.get(
            i, ()
        )
        for n in hits:
            levels[n][0] = 0.5
        if i == 0:
            a = publish(event, 1, first=16, last=40)
            a.update(command_tail="continued", leading_speech_cut=True)
            publish(event, 5, first=57, last=88, tick=75)
        if i == 1:
            # The initial history is one frame plus the full five seconds.
            publish(event, 1, first=0, last=64)["end"] = 80000 + F
        for clip in event["clips"]:
            z = x[clip["start"] : clip["end"]]
            clip["rms"] = float(
                np.float32(np.sqrt(np.square(z, dtype=np.float64).mean()))
            )
    for i, (k, b) in enumerate(zip(FT.fresh.ORDERS, _streams(events), strict=True)):
        (root / FT.fresh.FOLDER / (k + ".jsonl")).write_bytes(b)
        pins[3 + i] = sha(b)
    base = FT.fresh.evaluate(root, pins)
    files = _activity_files(root, "vd86", (activity, activity[::-1]))
    seal = FT.evaluate(root, "vd86", base, files)
    return root, seal, lab.scope(root, seal)


@pytest.fixture(scope="module")
def bank(tmp_path_factory):
    return _inventory(tmp_path_factory.mktemp("vn99").resolve())


@pytest.fixture
def inventory(bank, monkeypatch):
    root, pin, data = bank
    slots = data[0]
    first = {sha(encode(i)) for i in range(2160)}
    more = {sha(encode(-1 - i)) for i in range(2160)}
    first.add(sha(slots[0][1]))
    more.add(sha(slots[0][1][2 * F : 23 * F]))

    def training(path):
        assert path == root
        return (
            (first, ("other synthetic",) * 2160),
            (more, (slots[4][0]["text"].upper(),) * 2160),
            {("synthetic", i) for i in range(3)},
        )

    monkeypatch.setattr(lab.training, "_training", training)
    monkeypatch.setattr(lab.voice, "Reader", lambda *_: pytest.fail("unexpected VAD"))
    return bank


def test_load_with_verified_scope_reuses_both_orders(inventory, monkeypatch, capsys):
    root, pin, scope = inventory
    spy = Mock(wraps=FT.verified)
    monkeypatch.setattr(FT, "verified", spy)
    pcm, layout, overlap = lab.load(root, pin)
    assert spy.call_count == 1
    summary = scope[3]
    assert spy.call_args.args == (
        root,
        "vd86",
        summary["seal"],
        [summary["activity"][name + ".jsonl"] for name in FT.SUITES["vd86"][1]],
    )
    assert spy.call_args.kwargs == dict(verify=pin)
    again, rows, report = lab.inputs(root, scope)
    assert spy.call_count == 1 and rows == layout and report == overlap
    assert tuple(again) == tuple(pcm)
    assert len(layout) == 1536 and len(overlap["missing_positions"]) == 1529
    assert layout[510] == dict(slot=510, key=None, native=None, short=None, pause=None)
    assert layout[511]["key"] and all(layout[511][v] is None for v in lab.VIEWS)
    seen = {}
    for i, ((_, wave, _), row) in enumerate(zip(scope[0], layout, strict=True)):
        assert tuple(row) == ("slot", "key", "native", "short", "pause")
        assert row["slot"] == i and row["key"] == (None if wave is None else sha(wave))
        for v in lab.VIEWS:
            part = row[v]
            if part is None:
                continue
            assert set(part) == {"key", "start", "end", "closed"}
            assert (part["closed"] is None) == (v == "native")
            k = part["key"]
            seen[k] = None
            x = pcm[k]
            raw = wave[part["start"] : part["end"]].tobytes()
            assert (
                sha(raw) == k and x.base == raw and x.dtype.str == "<f4" and x.ndim == 1
            )
            assert x.flags.c_contiguous and not x.flags.writeable
            with pytest.raises(ValueError):
                x.setflags(write=True)
    assert tuple(seen) == tuple(pcm)
    assert capsys.readouterr() == ("", "")


def test_first_does_not_depend_on_coverage_veto_or_later_closure(inventory):
    root, _, data = inventory
    _, rows, overlap = lab.inputs(root, data)
    for name, a, b, closed in (
        ("native", 16, 40, None),
        ("short", 5, 12, True),
        ("pause", 2, 23, True),
    ):
        key = sha(data[0][0][1][a * F : b * F])
        assert rows[0][name] == dict(start=a * F, end=b * F, key=key, closed=closed)
    assert rows[1]["native"]["end"] == 80000 + F
    assert rows[1]["short"] is rows[1]["pause"] is None
    for k in ("short", "pause"):
        assert rows[2][k]["closed"] is False
        assert rows[2][k]["end"] == data[0][2][1].size
        assert rows[508][k]["end"] == 80 * F and rows[508][k]["closed"] is False
    assert overlap["scheduled"] == 1536 and overlap["present"] == dict(
        native=2, short=4, pause=4
    )
    assert overlap["activity_source"] == "ft97_native_silero"
    assert not overlap["independent_validation"] and overlap["same_generator"] == 0
    assert overlap["wla1"]["wave_pcm"]["positions"] == [0]
    assert overlap["wla2_extra"]["clip_pcm"]["pause"]["positions"] == [0]
    assert 4 in overlap["wla2"]["normalized_text"]["positions"]
    assert 4 in overlap["missing_positions"]
    assert b"synthetic-sentinel" not in encode((rows, overlap))


def test_no_repair_of_first_open_segment_or_byte_duplicate():
    x = np.zeros(104 * F, dtype="<f4")
    wave = FT.fresh.audio.label(0)
    e = dict(id=wave, sha256="a" * 64, frames=104, clips=[])
    activity = [[float(i < 80 or i in (81, 82)), 0.0] for i in range(104)]
    a = dict(id=wave, sha256=e["sha256"], activity=activity)
    pcm = {}
    row = lab._row(pcm, 0, x, e, a)
    assert (
        row["short"]
        == row["pause"]
        == dict(start=0, end=80 * F, closed=False, key=sha(x[: 80 * F]))
    )
    other = lab._put(pcm, x, (F, 81 * F, True))
    assert len(pcm) == 1 and other["key"] == row["short"]["key"]
    assert row["short"]["start"] == 0 and not row["short"]["closed"]


@pytest.mark.parametrize(
    "fault", ["seal", "base", "missing", "swapped", "extra", "other", "permissions"]
)
def test_reject_bad_provenance_before_any_model(bank, tmp_path, monkeypatch, fault):
    _, pin, scope = bank
    root = tmp_path.resolve()
    root.chmod(0o700)
    summary = json.loads(encode(scope[3]))
    a = summary["activity"]
    k, r = a
    if fault == "base":
        summary["seal"] = "0" * 64
    elif fault == "missing":
        del a[k]
    elif fault == "swapped":
        a[k], a[r] = a[r], a[k]
    elif fault == "extra":
        a["unbound"] = "a" * 64
    elif fault == "other":
        summary["suite"] = "vd54"
    body = encode(summary)
    folder = root / "ft97-vd86"
    lab.store.store_new(root, folder, {"summary.json": body})
    if fault == "permissions":
        (folder / "summary.json").chmod(0o644)
    if fault in ("base", "swapped"):
        # Bind to the existing synthetic sources so another failure cannot mask a wrong seal.
        original = FT.verified

        def check(_, suite, base, activity, verify):
            return original(bank[0], suite, base, activity, verify=pin)

        monkeypatch.setattr(FT, "verified", check)
    else:
        monkeypatch.setattr(
            FT, "verified", lambda *a, **kw: pytest.fail("invalid source")
        )
    cause = {
        "base": "ac7_seal",
        "swapped": "ac7_seal",
        "seal": "ac7_seal",
        "permissions": "ac7_private",
    }.get(fault, "vn99_suite")
    with pytest.raises(Invalid, match=f"^{cause}$"):
        lab.scope(root, "0" * 64 if fault == "seal" else sha(body))


@pytest.mark.parametrize(
    "fault,cause",
    [
        ("slot", "vn99_slot"),
        ("event", "vn99_link"),
        ("activity", "vn99_changed"),
        ("wave", "vn99_changed"),
        ("missing", "vn99_hole"),
        ("clip", "vn99_changed"),
        ("reference", "vn99_changed"),
        ("summary", "vn99_changed"),
        ("shorter", "vn99_inputs"),
        ("root", "vn99_scope"),
        ("mutable", "vn99_signal"),
    ],
)
def test_no_mutation_after_verification(inventory, tmp_path, fault, cause):
    root, _, original = inventory
    data = deepcopy(original)
    slots, events, activity, summary = data
    for _, x, _ in slots:
        if x is not None:
            x.flags.writeable = False
    if fault == "slot":
        slots[0][2]["slot"] = False
    elif fault == "event":
        events[0]["id"] = events[1]["id"]
    elif fault == "activity":
        activity[0]["activity"].reverse()
    elif fault in ("wave", "mutable"):
        x = slots[0][1]
        x.flags.writeable = True
        if fault == "wave":
            x[0] += np.float32(1 / 32768)
            x.flags.writeable = False
    elif fault == "missing":
        events[510] = events[511]
    elif fault == "clip":
        events[0]["clips"][0]["end"] = 41 * F
    elif fault == "reference":
        slots[0][0]["text"] = "changed"
    elif fault == "summary":
        summary["independent_validation"] = True
    elif fault == "shorter":
        events.pop()
    else:
        root = tmp_path.resolve()
    with pytest.raises(Invalid, match=f"^{cause}$"):
        lab.inputs(root, data)


def test_no_late_replacement_of_the_summary(inventory, monkeypatch):
    root, _, data = inventory
    original = lab._anchor

    def changed(*args):
        return (*original(*args), "changed")

    training = lab.training._training

    def on_read(path):
        monkeypatch.setattr(lab, "_anchor", changed)
        return training(path)

    monkeypatch.setattr(lab.training, "_training", on_read)
    with pytest.raises(Invalid, match="^vn99_changed$"):
        lab.inputs(root, data)


@pytest.mark.parametrize(
    "span,native",
    [
        ((True, 16 * F, None), True),
        ((1, 15 * F, None), True),
        ((0, 81500, None), True),
        ((0, 12 * F, None), True),
        ((0, 120000, None), True),
        ((0, 60 * F, False), True),
        ((0, 80 * F, None), False),
        ((F, 80 * F, 1), False),
        ((0, 81 * F, False), False),
    ],
)
def test_geometry_cannot_be_repaired(span, native):
    with pytest.raises(Invalid):
        lab._put({}, np.zeros(100 * F, "<f4"), span, native=native)
