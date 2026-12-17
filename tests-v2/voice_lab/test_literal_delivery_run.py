"""WN13-R. Miniature BA15 intervals and a literal probe double, with no weights."""

from dataclasses import dataclass
import json
from types import SimpleNamespace

import pytest

from experiment import Invalid
from hybrid_run import encode, sha
import literal_delivery_run as lab
import private_literal_run as direct
import test_literal_delivery_inputs as fixtures

small = fixtures.small
inputs = lab.inputs
gr = inputs.gr
F = gr.cpu.STEP
GIT = "a" * 40


@dataclass(frozen=True)
class Reading:
    samples: int
    label: int
    band: int


@pytest.fixture
def sample(small, monkeypatch):
    # Expand two intervals of the real WN13-I fixture to lengths 4F and 5F.
    # One too-short entry remains, including when the traversal is reversed.
    root = small.root
    for arm, slots in small.bank.slots.items():
        for k, i in slots.items():
            clip = small.bank.batch[1][arm][k]["clips"][0]
            clip["end"] = clip["start"] + (3 + i) * F
    for i, row in enumerate(small.rows):
        k, a, _, _ = row
        row[2] = a + (3 + i) * F
        raw = (root / inputs.COPIES[0] / (k + ".wav")).read_bytes()
        row[3] = sha(gr.ep.pcm(raw, small.cases[k])[a : row[2]])
    monkeypatch.setattr(gr, "INTERVALS", sha(encode(small.rows)))
    monkeypatch.setattr(inputs, "FRAMES", 12)
    small.bank = gr.inventory(root)
    (root / inputs.wla.CATALOG).write_bytes(inputs.wla.inputs.catalog(small.bank))
    small.pin = inputs.produce(root)
    monkeypatch.setattr(lab, "INDEX_SHA", small.pin)
    monkeypatch.setattr(lab.exp, "source", lambda: dict(git=GIT))
    small.order = []
    small.response = lambda i, n: Reading(n, 0, 0) if i == 1 else Reading(n, 4, 3)

    class Probe:
        def __init__(self, p):
            assert p == root / "assets" / "char"
            small.order.append([])

        def evaluate(self, x, *, stop):
            assert stop() is False and not x.flags.writeable
            i = small.bank.keys.index(sha(x))
            small.order[-1].append(i)
            return small.response(i, len(x))

    small.ml = SimpleNamespace(
        LiteralReading=Reading,
        LiteralProbe=Probe,
        _MODEL=lab.CHAR["model_int8.onnx"],
        _TOKENS=lab.CHAR["vocab.json"],
        _MIN=5120,
        _MAX=112000,
    )
    small.runtime = dict(lab.RUNTIME)
    monkeypatch.setattr(direct, "_worker", lambda: (small.ml, small.runtime))
    small.cli = [str(root), "--inputs", small.pin]
    return small


def _pair(sample):
    return [lab.produce(sample.root, sample.pin, i) for i in (1, 2)]


def _read(sample, pins, producer=GIT):
    return lab.verified(sample.root, sample.pin, pins, sample.bank, producer=producer)


def _forbid(*a, **kw):
    pytest.fail("external verifier depends on runtime, weights or acquisition")


def test_real_index_and_two_traversals_verify_without_inference(
    sample, monkeypatch, capsys
):
    root = sample.root
    before = set(root.rglob("*"))
    pins = []
    for i, file in enumerate(lab.FILES, 1):
        assert lab.main([*sample.cli, "--replica", str(i)]) == 0
        path = root / file
        pins.append(capsys.readouterr().out.strip())
        raw = path.read_bytes()
        assert pins[-1] == sha(raw) and path.stat().st_mode & 0o777 == 0o600
        assert encode(json.loads(raw)) == raw
        assert not any(
            v.encode() in raw
            for c in sample.cases.values()
            for v in (c["id"], c["text"], c["voice"])
        )
        assert lab.main([*sample.cli, "--replica", str(i)]) == 1
        assert not capsys.readouterr().out and path.read_bytes() == raw
    assert sample.order == [[1, 2], [2, 1]]
    monkeypatch.setattr(direct, "_worker", _forbid)
    assert lab.main([*sample.cli, "--verify", *pins]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["changes"] == report["blocked_by"] == []
    assert report["passes"]["forward"]["cold_slot"] == 1
    assert report["passes"]["reverse"]["cold_slot"] == 2
    for x in report["passes"].values():
        assert x["counts"] == dict(
            slots=3,
            eligible=2,
            too_short=1,
            too_long=0,
            by_label=[1, 0, 0, 0, 1],
            by_band=[1, 0, 0, 1],
        )
        assert x["warm"]["ms"]["n"] == 1
    monkeypatch.setattr(lab.exp, "source", _forbid)
    monkeypatch.setattr(lab.exp, "LAB", root)
    for obj, name in (
        (inputs, "verified"),
        (inputs, "source"),
        (gr, "inventory"),
        (direct, "_source"),
    ):
        monkeypatch.setattr(obj, name, _forbid)
    expected = [None, (0, 0), (4, 3)]
    assert _read(sample, pins) == (expected, expected)
    assert set(root.rglob("*")) == before | {root / name for name in lab.FILES}


@pytest.mark.parametrize("changed", [(0, 0), (1, 3), (4, 1)])
def test_drift_is_reported_and_both_votes_survive(sample, changed):
    a = lab.produce(sample.root, sample.pin, 1)
    sample.response = lambda i, n: Reading(n, *changed) if i == 2 else Reading(n, 0, 0)
    b = lab.produce(sample.root, sample.pin, 2)
    left, right = _read(sample, (a, b))
    assert left == [None, (0, 0), (4, 3)] and right == [None, (0, 0), changed]
    report = lab.verify(sample.root, sample.pin, (a, b))
    assert report["blocked_by"] == ["order_drift"]
    assert report["changes"] == [dict(slot=2, forward=(4, 3), reverse=changed)]


@pytest.mark.parametrize("i", [1, 2])
def test_samples_and_strict_budgets_in_nanoseconds(i, monkeypatch):
    sizes = (5119, 5120, 5121, 111999, 112000, 112001)
    slots = [[str(i), n] for i, n in enumerate(sizes)]
    monkeypatch.setattr(gr, "COUNT", len(slots))
    times = (None, 900_000_000, 900_000_001, 1_600_000_000, 1_600_000_001, None)
    rows = [
        [k, *slots[k], *([None] * 3 if t is None else [[2, 1], t, 0])]
        for k, t in enumerate(times)
    ]
    if i == 2:
        rows.reverse()
    report, votes = lab._report({}, slots, rows, i, 16)
    assert votes == [None, *([(2, 1)] * 4), None]
    assert report["cold_slot"] == (1 if i == 1 else 4)
    assert report["counts"]["too_long"] == report["counts"]["too_short"] == 1
    assert report["total"]["over_900"] == 3 and report["total"]["at_least_900"] == 4
    assert report["total"]["over_1600"] == 1 and report["total"]["at_least_1600"] == 2
    assert report["warm"]["over_1600"] == (1 if i == 1 else 0)
    assert report["warm"]["over_900"] == (3 if i == 1 else 2)
    assert report["warm"]["ms"]["n"] == 3 and report["warm_cpu_ms"]["n"] == 3


@pytest.mark.parametrize(
    "value",
    [
        None,
        Reading(5120, True, 1),
        Reading(5120, 3, 0),
        Reading(5120, 0, 1),
        Reading(5120, 5, 1),
        Reading(5120, 1, 4),
        Reading(5121, 4, 1),
        Reading(5120.0, 2, 1),
        [1, 1],
    ],
)
def test_no_receipt_for_ineligible_return_value(sample, value, capsys):
    sample.response = lambda i, n: value
    assert lab.main([*sample.cli, "--replica", "1"]) == 1
    out = capsys.readouterr()
    assert out.err == "wn13_measure_invalid\n" and not out.out
    assert sample.order == [[1]]
    assert not (sample.root / lab.FILES[0]).exists()


@pytest.mark.parametrize(
    "field,bad",
    [
        (("identity", "producer"), "b" * 40),
        (("identity", "inputs"), "1" * 64),
        (("identity", "files", "literal_probe.py"), "3" * 64),
        (("identity", "files", "literal_delivery_run.py"), "4" * 64),
        (("identity", "runtime", "ort"), "1.24.3"),
        (("identity", "weights", "vocab.json", 0), 464),
        (("identity", "rows_sha256"), "2" * 64),
        (("replica",), True),
        (("order",), "reverse"),
        (("synthetic_only",), 1),
        (("physical_actions_measured",), True),
        (("semantic_sha256",), "a" * 64),
        (("extra",), False),
        (("rows", 0, 3), [0, 0]),
        (("rows", 0, 4), 0),
        (("rows", 1, 0), True),
        (("rows", 1, 1), "9" * 64),
        (("rows", 1, 2), 5120.0),
        (("rows", 1, 3), None),
        (("rows", 1, 3), [False, 0]),
        (("rows", 1, 3), [0, 0, 0]),
        (("rows", 1, 3), [1, 0]),
        (("rows", 2, 3), [4, 2]),
        (("rows", 2, 4), 0),
        (("rows", 2, 5), 2**53),
        (("rows", 2, 5), True),
        (("counts", "eligible"), True),
        (("cold_cpu_ns",), None),
        (("cold_slot",), 2),
        (("rss_kib",), True),
        (("warm", "ms", "n"), 2),
        (("total", "over_1600"), 3),
    ],
)
def test_rebuilt_full_record_rejects_substitution_even_with_updated_pin(
    sample, field, bad
):
    pins = _pair(sample)
    path = sample.root / lab.FILES[0]
    entry = record = json.loads(path.read_bytes())
    for key in field[:-1]:
        entry = entry[key]
    entry[field[-1]] = bad
    path.write_bytes(encode(record))
    pins[0] = sha(path.read_bytes())
    with pytest.raises(Invalid):
        _read(sample, pins)


@pytest.mark.parametrize(
    "bad",
    [
        "old_producer",
        "pin",
        "swap",
        "duplicate",
        "fewer",
        "wrong_mode",
        "slot",
        "catalog",
        "pcm",
        "keys",
        "repeat",
        "shorter",
        "index",
        "unknown_type",
        "trailing_ws",
    ],
)
def test_no_unbound_votes(sample, bad):
    pins = _pair(sample)
    producer = GIT
    root = sample.root
    path = root / lab.FILES[1]
    bank = sample.bank
    if bad == "old_producer":
        producer = gr.PRODUCER
    elif bad == "pin":
        pins[1] = "a" * 64
    elif bad == "swap":
        pins.reverse()
    elif bad == "duplicate":
        pins[1] = pins[0]
    elif bad == "fewer":
        pins.pop()
    elif bad == "wrong_mode":
        path.chmod(0o640)
    elif bad == "slot":
        bank.slots["current"][sample.a] = False
    elif bad == "catalog":
        (root / inputs.wla.CATALOG).write_bytes(b"[]\n")
    elif bad == "pcm":
        bank.pcm[-1][-1] = 0.75
    elif bad == "keys":
        bank.keys.reverse()
    elif bad == "index":
        (root / inputs.INDEX).write_bytes(b"{}\n")
    elif bad == "unknown_type":
        sample.bank = SimpleNamespace(**vars(bank))
    else:
        data = json.loads(path.read_bytes())
        if bad == "repeat":
            data["rows"][0] = data["rows"][1]
        elif bad == "shorter":
            data["rows"].pop()
        path.write_bytes(encode(data) + (b" " if bad == "trailing_ws" else b""))
        pins[1] = sha(path.read_bytes())
    with pytest.raises(Invalid):
        _read(sample, pins, producer)


@pytest.mark.parametrize(
    "err",
    [
        "index",
        "python",
        "ort",
        "provider",
        "thread",
        "input_limit",
        "char",
        "source",
        "dirty",
    ],
)
def test_source_version_and_asset_pins_before_publication(sample, err, monkeypatch):
    if err == "index":
        sample.pin = "f" * 64
        monkeypatch.setattr(direct, "_worker", _forbid)
    elif err in ("python", "ort", "provider"):
        sample.runtime[err] = "other"
    elif err == "thread":
        sample.runtime["inter"] = True
    elif err == "input_limit":
        sample.ml._MAX += 1
    elif err == "char":
        sample.ml._TOKENS = (465, "f" * 64)
    elif err == "source":
        monkeypatch.setattr(direct, "_source", lambda: {})
    elif err == "dirty":
        origins = iter([GIT, "b" * 40])
        monkeypatch.setattr(lab.exp, "source", lambda: dict(git=next(origins)))
    with pytest.raises(Invalid):
        lab.produce(sample.root, sample.pin, 1)
    assert sample.order == ([[1, 2]] if err == "dirty" else [])
    assert not (sample.root / lab.FILES[0]).exists()


def test_real_input_hash_unchanged_by_forged_manifest(sample):
    pins = _pair(sample)
    # Even internally consistent keys and PCM must match the pinned index.
    x = sample.bank.pcm[-1]
    x[-1] = 0.5
    sample.bank.keys[-1] = sample.rows[-1][-1] = sha(x)
    with pytest.raises(Invalid, match="wn13r_manifest"):
        lab._pair(sample.root, sample.pin, pins, sample.bank.keys, sample.bank.pcm, GIT)


def test_no_receipt_if_worker_mutates_input(sample, monkeypatch):
    mutable = [x.copy() for x in sample.bank.pcm]
    monkeypatch.setattr(inputs, "verified", lambda *_: (sample.bank.keys, mutable))

    class Mutating:
        def __init__(self, p):
            pass

        def evaluate(self, x, *, stop):
            x[0] = 0.5
            return Reading(len(x), 0, 0)

    monkeypatch.setattr(sample.ml, "LiteralProbe", Mutating)
    with pytest.raises(Invalid, match="wn13r_mutated"):
        lab.produce(sample.root, sample.pin, 1)
    assert not (sample.root / lab.FILES[0]).exists()


@pytest.mark.parametrize("replacement", [[], {}, {"rows": []}, {"rss_kib": 123}])
def test_missing_fields_reject_locked_record(sample, replacement):
    pins = _pair(sample)
    path = sample.root / lab.FILES[1]
    path.write_bytes(encode(replacement))
    pins[1] = sha(path.read_bytes())
    with pytest.raises(Invalid, match="wn13r_record"):
        _read(sample, pins)


def test_swapped_slot_mid_read_is_not_returned(sample, monkeypatch):
    pins = _pair(sample)
    pair = lab._pair

    def swap(*args):
        votes = pair(*args)
        sample.bank.slots["current"][sample.a] = 1
        return votes

    monkeypatch.setattr(lab, "_pair", swap)
    with pytest.raises(Invalid, match="wla3_slot"):
        _read(sample, pins)
