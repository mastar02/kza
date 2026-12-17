"""Strict synthetic window, telemetry, provenance and cross-run checks for WN8."""

from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

from experiment import Invalid
from hybrid_run import encode, sha
import wake_encoder_cache as c

GIT = "c" * 40


def _clip(k=1, frames=3):
    return np.full(c.inputs.FRAME * frames, k / 32768, dtype="<f4")


def _slots():
    return [
        (part, i, c.inputs.key(x), x)
        for part, i, x in (
            ("train", 0, _clip()),
            ("train", 1, _clip(2, 4)),
            ("held", 0, _clip(3, 2)),
        )
    ]


def _fake_encode(model, clip):
    arr = np.zeros(c.turbo.SHAPE, dtype="<f2")
    k = len(clip) // 320
    arr[:k, :] = int(clip[0] * 32768)
    arr[k:, :] = 7
    return arr.tobytes()


@pytest.mark.parametrize(
    "clip",
    [
        _clip().astype("<f2"),
        _clip()[1:],
        _clip()[::2],
        _clip().reshape(3, -1),
        _clip(1, 104),
        _clip(1, 1),
        _clip(32768),
        _clip(-32769),
        _clip(0.5),
        np.full(2560, np.nan, dtype=np.float32),
    ],
)
def test_only_possible_wn5_clips(clip):
    with pytest.raises(Invalid, match="wn8_s16"):
        c.inputs.key(clip)


def test_trimming_and_second_input_check(monkeypatch):
    clip = _clip(-32768)
    mark = c.inputs.key(clip)
    monkeypatch.setattr(c.turbo, "matrix", _fake_encode)
    raw, _ = c.extract(None, clip, mark)
    assert len(raw) == 2 * 12 * 1280
    assert np.all(c._decode(raw, 12) == -32768)
    with pytest.raises(Invalid, match="wn8_original"):
        c.extract(None, _clip(), mark)

    def mutate(model, x):
        x[0] = np.float32(0.5)
        return _fake_encode(model, x)

    monkeypatch.setattr(c.turbo, "matrix", mutate)
    with pytest.raises(Invalid, match="wn8_mutation"):
        c.extract(None, clip, mark)


@pytest.mark.parametrize("shape", [True, 0, 1001, 2.0, 3])
def test_shape_must_agree_even_when_gridded(shape):
    with pytest.raises(Invalid, match="wn8_shape"):
        c._decode(bytes(2 * 2 * 1280), shape)


def test_nonfinite_encoded_values_are_not_features():
    vals = np.zeros(1280, dtype="<f2")
    vals[-1] = np.inf
    with pytest.raises(Invalid, match="wn8_finite"):
        c._decode(vals.tobytes(), 1)


def _meter():
    return [4500, 60, 0]


def _load():
    return dict(load_ms=3.0, before=_meter(), ready=_meter())


def _folder(tmp_path, monkeypatch, i, change=False):
    root = tmp_path.resolve()
    root.chmod(0o700)
    folder = c._folder(root, "fit", i)
    folder.mkdir(mode=0o700)
    slots = _slots()
    ident = (GIT, {}, {}, dict(count=len(slots)), i)
    order = []

    def fake(model, x):
        order.append(int(x[0] * 32768))
        raw = _fake_encode(model, x)
        if change and len(order) == 2:
            raw = b"\x01" + raw[1:]
        return raw

    monkeypatch.setattr(c.turbo, "matrix", fake)
    monkeypatch.setattr(c.fa, "_sample", _meter)
    rows, perf = c._produce(folder, None, slots, i)
    assert order == ([1, 2, 3] if i == 1 else [3, 2, 1])
    raw = c._report(*ident, rows, _load(), perf)
    c.store.publish(folder / c.REPORT, raw)
    return folder, sha(raw), ident, slots


def test_pair_loads_selected_order_only_and_preserves_positions(tmp_path, monkeypatch):
    seals = []
    for i in [1, 2]:
        args = _folder(tmp_path, monkeypatch, i)
        pin, feat = c._inspect(*args, True)
        seals.append(pin)
        assert all(x.dtype == np.float32 and x.flags.c_contiguous for x in feat)
        assert [(x.shape, x[-1, -1]) for x in feat] == [
            ((12, 1280), 1),
            ((16, 1280), 2),
            ((8, 1280), 3),
        ]
        assert c._inspect(*args, False) == (pin, [])
    assert seals[0] == seals[1]


@pytest.mark.parametrize(
    "bad",
    [
        "producer",
        "index",
        "code",
        "runtime",
        "agenda",
        "replica",
        "pcm",
        "feature",
        "extra",
        "pin",
        "link",
    ],
)
def test_no_cache_substitution(tmp_path, monkeypatch, bad):
    folder, pin, identity, slots = _folder(tmp_path, monkeypatch, 1)
    ident = list(identity)
    path = folder / c._name(1)
    if bad == "producer":
        ident[0] = "a" * 40
    if bad == "index":
        slots.reverse()
    if bad == "code":
        ident[1] = {"a": 2}
    if bad == "runtime":
        ident[2] = {"a": 2}
    if bad == "agenda":
        ident[3] = {"count": 3, "extra": 0}
    if bad == "replica":
        ident[4] = 2
    if bad == "pcm":
        slots[2][-1][45] = np.float32(0.25)
    if bad == "feature":
        path.write_bytes(bytes(path.stat().st_size))
    if bad == "extra":
        (folder / "tmp").touch()
    if bad == "pin":
        pin = "3" * 64
    if bad == "link":
        (tmp_path / "other").hardlink_to(path)
    reason = {
        "index": "wn8_link",
        "feature": "ac7_seal",
        "extra": "wn8_files",
        "pcm": "wn8_link",
        "pin": "ac7_seal",
        "link": "ac7_private",
    }.get(bad, "wn8_receipt")
    with pytest.raises(Invalid, match=f"^{reason}$"):
        c._inspect(folder, pin, ident, slots, True)


@pytest.mark.parametrize(
    "bad",
    [
        "rss",
        "temperature",
        "busy",
        "cadence",
        "samples",
        "free",
        "delay",
        "nan",
        "p50",
        "p99",
    ],
)
def test_load_and_encode_receipts_are_bounded(bad):
    load = _load()
    perf = dict(
        encode_ms=dict(n=20, p50=2.0, p95=4.0, p99=5.0),
        rss_kib=341,
        samples=[[n, _meter()] for n in (0, 10, 20)],
    )
    c._cost(20, deepcopy(load), deepcopy(perf))
    if bad == "rss":
        perf["rss_kib"] = True
    if bad == "temperature":
        perf["samples"][2][1][1] = 79
    if bad == "busy":
        load["before"][2] = 30
    if bad == "cadence":
        perf["samples"][1][0] = 11
    if bad == "samples":
        perf["samples"].pop()
    if bad == "free":
        perf["samples"][0][1][0] = 1321
    if bad == "delay":
        load["load_ms"] = -1.0
    if bad == "nan":
        perf["encode_ms"]["p95"] = float("nan")
    if bad == "p50":
        perf["encode_ms"]["p50"] = 0
    if bad == "p99":
        perf["encode_ms"]["p99"] = 3.0
    reason = {
        "temperature": "fa1_gpu_budget",
        "free": "fa1_gpu_budget",
        "busy": "fa1_preflight",
        "rss": "wn8_cost",
        "cadence": "wn8_sample",
        "samples": "wn8_cadence",
        "delay": "wn8_load",
    }.get(bad, "wn8_times")
    with pytest.raises(Invalid, match=f"^{reason}$"):
        c._cost(20, load, perf)


@pytest.mark.parametrize(
    "change,reason",
    [
        ({"rss_kib": 0}, "wn8_cost"),
        ({"rss_kib": -2}, "wn8_cost"),
        ({"junk": 1}, "wn8_cost"),
        ({"samples": {}}, "wn8_cadence"),
        ({"encode_ms": dict(n=2, p50=1, p95=1, p99=1)}, "wn8_count"),
        ({"encode_ms": dict(n=1, p50=3, p95=2, p99=4)}, "wn8_times"),
    ],
)
def test_cost_fields_require_valid_shape_and_range(change, reason):
    perf = dict(
        encode_ms=dict(n=1, p50=2.0, p95=3.0, p99=4.0),
        rss_kib=3,
        samples=[[0, _meter()], [1, _meter()]],
    )
    c._cost(1, _load(), perf)
    with pytest.raises(Invalid, match=f"^{reason}$"):
        c._cost(1, _load(), perf | change)


@pytest.mark.parametrize(
    "error,code,status",
    [
        (Invalid("wn8_slice"), "wn8_slice", 2),
        (Invalid("wn8_history"), "wn8_history", 2),
        (Invalid("wn8_changed"), "wn8_changed", 2),
        (Invalid("unrecognized data"), "wn8_inputs_failed", 2),
        (ValueError("do not show"), "wn8_inputs_failed", 2),
        (KeyboardInterrupt(), "wn8_interrupted", 130),
    ],
)
def test_preflight_explains_only_closed_reasons(
    monkeypatch, capsys, error, code, status
):
    def stop(*args):
        raise error

    monkeypatch.setattr(c.inputs.exp, "source", stop)
    assert c.inputs.main(["ignored", "fit"]) == status
    assert capsys.readouterr() == ("", code + "\n")


@pytest.mark.parametrize("keep", [None, 1, 2])
def test_one_changed_matrix_fails_even_if_it_was_not_loaded(
    tmp_path, monkeypatch, keep
):
    pairs = [_folder(tmp_path, monkeypatch, i, change=i == 2) for i in range(1, 3)]
    bank = SimpleNamespace(slots=pairs[0][-1])
    monkeypatch.setattr(c, "_start", lambda *args: (None, {}, {}, dict(count=3), bank))
    with pytest.raises(Invalid, match="wn8_drift"):
        c.verified(
            tmp_path.resolve(), "fit", "", tuple(p[1] for p in pairs), GIT, keep=keep
        )


def test_readonly_preflight_covers_order_and_label_partition(monkeypatch):
    monkeypatch.setitem(c.inputs.COUNTS, "fit", 3)
    pop = c.inputs.Population(SimpleNamespace(inventory={}), _slots())
    mark = pop.inventory()
    assert mark["fit"] == sha(encode({})) and not pop.slots[1][-1].flags.writeable
    pop.slots.reverse()
    assert pop.inventory()["agenda"] != mark["agenda"]
    pop.slots.reverse()
    pop.slots[0] = ("held", *pop.slots[0][1:])
    assert pop.inventory()["agenda"] != mark["agenda"]
    pop.slots.pop()
    with pytest.raises(Invalid, match="wn8_size"):
        pop.inventory()
