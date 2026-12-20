"""WT102-M. Synthetic linear projections without weights, training or inference."""

from hashlib import sha256
import json
import os

import numpy as np
import pytest

import ct2_merge as lab
from experiment import Invalid


NAMES = tuple(
    f"model.decoder.layers.{i}.{path}.weight"
    for i in range(4)
    for path in (
        "self_attn.q_proj",
        "self_attn.v_proj",
        "encoder_attn.q_proj",
        "encoder_attn.out_proj",
    )
)
SHAPE = (1280, 1280)
SIZE = 1_310_720
ROWS = [0, 52, 1113, 1279]
COLS = [2, 707, 972]


@pytest.fixture(autouse=True)
def environment(monkeypatch):
    monkeypatch.setenv("OPENBLAS_NUM_THREADS", "1")


def _digest(x):
    return sha256(x.tobytes(order="C")).hexdigest()


def _weights():
    value = np.zeros(SHAPE, dtype="<f2")
    return dict.fromkeys(reversed(NAMES), value)


def _pair():
    return np.zeros((8, 1280), dtype="<f4"), np.zeros((1280, 8), dtype="<f4")


def _raw(a, b):
    return a.tobytes() + b.tobytes() + bytes(SIZE - a.nbytes - b.nbytes)


def test_base_keeps_signed_zeros_subnormals_and_strided_weights_in_separate_copies():
    source = _weights()
    weight = source[NAMES[0]]
    weight.view("<u2")[0, :6] = [0x8000, 1, 0x8001, 0x7BFF, 0xFBFF, 1]
    source[NAMES[1]] = weight.T
    source[NAMES[2]] = weight[::-1]
    original = weight.tobytes()
    result, proof = lab.apply(source, "base", b"")
    assert tuple(result) == tuple(proof["matrices"]) == lab.NAMES == NAMES
    assert proof["changed"] == 0 and proof["arm"] == "base"
    assert proof["adapter_sha256"] == sha256(b"").hexdigest()
    no_update = sha256(bytes(1280 * 1280 * 4)).hexdigest()
    for key in NAMES:
        out = result[key]
        assert out.dtype.str == "<f2" and out.shape == SHAPE and out.flags.c_contiguous
        assert out.flags.owndata and not np.shares_memory(out, source[key])
        assert out.tobytes() == source[key].tobytes()
        digest = _digest(source[key])
        assert proof["matrices"][key] == dict(
            input_sha256=digest,
            update_sha256=no_update,
            output_sha256=digest,
            changed=0,
        )
    result[NAMES[0]][0, 0] = 7
    assert weight.tobytes() == result[NAMES[3]].tobytes() == original


def _linear(a, b, x):
    # Evaluate the two hooks on a three-coordinate input with exact integers.
    hidden = [
        sum(int(a[k, c]) * v for v, c in zip(x, COLS, strict=True)) for k in range(8)
    ]
    return [2 * sum(int(b[r, k]) * hidden[k] for k in range(8)) for r in ROWS]


@pytest.mark.parametrize("arm,offset", [("wla1", 1), ("wla2", 17)])
def test_hook_basis_probes_every_location_axis_rank_and_scale(arm, offset):
    source = _weights()
    pairs, exports = [], []
    for i, name in enumerate(NAMES):
        weight = np.zeros(SHAPE, dtype="<f2")
        weight[np.ix_(ROWS, COLS)] = np.arange(12).reshape(4, 3) + i
        weight.flags.writeable = False
        source[name] = weight
        a, b = _pair()
        for k in range(8):
            a[k, COLS] = [k + j + 1 if k else offset + i for j in range(3)]
            b[ROWS, k] = [1 + ((j + 2) * k + j) % 4 for j in range(4)]
        pairs.append((a, b))
        exports.extend((a.tobytes(), b.tobytes()))
    raw = b"".join(exports)
    assert len(raw) == SIZE
    result, proof = lab.apply(source, arm, raw)
    assert tuple(result) == tuple(proof["matrices"]) == NAMES
    assert proof["schema"] == "wt102-merge-v1" and proof["arm"] == arm
    assert proof["adapter_sha256"] == sha256(raw).hexdigest()
    assert proof["changed"] == 16 * 12
    assert json.loads(json.dumps(proof, allow_nan=False)) == proof
    assert len({row["update_sha256"] for row in proof["matrices"].values()}) == 16
    for name, (a, b) in zip(NAMES, pairs, strict=True):
        weight = source[name]
        delta = np.zeros(SHAPE, dtype="<f4")
        for col in COLS:
            delta[ROWS, col] = _linear(a, b, [int(k == col) for k in COLS])
        expected = (weight.astype("<f4") + delta).astype("<f2")
        out = result[name]
        assert out.dtype.str == "<f2" and out.flags.owndata and out.flags.c_contiguous
        assert not np.shares_memory(out, weight)
        assert out.tobytes() == expected.tobytes()
        assert proof["matrices"][name] == dict(
            input_sha256=_digest(weight),
            update_sha256=_digest(delta),
            output_sha256=_digest(expected),
            changed=12,
        )
        x = (2, -3, 1)
        observed = [
            sum(
                (int(out[r, c]) - int(weight[r, c])) * v
                for v, c in zip(x, COLS, strict=True)
            )
            for r in ROWS
        ]
        assert observed == _linear(a, b, x)


def test_fp32_sum_before_single_half_rounding_and_count_bits():
    source = _weights()
    source[NAMES[0]][0, :2] = 1
    a, b = _pair()
    # First two increments lie just above the half-precision tie at 1.
    # Casting the increment first loses the first bit. Summing in FP64
    # incorrectly keeps the second. The third flips only the zero sign.
    a[0, :3] = [2**-12 + 2**-24, 2**-12 + 2**-26, -(2**-26)]
    b[0, 0] = 1
    with np.errstate(all="raise"):
        result, proof = lab.apply(source, "wla1", _raw(a, b))
    assert result[NAMES[0]].view("<u2")[0, :3].tolist() == [0x3C01, 0x3C00, 0x8000]
    assert source[NAMES[0]].view("<u2")[0, :3].tolist() == [0x3C00, 0x3C00, 0]
    assert proof["changed"] == proof["matrices"][NAMES[0]]["changed"] == 2


@pytest.mark.parametrize(
    ("a0", "b0", "w0"),
    [
        (1e30, 1e30, 0),  # product overflows
        (np.finfo(np.float32).max, 1, 0),  # scaling overflows
        (-32768, 1, 0),  # half conversion overflows
        (8, 1, 65504),  # finite update tips a large weight into overflow
    ],
)
def test_overflow_fails_closed_even_when_caller_ignores_warnings(a0, b0, w0):
    source = _weights()
    source[NAMES[0]][0, 0] = w0
    a, b = _pair()
    a[0, 0], b[0, 0] = a0, b0
    with np.errstate(all="ignore"), pytest.raises(Invalid, match="^wt102m_overflow$"):
        lab.apply(source, "wla1", _raw(a, b))
    assert source[NAMES[0]][0, 0] == w0


@pytest.mark.parametrize(
    "fault",
    [
        "missing",
        "extra",
        "wrong-name",
        "list",
        "double",
        "endian",
        "metadata",
        "short",
        "flat",
        "nan",
        "inf",
        "-inf",
    ],
)
def test_exact_projection_inventory_and_tensor_formats(fault):
    source = _weights()
    key = NAMES[0]
    if fault == "missing":
        del source[key]
    elif fault == "extra":
        source["model.decoder.layers.0.self_attn.k_proj.weight"] = source[key]
    elif fault == "wrong-name":
        source[key.replace(".weight", ".bias")] = source.pop(key)
    elif fault == "list":
        source[key] = []
    elif fault == "double":
        source[key] = source[key].astype("<f8")
    elif fault == "endian":
        source[key] = source[key].astype(">f2")
    elif fault == "metadata":
        source[key] = source[key].view(np.dtype("<f2", metadata={"extra": 1}))
    elif fault == "short":
        source[key] = source[key][:1]
    elif fault == "flat":
        source[key] = source[key].reshape(-1)
    else:
        source[key][-1, -1] = float(fault)
    code = "names" if fault in ("missing", "extra", "wrong-name") else "weight"
    with pytest.raises(Invalid, match=f"^wt102m_{code}$"):
        lab.apply(source, "base", b"")


@pytest.mark.parametrize(
    ("arm", "raw"),
    [
        ("BASE", b""),
        (None, b""),
        ("wla3", b""),
        ("base", b"x"),
        ("base", bytearray()),
        ("wla1", b""),
        ("wla2", None),
        ("wla1", memoryview(b"")),
    ],
)
def test_arm_and_raw_types(arm, raw):
    if arm not in ("base", "wla1", "wla2"):
        code = "arm"
    elif type(raw) is not bytes:
        code = "bytes"
    else:
        code = "base" if arm == "base" else "size"
    with pytest.raises(Invalid, match=f"^wt102m_{code}$"):
        lab.apply(_weights(), arm, raw)


@pytest.mark.parametrize("size", [SIZE - 4, SIZE - 1, SIZE + 1, SIZE + 4])
def test_partial_and_appended_exports(size):
    with pytest.raises(Invalid, match="^wt102m_size$"):
        lab.apply(_weights(), "wla2", bytes(size))


@pytest.mark.parametrize(
    ("index", "value"), [(0, np.inf), (10240, -np.inf), (-1, np.nan)]
)
def test_nonfinite_factors_even_in_the_last_projection(index, value):
    data = np.zeros(SIZE // 4, dtype="<f4")
    data[index] = value
    with pytest.raises(Invalid, match="^wt102m_factors$"):
        lab.apply(_weights(), "wla2", data.tobytes())


@pytest.mark.parametrize("threads", [None, "2"])
def test_single_thread_precondition_has_no_environment_side_effect(
    monkeypatch, threads
):
    if threads is None:
        monkeypatch.delenv("OPENBLAS_NUM_THREADS")
    else:
        monkeypatch.setenv("OPENBLAS_NUM_THREADS", threads)
    with pytest.raises(Invalid, match="^wt102m_threads$"):
        lab.apply(_weights(), "wla1", bytes(SIZE))
    assert os.environ.get("OPENBLAS_NUM_THREADS") == threads


@pytest.mark.parametrize("change", [NAMES[::-1], (NAMES[0],) * 16])
def test_permuted_or_duplicated_projections_are_not_a_recipe(monkeypatch, change):
    monkeypatch.setattr(lab, "NAMES", change)
    with pytest.raises(Invalid, match="^wt102m_recipe$"):
        lab.apply(_weights(), "base", b"")


def test_zero_adapter_still_performs_the_signed_float_addition():
    source = _weights()
    source[NAMES[0]][0, 0] = -0.0
    out, proof = lab.apply(source, "wla2", bytes(SIZE))
    assert proof["changed"] == len(NAMES)
    assert np.signbit(source[NAMES[0]][0, 0]) and not np.signbit(out[NAMES[0]][0, 0])
