"""SB1 shape, accounting, independent reference and fail-closed examples."""

import hashlib
import inspect
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import signal_bands_reference as sb
import signal_bands_verify as verify
from experiment import Invalid


def test_fixed_bank_and_edges():
    specimens = list(sb.fixtures())
    assert len(specimens) == sb.FIXED
    for x in specimens:
        result = sb.spectrum(x)
        if x.any():
            assert all(type(n) is int and 0 <= n <= 100 for n in result)
            assert sum(result) == 100
        else:
            assert result is None
        assert sb.HEADER.unpack(sb.record(x)) == (x.size, hashlib.sha256(x).digest())
    a = np.ones(112000, dtype="<i2")
    assert sb.spectrum(a) == [100, 0, 0, 0]
    a[::2] = -1
    assert sb.spectrum(a) == [0, 0, 0, 100]
    for i in (0, 512, 112000 - 1):
        a.fill(0)
        a[i] = 1
        assert sb.spectrum(a) == [1, 11, 38, 50]


@pytest.mark.parametrize(
    "x",
    [
        np.zeros(0, dtype="<i2"),
        np.zeros(112001, dtype="<i2"),
        np.zeros((1, 1), dtype="<i2"),
        np.zeros(16, dtype=">i2"),
        np.zeros(16, dtype="<f4"),
        np.zeros(16, dtype="<i2")[::2],
    ],
)
def test_signal_shape(x):
    with pytest.raises(Invalid, match="sb1_signal"):
        sb.spectrum(x)


def test_manifest_and_substitution(monkeypatch):
    x = np.ones(2, dtype="<i2")
    bank = (x,) * (sb.ARCHIVE + sb.FIXED)
    with pytest.raises(Invalid, match="sb1_size"):
        verify.inputs(bank[:-1])
    with pytest.raises(Invalid, match="sb1_table"):
        verify.inputs(bank)
    monkeypatch.setattr(sb, "SEAL", sb.digest(sb.manifest(bank)))
    assert verify.inputs(bank) == sb.manifest(bank) + x.tobytes() * len(bank)
    x[1] = 2
    with pytest.raises(Invalid, match="sb1_table"):
        verify.inputs(bank)


def test_schema_does_not_coerce_values_or_missing_measurements():
    x = np.ones(16_000, dtype="<f4") / 2
    ok = sb.digest(x)
    verify.validate([ok, [100, 0, 0, 0]], x)
    for wrong in [
        None,
        [100, False, 0, 0],
        [100.0, 0, 0, 0],
        [100, 0, 0],
        [100, 12, 0, 0],
        [101, -1, 0, 0],
        [99, 1, 0, 0],
        True,
    ]:
        with pytest.raises(Invalid):
            verify.validate([ok, wrong], x)
    with pytest.raises(Invalid, match="sb1_pcm"):
        verify.validate([ok, [100, 0, 0, 0]], -x)
    x.fill(0)
    verify.validate([sb.digest(x), None], x)
    with pytest.raises(Invalid):
        verify.validate([sb.digest(x), [100, 0, 0, 0]], x)


@pytest.fixture(scope="module")
def receipt():
    row = [sb.digest(np.ones(16000, dtype="<f4") / 2), [100, 0, 0, 0]]
    return json.dumps([row] * 6306, separators=(",", ":")).encode() + b"\n"


def test_native_receipt_count_and_uniqueness(receipt):
    line = verify.MARK + receipt
    assert len(verify.extract(b"test harness\n" + line + b"ok\n")) == 6306
    for invalid in (b"", line + line, line.decode(), bytearray(line), None):
        with pytest.raises(Invalid, match="^sb1_receipt$"):
            verify.extract(invalid)
    for rows in (None, [], [[]] * 6305, [[]] * 6307):
        with pytest.raises(Invalid, match="^sb1_rows$"):
            verify.extract(verify.MARK + verify.encode(rows))
    for raw in (b"{\n", b"[] trailing\n", b"\xff\n"):
        with pytest.raises(Invalid, match="^sb1_receipt$"):
            verify.extract(verify.MARK + raw)


@pytest.mark.parametrize(
    "token",
    [b"-0", b"-1", b"-0.0", b"100.0", b"1e2", b"NaN", b"Infinity", b"-Infinity"],
)
def test_wire_accepts_only_unsigned_decimal_integer_tokens(receipt, token):
    if token in (b"100.0", b"1e2"):
        raw = receipt.replace(b"[100,", b"[" + token + b",", 1)
    else:
        raw = receipt.replace(b"[100,0,", b"[100," + token + b",", 1)
    assert raw != receipt
    with pytest.raises(Invalid, match="^sb1_points$"):
        verify.extract(verify.MARK + raw)


@pytest.mark.parametrize("encoding", ["utf-16-be", "utf-16-le", "utf-32", "utf-8-sig"])
def test_wire_rejects_alternate_encodings_of_the_same_rows(receipt, encoding):
    other = receipt[:-1].decode().encode(encoding)
    with pytest.raises(Invalid, match="^sb1_receipt$"):
        verify.extract(verify.MARK + other + b"\n")


def test_only_one_complete_canonical_line_is_evidence(receipt):
    line = verify.MARK + receipt
    for invalid in (
        b"noise\r" + line,
        line[:-1] + b"\r",
        line[:-1] + b"\r\n",
        line[:-1],
        verify.MARK + b" " + receipt,
        line.replace(b"[100,", b"[100, ", 1),
        line + b"noise\r" + line,
    ):
        with pytest.raises(Invalid, match="^sb1_receipt$"):
            verify.extract(invalid)


def test_receipt_decoder_exhaustion_is_a_closed_error(monkeypatch):
    def fail(*args, **kwargs):
        raise RecursionError("canary")

    monkeypatch.setattr(verify, "json", SimpleNamespace(loads=fail))
    with pytest.raises(Invalid, match="^sb1_receipt$"):
        verify.extract(verify.MARK + b"[]\n")


def test_fractional_ties_go_to_the_lower_band_first():
    assert sb._distribute(np.array([1.0, 1, 1, 5])) == [13, 13, 12, 62]
    assert sb._distribute(np.array([0.0, 1, 1, 1])) == [0, 34, 33, 33]
    # At float64 precision 5 * (100 / 150) has a slightly smaller
    # fractional remainder than 2 * (100 / 150). Only the two 2s tie.
    assert sb._distribute(np.array([2.0, 5, 2, 141])) == [2, 3, 1, 94]
    assert sb._distribute(np.array([5.0, 2, 2, 141])) == [3, 2, 1, 94]


def test_matching_hash_cannot_authorize_a_different_pcm_representation():
    sample = np.full(16000, 0.5, dtype="<f4")
    tagged = np.dtype("<f4", metadata={"tag": 1})
    for bad in (
        sample.astype("<f8"),
        sample.astype(">f4"),
        sample.view(tagged),
        sample.reshape(1, -1),
        sample[::2],
        sample[:0],
        np.zeros(112001, dtype="<f4"),
    ):
        row = [hashlib.sha256(bad.tobytes()).hexdigest(), [100, 0, 0, 0]]
        with pytest.raises(Invalid, match="^sb1_signal$"):
            verify.validate(row, bad)
    for bad in (
        0.1,
        -0.0,
        1,
        -1.1,
        np.nan,
        np.inf,
        -np.inf,
        np.nextafter(np.float32(1), np.float32(0)),
    ):
        x = np.array([bad], dtype="<f4")
        with np.errstate(all="raise"), pytest.raises(Invalid, match="^sb1_units$"):
            verify.validate([sb.digest(x), None], x)
    rails = np.arange(-32768, 32768, dtype="<i2")
    assert np.array_equal(sb.units(rails.astype("<f4") / np.float32(32768)), rails)
    for row in (None, {}, (), [1], [1, 2, 3], (sb.digest(sample), [100, 0, 0, 0])):
        with pytest.raises(Invalid, match="^sb1_schema$"):
            verify.validate(row, sample)


def test_bank_requires_inventory_and_checks_each_variant_before_narrowing(monkeypatch):
    data = SimpleNamespace(pcm=tuple(range(975)))
    monkeypatch.setattr(sb.source, "evaluation", lambda root: data)
    monkeypatch.setattr(sb, "fixtures", lambda: ())
    # The real AC5 verifier must still reject an unsealed external object.
    with pytest.raises(Invalid, match="^ac5_inventory$"):
        next(sb.bank(None))
    for wrong in (dict.fromkeys(range(974)), tuple(range(975))):
        monkeypatch.setattr(sb.ac, "inventory", lambda _, wrong=wrong: wrong)
        with pytest.raises(Invalid, match="^sb1_inventory$"):
            next(sb.bank(None))
    monkeypatch.setattr(sb.ac, "inventory", lambda _: dict.fromkeys(reversed(data.pcm)))
    calls = []

    def variant(index, level, profile):
        calls.append((index, level, profile))
        return np.array([1 / 32768 if index == 0 else 1.0], dtype="<f4")

    monkeypatch.setattr(sb.ac, "variant", variant)
    gen = sb.bank(None)
    for _ in range(2):
        assert next(gen).tolist() == [1]
    with pytest.raises(Invalid, match="^sb1_units$"):
        next(gen)
    assert calls == [
        (0, "native", "neutral"),
        (0, "quiet", "neutral"),
        (1, "native", "neutral"),
    ]
    for levels in [("quiet", "native"), list(sb.LEVELS)]:
        monkeypatch.setattr(sb.ac, "LEVELS", levels)
        with pytest.raises(Invalid, match="^sb1_levels$"):
            next(sb.bank(None))


@pytest.fixture
def tiny(monkeypatch):
    """Use real cardinalities, one two-sample impulse and one-sample silences."""
    silence = np.zeros(1, dtype="<i2")
    bank = (np.array([1000, 0], dtype="<i2"),) + (silence,) * 2101
    monkeypatch.setattr(sb, "bank", lambda root: iter(bank))
    monkeypatch.setattr(sb, "SEAL", sb.digest(sb.manifest(bank)))
    monkeypatch.setattr(
        verify,
        "subprocess",
        SimpleNamespace(run=lambda *a, **k: pytest.fail("unexpected child")),
    )
    rows = [
        [sb.digest(np.array(samples, dtype="<f4") / 32768), bands]
        for samples, bands in [
            ([1000, 0], [1, 11, 38, 50]),
            ([4000, 0], [1, 11, 38, 50]),
            ([3923, -151], [1, 10, 36, 53]),
        ]
    ]
    return bank, rows + [[sb.digest(np.zeros(1, dtype="<f4")), None]] * 6303


def test_native_rejects_changed_stdin_before_starting_a_process(tiny, monkeypatch):
    bank, _ = tiny
    packet = verify.inputs(bank)
    pos = sb.HEADER.size * len(bank)
    for bad, code in [
        (bytearray(packet), "sb1_size"),
        (packet[: pos - 1], "sb1_size"),
        (b"\x00" + packet[1:], "sb1_table"),
        (packet[:-1], "sb1_payload"),
        (packet + b"\x00", "sb1_payload"),
        (packet[:-1] + b"\x01", "sb1_payload"),
    ]:
        with pytest.raises(Invalid, match=f"^{code}$"):
            verify.native(bad)
    # Re-sign a toy header so neither seal nor record hash masks the length check.
    for n in (0, 112001):
        raw = bytes(n * 2)
        table = (
            sb.HEADER.pack(n, hashlib.sha256(raw).digest())
            + packet[sb.HEADER.size : pos]
        )
        monkeypatch.setattr(sb, "SEAL", sb.digest(table))
        with pytest.raises(Invalid, match="^sb1_payload$"):
            verify.native(table + raw + packet[pos + 4 :])


def test_full_count_and_private_aggregate_with_fake_child(tiny, monkeypatch, capsys):
    bank, rows = tiny
    encoded = json.dumps(rows, separators=(",", ":")).encode() + b"\n"
    child = SimpleNamespace(
        returncode=0, stdout=b"noise\n" + verify.MARK + encoded, stderr=b"canary"
    )
    calls = []

    def run(cmd, **kwargs):
        assert cmd == [
            "cargo",
            "test",
            "--release",
            "--offline",
            "--locked",
            "-p",
            "nexa-brain",
            "--lib",
            "pipeline::review::archive::signal_levels::oracle::sb1_pinned_bank",
            "--",
            "--ignored",
            "--exact",
            "--test-threads=1",
            "--nocapture",
        ]
        assert kwargs == dict(
            cwd=Path(__file__).resolve().parents[2],
            input=verify.inputs(bank),
            capture_output=True,
            timeout=600,
            check=False,
        )
        calls.append(True)
        return child

    monkeypatch.setattr(verify.subprocess, "run", run)
    monkeypatch.setattr(verify.sys, "argv", ["verify", "canary"])
    assert verify.main() == 0
    printed = capsys.readouterr()
    expected = dict(
        schema="nexa-sb1-numpy-v1",
        synthetic_only=True,
        production_authorized_by_report=False,
        numpy="2.5.5",
        manifest_sha256=sb.SEAL,
        rows_sha256=hashlib.sha256(encoded).hexdigest(),
        fixed=152,
        cuts=975,
        checked=6306,
        absent=6303,
    )
    assert (
        printed.out
        == json.dumps(expected, sort_keys=True, separators=(",", ":")) + "\n"
    )
    assert printed.err == ""
    for status in (101, False):
        child.returncode = status
        assert verify.main() == 1
        assert capsys.readouterr() == ("", "sb1_rust\n")
    assert len(calls) == 3


def test_recheck_counts_profiles_order_and_late_mutation(tiny, monkeypatch):
    bank, rows = tiny
    for profiles in [
        list(sb.PROFILES),
        ("neutral", "hp100", "peak"),
        (*sb.PROFILES, "extra"),
        sb.PROFILES[:-1],
    ]:
        monkeypatch.setattr(sb.ac, "PROFILES", profiles)
        with pytest.raises(Invalid, match="^sb1_profiles$"):
            verify.measure(None)
    monkeypatch.setattr(sb.ac, "PROFILES", sb.PROFILES)
    for bad, code in [
        (rows[1:], "sb1_rows"),
        (rows + rows[:1], "sb1_rows"),
        ([rows[1], rows[0], *rows[2:]], "sb1_pcm"),
        ([[rows[0][0], None], *rows[1:]], "sb1_result"),
    ]:
        monkeypatch.setattr(verify, "native", lambda packet, value=bad: value)
        with pytest.raises(Invalid, match=f"^{code}$"):
            verify.measure(None)

    def changed_after_sealing(packet):
        bank[0].fill(0)
        rows[:3] = [[sb.digest(np.zeros(2, dtype="<f4")), None]] * 3
        return rows

    monkeypatch.setattr(verify, "native", changed_after_sealing)
    with pytest.raises(Invalid, match="^sb1_recheck$"):
        verify.measure(None)


def test_numpy_pin_is_checked_before_loading_inputs(monkeypatch):
    monkeypatch.setattr(verify, "np", SimpleNamespace(__version__="other"))
    monkeypatch.setattr(sb, "bank", lambda root: pytest.fail("unexpected read"))
    with pytest.raises(Invalid, match="^sb1_numpy$"):
        verify.measure(None)


def test_cli_rejects_unexpected_arguments_optimization_and_error_details(
    monkeypatch, capsys
):
    monkeypatch.setattr(verify, "measure", lambda root: pytest.fail("unexpected read"))
    for argv in (["verify"], ["verify", ""], ["verify", "canary", "extra"]):
        monkeypatch.setattr(verify.sys, "argv", argv)
        assert verify.main() == 1
        assert capsys.readouterr() == ("", "sb1_argument\n")
    monkeypatch.setattr(verify.sys, "argv", ["verify", "canary"])
    optimized = vars(verify).copy()
    exec(
        compile(inspect.getsource(verify.main), "<sb1>", "exec", optimize=1), optimized
    )
    assert optimized["main"]() == 1
    assert capsys.readouterr() == ("", "sb1_argument\n")

    class Alias(str):
        pass

    for cause in (
        Invalid("sb1_pcm canary"),
        Invalid("sb1_pcm", "canary"),
        Invalid(Alias("sb1_pcm")),
        Invalid("sb1_canary"),
        IndexError("canary"),
    ):

        def fail(root, error=cause):
            raise error

        monkeypatch.setattr(verify, "measure", fail)
        assert verify.main() == 1
        assert capsys.readouterr() == ("", "sb1_failed\n")
