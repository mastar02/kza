"""HF13 contract tests. No USB package or hardware needed."""

import struct
import sys
from array import array
from types import SimpleNamespace

import pytest

import xvf_beam
import xvf_status

_VERSION = (0xC0, 0, 0x80, 48, 4, 250)
_ENERGY = (0xC0, 0, 0xD0, 33, 17, 250)
_GAIN = (0xC0, 0, 0x8D, 17, 5, 250)
_GOOD = (
    b"\x00\x02\x00\x06",
    b"\x00" + struct.pack("<4f", 0, 2**-20, 0.5, 14),
    b"\x00" + struct.pack("<f", 32),
)


class _Device:
    idVendor, idProduct = 0x2886, 0x001A
    bus = 2

    def __init__(self, hub, log):
        self.port_numbers = (3, hub)
        self.log = log
        self.responses = []

    @property
    def serial_number(self):
        pytest.fail("serial number requested")

    def ctrl_transfer(self, kind, request, value, index, size, *, timeout):
        self.log.append((kind, request, value, index, size, timeout))
        if not self.responses:
            pytest.fail("unexpected USB request")
        result = self.responses.pop(0)
        if isinstance(result, Exception):
            raise result
        return array("B", result)


@pytest.fixture
def lab(monkeypatch, capsys):
    calls = []
    devices = [_Device(i, calls) for i in range(1, 5)]
    selected = devices[2]
    config = {
        "rooms": [
            {"room_id": room, "mic_usb_port": f"2-3.{port}"}
            for room, port in (
                ("living", 4),
                ("escritorio", 3),
                ("hall", 1),
                ("cocina", 2),
            )
        ]
    }
    backend = object()
    lib = SimpleNamespace(get_backend=lambda: backend)
    discoveries = []

    def find(**options):
        discoveries.append(options)
        return iter(devices)

    def dispose(device):
        if device is not selected:
            pytest.fail("disposed a non-selected device")
        calls.append("closed")

    core = SimpleNamespace(find=find)
    util = SimpleNamespace(dispose_resources=dispose)
    monkeypatch.setitem(sys.modules, "usb", SimpleNamespace(core=core, util=util))
    monkeypatch.setitem(sys.modules, "usb.backend", SimpleNamespace(libusb1=lib))
    monkeypatch.setattr(xvf_beam, "_sleep", calls.append)
    yield SimpleNamespace(
        config=config,
        devices=devices,
        selected=selected,
        calls=calls,
        core=core,
        util=util,
        lib=lib,
        backend=backend,
        discoveries=discoveries,
    )
    assert capsys.readouterr() == ("", "")


def test_desk_only_input_transfers_and_single_release(lab):
    registers = xvf_status.REGISTERS.copy()
    lab.selected.responses = [*_GOOD, bytes(17), b"\0" + struct.pack("<f", 0.125)]
    session = xvf_beam.desk(lab.config)
    assert not lab.discoveries and not lab.calls
    with session as read:
        assert lab.discoveries == [
            dict(idVendor=0x2886, idProduct=0x001A, find_all=True, backend=lab.backend)
        ]
        assert lab.calls == [0.12, _VERSION]
        assert read() == ((0.0, 2**-20, 0.5, 14.0), 32.0)
        assert read() == ((0.0,) * 4, 0.125)
    with pytest.raises(ValueError):
        read()
    assert lab.calls == [0.12, _VERSION] + [0.12, _ENERGY, 0.12, _GAIN] * 2 + ["closed"]
    assert xvf_status.REGISTERS == registers
    assert "AEC_SPENERGY_VALUES" not in registers


@pytest.mark.parametrize(
    "mutation",
    [
        lambda r: r.pop(),
        lambda r: r.append(r[0]),
        lambda r: r[0].pop("room_id"),
        lambda r: r[1].pop("mic_usb_port"),
        lambda r: r[2].update(room_id="otra"),
        lambda r: r[0].update(room_id="escritorio"),
        lambda r: r[0].update(mic_usb_port=r[1]["mic_usb_port"]),
        lambda r: r[0].update(mic_usb_port="02-3.4"),
    ],
)
def test_exact_configured_rooms_and_ports(lab, mutation):
    mutation(lab.config["rooms"])
    with pytest.raises(ValueError) as err, xvf_beam.desk(lab.config):
        pytest.fail("invalid configuration accepted")
    assert not err.value.args and not lab.calls


@pytest.mark.parametrize(
    "mutation",
    [
        lambda d: d.remove(d[0]),
        lambda d: d.append(_Device(5, [])),
        lambda d: d.append(d[2]),
        lambda d: setattr(d[0], "port_numbers", (3, 3)),
        lambda d: setattr(d[2], "port_numbers", (3, 8)),
        lambda d: setattr(d[0], "port_numbers", None),
        lambda d: setattr(d[2], "bus", 0),
        lambda d: setattr(d[1], "bus", 3),
        lambda d: setattr(d[2], "idVendor", 0),
        lambda d: setattr(d[3], "idProduct", 0),
    ],
)
def test_exact_physical_map_before_first_transfer(lab, mutation):
    mutation(lab.devices)
    with pytest.raises(ValueError) as err, xvf_beam.desk(lab.config):
        pytest.fail("invalid topology accepted")
    assert not err.value.args and not lab.calls


@pytest.mark.parametrize("failure", ["pyusb", "backend", "enumeration"])
def test_discovery_failures_are_closed(lab, monkeypatch, failure):
    def partial(**_):
        yield lab.selected
        raise PermissionError("private-marker")

    if failure == "pyusb":
        monkeypatch.setitem(sys.modules, "usb", None)
    elif failure == "backend":
        lab.lib.get_backend = lambda: None
    else:
        lab.core.find = partial
    with pytest.raises(ValueError) as err, xvf_beam.desk(lab.config):
        pytest.fail("discovery error ignored")
    assert not err.value.args and not lab.calls


@pytest.mark.parametrize(
    ("step", "failure"),
    [
        (0, b"\0\2\0\5"),
        (0, b"\0\2\0\6\0"),
        (0, PermissionError("private-marker")),
        (1, b""),
        (1, b"\x40"),
        (1, b"\x44" + bytes(16)),
        (1, bytes(16)),
        (1, bytes(18)),
        (1, b"\0" + struct.pack("<4f", 1, 2, -0.1, 4)),
        (1, b"\0" + struct.pack("<4f", 1, 2, 3, float("nan"))),
        (1, b"\0" + struct.pack("<4f", float("inf"), 2, 3, 4)),
        (2, b"\x44" + bytes(4)),
        (2, bytes(5)),
        (2, b"\0" + struct.pack("<f", -1)),
        (2, b"\0" + struct.pack("<f", float("nan"))),
        (2, b"\0" + struct.pack("<f", float("inf"))),
        (2, TimeoutError("private-marker")),
    ],
)
def test_single_attempt_and_release_on_bad_read(lab, step, failure):
    lab.selected.responses = [*_GOOD[:step], failure]
    with pytest.raises(ValueError) as err, xvf_beam.desk(lab.config) as read:
        read()
    assert not err.value.args
    assert lab.calls == [0.12, _VERSION, 0.12, _ENERGY, 0.12, _GAIN][
        : 2 * (step + 1)
    ] + ["closed"]


def test_a_caught_failure_invalidates_prior_samples_and_future_reads(lab):
    lab.selected.responses = [*_GOOD, _GOOD[1], PermissionError("private-marker")]
    with pytest.raises(ValueError) as err, xvf_beam.desk(lab.config) as read:
        assert read()[1] == 32
        with pytest.raises(ValueError):
            read()
        assert lab.calls[-1] == "closed"
        with pytest.raises(ValueError):
            read()
    assert not err.value.args
    assert lab.calls == [0.12, _VERSION] + [0.12, _ENERGY, 0.12, _GAIN] * 2 + ["closed"]


@pytest.mark.parametrize("step", [0, 1, 2])
@pytest.mark.parametrize("pending", [1, 2, 3])
def test_only_complete_deferred_replies_may_repeat_the_same_read(lab, step, pending):
    # Discard the entire padded response, even when its bytes look like f32.
    retry = b"\x40" + b"\xff" * (len(_GOOD[step]) - 1)
    lab.selected.responses = [*_GOOD[:step], *[retry] * pending, *_GOOD[step:]]
    command = (_VERSION, _ENERGY, _GAIN)[step]
    normal = [0.12, _VERSION, 0.12, _ENERGY, 0.12, _GAIN]
    stop = 2 * (step + 1)
    if pending == 3:
        with pytest.raises(ValueError), xvf_beam.desk(lab.config) as read:
            read()
        assert lab.calls == normal[:stop] + [0.012, command] * 2 + ["closed"]
    else:
        with xvf_beam.desk(lab.config) as read:
            assert read() == ((0.0, 2**-20, 0.5, 14.0), 32.0)
        assert lab.calls == normal[:stop] + [0.012, command] * pending + normal[
            stop:
        ] + ["closed"]


def test_permission_revocation_in_caller_releases_without_read(lab):
    lab.selected.responses = [_GOOD[0]]
    with pytest.raises(PermissionError), xvf_beam.desk(lab.config) as read:
        raise PermissionError
    with pytest.raises(ValueError):
        read()
    assert lab.calls == [0.12, _VERSION, "closed"]


def test_release_error_invalidates_complete_session_and_does_not_retry(lab):
    dispose = lab.util.dispose_resources

    def failed(device):
        dispose(device)
        raise OSError("private-marker")

    lab.util.dispose_resources = failed
    lab.selected.responses = list(_GOOD)
    with pytest.raises(ValueError) as err, xvf_beam.desk(lab.config) as read:
        read()
    assert not err.value.args
    with pytest.raises(ValueError):
        read()
    assert lab.calls == [0.12, _VERSION, 0.12, _ENERGY, 0.12, _GAIN, "closed"]
