"""HF13. Single-reader, input-only USB session for the configured desk.

The caller owns permission checks and must discard the entire sample series
on error. The energy and gain registers are successive reads, not a snapshot.
"""

import math
import struct
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from time import sleep as _sleep

from xvf_status import port_of as _port_of

__all__ = ("desk",)

_ROOMS = {"escritorio", "living", "cocina", "hall"}
_VID, _PID = 0x2886, 0x001A
_Reading = tuple[tuple[float, float, float, float], float]


def _resolve(config):
    rooms = config["rooms"]
    if type(rooms) is not list or len(rooms) != len(_ROOMS):
        raise ValueError
    ports = {r["room_id"]: r["mic_usb_port"] for r in rooms}
    if ports.keys() != _ROOMS or len(set(ports.values())) != len(_ROOMS):
        raise ValueError

    from usb import core, util
    from usb.backend import libusb1

    backend = libusb1.get_backend()
    if backend is None:
        raise ValueError
    found = {}
    for dev in core.find(idVendor=_VID, idProduct=_PID, find_all=True, backend=backend):
        if (
            (dev.idVendor, dev.idProduct) != (_VID, _PID)
            or not dev.port_numbers
            or not all(
                type(n) is int and 1 <= n <= 255 for n in (dev.bus, *dev.port_numbers)
            )
        ):
            raise ValueError
        port = _port_of(dev)
        if port in found:
            raise ValueError
        found[port] = dev
    if found.keys() != set(ports.values()):
        raise ValueError
    return found[ports["escritorio"]], util.dispose_resources


def _once(device, resource, command, fmt):
    # Firmware 2.0.6 can defer the value (64) on the first correctly
    # sized reply. A busy control (68), short read or USB error still aborts.
    length = 1 + struct.calcsize(fmt)
    _sleep(0.120)
    for attempt in range(3):
        if attempt:
            _sleep(0.012)
        packet = device.ctrl_transfer(
            0xC0, 0, 0x80 | command, resource, length, timeout=250
        )
        if len(packet) != length or packet[0] not in (0, 64):
            raise ValueError
        if packet[0] == 0:
            break
    else:
        raise ValueError
    values = struct.unpack(fmt, bytes(packet[1:]))
    if not all(map(math.isfinite, values)):
        raise ValueError
    return values


@contextmanager
def desk(config: dict) -> Iterator[Callable[[], _Reading]]:
    """Yield only read(). A failed read closes the session permanently."""
    try:
        device, dispose = _resolve(config)
    except Exception:
        raise ValueError from None

    def close():
        nonlocal device
        if device is not None:
            active, device = device, None
            try:
                dispose(active)
            except Exception:
                raise ValueError from None

    def read() -> _Reading:
        if device is None:
            raise ValueError
        try:
            energy = _once(device, 33, 80, "<4f")  # AEC_SPENERGY_VALUES
            if min(energy) < 0:
                raise ValueError
            (gain,) = _once(device, 17, 13, "<f")  # PP_AGCGAIN
            if gain <= 0:
                raise ValueError
            return energy, gain
        except Exception:
            close()
            raise ValueError from None

    try:
        try:
            if _once(device, 48, 0, "<3B") != (2, 0, 6):
                raise ValueError
        except Exception:
            raise ValueError from None
        yield read
        if device is None:  # Even a caught read error invalidates the whole session.
            raise ValueError
    finally:
        close()
