"""Read XVF3800 routing and DSP parameters for configured ports. Never set controls.

Usage on the Linux host: python -IB xvf_status.py /etc/nexa/rooms.toml
Requires PyUSB with a libusb-1.0 backend. No ALSA stream, raw audio, GPIO writes
or serial numbers. Register reference: Seeed's python_control/xvf_host.py.
"""

import argparse
import json
import math
import re
import struct
import time
import tomllib
from pathlib import Path

# (resource, control, little-endian response), constrained to non-mutating reads.
REGISTERS = {
    "VERSION": (48, 0, "3B"),
    "GPO_READ_VALUES": (20, 0, "5B"),
    "GPI_READ_VALUES": (36, 0, "3B"),
    "USB_BIT_DEPTH": (48, 8, "2B"),
    "AUDIO_MGR_OP_PACKED": (35, 13, "2B"),
    "AUDIO_MGR_OP_L": (35, 15, "2B"),
    "AUDIO_MGR_OP_R": (35, 19, "2B"),
    "AUDIO_MGR_SELECTED_CHANNELS": (35, 12, "2B"),
    "AUDIO_MGR_OP_UPSAMPLE": (35, 14, "2B"),
    "AUDIO_MGR_MIC_GAIN": (35, 0, "f"),
    "AUDIO_MGR_REF_GAIN": (35, 1, "f"),
    "SHF_BYPASS": (33, 70, "B"),
    "AEC_ASROUTONOFF": (33, 35, "i"),
    "AEC_ASROUTGAIN": (33, 36, "f"),
    "AEC_FIXEDBEAMSONOFF": (33, 37, "i"),
    "AEC_AECCONVERGED": (33, 3, "i"),
    "AEC_RT60": (33, 9, "f"),
    "PP_AGCONOFF": (17, 10, "i"),
    "PP_AGCMAXGAIN": (17, 11, "f"),
    "PP_AGCDESIREDLEVEL": (17, 12, "f"),
    "PP_AGCGAIN": (17, 13, "f"),
    "PP_LIMITONOFF": (17, 19, "i"),
    "PP_MIN_NS": (17, 21, "f"),
    "PP_MIN_NN": (17, 22, "f"),
    "PP_ECHOONOFF": (17, 23, "i"),
    "PP_NLATTENONOFF": (17, 27, "i"),
    "PP_ATTNS_MODE": (17, 32, "i"),
    "PP_ATTNS_NOMINAL": (17, 33, "f"),
    "PP_ATTNS_SLOPE": (17, 34, "f"),
}


def query(device, key: str):
    """Issue one vendor IN request, deferring on saturation or protocol errors."""
    resource, command, fmt = REGISTERS[key]
    n = 1 + struct.calcsize("<" + fmt)
    for attempt in range(3):
        if attempt:
            time.sleep(0.025)
        packet = device.ctrl_transfer(0xC0, 0, 0x80 | command, resource, n, timeout=250)
        if not packet:
            raise ValueError("empty")
        if packet[0] == 64:
            continue
        if packet[0] != 0 or len(packet) != n:
            raise ValueError("status-" + str(packet[0]) if packet[0] else "short")
        values = struct.unpack("<" + fmt, bytes(packet[1:]))
        if not all(math.isfinite(x) for x in values):
            raise ValueError("non-finite")
        if key in ("GPO_READ_VALUES", "GPI_READ_VALUES") and not set(values) <= {0, 1}:
            raise ValueError("invalid GPIO value")
        return values[0] if len(values) == 1 else values
    raise ValueError("deferred")


def port_of(device):
    """Match the physical topology to ALSA config, including hubs."""
    if not device.port_numbers:
        return None
    return str(device.bus) + "-" + ".".join(map(str, device.port_numbers))


def inventory(config):
    import usb.backend.libusb1
    import usb.core
    import usb.util

    backend = usb.backend.libusb1.get_backend()
    if backend is None:
        raise RuntimeError("libusb-1.0 unavailable")
    found = list(
        usb.core.find(idVendor=0x2886, idProduct=0x001A, find_all=True, backend=backend)
    )
    rooms = config["rooms"]
    ports = [r["mic_usb_port"] for r in rooms]
    if len(set(ports)) != len(ports) or not ports:
        raise ValueError("non-unique or missing port")
    for room in rooms:
        port = room["mic_usb_port"]
        if not re.fullmatch(r"[0-9]+-[0-9]+(?:\.[0-9]+)*", port):
            raise ValueError("invalid topology")
        matches = [d for d in found if port_of(d) == port]
        data = {"port": port, "channel": int(room["mic_channel"])}
        if len(matches) != 1:
            yield {**data, "error": "unresolved"}
            continue
        device = matches[0]
        try:
            for name in REGISTERS:
                time.sleep(0.12)
                try:
                    first = query(device, name)
                    if name in ("GPO_READ_VALUES", "GPI_READ_VALUES"):
                        time.sleep(0.1)
                        second = query(device, name)
                        pin = 1 if name == "GPO_READ_VALUES" else 0
                        if first[pin] != second[pin]:
                            raise ValueError("unstable mute indicator")
                        data[name] = {
                            "X0D30_muted" if pin else "X1D09_released": bool(first[pin])
                        }
                    else:
                        data[name] = first
                except ValueError as error:
                    data[name] = {"error": str(error)}
                    if name == "VERSION" or str(error) in ("status-68", "deferred"):
                        break
                except usb.core.USBError:
                    data[name] = {"error": "unavailable"}
                    break
        finally:
            usb.util.dispose_resources(device)
        yield data


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("config", type=Path)
    args = p.parse_args()
    with args.config.open("rb") as f:
        rooms = tomllib.load(f)
    incomplete = False
    for row in inventory(rooms):
        print(json.dumps(row, allow_nan=False), flush=True)
        incomplete |= any(
            key not in row or (isinstance(row[key], dict) and "error" in row[key])
            for key in REGISTERS
        )
    raise SystemExit(int(incomplete))


if __name__ == "__main__":
    main()
