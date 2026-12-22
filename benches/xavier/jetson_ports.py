"""List candidate Xavier debug consoles and NVIDIA USB devices on a Linux host.

Read-only. Never opens a console or assumes that two USB cables on one board
are adjacent. No libusb, serial package, root privileges or JetPack required.
"""
import argparse
import json
from pathlib import Path
import re


def consoles(serial=Path("/dev/serial/by-path"), tty=Path("/sys/class/tty")):
    # One Quad RS232-HS exposes four ttyUSB devices. Recent udev builds
    # may give each of them both usb- and usbv2- links.
    seen = set()
    for path in sorted(serial.glob("*-usb*-*:1.3-port0")):
        try:
            device = path.resolve(strict=True)
            if device in seen or not re.fullmatch(r"ttyUSB\d+", device.name):
                continue
            node = (tty / device.name / "device").resolve(strict=True)
            ancestor = next(d for d in node.parents if (d / "idVendor").is_file())
            # ttyUSB numbers can be recycled before udev removes old links.
            # For sysfs 3-9.2:1.3 the route in by-path ends in :9.2:1.3-port0.
            route = ancestor.name.partition("-")[2]
            interface = ancestor / f"{ancestor.name}:1.3"
            if not route or not path.name.endswith(f":{route}:1.3-port0"):
                continue
            if node != interface and interface not in node.parents:
                continue
            ids = [(ancestor / key).read_text().strip().lower() for key in ("idVendor", "idProduct")]
            if ids != ["0403", "6011"]:
                continue
        except (OSError, StopIteration):
            continue  # disconnected during enumeration
        seen.add(device)
        yield dict(path=str(path), tty=device.name, usb_port=ancestor.name)


def nvidia_devices(usb=Path("/sys/bus/usb/devices")):
    for root in sorted(usb.glob("*-*")):
        if not re.fullmatch(r"\d+-\d+(?:\.\d+)*", root.name):
            continue
        try:
            if (root / "idVendor").read_text().strip().lower() != "0955":
                continue
            product = (root / "idProduct").read_text().strip().lower()
        except OSError:
            continue
        if not re.fullmatch(r"[0-9a-f]{4}", product):
            continue
        yield dict(usb_port=root.name, product=product)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="emit one JSON object")
    args = parser.parse_args()
    ports = list(consoles())
    devices = list(nvidia_devices())
    if args.json:
        print(json.dumps(dict(consoles=ports, nvidia_usb=devices)))
        return
    print("Candidate AGX Xavier developer kit debug consoles")
    for item in ports:
        print("  {path}  ({tty}, USB {usb_port})".format(**item))
    print("NVIDIA USB devices, listed independently")
    for item in devices:
        print("  {usb_port}  0955:{product}".format(**item))
    print(f"Found {len(ports)} console candidates and {len(devices)} NVIDIA USB devices.")
    print("Confirm each cable and the board identity before targeting it.")


if __name__ == "__main__":
    main()
