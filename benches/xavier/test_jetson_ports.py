import tempfile
import unittest
from pathlib import Path

from jetson_ports import consoles, nvidia_devices


class TestJetsonPorts(unittest.TestCase):
    def test_cables_are_independent(self):
        with tempfile.TemporaryDirectory() as root:
            base = Path(root)
            links = base / "by-path"
            tty = base / "tty"
            usb = base / "devices"
            links.mkdir()
            for i, (port, vendor, pid) in enumerate([
                ("1-8", "0403", "6011"), ("1-9.2", "0403", "6011"),
                ("1-10", "0403", "6010"), ("2-1.1", "0955", "7019"),
                ("3-2", "0955", "7020"),
            ]):
                dev = usb / port
                dev.mkdir(parents=True)
                (dev / "idVendor").write_text(vendor)
                (dev / "idProduct").write_text(pid)
                for j in range(4):
                    name = "ttyUSB" + str(4 * i + j)
                    (base / name).touch()
                    (tty / name).mkdir(parents=True)
                    interface = dev / f"{port}:1.{j}"
                    interface.mkdir()
                    (tty / name / "device").symlink_to(interface)
                    route = port.split("-", 1)[1]
                    for variant in ("usb", "usbv2"):
                        (links / f"pci-{variant}-0:{route}:1.{j}-port0").symlink_to(base / name)
            (links / "gone-usb-0:56:1.3-port0").symlink_to(base / "missing")
            ports = list(consoles(links, tty))
            self.assertEqual([(p["tty"], p["usb_port"]) for p in ports],
                             [("ttyUSB3", "1-8"), ("ttyUSB7", "1-9.2")])
            self.assertTrue(all("-usb-" in p["path"] for p in ports))
            self.assertEqual(list(nvidia_devices(usb)), [
                dict(usb_port="2-1.1", product="7019"), dict(usb_port="3-2", product="7020")])

    def test_stale_links_after_tty_reuse(self):
        with tempfile.TemporaryDirectory() as root:
            base = Path(root)
            links = base / "by-path"
            links.mkdir()
            usb = base / "devices" / "3-9.2"
            usb.mkdir(parents=True)
            (usb / "idVendor").write_text("0403")
            (usb / "idProduct").write_text("6011")
            for j in (0, 3):
                name = f"ttyUSB{j}"
                (base / name).touch()
                (base / "tty" / name).mkdir(parents=True)
                # A USB-serial child may sit between the tty and the interface.
                node = usb / f"{usb.name}:1.{j}" / name
                node.mkdir(parents=True)
                (base / "tty" / name / "device").symlink_to(node)
            # An old link from another port sorts before the valid alias.
            (links / "pci-usb-0:8:1.3-port0").symlink_to(base / "ttyUSB3")
            # The correct route alone cannot identify a recycled interface.
            (links / "pci-usb-0:9.2:1.3-port0").symlink_to(base / "ttyUSB0")
            valid = links / "pci-usbv2-0:9.2:1.3-port0"
            valid.symlink_to(base / "ttyUSB3")
            self.assertEqual(list(consoles(links, base / "tty")), [
                dict(path=str(valid), tty="ttyUSB3", usb_port="3-9.2")])

    def test_incomplete_device_ids(self):
        with tempfile.TemporaryDirectory() as root:
            usb = Path(root)
            for i, product in enumerate((None, "", "702", "ZZZZ", "7019\n", "ABCD\n"), 1):
                dev = usb / f"1-{i}"
                dev.mkdir()
                (dev / "idVendor").write_text("0955\n")
                if product is not None:
                    (dev / "idProduct").write_text(product)
            self.assertEqual(list(nvidia_devices(usb)), [
                dict(usb_port="1-5", product="7019"), dict(usb_port="1-6", product="abcd")])

    def test_missing_enumeration(self):
        with tempfile.TemporaryDirectory() as root:
            base = Path(root) / "not-mounted"
            self.assertFalse(list(consoles(base, base)))
            self.assertFalse(list(nvidia_devices(base)))


if __name__ == "__main__":
    unittest.main()
