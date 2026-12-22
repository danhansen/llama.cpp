# Running independent experiments on two Jetsons

Give each kit its own power supply and cooling. Put them on the LAN with distinct addresses, hostnames and SSH host keys. Check the hostname, boot ID, kernel, page size, module serial number and cooling on **each** board. Keep that identity check in the workload launcher. A cloned system image may have reused keys, a hostname or a static address. Bring a clone online separately first. Keep the inventory and board identifiers private.

On an AGX Xavier developer kit the [debug micro-USB connector](https://forums.developer.nvidia.com/t/j501-usb-port/67177) exposes a four-interface USB serial adapter. The fourth interface is the usual console at 115200 8N1. Run the following on the host before and after connecting each cable.

```bash
python3 benches/xavier/jetson_ports.py
```

- Label each cable with the board and keep it on the same host port. Use the printed `/dev/serial/by-path` link and check the console banner against the expected system. A path follows a physical USB port through re-enumeration. Rerun the inventory after a reconnect and verify which board is attached before using the path. Device numbers can change and two adapters may present the same name under `by-id`.
- A USB-C data cable connected to the device-mode port is independent of the debug cable. It can be useful for recovery. An OS using regular Ethernet might expose no NVIDIA USB device. For USB networking check for duplicate gadget addresses and routes, or use LAN SSH for both kits.
- The inventory lists NVIDIA USB vendor IDs separately. It cannot associate a serial adapter with a particular USB-C cable. Determine that by plugging in one cable at a time. If recovery is needed, follow the BSP's [USB instance instructions](https://docs.nvidia.com/jetson/archives/r35.6.2/DeveloperGuide/SD/FlashingSupport.html#how-to-find-usb-instance) and select the current recovery device by USB port. Never infer the recovery target from the console device number.

## Fair comparisons

Use a local model, unique results directory and per-board job lock on each machine. Record the build hash, preset, power profile, temperatures, clock readbacks, cache hits and request ID. Keep one timed inference at a time per board and follow it with a separate Nsight replay. Avoid transferring traces while timing a networked client.

Split independent prompts, contexts, optimization candidates or repeat pairs. Run control then candidate on board A and candidate then control on board B. For a larger sweep keep a matched control on **each** board for every workload. Repeat finalists on both. Report each board's time reduction, computed as `100 × (1 − candidate time / control time)`. Differences in absolute speed can come from cooling, memory or BSP differences. Use one board as the reference if hardware differs. Do not add two boards' throughputs to estimate the latency of a single request.
