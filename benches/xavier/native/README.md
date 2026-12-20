# Xavier DLA runtime experiments

This subdirectory builds on its own. It has no ggml or model dependency. The Rust module reader targets the fixed-pitch INT8 CHW32 programs used by the Xavier benchmarks. It materializes the submitted address list in task order and exposes a C interface in [dla_module.h](include/dla_module.h).

## Reading a module

Use a 64-bit host with Rust 1.88 or later. For example, with a trusted locally compiled `B65536-S4-L1.dla` produced by the [round-trip builder](../dla_roundtrip_build.cpp), run the following commands from this directory.

```bash
cargo test --locked
cargo run --locked --bin inspect -- /path/to/B65536-S4-L1.dla
cargo build --locked --release --lib
cc -std=c11 -Iinclude tests/module.c target/release/libtegra_dla.a -ldl -lm -pthread -o target/module
target/module /path/to/B65536-S4-L1.dla
```

For a cross-build, add the `aarch64-unknown-linux-gnu` Rust target and pass `--target aarch64-unknown-linux-gnu` to `cargo build`. Link the resulting `target/aarch64-unknown-linux-gnu/release/libtegra_dla.a` on the board. It does not require Rust on the board.

The parser uses the [public NVDA schema](https://github.com/nvdla/sw/blob/79538ba1b52b040a4a4645f630e457fa01839e90/umd/core/src/common/loadable.fbs). Supported inputs have container version 0.8.0, a single native 1.2.0 task, one input, one output and a fixed memory layout. The reader never changes strides or applies pitch relocations. The official open compiler’s 0.12.3 operation and surface lists require a different firmware interface. This code cannot translate them.

`inspect` prints a SHA-256 fingerprint over each ordered segment's size, memory domain, flags, dependency indicator and image length as five little-endian 32-bit words, followed by its initialized bytes. This lets callers compare emitted data across serializations. Check the input and output shapes separately. The fingerprint covers the materialized task, excluding unused container metadata. It does not authenticate the source. Only load trusted locally generated programs. The instruction and data buffers remain opaque, and their internal semantics are outside these checks.

The tests use synthetic in-memory tables or a file supplied at invocation. No NVIDIA compiler output, model weights, firmware or driver headers are distributed here.
