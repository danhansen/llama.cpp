//! Tiny host-only reader tests. The generated sections contain placeholder
//! bytes and never cross the hardware interface.
use tegra_dla::{Error, Module, Shape};

struct Writer(Vec<u8>);
impl Writer {
    fn reserve(&mut self, n: usize) -> usize {
        let p = self.0.len().next_multiple_of(8);
        self.0.resize(p + n, 0);
        p
    }
    fn put(&mut self, p: usize, v: u64, n: usize) {
        self.0[p..p + n].copy_from_slice(&v.to_le_bytes()[..n]);
    }
    fn table(&mut self, slot: usize, fields: &[u64]) -> Vec<usize> {
        let v = self.reserve(4 + 2 * fields.len());
        let base = self.reserve(8 + 8 * fields.len());
        self.put(slot, (base - slot) as u64, 4);
        self.put(base, (base - v) as u64, 4);
        self.put(v, (4 + 2 * fields.len()) as u64, 2);
        self.put(v + 2, (8 + 8 * fields.len()) as u64, 2);
        fields
            .iter()
            .enumerate()
            .map(|(i, &value)| {
                let off = 8 + 8 * i;
                if value != 0 {
                    self.put(v + 4 + 2 * i, off as u64, 2);
                }
                self.put(base + off, value, 8);
                base + off
            })
            .collect()
    }
    fn list(&mut self, slot: usize, values: &[u64], width: usize) -> Vec<usize> {
        let p = self.reserve(4 + width * values.len());
        self.put(slot, (p - slot) as u64, 4);
        self.put(p, values.len() as u64, 4);
        values
            .iter()
            .enumerate()
            .map(|(i, &v)| {
                let field = p + 4 + width * i;
                self.put(field, v, width);
                field
            })
            .collect()
    }
    fn string(&mut self, slot: usize, bytes: &[u8]) {
        let p = self.reserve(5 + bytes.len());
        self.put(slot, (p - slot) as u64, 4);
        self.put(p, bytes.len() as u64, 4);
        self.0[p + 4..p + 4 + bytes.len()].copy_from_slice(bytes);
    }
}

#[derive(Clone, Copy, Default)]
struct Change {
    old_firmware: bool,
    repeat_address: bool,
    short_output: bool,
    misplaced: bool,
    stale_pitch: bool,
    sram: bool,
    dependency_bytes: Option<u64>,
}
fn sample(opts: Change) -> Vec<u8> {
    let mut b = Writer(b"\0\0\0\0NVDA".to_vec());
    let root = b.table(0, &[0x800, 1, 1, 1, 1, 1, 1, 0, 1]);
    let task = b.list(root[1], &[1], 4);
    let t = b.table(task[0], &[0, 1, 65535, 1, 0, 1]);
    b.list(
        t[3],
        &[1, 2, 3, 4, 5, 6, if opts.repeat_address { 6 } else { 7 }],
        2,
    );
    b.list(t[5], &[0], 2);
    let names = ["task-0-addr0", "task-0-dep_graph", "task-0-ib", "task-0-db"];
    let dependency = opts.dependency_bytes.unwrap_or(128);
    let sizes = [4096, 64, dependency, 32, 16, 65536, 65536, 4096];
    let mem = b.list(root[2], &[1; 8], 4);
    let addr = b.list(root[3], &[1; 8], 4);
    let obj = b.list(root[5], &[1; 4], 4);
    for i in 0..8 {
        let id = i as u64;
        let present = u64::from((1..=4).contains(&i));
        let flags = [1, 3, 3, 3, 3, 5, 9, 1][i];
        let domain = u64::from(i == 7 && opts.sram);
        let n = sizes[i] - u64::from(i == 6 && opts.short_output);
        let m = b.table(
            mem[i],
            &[
                id,
                domain,
                flags,
                n,
                4096,
                present,
                present,
                0,
                u64::from(i == 6),
            ],
        );
        b.table(addr[i], &[id, id, 0, n]);
        if present == 0 {
            continue;
        }
        let j = i - 1;
        let keys = b.list(m[5], &[1], 4);
        b.string(keys[0], names[j].as_bytes());
        b.list(m[6], &[u64::from(opts.misplaced && i == 2)], 8);
        let ver = if opts.old_firmware { 0x030c00 } else { 0x0201 };
        let blob = b.table(obj[j], &[1, n, 1, [1, 2, 6, 7][j], ver, 1]);
        b.string(blob[0], names[j].as_bytes());
        b.string(blob[5], &vec![i as u8; n as usize]);
    }
    let event = b.list(root[4], &[1], 4);
    b.table(event[0], &[0, 0, 0, 1, 1]);
    for (i, slot) in b.list(root[6], &[1; 2], 4).into_iter().enumerate() {
        let id = i as u64;
        b.table(
            slot,
            &[
                0,
                id,
                5 + id,
                65536,
                0,
                3,
                4,
                2,
                36,
                0,
                1,
                32,
                32,
                64,
                1,
                2048 + u64::from(opts.stale_pitch),
                65536,
                0,
                65536,
            ],
        );
    }
    let submit = b.list(root[8], &[1], 4);
    let t = b.table(submit[0], &[0, 1]);
    b.list(t[1], &[0], 2);
    b.0
}

#[test]
fn shapes_and_images() {
    let data = sample(Change::default());
    let a = Module::parse(&data).unwrap();
    assert_eq!(
        a.input,
        Shape {
            channels: 32,
            height: 32,
            width: 64,
            bytes: 65536
        }
    );
    assert_eq!(a.output, a.input);
    assert_eq!(a.segments.len(), 7);
    assert!(a.segments[1].dependency);
    assert_eq!(a.segments[1].image, vec![2; 128]);
    assert!(a.segments[4].image.is_empty());
    let b = Module::parse(&sample(Change {
        sram: true,
        ..Change::default()
    }))
    .unwrap();
    assert_ne!(a.fingerprint(), b.fingerprint());
}

#[test]
fn unsupported_layouts() {
    let base = Change::default();
    assert_eq!(
        Module::parse(&sample(Change {
            old_firmware: true,
            ..base
        }))
        .unwrap_err(),
        Error::Firmware
    );
    for opts in [
        Change {
            repeat_address: true,
            ..base
        },
        Change {
            short_output: true,
            ..base
        },
        Change {
            misplaced: true,
            ..base
        },
        Change {
            stale_pitch: true,
            ..base
        },
    ] {
        assert_eq!(Module::parse(&sample(opts)).unwrap_err(), Error::Format);
    }
    let mut data = sample(base);
    data.truncate(data.len() - 1);
    assert_eq!(Module::parse(&data).unwrap_err(), Error::Format);
    data[4] = b'?';
    assert_eq!(Module::parse(&data).unwrap_err(), Error::Format);
}

#[test]
fn reset_extent_tracks_per_tile_storage() {
    for n in [0, 16, 4096, 4544, 8191, 8192, 8208] {
        let data = sample(Change {
            dependency_bytes: Some(n),
            ..Change::default()
        });
        let result = Module::parse(&data);
        if n == 0 || n % 16 != 0 || n > 8192 {
            assert_eq!(result.unwrap_err(), Error::Format);
        } else {
            let parsed = result.unwrap();
            let reset = parsed.segments.iter().find(|s| s.dependency).unwrap();
            assert_eq!(reset.image.len(), n as usize);
            assert_eq!(reset.size as u64, n);
        }
    }
}
