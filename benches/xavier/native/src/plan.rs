//! Parse a fixed-shape, single-task Xavier loadable.
//!
//! This validates the wrapper and materializes the specified memory images.
//! The firmware instruction and data buffers are opaque. Never treat structural
//! checks as authorization to run an unknown program.
use crate::flat::{Buf, Table};
use crate::{Error, Result, check};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};

pub const MAX_FILE: usize = 128 << 20;
/// The pristine reset image and each writable copy have this capacity.
const MAX_DEPENDENCY: usize = 8 << 10;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(C)]
pub struct Shape {
    pub channels: u32,
    pub height: u32,
    pub width: u32,
    pub bytes: u32,
}

#[derive(Debug)]
pub struct Segment {
    pub size: u32,
    pub domain: u32,
    pub flags: u32,
    pub dependency: bool,
    pub image: Vec<u8>,
}

#[derive(Debug)]
pub struct Module {
    pub input: Shape,
    pub output: Shape,
    pub segments: Vec<Segment>,
}

fn tensor(t: Table<'_>, index: usize) -> Result<(Shape, usize)> {
    check(t.n(1, 2)? == index as u64 && t.n(4, 8)? == 0)?;
    let id = t.n(2, 2)? as usize;
    for (k, v) in [3, 4, 2, 36, 0].into_iter().enumerate() {
        check(t.n(5 + k, 1)? == v)?;
    }
    // Batch one, planar groups of 32 signed bytes. No padding or slicing.
    let c = t.n(11, 4)?;
    let h = t.n(12, 4)?;
    let w = t.n(13, 4)?;
    check(t.n(10, 4)? == 1 && (32..=8192).contains(&c) && c % 32 == 0)?;
    check((1..=8192).contains(&w) && (1..=8192).contains(&h))?;
    let bytes = c * h * w;
    check(bytes <= 64 << 20 && t.n(3, 8)? == bytes)?;
    for (k, v) in [1, 32 * w, 32 * w * h, 0, bytes, 0, 0, 0]
        .into_iter()
        .enumerate()
    {
        check(t.n(14 + k, 4)? == v)?;
    }
    Ok((
        Shape {
            channels: c as u32,
            height: h as u32,
            width: w as u32,
            bytes: bytes as u32,
        },
        id,
    ))
}

fn objects(root: Table<'_>) -> Result<BTreeMap<&[u8], &[u8]>> {
    let mut blobs = BTreeMap::new();
    let mut fw = BTreeSet::new();
    for t in root.entries(5, 6, 512)? {
        let key = t.bytes(0, 128)?;
        let data = t.bytes(5, MAX_FILE)?;
        check(!key.is_empty() && !data.is_empty() && t.n(1, 8)? == data.len() as u64)?;
        check(blobs.insert(key, data).is_none())?;
        let interface = t.n(2, 4)?;
        let sub = t.n(3, 4)?;
        if interface == 1 {
            if t.n(4, 3)? != 0x0201 {
                return Err(Error::Firmware);
            }
            match (key, sub) {
                (b"task-0-addr0", 1) => check(data.len() == 64)?,
                (b"task-0-dep_graph", 2) => {
                    check(data.len() <= MAX_DEPENDENCY && data.len() % 16 == 0)?
                }
                (b"task-0-ib", 6) | (b"task-0-db", 7) => (),
                _ => return Err(Error::Unsupported),
            }
            check(fw.insert(sub))?;
        } else {
            check(interface == 0 && sub == 0 && t.n(4, 3)? == 0)?;
        }
    }
    check(fw.len() == 4)?;
    Ok(blobs)
}

impl Module {
    pub fn parse(data: &[u8]) -> Result<Self> {
        let root = Buf(data).root()?;
        if root.n(0, 3)? != 0x0800 {
            return Err(Error::Unsupported);
        }
        let mut blobs = objects(root)?;
        let tasks = root.entries(1, 6, 1)?;
        let events = root.entries(4, 5, 1)?;
        let submits = root.entries(8, 2, 1)?;
        let tensors = root.entries(6, 22, 2)?;
        check(tasks.len() == 1 && events.len() == 1 && submits.len() == 1 && tensors.len() == 2)?;
        let task = tasks[0];
        check(task.n(0, 2)? == 0 && task.n(1, 4)? == 1 && task.n(2, 2)? == 0xffff)?;
        check(task.numbers(4, 2)?.is_empty() && task.numbers(5, 2)? == [0])?;
        let event = events[0];
        check(
            event.n(0, 2)? == 0
                && event.n(1, 1)? == 0
                && event.n(2, 2)? == 0
                && event.n(3, 4)? == 1
                && event.n(4, 1)? == 1,
        )?;
        check(submits[0].n(0, 2)? == 0 && submits[0].numbers(1, 2)? == [0])?;
        let (input, in_id) = tensor(tensors[0], 0)?;
        let (output, out_id) = tensor(tensors[1], 1)?;
        check(in_id != out_id)?;
        let memories = root.entries(2, 9, 65)?;
        let addresses = root.entries(3, 4, 65)?;
        let order = task.numbers(3, 2)?;
        check(order.len() + 1 == memories.len() && memories.len() == addresses.len())?;
        check((1..memories.len()).contains(&in_id) && (1..memories.len()).contains(&out_id))?;
        let mut indices = order.clone();
        indices.sort_unstable();
        check(indices.into_iter().eq(1..memories.len() as u64))?;
        // These records describe optional pitch changes. Keep the original
        // tensor strides. Relocation offsets are never dereferenced or applied.
        for r in root.entries(7, 6, 32)? {
            let target = r.n(0, 2)? as usize;
            check(
                (target == in_id || target == out_id)
                    && r.n(1, 2)? == 0
                    && r.n(3, 4)? == 1
                    && r.n(4, 4)? == 4
                    && matches!(r.n(5, 1)?, 1 | 2),
            )?;
        }
        let mut total = 0;
        let mut segments = Vec::with_capacity(order.len());
        for (pos, id) in order.into_iter().enumerate() {
            let j = id as usize;
            let m = memories[j];
            let a = addresses[j];
            let size = m.n(3, 8)?;
            check(
                m.n(0, 2)? == id
                    && a.n(0, 2)? == id
                    && a.n(1, 2)? == id
                    && a.n(2, 8)? == 0
                    && a.n(3, 8)? == size,
            )?;
            check((1..=MAX_FILE as u64).contains(&size) && m.n(4, 4)? == 4096)?;
            total += size;
            check(total <= 256 << 20)?;
            let domain = m.n(1, 1)?;
            let flags = m.n(2, 2)?;
            let keys = m.strings(5)?;
            let offsets = m.numbers(6, 8)?;
            check(keys.len() == offsets.len() && keys.is_empty() == (flags != 3))?;
            check(domain == 0 || (domain == 1 && size <= 2 << 20 && flags == 1))?;
            check(m.n(7, 2)? == 0 && m.n(8, 2)? == u64::from(j == out_id))?;
            if j == in_id {
                check(flags == 5 && size == input.bytes as u64)?;
            } else if j == out_id {
                check(flags == 9 && size == output.bytes as u64)?;
            } else {
                check(matches!(flags, 1 | 3))?;
            }
            let mut image = if keys.is_empty() {
                vec![]
            } else {
                vec![0; size as usize]
            };
            let mut spans = Vec::new();
            let mut dependency = false;
            let mut first = false;
            for (key, off) in keys.iter().zip(offsets) {
                let bytes = blobs.remove(key).ok_or(Error::Format)?;
                let end = off.checked_add(bytes.len() as u64).ok_or(Error::Format)?;
                check(end <= size && spans.iter().all(|&(p, q)| q <= off || end <= p))?;
                spans.push((off, end));
                if key.starts_with(b"task-") {
                    check(off == 0 && end == size && keys.len() == 1)?;
                    dependency = *key == b"task-0-dep_graph";
                    first = *key == b"task-0-addr0";
                } else {
                    check(key.starts_with(b"tb-"))?;
                }
                image[off as usize..end as usize].copy_from_slice(bytes);
            }
            check((pos == 0) == first)?;
            segments.push(Segment {
                size: size as u32,
                domain: domain as u32,
                flags: flags as u32,
                dependency,
                image,
            });
        }
        check(
            blobs
                .iter()
                .all(|(key, value)| key.starts_with(b"property_") && value.len() == 8),
        )?;
        Ok(Self {
            input,
            output,
            segments,
        })
    }

    /// Identify exactly what will be submitted in task address order. This
    /// deliberately ignores unordered table entries and unused relocations.
    pub fn fingerprint(&self) -> [u8; 32] {
        let mut hasher = Sha256::new();
        for s in &self.segments {
            for n in [
                s.size,
                s.domain,
                s.flags,
                u32::from(s.dependency),
                s.image.len() as u32,
            ] {
                hasher.update(n.to_le_bytes());
            }
            hasher.update(&s.image);
        }
        hasher.finalize().into()
    }
}
