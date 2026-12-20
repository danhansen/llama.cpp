//! Bounded reader for the little-endian NVDA tables needed by the T194 backend.
//! Field ordinals follow nvdla/sw umd/core/src/common/loadable.fbs. The three
//! version bytes are an inline struct, not a pointer to another table.

use crate::{Error, Result, check};

#[derive(Clone, Copy)]
pub(crate) struct Buf<'a>(pub &'a [u8]);

#[derive(Clone, Copy)]
pub(crate) struct Table<'a> {
    b: Buf<'a>,
    base: usize,
    vtable: usize,
    slots: usize,
    extent: usize,
}

impl<'a> Buf<'a> {
    fn range(self, base: usize, n: usize) -> Result<&'a [u8]> {
        self.0
            .get(base..)
            .and_then(|tail| tail.get(..n))
            .ok_or(Error::Format)
    }

    fn num(self, base: usize, n: usize) -> Result<u64> {
        let mut v = [0; 8];
        v.get_mut(..n)
            .ok_or(Error::Format)?
            .copy_from_slice(self.range(base, n)?);
        Ok(u64::from_le_bytes(v))
    }

    fn pointer(self, at: usize) -> Result<usize> {
        let delta = self.num(at, 4)? as usize;
        check(delta >= 4 && at.is_multiple_of(4))?;
        let pos = at.checked_add(delta).ok_or(Error::Format)?;
        self.range(pos, 4)?;
        Ok(pos)
    }

    fn table(self, base: usize, max_slots: usize) -> Result<Table<'a>> {
        let d = self.num(base, 4)? as i32;
        let vtable = base
            .checked_add_signed(-(d as isize))
            .ok_or(Error::Format)?;
        let len = self.num(vtable, 2)? as usize;
        let extent = self.num(vtable + 2, 2)? as usize;
        check(len >= 4 && len.is_multiple_of(2) && len / 2 - 2 <= max_slots && extent >= 4)?;
        self.range(vtable, len)?;
        self.range(base, extent)?;
        Ok(Table {
            b: self,
            base,
            vtable,
            slots: len / 2 - 2,
            extent,
        })
    }

    pub fn root(self) -> Result<Table<'a>> {
        check(self.0.len() <= 128 << 20 && self.range(4, 4)? == b"NVDA")?;
        self.table(self.pointer(0)?, 9)
    }

    fn block(self, at: usize, stride: usize, limit: usize) -> Result<(usize, usize)> {
        let p = self.pointer(at)?;
        let count = self.num(p, 4)? as usize;
        check(count <= limit)?;
        self.range(p + 4, count.checked_mul(stride).ok_or(Error::Format)?)?;
        Ok((p + 4, count))
    }
}

impl<'a> Table<'a> {
    fn slot(self, index: usize, n: usize) -> Result<Option<usize>> {
        if index >= self.slots {
            return Ok(None);
        }
        let off = self.b.num(self.vtable + 4 + index * 2, 2)? as usize;
        if off == 0 {
            return Ok(None);
        }
        check(off >= 4 && off + n <= self.extent)?;
        Ok(Some(self.base + off))
    }

    pub fn n(self, k: usize, width: usize) -> Result<u64> {
        match self.slot(k, width)? {
            None => Ok(0),
            Some(addr) => self.b.num(addr, width),
        }
    }

    pub fn bytes(self, k: usize, max: usize) -> Result<&'a [u8]> {
        let Some(slot) = self.slot(k, 4)? else {
            return Ok(&[]);
        };
        let (p, n) = self.b.block(slot, 1, max)?;
        self.b.range(p, n)
    }

    pub fn strings(self, k: usize) -> Result<Vec<&'a [u8]>> {
        let Some(slot) = self.slot(k, 4)? else {
            return Ok(Vec::new());
        };
        let (p, n) = self.b.block(slot, 4, 512)?;
        (0..n)
            .map(|i| {
                let (q, m) = self.b.block(p + 4 * i, 1, 128)?;
                self.b.range(q, m)
            })
            .collect()
    }

    pub fn numbers(self, k: usize, width: usize) -> Result<Vec<u64>> {
        let Some(slot) = self.slot(k, 4)? else {
            return Ok(Vec::new());
        };
        let (p, n) = self.b.block(slot, width, 512)?;
        (0..n).map(|i| self.b.num(p + i * width, width)).collect()
    }

    pub fn entries(self, k: usize, max_fields: usize, limit: usize) -> Result<Vec<Self>> {
        let Some(slot) = self.slot(k, 4)? else {
            return Ok(Vec::new());
        };
        let (p, n) = self.b.block(slot, 4, limit)?;
        (0..n)
            .map(|i| self.b.table(self.b.pointer(p + i * 4)?, max_fields))
            .collect()
    }
}
