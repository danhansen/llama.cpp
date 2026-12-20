//! Device-independent ownership of the submission cursor. Each group can
//! be issued once. After a driver error a prefix may already be running.
use crate::{Error, Result};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct Config {
    pub core: u32,
    pub tiles: u32,
    pub group_size: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Phase {
    Idle,
    Recorded(u32),
    Joined,
    Failed,
}

pub struct Schedule {
    config: Config,
    ticket: u32,
    phase: Phase,
}

impl Schedule {
    pub fn new(config: Config) -> Result<Self> {
        if config.core > 1
            || !(1..=64).contains(&config.tiles)
            || !(1..=16).contains(&config.group_size)
        {
            return Err(Error::InvalidValue);
        }
        Ok(Self {
            config,
            ticket: 0,
            phase: Phase::Idle,
        })
    }
    pub fn retire(&mut self, poll: impl FnOnce() -> Result<()>) -> Result<()> {
        match self.phase {
            Phase::Idle => Ok(()),
            Phase::Joined => {
                poll()?;
                self.phase = Phase::Idle;
                Ok(())
            }
            Phase::Recorded(_) => Err(Error::Busy),
            Phase::Failed => Err(Error::State),
        }
    }
    pub fn record(&mut self, submit: impl FnOnce(u32) -> Result<()>) -> Result<()> {
        if self.phase != Phase::Idle {
            return Err(Error::Busy);
        }
        // The device uses an unsigned greater-or-equal comparison. Never
        // wrap the ticket into a value satisfied by an old fence.
        let next = self.ticket.checked_add(1).ok_or(Error::State)?;
        submit(next)?;
        self.ticket = next;
        self.phase = Phase::Recorded(0);
        Ok(())
    }
    pub fn submit(
        &mut self,
        one: bool,
        mut send: impl FnMut(u32, u32) -> Result<()>,
    ) -> Result<()> {
        let Phase::Recorded(mut offset) = self.phase else {
            return Err(Error::State);
        };
        if offset == self.config.tiles {
            return Err(Error::State);
        }
        while offset < self.config.tiles {
            let n = self.config.group_size.min(self.config.tiles - offset);
            // A failed ioctl may have consumed part of the group. Replaying
            // the list, dropping its buffers or queuing a final wait is unsafe.
            self.phase = Phase::Failed;
            send(offset, n)?;
            offset += n;
            self.phase = Phase::Recorded(offset);
            if one {
                break;
            }
        }
        Ok(())
    }
    pub fn join(&mut self, wait: impl FnOnce(u32) -> Result<()>) -> Result<()> {
        if self.phase != Phase::Recorded(self.config.tiles) {
            return Err(Error::State);
        }
        wait(self.ticket)?;
        self.phase = Phase::Joined;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    const CONFIG: Config = Config {
        core: 1,
        tiles: 9,
        group_size: 4,
    };
    #[test]
    fn partial_then_drain() {
        let mut s = Schedule::new(CONFIG).unwrap();
        let mut seen = vec![];
        assert_eq!(s.submit(false, |_, _| panic!()), Err(Error::State));
        s.record(|v| {
            assert_eq!(v, 1);
            Ok(())
        })
        .unwrap();
        assert_eq!(s.retire(|| panic!()), Err(Error::Busy));
        s.submit(true, |a, b| {
            seen.push((a, b));
            Ok(())
        })
        .unwrap();
        assert_eq!(s.join(|_| panic!()), Err(Error::State));
        s.submit(false, |a, b| {
            seen.push((a, b));
            Ok(())
        })
        .unwrap();
        assert_eq!(seen, [(0, 4), (4, 4), (8, 1)]);
        assert_eq!(s.submit(false, |_, _| panic!()), Err(Error::State));
        s.join(|v| {
            assert_eq!(v, 1);
            Ok(())
        })
        .unwrap();
        assert_eq!(s.retire(|| Err(Error::NotReady)), Err(Error::NotReady));
        assert_eq!(s.record(|_| panic!()), Err(Error::Busy));
        s.retire(|| Ok(())).unwrap();
        s.record(|v| {
            assert_eq!(v, 2);
            Ok(())
        })
        .unwrap();
    }
    #[test]
    fn no_resubmit_after_error() {
        let mut s = Schedule::new(CONFIG).unwrap();
        s.record(|_| Ok(())).unwrap();
        assert_eq!(
            s.submit(false, |_, _| Err(Error::Device)),
            Err(Error::Device)
        );
        assert_eq!(s.submit(false, |_, _| panic!()), Err(Error::State));
        assert_eq!(s.join(|_| panic!()), Err(Error::State));
        assert_eq!(s.retire(|| panic!()), Err(Error::State));
    }
    #[test]
    fn bad_geometry_and_rollover() {
        assert!(Schedule::new(Config { core: 2, ..CONFIG }).is_err());
        assert!(Schedule::new(Config { tiles: 0, ..CONFIG }).is_err());
        assert!(
            Schedule::new(Config {
                group_size: 17,
                ..CONFIG
            })
            .is_err()
        );
        let mut s = Schedule::new(CONFIG).unwrap();
        s.ticket = u32::MAX;
        assert_eq!(s.record(|_| panic!()), Err(Error::State));
    }
}
