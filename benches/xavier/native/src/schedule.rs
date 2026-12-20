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
    Armed(usize),
    Recorded(u32),
    Joined(usize),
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
            Phase::Joined(_) => {
                poll()?;
                self.phase = Phase::Idle;
                Ok(())
            }
            Phase::Armed(_) | Phase::Recorded(_) => Err(Error::Busy),
            Phase::Failed => Err(Error::State),
        }
    }
    pub fn can_record(&self, stream: usize) -> bool {
        match self.phase {
            Phase::Idle => true,
            Phase::Armed(target) | Phase::Joined(target) => stream == target,
            _ => false,
        }
    }
    // Ordering a new producer after a pending join uses a GPU event. A
    // split launch must record the input on the stream which acquired it.
    pub fn acquire(&mut self, stream: usize, bind: impl FnOnce(bool) -> Result<()>) -> Result<()> {
        let wait = match self.phase {
            Phase::Idle => false,
            Phase::Joined(last) => last != stream,
            Phase::Failed => return Err(Error::State),
            _ => return Err(Error::Busy),
        };
        bind(wait)?;
        self.phase = Phase::Armed(stream);
        Ok(())
    }
    pub fn record(&mut self, stream: usize, submit: impl FnOnce(u32) -> Result<()>) -> Result<()> {
        if !self.can_record(stream) {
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
    pub fn join(&mut self, stream: usize, wait: impl FnOnce(u32) -> Result<()>) -> Result<()> {
        if self.phase != Phase::Recorded(self.config.tiles) {
            return Err(Error::State);
        }
        wait(self.ticket)?;
        self.phase = Phase::Joined(stream);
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
        s.record(1, |v| {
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
        assert_eq!(s.join(2, |_| panic!()), Err(Error::State));
        s.submit(false, |a, b| {
            seen.push((a, b));
            Ok(())
        })
        .unwrap();
        assert_eq!(seen, [(0, 4), (4, 4), (8, 1)]);
        assert_eq!(s.submit(false, |_, _| panic!()), Err(Error::State));
        s.join(2, |v| {
            assert_eq!(v, 1);
            Ok(())
        })
        .unwrap();
        assert_eq!(s.retire(|| Err(Error::NotReady)), Err(Error::NotReady));
        assert_eq!(s.record(1, |_| panic!()), Err(Error::Busy));
        s.retire(|| Ok(())).unwrap();
        s.record(1, |v| {
            assert_eq!(v, 2);
            Ok(())
        })
        .unwrap();
    }
    #[test]
    fn consecutive_launches_and_acquisition() {
        let mut q = Schedule::new(CONFIG).unwrap();
        q.acquire(1, |wait| {
            assert!(!wait);
            Ok(())
        })
        .unwrap();
        assert_eq!(q.record(2, |_| panic!()), Err(Error::Busy));
        q.record(1, |_| Ok(())).unwrap();
        assert_eq!(q.acquire(1, |_| panic!()), Err(Error::Busy));
        q.submit(false, |_, _| Ok(())).unwrap();
        q.join(1, |_| Ok(())).unwrap();
        assert!(q.can_record(1));
        q.record(1, |v| {
            assert_eq!(v, 2);
            Ok(())
        })
        .unwrap();
        q.submit(false, |_, _| Ok(())).unwrap();
        q.join(2, |_| Ok(())).unwrap();
        q.acquire(1, |wait| {
            assert!(wait);
            Ok(())
        })
        .unwrap();
        assert_eq!(q.retire(|| panic!()), Err(Error::Busy));
        q.record(1, |v| {
            assert_eq!(v, 3);
            Ok(())
        })
        .unwrap();
    }
    #[test]
    fn no_resubmit_after_error() {
        let mut s = Schedule::new(CONFIG).unwrap();
        s.record(1, |_| Ok(())).unwrap();
        assert_eq!(
            s.submit(false, |_, _| Err(Error::Device)),
            Err(Error::Device)
        );
        assert_eq!(s.submit(false, |_, _| panic!()), Err(Error::State));
        assert_eq!(s.join(2, |_| panic!()), Err(Error::State));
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
        assert_eq!(s.record(1, |_| panic!()), Err(Error::State));
    }
}
