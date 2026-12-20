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
    prefix: Option<(usize, u32)>,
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
            prefix: None,
            phase: Phase::Idle,
        })
    }
    // Each group may reread the same immutable activation slots. Count
    // outputs against all tiles because later work can overlap their users.
    pub(crate) fn fits_slots(
        &self,
        slots: u32,
        input_bytes: u32,
        output_bytes: u32,
        input_capacity: usize,
        output_capacity: usize,
    ) -> bool {
        slots != 0
            && self.config.tiles.is_multiple_of(slots)
            && slots as usize * input_bytes as usize <= input_capacity
            && self.config.tiles as usize * output_bytes as usize <= output_capacity
    }
    pub fn retire(&mut self, poll: impl FnOnce() -> Result<()>) -> Result<()> {
        match self.phase {
            Phase::Idle => Ok(()),
            Phase::Joined(_) => {
                if let Err(error) = poll() {
                    if error != Error::NotReady {
                        self.phase = Phase::Failed;
                    }
                    return Err(error);
                }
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
        // Stream validation and queue contention fail before any device
        // work. A CUDA failure can follow a queued reset kernel.
        // Do not release the control buffer or reuse this ticket then.
        let previous = self.phase;
        self.phase = Phase::Failed;
        if let Err(error) = submit(next) {
            if matches!(
                error,
                Error::InvalidValue | Error::Unsupported | Error::Busy
            ) {
                self.phase = previous;
            }
            return Err(error);
        }
        self.ticket = next;
        self.prefix = None;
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
    fn wait_on(&mut self, stream: usize, wait: impl FnOnce(u32) -> Result<()>) -> Result<()> {
        if self.prefix.is_some_and(|(s, _)| s != stream) {
            return Err(Error::Busy);
        }
        if let Err(error) = wait(self.ticket) {
            if !matches!(error, Error::InvalidValue | Error::Unsupported) {
                self.phase = Phase::Failed;
            }
            return Err(error);
        }
        Ok(())
    }
    // Keep the launch live. Only the final event, ordered after all prefix
    // consumers, allows a new producer or safe destruction.
    pub fn prefix(
        &mut self,
        stream: usize,
        count: u32,
        wait: impl FnOnce(u32) -> Result<()>,
    ) -> Result<()> {
        if count == 0 || count >= self.config.tiles {
            return Err(Error::InvalidValue);
        }
        let Phase::Recorded(submitted) = self.phase else {
            return Err(Error::State);
        };
        if count > submitted || self.prefix.is_some_and(|(_, n)| count <= n) {
            return Err(Error::State);
        }
        self.wait_on(stream, wait)?;
        self.prefix = Some((stream, count));
        Ok(())
    }
    pub fn join(&mut self, stream: usize, wait: impl FnOnce(u32) -> Result<()>) -> Result<()> {
        if self.phase != Phase::Recorded(self.config.tiles) {
            return Err(Error::State);
        }
        self.wait_on(stream, wait)?;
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
    fn busy_queue_preserves_armed_stream_and_ticket() {
        let mut s = Schedule::new(CONFIG).unwrap();
        s.acquire(7, |_| Ok(())).unwrap();
        assert_eq!(s.record(7, |_| Err(Error::Busy)), Err(Error::Busy));
        assert_eq!(s.record(8, |_| panic!()), Err(Error::Busy));
        s.record(7, |ticket| {
            assert_eq!(ticket, 1);
            Ok(())
        })
        .unwrap();
        s.submit(false, |_, _| Ok(())).unwrap();
        s.join(7, |_| Ok(())).unwrap();
        s.retire(|| Ok(())).unwrap();
    }
    #[test]
    fn ordered_prefix_is_not_a_join() {
        let mut s = Schedule::new(CONFIG).unwrap();
        assert_eq!(s.prefix(2, 1, |_| panic!()), Err(Error::State));
        s.record(1, |_| Ok(())).unwrap();
        s.submit(true, |_, _| Ok(())).unwrap();
        for count in [0, CONFIG.tiles, u32::MAX] {
            assert_eq!(s.prefix(2, count, |_| panic!()), Err(Error::InvalidValue));
        }
        assert_eq!(s.prefix(2, 5, |_| panic!()), Err(Error::State));
        s.prefix(2, 4, |ticket| {
            assert_eq!(ticket, 1);
            Ok(())
        })
        .unwrap();
        assert_eq!(s.retire(|| panic!()), Err(Error::Busy));
        assert_eq!(s.prefix(2, 4, |_| panic!()), Err(Error::State));
        s.submit(false, |_, _| Ok(())).unwrap();
        assert_eq!(s.prefix(1, 8, |_| panic!()), Err(Error::Busy));
        s.prefix(2, 8, |_| Ok(())).unwrap();
        assert_eq!(s.join(1, |_| panic!()), Err(Error::Busy));
        s.join(2, |_| Ok(())).unwrap();
        s.record(2, |_| Ok(())).unwrap();
        s.submit(false, |_, _| Ok(())).unwrap();
        s.prefix(1, 1, |ticket| {
            assert_eq!(ticket, 2);
            Ok(())
        })
        .unwrap();
        assert_eq!(s.prefix(1, 2, |_| Err(Error::Cuda)), Err(Error::Cuda));
        assert_eq!(s.join(1, |_| panic!()), Err(Error::State));
    }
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
    fn invalid_stream_is_retryable_but_failed_record_is_terminal() {
        let mut s = Schedule::new(CONFIG).unwrap();
        for error in [Error::InvalidValue, Error::Unsupported] {
            assert_eq!(s.record(1, |_| Err(error)), Err(error));
            assert!(s.can_record(2));
        }
        assert_eq!(s.record(2, |_| Err(Error::Cuda)), Err(Error::Cuda));
        assert!(!s.can_record(2));
        assert_eq!(s.retire(|| panic!()), Err(Error::State));
    }
    #[test]
    fn join_and_completion_errors_retain_active_memory() {
        for fail_join in [true, false] {
            let mut s = Schedule::new(CONFIG).unwrap();
            s.record(1, |_| Ok(())).unwrap();
            s.submit(false, |_, _| Ok(())).unwrap();
            assert_eq!(
                s.join(2, |_| Err(Error::Unsupported)),
                Err(Error::Unsupported)
            );
            if fail_join {
                assert_eq!(s.join(2, |_| Err(Error::Cuda)), Err(Error::Cuda));
            } else {
                s.join(2, |_| Ok(())).unwrap();
                assert_eq!(s.retire(|| Err(Error::Device)), Err(Error::Device));
            }
            assert_eq!(s.retire(|| panic!()), Err(Error::State));
            assert!(!s.can_record(2));
            assert_eq!(s.acquire(2, |_| panic!()), Err(Error::State));
        }
    }
    #[test]
    fn repeated_inputs_have_independent_outputs() {
        let s = Schedule::new(Config { tiles: 6, ..CONFIG }).unwrap();
        for slots in [1, 2, 3, 6] {
            let size = slots as usize * 1024;
            assert!(s.fits_slots(slots, 1024, 512, size, 3072));
            assert!(!s.fits_slots(slots, 1024, 512, size - 1, 3072));
            assert!(!s.fits_slots(slots, 1024, 512, size, 3071));
        }
        for bad in [0, 4, 5, 7, u32::MAX] {
            assert!(!s.fits_slots(bad, 1024, 512, usize::MAX, usize::MAX));
        }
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
