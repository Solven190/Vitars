//! The kernel's virtual timers (`sceKernelCreateTimer` and friends).
//!
//! A timer is a stopwatch over the same virtual clock every other guest-visible time call
//! reads. It is also an event object: `sceKernelSetTimerEvent` arms an event at a logical
//! timer count, and a thread waits on it with `sceKernelWaitEvent` for the timer pattern.
//! The schedule is stored in the timer's own count domain, so stopping the timer pauses
//! the event with the count and starting it resumes both together.
//!
//! [`KernelTimers`] owns the timers outright; the clock reading each operation needs is handed
//! in as `now`. The `VitaState` methods the NID handlers call forward to it from
//! `state_kobjects.rs`. It needs nothing from the rest of the host.

/// A live virtual timer. It is a stopwatch, so what is stored is `accrued_us` (banked
/// by every stop) plus the clock reading it was last started at; the current count is
/// derived, never ticked. That is what keeps it exact under a scheduler that does not
/// run in real time - a timer that were incremented per frame would measure frames.
struct TimerRec {
    uid: i32,
    /// Every live uid naming this timer: the creator's plus one per open.
    /// Delete/close removes one; the timer dies with the last.
    aliases: Vec<i32>,
    /// The name passed to `sceKernelCreateTimer`, which is the key `sceKernelOpenTimer`
    /// resolves - a lookup key, not just a label.
    name: String,
    attr: u32,
    running: bool,
    /// Microseconds banked by previous stops.
    accrued_us: u64,
    /// The clock reading at the last start; meaningless unless `running`.
    started_us: u64,
    event: Option<TimerEvent>,
}

/// An armed (or last armed) timer event. `schedule` is the logical timer count at
/// which it next fires; it is reported as zero once disarmed.
#[derive(Clone, Copy)]
struct TimerEvent {
    pulse: bool,
    interval: u64,
    repeat: bool,
    schedule: u64,
    armed: bool,
}

impl TimerRec {
    fn count(&self, now: u64) -> u64 {
        if self.running {
            self.accrued_us
                .saturating_add(now.saturating_sub(self.started_us))
        } else {
            self.accrued_us
        }
    }
}

/// Every live kernel timer. See the module docs.
#[derive(Default)]
pub(super) struct KernelTimers {
    timers: Vec<TimerRec>,
}

impl KernelTimers {
    pub(super) fn create(&mut self, uid: i32, name: &str, attr: u32) {
        self.timers.push(TimerRec {
            uid,
            aliases: vec![uid],
            name: name.to_string(),
            attr,
            running: false,
            accrued_us: 0,
            started_us: 0,
            event: None,
        });
    }

    pub(super) fn by_name(&self, name: &str) -> Option<i32> {
        self.timers.iter().find(|t| t.name == name).map(|t| t.uid)
    }

    /// The creator uid of the timer any live alias names.
    pub(super) fn resolve(&self, uid: i32) -> Option<i32> {
        self.timers
            .iter()
            .find(|t| t.aliases.contains(&uid))
            .map(|t| t.uid)
    }

    fn get(&self, uid: i32) -> Option<&TimerRec> {
        self.timers.iter().find(|t| t.aliases.contains(&uid))
    }

    fn get_mut(&mut self, uid: i32) -> Option<&mut TimerRec> {
        self.timers.iter_mut().find(|t| t.aliases.contains(&uid))
    }

    /// Open the named timer under the fresh uid `alias`.
    pub(super) fn open(&mut self, name: &str, alias: i32) -> Option<i32> {
        let t = self.timers.iter_mut().find(|t| t.name == name)?;
        t.aliases.push(alias);
        Some(alias)
    }

    /// Close one opened uid; the creating uid is refused. `Some(Some(creator))`
    /// when it was the last and the timer was destroyed, `Some(None)` when
    /// other uids keep it live.
    pub(super) fn close(&mut self, uid: i32) -> Option<Option<i32>> {
        let idx = self
            .timers
            .iter()
            .position(|t| t.uid != uid && t.aliases.contains(&uid))?;
        self.timers[idx].aliases.retain(|&a| a != uid);
        if self.timers[idx].aliases.is_empty() {
            Some(Some(self.timers.remove(idx).uid))
        } else {
            Some(None)
        }
    }

    pub(super) fn start(&mut self, uid: i32, now: u64) -> Option<bool> {
        let t = self.get_mut(uid)?;
        let already = t.running;
        if !already {
            t.running = true;
            t.started_us = now;
        }
        Some(already)
    }

    pub(super) fn stop(&mut self, uid: i32, now: u64) -> Option<bool> {
        let t = self.get_mut(uid)?;
        let was_running = t.running;
        if was_running {
            t.accrued_us = t.count(now);
            t.running = false;
        }
        Some(was_running)
    }

    pub(super) fn time_us(&self, uid: i32, now: u64) -> Option<u64> {
        self.get(uid).map(|t| t.count(now))
    }

    pub(super) fn exists(&self, uid: i32) -> bool {
        self.get(uid).is_some()
    }

    pub(super) fn set_time_us(&mut self, uid: i32, us: u64, now: u64) -> Option<u64> {
        let t = self.get_mut(uid)?;
        let before = t.count(now);
        t.accrued_us = us;
        t.started_us = now;
        Some(before)
    }

    /// Delete the creating uid; an opened uid is refused. Returns
    /// `Some(Some(creator))` when it was the last uid and the timer was
    /// destroyed, `Some(None)` when opened uids keep it live.
    pub(super) fn delete(&mut self, uid: i32) -> Option<Option<i32>> {
        let idx = self
            .timers
            .iter()
            .position(|t| t.uid == uid && t.aliases.contains(&uid))?;
        self.timers[idx].aliases.retain(|&a| a != uid);
        if self.timers[idx].aliases.is_empty() {
            Some(Some(self.timers.remove(idx).uid))
        } else {
            Some(None)
        }
    }

    pub(super) fn name(&self, uid: i32) -> &str {
        self.get(uid).map(|t| t.name.as_str()).unwrap_or("")
    }

    pub(super) fn attr(&self, uid: i32) -> u32 {
        self.get(uid).map(|t| t.attr).unwrap_or(0)
    }

    pub(super) fn running(&self, uid: i32) -> bool {
        self.get(uid).is_some_and(|t| t.running)
    }

    // Timer info fields: name, attr, active, base, current, schedule, interval,
    // pulse, repeat. Schedule is zero when no event is armed.
    #[allow(clippy::type_complexity)]
    pub(super) fn info(
        &self,
        uid: i32,
        now: u64,
    ) -> Option<(&str, u32, bool, u64, u64, u64, u64, bool, bool)> {
        let t = self.get(uid)?;
        let base = if t.running {
            t.started_us.saturating_sub(t.accrued_us)
        } else {
            t.accrued_us
        };
        let (schedule, interval, pulse, repeat) = match t.event {
            Some(e) => (
                if e.armed { e.schedule } else { 0 },
                e.interval,
                e.pulse,
                e.repeat,
            ),
            None => (0, 0, false, false),
        };
        Some((
            t.name.as_str(),
            // An opened UID reports the opened attribute bit over the
            // creation attr; the creating UID does not.
            t.attr | if uid == t.uid { 0 } else { 0x0008_0000 },
            t.running,
            base,
            t.count(now),
            schedule,
            interval,
            pulse,
            repeat,
        ))
    }

    /// Arm an event `interval` counts from the current count, replacing any armed one.
    pub(super) fn set_event(
        &mut self,
        uid: i32,
        pulse: bool,
        interval: u64,
        repeat: bool,
        now: u64,
    ) -> Option<()> {
        let t = self.get_mut(uid)?;
        t.event = Some(TimerEvent {
            pulse,
            interval,
            repeat,
            schedule: t.count(now).saturating_add(interval),
            armed: true,
        });
        Some(())
    }

    /// Remaining counts before the armed event, `None` inside when none is armed.
    pub(super) fn event_remaining(&self, uid: i32, now: u64) -> Option<Option<u64>> {
        let t = self.get(uid)?;
        Some(match t.event {
            Some(e) if e.armed => Some(e.schedule.saturating_sub(t.count(now))),
            _ => None,
        })
    }

    /// Disarm the event. `None` for an unknown uid.
    pub(super) fn cancel_event(&mut self, uid: i32) -> Option<()> {
        let t = self.get_mut(uid)?;
        if let Some(e) = &mut t.event {
            e.armed = false;
        }
        Some(())
    }

    /// Fire every due event, returning `(uid, pulse)` per firing. A repeating event
    /// advances past every elapsed interval at once; a zero interval cannot repeat.
    pub(super) fn due_events(&mut self, now: u64) -> Vec<(i32, bool)> {
        let mut fired = Vec::new();
        for t in &mut self.timers {
            if !t.running {
                continue;
            }
            let count = t.count(now);
            let Some(e) = &mut t.event else { continue };
            if !e.armed || count < e.schedule {
                continue;
            }
            fired.push((t.uid, e.pulse));
            let next = if e.repeat && e.interval > 0 {
                let elapsed = count - e.schedule;
                let steps = elapsed / e.interval + 1;
                steps
                    .checked_mul(e.interval)
                    .and_then(|advance| e.schedule.checked_add(advance))
                    .filter(|&next| next > count)
            } else {
                None
            };
            if let Some(next) = next {
                e.schedule = next;
            } else {
                e.armed = false;
            }
        }
        fired
    }

    /// Process-clock deadlines of every armed running event, with their uids.
    pub(super) fn event_deadlines(&self, now: u64) -> Vec<(u64, i32)> {
        self.timers
            .iter()
            .filter(|t| t.running)
            .filter_map(|t| match t.event {
                Some(e) if e.armed => Some((
                    now.saturating_add(e.schedule.saturating_sub(t.count(now))),
                    t.uid,
                )),
                _ => None,
            })
            .collect()
    }
}
