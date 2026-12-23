use super::*;

// The kernel synchronization API the NID handlers call. The state and the logic are
// [`SyncObjects`]'s (`host/sync.rs`); every method here supplies what that type cannot see -
// the clock, the calling thread, a fresh uid, the scheduler's queues - and forwards.
impl VitaState {
    // semaphores

    /// Create a semaphore, returning its SceUID. `name`, `attr` and `max` are kept
    /// because they are observable: `sceKernelOpenSema` resolves the name and
    /// `sceKernelGetSemaInfo` reports all three.
    pub fn create_sema(&mut self, name: &str, attr: u32, init: i32, max: i32) -> i32 {
        let uid = self.new_uid();
        self.sync.create_sema(uid, name, attr, init, max);
        uid
    }

    /// Whether a semaphore with this uid currently exists.
    #[inline]
    pub fn sema_exists(&self, uid: i32) -> bool {
        let uid = self.sync.guest_uid(uid);
        self.sync.sema_exists(uid)
    }

    /// `sceKernelDeleteSema`: end the creating UID; opened UIDs keep the
    /// semaphore live, and only the last UID's end destroys it and releases
    /// its parked waiters with WAIT_DELETE. `false` for an unknown or
    /// opened uid.
    pub fn delete_sema(&mut self, uid: i32) -> bool {
        if !self.sema_exists(uid) || !self.sync.is_creator_uid(uid) {
            return false;
        }
        let Some((canonical, last)) = self.sync.take_reference(uid) else {
            return false;
        };
        if last {
            let mut cx = sched!(self);
            self.sync.delete_sema(&mut cx, canonical);
        }
        true
    }

    /// The SceUID of the live semaphore created with this name, if any.
    /// `sceKernelOpenSema` resolves a name to the existing object rather than making
    /// a new one, so this is the lookup behind it. First match wins, which matches a
    /// kernel that refuses a duplicate openable name.
    #[inline]
    pub fn sema_by_name(&self, name: &str) -> Option<i32> {
        self.sync.sema_by_name(name)
    }

    /// Everything `sceKernelGetSemaInfo` reports: `(name, attr, init, current, max,
    /// waiting threads)`. The waiter count is derived from the park queue rather than
    /// stored, so it cannot drift from the threads actually blocked.
    #[inline]
    pub fn sema_info(&self, uid: i32) -> Option<(&str, u32, i32, i32, i32, i32)> {
        let uid = self.info_uid(uid);
        self.sync.sema_info(uid)
    }

    // opened UIDs and counted close

    /// The creating uid a guest uid names, for handlers that must act on the
    /// object after a delete has dropped its reference records.
    pub fn sync_canonical(&self, uid: i32) -> i32 {
        self.sync.guest_uid(uid)
    }

    /// A guest uid for an info report: the uid itself, so an opened UID
    /// keeps its opened attribute bit, or -1 for a creating uid already
    /// closed under its opened UIDs.
    fn info_uid(&self, uid: i32) -> i32 {
        if self.sync.guest_uid(uid) == -1 {
            -1
        } else {
            uid
        }
    }

    /// Mint an opened UID for the live openable object `canonical`.
    fn open_alias(&mut self, canonical: Option<i32>) -> Option<i32> {
        let canonical = canonical?;
        let alias = self.new_uid();
        self.sync.register_alias(canonical, alias);
        Some(alias)
    }

    /// `sceKernelOpenSema`: a fresh UID for the named semaphore.
    pub fn open_sema(&mut self, name: &str) -> Option<i32> {
        let canonical = self.sync.sema_by_name(name);
        self.open_alias(canonical)
    }

    /// `sceKernelOpenMutex`: a fresh UID for the named mutex.
    pub fn open_mutex(&mut self, name: &str) -> Option<i32> {
        let canonical = self.sync.mutex_by_name(name);
        self.open_alias(canonical)
    }

    /// `sceKernelOpenCond`: a fresh UID for the named condition variable.
    pub fn open_cond(&mut self, name: &str) -> Option<i32> {
        let canonical = self.sync.cond_by_name(name);
        self.open_alias(canonical)
    }

    /// `sceKernelOpenRWLock`: a fresh UID for the named reader/writer lock.
    pub fn open_rwlock(&mut self, name: &str) -> Option<i32> {
        let canonical = self.sync.rwlock_by_name(name);
        self.open_alias(canonical)
    }

    /// `sceKernelOpenEventFlag`: a fresh UID for the named event flag.
    pub fn open_event_flag(&mut self, name: &str) -> Option<i32> {
        let canonical = self.sync.event_flag_by_name(name);
        self.open_alias(canonical)
    }

    /// `sceKernelOpenMsgPipe`: a fresh UID for the named message pipe.
    pub fn open_msg_pipe(&mut self, name: &str) -> Option<i32> {
        let canonical = self.sync.msg_pipe_by_name(name);
        self.open_alias(canonical)
    }

    /// `sceKernelCloseSema`: end this opened UID; ending the last UID destroys the
    /// semaphore and releases its waiters. `false` for an unknown or creating UID.
    pub fn close_sema(&mut self, uid: i32) -> bool {
        if !self.sema_exists(uid) || !self.sync.is_opened_uid(uid) {
            return false;
        }
        let Some((canonical, last)) = self.sync.take_reference(uid) else {
            return false;
        };
        if last {
            let mut cx = sched!(self);
            self.sync.delete_sema(&mut cx, canonical);
        }
        true
    }

    /// `sceKernelCloseMutex`: end this opened UID; ending the last UID destroys the
    /// mutex and releases its lockers. `false` for an unknown or creating UID.
    pub fn close_mutex(&mut self, w: &mut dyn GuestWords, uid: i32) -> bool {
        if !self.mutex_exists(uid) || !self.sync.is_opened_uid(uid) {
            return false;
        }
        let Some((canonical, last)) = self.sync.take_reference(uid) else {
            return false;
        };
        if last {
            let mut cx = sched!(self);
            self.sync.delete_mutex(&mut cx, w, canonical);
        }
        true
    }

    /// `sceKernelCloseCond`: end this opened UID; ending the last UID destroys the
    /// condition variable and releases its waiters. `false` if unknown or creating.
    pub fn close_cond(&mut self, w: &mut dyn GuestWords, uid: i32) -> bool {
        if !self.cond_exists(uid) || !self.sync.is_opened_uid(uid) {
            return false;
        }
        let Some((canonical, last)) = self.sync.take_reference(uid) else {
            return false;
        };
        if last {
            let mut cx = sched!(self);
            self.sync.delete_cond(&mut cx, w, canonical);
        }
        true
    }

    /// `sceKernelCloseRWLock`: end this opened UID; ending the last UID destroys
    /// the lock and releases its lockers. `false` for an unknown or creating UID.
    pub fn close_rwlock(&mut self, uid: i32) -> bool {
        if self.rwlock_info(uid).is_none() || !self.sync.is_opened_uid(uid) {
            return false;
        }
        let Some((canonical, last)) = self.sync.take_reference(uid) else {
            return false;
        };
        if last {
            let mut cx = sched!(self);
            self.sync.delete_rwlock(&mut cx, canonical);
        }
        true
    }

    /// `sceKernelCloseEventFlag`: end this opened UID; ending the last UID destroys
    /// the flag and releases its waiters. A simple event or timer sharing
    /// the storage is its own family and is refused here.
    pub fn close_event_flag(&mut self, uid: i32) -> bool {
        if !self.event_flag_exists(uid) || !self.sync.is_opened_uid(uid) {
            return false;
        }
        let Some((canonical, last)) = self.sync.take_reference(uid) else {
            return false;
        };
        if last {
            let pattern = self.sync.event_pattern(canonical);
            let mut cx = sched!(self);
            if self.sync.delete_event_flag(&mut cx, canonical) {
                self.stamp_deleted_pattern(canonical, pattern);
            }
        }
        true
    }

    /// `sceKernelCloseMsgPipe`: end this opened UID; ending the last UID destroys
    /// the pipe and releases its receivers. `false` for an unknown or creating UID.
    pub fn close_msg_pipe(&mut self, uid: i32) -> bool {
        if self.msg_pipe(uid).is_none() || !self.sync.is_opened_uid(uid) {
            return false;
        }
        let Some((canonical, last)) = self.sync.take_reference(uid) else {
            return false;
        };
        if last && self.sync.msg_pipe_remove(canonical) {
            let mut cx = sched!(self);
            self.sync.msgpipe_release(
                &mut cx,
                canonical,
                crate::host_calls::SCE_KERNEL_ERROR_WAIT_DELETE,
            );
        }
        true
    }

    /// Whether signalling `uid` by `n` would push its count past the MAXIMUM it was created
    /// with - `None` when no such semaphore exists.
    ///
    /// A SEMAPHORE HAS A CEILING AND THE KERNEL ENFORCES IT.
    ///
    /// `sceKernelCreateSema` takes a `maxCount`, and a signal that would exceed it is REFUSED
    /// with `SCE_KERNEL_ERROR_SEMA_OVF`, leaving the count where it was. This engine used to
    /// add unconditionally, which turns a BINARY semaphore (`max = 1`, the shape a handshake
    /// between a producer and one consumer uses) into a counter: the consumer's next wait is
    /// then satisfied by a count the device would never have handed it, so it runs a second
    /// time on data that arrived once. That is not a stall, it is a DESYNC, and it surfaces
    /// wherever the two ends next expect to agree.
    #[inline]
    pub fn sema_signal_overflows(&self, uid: i32, n: i32) -> Option<bool> {
        let uid = self.sync.guest_uid(uid);
        self.sync.sema_signal_overflows(uid, n)
    }

    /// Try to take `need` from semaphore `uid` without blocking. Returns true if
    /// the count was available (and consumed), false otherwise.
    #[inline]
    pub fn sema_try_acquire(&mut self, uid: i32, need: i32) -> bool {
        let uid = self.sync.guest_uid(uid);
        self.sync.sema_try_acquire(uid, need)
    }

    /// Wait on a semaphore: take `n` from its count (never blocks in the single-
    /// thread model; the count floors at 0).
    #[inline]
    pub fn sema_wait(&mut self, uid: i32, n: i32) {
        let uid = self.sync.guest_uid(uid);
        self.sync.sema_wait(uid, n)
    }

    /// Signal a semaphore: add `n` to its count.
    #[inline]
    pub fn sema_signal(&mut self, uid: i32, n: i32) {
        let uid = self.sync.guest_uid(uid);
        self.sync.sema_signal(uid, n)
    }

    /// `sceKernelCancelSema`: release the waiters with WAIT_CANCEL and set the
    /// count. `None` when `uid` is not a semaphore. Returns how many waiters
    /// there were.
    pub fn sema_cancel(&mut self, uid: i32, set_count: i32) -> Option<i32> {
        let uid = self.sync.guest_uid(uid);
        let mut cx = sched!(self);
        self.sync.sema_cancel(&mut cx, uid, set_count)
    }

    /// Park the current thread waiting for `need` signals on semaphore `uid`.
    /// `timeout_us` of 0 is an infinite wait; non-zero arms a deadline at
    /// `now + timeout_us`, after which the wait is woken with
    /// `SCE_KERNEL_ERROR_WAIT_TIMEOUT` even if no signal arrives.
    pub fn sema_block(&mut self, uid: i32, need: i32, timeout_us: u32) {
        let deadline = (timeout_us != 0).then(|| self.virtual_us + timeout_us as u64);
        self.sema_block_callback(uid, need, deadline, false, 0);
    }

    /// [`Self::sema_block`] with an absolute deadline and the `...CB` flags.
    pub fn sema_block_callback(
        &mut self,
        uid: i32,
        need: i32,
        deadline: Option<u64>,
        callback: bool,
        timeout_addr: u32,
    ) {
        let uid = self.sync.guest_uid(uid);
        self.sema_block_for(self.current, uid, need, deadline, callback, timeout_addr);
    }

    /// [`Self::sema_block_callback`] for a named owner (callback resumption,
    /// where the current thread is the delivery thread, not the waiter).
    pub fn sema_block_for(
        &mut self,
        owner: i32,
        uid: i32,
        need: i32,
        deadline: Option<u64>,
        callback: bool,
        timeout_addr: u32,
    ) {
        let began = (
            self.virtual_us,
            self.clock_from_quanta_us,
            self.clock_from_wall_us,
            self.clock_from_idle_us,
        );
        self.sync.sema_block(
            uid,
            owner,
            need,
            deadline,
            began,
            callback,
            timeout_addr,
        );
    }

    /// Signal semaphore `uid` by `n`, then release every parked waiter the new
    /// count can satisfy (in FIFO order), consuming the count for each. Preemptive
    /// counterpart of [`sema_signal`](Self::sema_signal).
    pub fn sema_signal_wake(&mut self, uid: i32, n: i32) {
        let uid = self.sync.guest_uid(uid);
        let mut cx = sched!(self);
        self.sync.sema_signal_wake(&mut cx, uid, n)
    }

    // heavyweight mutexes

    /// Publish where the KERNEL MUTEX TABLE lives, once the scheduler knows the host-mirror
    /// block's guest address. Before this the table address is zero, which
    /// [`crate::vita::kmutex::owns_entry`] reads as "no table" - so a mutex created earlier is
    /// host-resident and stays so, which is correct rather than merely safe.
    #[inline]
    pub fn set_mutex_table(&mut self, addr: u32) {
        self.sync.set_mutex_table(addr)
    }

    /// Where the KERNEL MUTEX TABLE lives, for the diagnostics that dump it.
    #[inline]
    pub fn mutex_table(&self) -> u32 {
        self.sync.mutex_table()
    }

    /// The table address the engine may cache for the fast
    /// kernel-mutex imports, or 0 for none: ownership is only
    /// tracked under the preemptive scheduler, so the
    /// single-thread model - where lock and unlock are no-ops
    /// that seed no depth - must not let a fast form write a
    /// depth the handlers would never have written.
    #[inline]
    pub fn fast_mutex_table(&self) -> u32 {
        if self.is_preemptive() {
            self.sync.mutex_table()
        } else {
            0
        }
    }

    /// Create a recursive mutex, recording its state (preemptive ownership
    /// tracking), and return its SceUID.
    ///
    /// The uid claims its table entry here when that entry is free. A COLLISION - another live
    /// mutex already owns the entry this uid indexes - leaves the newcomer host-resident for
    /// its whole life, which is exactly what every kernel mutex was before the table existed.
    /// Refused rather than shared, because two mutexes in one entry would each read the
    /// other's owner.
    pub fn create_mutex(
        &mut self,
        w: &mut dyn GuestWords,
        name: &str,
        attr: u32,
        init: i32,
    ) -> i32 {
        let uid = self.new_uid();
        // Ownership is preemptive-mode state: in the single-thread model lock
        // and unlock are no-ops, so seeding the creation depth there would
        // freeze it in the info report. `init` is still recorded as given.
        let creator = self.is_preemptive().then_some(self.current);
        self.sync.create_mutex(w, uid, name, attr, init, creator);
        uid
    }

    /// What `sceKernelGetMutexInfo` reports for `uid`: `(name, attr, init count, current
    /// count, owner thread or 0, waiting threads)`, from whichever home the mutex's ownership
    /// lives in. `None` for an unknown id.
    #[inline]
    pub fn mutex_info(
        &self,
        w: &dyn GuestWords,
        uid: i32,
    ) -> Option<(String, u32, i32, i32, i32, i32)> {
        let uid = self.info_uid(uid);
        self.sync.mutex_info(w, uid)
    }

    /// Lock mutex `uid` for the current thread. Returns true if acquired (free, or
    /// already held by this thread - recursive), false if the caller was parked
    /// behind the current owner (return [`SvcOutcome::Block`]).
    #[inline]
    pub fn mutex_lock(&mut self, w: &mut dyn GuestWords, uid: i32) -> bool {
        let uid = self.sync.guest_uid(uid);
        self.sync.mutex_lock(w, uid, self.current, 1, None)
    }

    /// Whether `uid` names a created kernel mutex.
    #[inline]
    pub fn mutex_exists(&self, uid: i32) -> bool {
        let uid = self.sync.guest_uid(uid);
        self.sync.mutex_exists(uid)
    }

    /// Whether mutex `uid` was created recursive.
    #[inline]
    pub fn mutex_recursive(&self, uid: i32) -> bool {
        let uid = self.sync.guest_uid(uid);
        self.sync.mutex_recursive(uid)
    }

    /// Whether the current thread owns mutex `uid`.
    #[inline]
    pub fn mutex_owned_by_current(&self, w: &dyn GuestWords, uid: i32) -> bool {
        let uid = self.sync.guest_uid(uid);
        self.sync.mutex_owned_by(w, uid, self.current)
    }

    /// The live openable mutex created with this name, if any.
    #[inline]
    pub fn mutex_by_name(&self, name: &str) -> Option<i32> {
        self.sync.mutex_by_name(name)
    }

    /// `sceKernelDeleteMutex`: end the creating UID; opened UIDs keep the
    /// mutex live, and only the last UID's end destroys it and releases its
    /// parked lockers with WAIT_DELETE. `false` for an unknown or opened uid.
    pub fn delete_mutex(&mut self, w: &mut dyn GuestWords, uid: i32) -> bool {
        if !self.mutex_exists(uid) || !self.sync.is_creator_uid(uid) {
            return false;
        }
        let Some((canonical, last)) = self.sync.take_reference(uid) else {
            return false;
        };
        if last {
            let mut cx = sched!(self);
            self.sync.delete_mutex(&mut cx, w, canonical);
        } else {
            // The creating uid is dead but opened uids keep the
            // mutex live. Its table entry names the dead uid,
            // which the fast kernel-mutex form would still take
            // at face value, so ownership moves home to the
            // record and the entry is freed - the collision
            // fallback shape, for the rest of its life.
            self.sync.mutex_evacuate_table(w, canonical);
        }
        true
    }

    /// `sceKernelCancelMutex`: release the parked lockers with WAIT_CANCEL, then reset
    /// the lock to `new_count` for the caller (free at or below zero). `None` when
    /// `uid` is not a mutex; `Err` is the refusal code for an impossible depth.
    pub fn mutex_cancel(
        &mut self,
        w: &mut dyn GuestWords,
        uid: i32,
        new_count: i32,
    ) -> Option<Result<i32, u32>> {
        let uid = self.sync.guest_uid(uid);
        let owner = self.is_preemptive().then_some(self.current);
        let mut cx = sched!(self);
        self.sync.mutex_cancel(&mut cx, w, uid, new_count, owner)
    }

    /// [`mutex_lock`](Self::mutex_lock) with `sceKernelLockMutex`'s timeout:
    /// a parked caller wakes with `SCE_KERNEL_ERROR_WAIT_TIMEOUT` at the deadline.
    #[inline]
    pub fn mutex_lock_timed(
        &mut self,
        w: &mut dyn GuestWords,
        uid: i32,
        count: i32,
        timeout_us: Option<u32>,
    ) -> bool {
        let uid = self.sync.guest_uid(uid);
        let deadline = timeout_us.map(|us| self.virtual_us + us as u64);
        self.sync
            .mutex_lock(w, uid, self.current, count, deadline)
    }

    /// Whether deepening mutex `uid` by `count` for the current owner would
    /// overflow its recursion depth (`SCE_KERNEL_ERROR_MUTEX_LOCK_OVF`).
    #[inline]
    pub fn mutex_lock_overflows(&self, w: &dyn GuestWords, uid: i32, count: i32) -> bool {
        let uid = self.sync.guest_uid(uid);
        self.sync.mutex_lock_overflows(w, uid, self.current, count)
    }

    /// Whether locking mutex `uid` right now would contend (another thread owns
    /// it). Used by `sceKernelTryLockMutex`, which fails rather than blocks.
    #[inline]
    pub fn mutex_contended(&self, w: &dyn GuestWords, uid: i32) -> bool {
        let uid = self.sync.guest_uid(uid);
        self.sync.mutex_contended(w, uid, self.current)
    }

    /// Unlock mutex `uid`. When the recursion count reaches zero, hand ownership to
    /// the next parked waiter (FIFO) and wake it.
    pub fn mutex_unlock(&mut self, w: &mut dyn GuestWords, uid: i32) -> Result<(), u32> {
        self.mutex_unlock_count(w, uid, 1)
    }

    /// [`mutex_unlock`](Self::mutex_unlock) releasing `count` levels at once.
    pub fn mutex_unlock_count(
        &mut self,
        w: &mut dyn GuestWords,
        uid: i32,
        count: i32,
    ) -> Result<(), u32> {
        let uid = self.sync.guest_uid(uid);
        let mut cx = sched!(self);
        self.sync.mutex_unlock(&mut cx, w, uid, count)
    }

    // reader/writer locks

    /// Create a reader/writer lock, free, and return its SceUID.
    pub fn create_rwlock(&mut self, name: &str, attr: u32) -> i32 {
        let uid = self.new_uid();
        self.sync.create_rwlock(uid, name, attr);
        uid
    }

    /// `sceKernelDeleteRWLock`: end the creating UID; opened UIDs keep the
    /// lock live, and only the last UID's end destroys it and wakes its
    /// parked lockers with `SCE_KERNEL_ERROR_WAIT_DELETE`. `false` for an
    /// unknown or opened uid.
    pub fn delete_rwlock(&mut self, uid: i32) -> bool {
        if self.rwlock_info(uid).is_none() || !self.sync.is_creator_uid(uid) {
            return false;
        }
        let Some((canonical, last)) = self.sync.take_reference(uid) else {
            return false;
        };
        if last {
            let mut cx = sched!(self);
            self.sync.delete_rwlock(&mut cx, canonical);
        }
        true
    }

    /// The live openable reader/writer lock created with this name, if any.
    #[inline]
    pub fn rwlock_by_name(&self, name: &str) -> Option<i32> {
        self.sync.rwlock_by_name(name)
    }

    /// Take reader/writer lock `uid` for the current thread, for reading or writing, if it can
    /// be taken NOW. Never parks - [`Self::rwlock_block`] does that on [`RwLockResult::Busy`].
    ///
    /// A reader gets in while no OTHER thread writes and no writer is queued (a queued writer
    /// holds later readers back, or a steady stream of readers starves it). A thread that
    /// already holds the lock re-takes it in either mode when the lock is RECURSIVE - including
    /// a read under its own write, and a read while a writer is queued, which would otherwise
    /// deadlock the thread on itself. A writer gets in while nobody else holds it at all.
    #[inline]
    pub fn rwlock_try(&mut self, uid: i32, write: bool) -> RwLockResult {
        let uid = self.sync.guest_uid(uid);
        self.sync.rwlock_try(uid, write, self.current)
    }

    /// What `sceKernelGetRWLockInfo` reports for lock `uid`, all live state: `(name, attr,
    /// lockCount, writeOwnerId, numReadWaitThreads, numWriteWaitThreads)`. The count is the
    /// writer's recursion depth while one holds it, else every reader's depth summed (0 when
    /// free); the owner is 0 unless a thread holds it for writing. `None` for an unknown uid.
    #[inline]
    pub fn rwlock_info(&self, uid: i32) -> Option<(&str, u32, u32, i32, u32, u32)> {
        let uid = self.info_uid(uid);
        self.sync.rwlock_info(uid)
    }

    /// Park the current thread on reader/writer lock `uid` (`timeout_us` `None` = forever).
    pub fn rwlock_block(&mut self, uid: i32, write: bool, timeout_us: Option<u32>) {
        let uid = self.sync.guest_uid(uid);
        let deadline = timeout_us.map(|t| self.virtual_us + u64::from(t));
        self.sync.rwlock_block(uid, write, self.current, deadline)
    }

    /// Release one level of the current thread's hold on reader/writer lock `uid`, then let in
    /// whoever the release unblocks.
    pub fn rwlock_unlock(&mut self, uid: i32, write: bool) -> RwLockResult {
        let uid = self.sync.guest_uid(uid);
        let mut cx = sched!(self);
        self.sync.rwlock_unlock(&mut cx, uid, write)
    }

    /// `sceKernelCancelRWLock`: release the parked lockers with WAIT_CANCEL and
    /// reset the lock - free, or write-held by the caller when `flag` asks for
    /// it. `None` when `uid` is not a reader/writer lock; `Err` is the refusal
    /// code for a flag outside 0 and 1. The flag is checked once the uid names
    /// an object and before its class, so a timer or thread uid with a bad flag
    /// reports the flag; the synchronization families are checked the same way
    /// inside [`SyncObjects::rwlock_cancel`].
    pub fn rwlock_cancel(&mut self, uid: i32, flag: i32) -> Option<Result<(u32, u32), u32>> {
        let uid = self.sync.guest_uid(uid);
        if flag as u32 > 1
            && self.sync.rwlock_info(uid).is_none()
            && (self.timer_time_us(uid).is_some() || self.thread_exists(uid))
        {
            return Some(Err(super::sync::SCE_KERNEL_ERROR_INVALID_FLAGS));
        }
        let owner = self.is_preemptive().then_some(self.current);
        let mut cx = sched!(self);
        self.sync.rwlock_cancel(&mut cx, uid, flag, owner)
    }

    // lightweight mutexes, whose state lives in the GUEST WORK AREA

    /// Register the lightweight mutex at `work` and lay its state out there
    /// (`sceKernelCreateLwMutex`). Idempotent as a record; the work area is re-initialized,
    /// which is what a re-create means.
    pub fn lwmutex_register(&mut self, w: &mut dyn GuestWords, work: u32) {
        let mut cx = sched!(self);
        self.sync.lwmutex_register(&mut cx, w, work)
    }

    /// [`lwmutex_register`](Self::lwmutex_register) held `init` levels deep by
    /// the creating thread (`sceKernelCreateLwMutex`'s `initCount`).
    pub fn lwmutex_register_init(&mut self, w: &mut dyn GuestWords, work: u32, init: i32) {
        let mut cx = sched!(self);
        self.sync
            .lwmutex_register_init(&mut cx, w, work, init, self.current)
    }

    /// Record the create arguments of the lightweight mutex at `work`. See the record's `meta`.
    #[inline]
    pub fn lwmutex_set_meta(&mut self, work: u32, name: String, attr: u32, init: i32) {
        self.sync.lwmutex_set_meta(work, name, attr, init)
    }

    /// `(name, attr, initCount, parked waiters)` of a KNOWN lightweight mutex.
    #[inline]
    pub fn lwmutex_meta(&self, work: u32) -> Option<(String, u32, i32, usize)> {
        self.sync.lwmutex_meta(work)
    }

    /// Whether `work` is a lightweight mutex we have a record for (created, or already
    /// locked at least once). Used to resolve a possibly-copied work pointer.
    #[inline]
    pub fn lwmutex_is_known(&self, work: u32) -> bool {
        self.sync.lwmutex_is_known(work)
    }

    /// Creation attr of the lightweight mutex at `work`, if a create supplied one.
    #[inline]
    pub fn lwmutex_created_attr(&self, work: u32) -> Option<u32> {
        self.sync.lwmutex_created_attr(work)
    }

    /// Whether the lightweight mutex at `work` was deleted and not recreated.
    #[inline]
    pub fn lwmutex_is_deleted(&self, work: u32) -> bool {
        self.sync.lwmutex_is_deleted(work)
    }

    /// Adopt a work area no create was ever seen for, so it can be locked - and, from the
    /// next lock on, be taken inline.
    ///
    /// A zero identity stamp is unambiguous: a byte COPY of a created mutex carries the
    /// ORIGINAL's address there, so the only work area that can read zero is one no
    /// `sceKernelCreateLwMutex` ever touched. Statically-initialized mutexes are ordinary
    /// in libc, and this is the same lazy-by-address behaviour the host record has always
    /// had - just written down where the guest can see it.
    pub fn lwmutex_adopt(&mut self, w: &mut dyn GuestWords, work: u32) {
        let mut cx = sched!(self);
        self.sync.lwmutex_register(&mut cx, w, work)
    }

    /// Lock the lightweight mutex at `work` for the current thread. Returns true if
    /// acquired (free, or already held by this thread - recursive), false if the caller
    /// was parked behind the owner (return [`SvcOutcome::Block`]).
    ///
    /// The uncontended answer comes from [`lwwork::fast_lock`], which is the same function
    /// the inline form is compiled from - so the two paths cannot decide differently about
    /// the same four words.
    #[inline]
    pub fn lwmutex_lock(
        &mut self,
        w: &mut dyn GuestWords,
        work: u32,
        timeout_us: Option<u32>,
    ) -> bool {
        self.lwmutex_lock_count(w, work, 1, timeout_us)
    }

    /// [`lwmutex_lock`](Self::lwmutex_lock) acquiring `count` levels at once.
    #[inline]
    pub fn lwmutex_lock_count(
        &mut self,
        w: &mut dyn GuestWords,
        work: u32,
        count: i32,
        timeout_us: Option<u32>,
    ) -> bool {
        let deadline = timeout_us.map(|us| self.virtual_us + us as u64);
        self.sync
            .lwmutex_lock(w, work, self.current, count, deadline)
    }

    /// Whether locking the lightweight mutex at `work` now would contend (another
    /// thread owns it). A snapshot: under the parallel run it can change the moment it is
    /// read, so a decision that acts on it is [`Self::lwmutex_try_lock`] instead.
    #[inline]
    pub fn lwmutex_contended(&self, w: &dyn GuestWords, work: u32) -> bool {
        lwwork::count(w, work) != 0 && lwwork::owner(w, work) != self.current
    }

    /// `sceKernelTryLockLwMutex`: take the lightweight mutex at `work` for the current thread
    /// if that needs no wait. ONE decision, never a park - a check followed by a separate take
    /// would let an inline take on another worker land in between and queue a caller that
    /// was promised it would not wait.
    #[inline]
    pub fn lwmutex_try_lock(&mut self, w: &mut dyn GuestWords, work: u32) -> bool {
        self.lwmutex_try_lock_count(w, work, 1)
    }

    /// [`lwmutex_try_lock`](Self::lwmutex_try_lock) acquiring `count` levels at once.
    #[inline]
    pub fn lwmutex_try_lock_count(
        &mut self,
        w: &mut dyn GuestWords,
        work: u32,
        count: i32,
    ) -> bool {
        self.sync.lwmutex_try_lock(w, work, self.current, count)
    }

    /// Unlock the lightweight mutex at `work`. On full release, hand ownership to the
    /// next parked waiter (FIFO) and wake it.
    pub fn lwmutex_unlock(&mut self, w: &mut dyn GuestWords, work: u32) -> Result<(), u32> {
        self.lwmutex_unlock_count(w, work, 1)
    }

    /// [`lwmutex_unlock`](Self::lwmutex_unlock) releasing `count` levels at once.
    pub fn lwmutex_unlock_count(
        &mut self,
        w: &mut dyn GuestWords,
        work: u32,
        count: i32,
    ) -> Result<(), u32> {
        let mut cx = sched!(self);
        self.sync.lwmutex_unlock(&mut cx, w, work, count)
    }

    /// Destroy the lightweight mutex at `work` (`sceKernelDeleteLwMutex`), clearing
    /// the identity stamp so a guest that kept the pointer cannot take the stale
    /// work area inline, and releasing parked lockers with
    /// `SCE_KERNEL_ERROR_WAIT_DELETE_LW_MUTEX`.
    pub fn lwmutex_delete(&mut self, w: &mut dyn GuestWords, work: u32) {
        let mut cx = sched!(self);
        self.sync.lwmutex_delete(&mut cx, w, work)
    }

    /// Resolve the deferred lightweight-mutex handoffs queued where no guest memory was
    /// reachable, and report how many were applied.
    ///
    /// A lightweight-cond wait that TIMES OUT must re-acquire its bound mutex before it
    /// runs, and that expiry is decided in [`advance_time_to`](Self::advance_time_to) - on
    /// the scheduler's idle path, with no host call in flight and so no [`GuestCtx`]
    /// anywhere. The decision needs to READ the work area (is it free?), which is why it
    /// cannot simply be queued as a write. So it is queued as an INTENT and settled here,
    /// by the scheduler, before anything is resumed.
    ///
    /// That is exact rather than nearly exact: no guest code runs between the expiry and
    /// this drain, so there is no moment at which a guest could observe the difference.
    pub fn resolve_deferred_lwmutex(&mut self, w: &mut dyn GuestWords) -> usize {
        let mut cx = sched!(self);
        self.sync.resolve_deferred_lwmutex(&mut cx, w)
    }

    // condition variables (preemptive mode)

    /// Create a condition variable bound to mutex `mutex_uid`.
    pub fn create_cond(&mut self, name: &str, attr: u32, mutex_uid: i32) -> i32 {
        let mutex_uid = self.sync.guest_uid(mutex_uid);
        let uid = self.new_uid();
        self.sync.create_cond(uid, name, attr, mutex_uid);
        uid
    }

    /// The live openable condition variable created with this name, if any.
    #[inline]
    pub fn cond_by_name(&self, name: &str) -> Option<i32> {
        self.sync.cond_by_name(name)
    }

    // Cond info fields
    #[inline]
    pub fn cond_info(&self, uid: i32) -> Option<(&str, u32, i32, i32)> {
        let uid = self.info_uid(uid);
        self.sync.cond_info(uid)
    }

    /// Whether a condition variable with this uid exists. The companion of
    /// [`Self::sema_exists`] and [`Self::evf_exists`]: `cond_wait` silently does NOTHING for an
    /// unknown uid while its caller parks the thread regardless, so without this the wait is a
    /// guaranteed permanent stall with no waiter recorded anywhere - invisible even to the
    /// watchdog's dump, which lists waiters.
    #[inline]
    pub fn cond_exists(&self, uid: i32) -> bool {
        let uid = self.sync.guest_uid(uid);
        self.sync.cond_exists(uid)
    }

    /// `sceKernelDeleteCond`: end the creating UID; opened UIDs keep the
    /// condition variable live, and only the last UID's end destroys it and
    /// releases its parked waiters with WAIT_DELETE_COND without
    /// re-acquiring the associated mutex. `false` for an unknown or opened uid.
    pub fn delete_cond(&mut self, w: &mut dyn GuestWords, uid: i32) -> bool {
        if !self.cond_exists(uid) || !self.sync.is_creator_uid(uid) {
            return false;
        }
        let Some((canonical, last)) = self.sync.take_reference(uid) else {
            return false;
        };
        if last {
            let mut cx = sched!(self);
            self.sync.delete_cond(&mut cx, w, canonical);
        }
        true
    }

    /// `sceKernelWaitCond`: release the associated mutex (handing it to any waiter)
    /// and park the current thread on the condition variable. The caller returns
    /// [`SvcOutcome::Block`]; on wake it has re-acquired the mutex (see
    /// [`cond_signal`](Self::cond_signal)) and the wait returns 0. `timeout_us` of 0
    /// is an infinite wait; non-zero arms a deadline after which the wait times out
    /// (still re-acquiring the mutex) and returns `SCE_KERNEL_ERROR_WAIT_TIMEOUT`.
    pub fn cond_wait(&mut self, w: &mut dyn GuestWords, uid: i32, timeout_us: u32) {
        let deadline = (timeout_us != 0).then(|| self.virtual_us + timeout_us as u64);
        self.cond_wait_callback(w, uid, deadline, false, 0);
    }

    /// [`Self::cond_wait`] with an absolute deadline and the `...CB` flags.
    pub fn cond_wait_callback(
        &mut self,
        w: &mut dyn GuestWords,
        uid: i32,
        deadline: Option<u64>,
        callback: bool,
        timeout_addr: u32,
    ) {
        let uid = self.sync.guest_uid(uid);
        let mut cx = sched!(self);
        self.sync
            .cond_wait(&mut cx, w, uid, deadline, callback, timeout_addr)
    }

    /// `sceKernelSignalCond`/`SignalCondAll`: wake one (or all) parked waiter. Each
    /// woken thread must re-acquire the condition's mutex before it runs, so it is
    /// handed to the mutex (taken now if free, else queued behind the owner).
    pub fn cond_signal(&mut self, w: &mut dyn GuestWords, uid: i32, all: bool) {
        let uid = self.sync.guest_uid(uid);
        let mut cx = sched!(self);
        self.sync.cond_signal(&mut cx, w, uid, all)
    }

    /// `sceKernelSignalCondTo`: wake only `target` if it is parked on cond
    /// `uid`, re-acquiring the cond's mutex first.
    pub fn cond_signal_to(&mut self, w: &mut dyn GuestWords, uid: i32, target: i32) {
        let uid = self.sync.guest_uid(uid);
        let mut cx = sched!(self);
        self.sync.cond_signal_to(&mut cx, w, uid, target)
    }

    // lightweight condition variables

    /// Record a lightweight condition variable's associated lightweight mutex at
    /// `sceKernelCreateLwCond(cond_work, .., mutex_work, ..)`, so a later
    /// `sceKernelWaitLwCond` on `cond_work` knows which mutex to release and re-acquire.
    #[inline]
    pub fn lwcond_bind_mutex(&mut self, cond_work: u32, mutex_work: u32) {
        self.sync.lwcond_bind_mutex(cond_work, mutex_work)
    }

    pub fn lwcond_set_meta(&mut self, cond_work: u32, name: String, attr: u32) {
        self.sync.lwcond_set_meta(cond_work, name, attr)
    }

    /// `(name, attr, bound mutex work, live waiter count)` for `sceKernelGetLwCondInfo`.
    pub fn lwcond_info(&self, cond_work: u32) -> Option<(String, u32, u32, usize)> {
        self.sync.lwcond_info(cond_work)
    }

    /// Whether `cond_work` is a lightweight cond we recorded at `sceKernelCreateLwCond`
    /// (every created cond binds a mutex, so a recorded binding is its existence).
    #[inline]
    pub fn lwcond_is_known(&self, cond_work: u32) -> bool {
        self.sync.lwcond_mutex_of(cond_work).is_some()
    }

    /// Park the current thread in `sceKernelWaitLwCond` on cond `work`, atomically
    /// releasing its bound lightweight mutex (handing it to any waiter) - exactly like
    /// the heavyweight [`cond_wait`](Self::cond_wait). `timeout_us` of 0 is an infinite
    /// wait (only a signal wakes it); non-zero sets a deadline at `now + timeout_us`.
    /// On wake (signal or timeout) the thread re-acquires the mutex before it runs.
    ///
    /// Returns `false` if `work` is not a cond we recorded a `CreateLwCond` for: the
    /// kernel rejects an unknown lightweight cond (`SCE_KERNEL_ERROR_UNKNOWN_LW_COND_ID`)
    /// rather than releasing a mutex or blocking, so the caller must surface that error
    /// and the thread must NOT park. A cond with no binding reaching here means its
    /// creation was never observed upstream (the real bug lives there); faithful
    /// behavior here refuses to invent a binding.
    #[must_use]
    pub fn lwcond_wait(&mut self, w: &mut dyn GuestWords, work: u32, timeout_us: u32) -> bool {
        let deadline = (timeout_us != 0).then(|| self.virtual_us + timeout_us as u64);
        let mut cx = sched!(self);
        self.sync.lwcond_wait(&mut cx, w, work, deadline)
    }

    /// `sceKernelSignalLwCond`/`SignalLwCondAll`: wake one (or all) threads parked on
    /// cond `work`. Each woken thread must re-acquire the cond's bound lightweight mutex
    /// before it runs (taken now if free, else queued behind the owner), mirroring the
    /// heavyweight [`cond_signal`](Self::cond_signal).
    pub fn lwcond_signal(&mut self, w: &mut dyn GuestWords, work: u32, all: bool) {
        let mut cx = sched!(self);
        self.sync.lwcond_signal(&mut cx, w, work, all)
    }

    /// `sceKernelSignalLwCondTo`: wake only `target` if it is parked on cond
    /// `work`, re-acquiring the bound mutex first.
    pub fn lwcond_signal_to(&mut self, w: &mut dyn GuestWords, work: u32, target: i32) {
        let mut cx = sched!(self);
        self.sync.lwcond_signal_to(&mut cx, w, work, target)
    }

    /// Destroy lightweight cond `work`, releasing its parked waiters with
    /// `SCE_KERNEL_ERROR_WAIT_DELETE_LW_COND` after re-acquiring the bound
    /// mutex for each. `false` for an unknown cond.
    pub fn lwcond_delete(&mut self, w: &mut dyn GuestWords, work: u32) -> bool {
        let mut cx = sched!(self);
        self.sync.lwcond_delete(&mut cx, w, work)
    }

    // event flags

    /// Create an event flag with an initial bit pattern, returning its SceUID.
    pub fn create_event_flag(&mut self, init: u32) -> i32 {
        let uid = self.new_uid();
        self.sync.create_event_flag(uid, init);
        uid
    }

    /// Record the guest's name for an event flag, so every report that names the uid can
    /// name the subsystem too. Empty names are not stored.
    #[inline]
    pub fn name_event_flag(&mut self, uid: i32, name: &str) {
        self.sync.name_event_flag(uid, name)
    }

    /// Record an event flag's creation attributes, read back by [`Self::event_flag_info`].
    #[inline]
    pub fn record_event_flag_params(&mut self, uid: i32, attr: u32, init: u32) {
        self.sync.record_event_flag_params(uid, attr, init)
    }

    /// `(attr, initPattern, currentPattern, waiting threads)` of an event flag, or `None` for
    /// a uid that names none.
    #[inline]
    pub fn event_flag_info(&self, uid: i32) -> Option<(u32, u32, u32, u32)> {
        if !self.event_flag_exists(uid) {
            return None;
        }
        let canonical = self.sync.guest_uid(uid);
        let (attr, init, current, waiters) = self.sync.event_flag_info(self.info_uid(uid))?;
        let interrupted = self
            .cb_wait_resumes
            .iter()
            .filter(|r| matches!(r.kind, CbWaitKind::Event(_)) && r.kind.uid() == canonical)
            .count() as u32;
        Some((attr, init, current, waiters + interrupted))
    }

    /// The guest's name for an event flag, or `""`.
    #[inline]
    pub fn event_flag_name(&self, uid: i32) -> &str {
        let uid = self.sync.guest_uid(uid);
        self.sync.event_flag_name(uid)
    }

    /// The live openable event flag created with this name, if any.
    #[inline]
    pub fn event_flag_by_name(&self, name: &str) -> Option<i32> {
        self.sync.event_flag_by_name(name)
    }

    /// Set (OR in) bits on an event flag.
    #[inline]
    pub fn event_set(&mut self, uid: i32, bits: u32) {
        let uid = self.sync.guest_uid(uid);
        self.sync.event_set(uid, bits)
    }

    /// Whether the shared pattern record for this uid exists. Simple events
    /// and timers keep their pattern in the same storage, so this alone does
    /// not make `uid` an event flag; guest entry points check the kind with
    /// [`Self::event_flag_exists`].
    #[inline]
    pub fn evf_exists(&self, uid: i32) -> bool {
        let uid = self.sync.guest_uid(uid);
        self.sync.evf_exists(uid)
    }

    /// Whether `uid` names an event flag proper. A simple event or timer
    /// sharing the pattern storage is its own UID kind - each family has its
    /// own create/delete/open/close - and is refused by event-flag entry
    /// points, as cancel and close already did.
    #[inline]
    pub fn event_flag_exists(&self, uid: i32) -> bool {
        self.evf_exists(uid) && self.simple_event_mode(uid).is_none() && !self.timer_exists(uid)
    }

    /// `sceKernelDeleteEventFlag`: end the creating UID; opened UIDs keep
    /// the flag live, and only the last UID's end destroys it and releases
    /// its parked waiters with WAIT_DELETE. `false` for an unknown or
    /// opened uid.
    pub fn delete_event_flag(&mut self, uid: i32) -> bool {
        if !self.event_flag_exists(uid) || !self.sync.is_creator_uid(uid) {
            return false;
        }
        let Some((canonical, last)) = self.sync.take_reference(uid) else {
            return false;
        };
        if last {
            let pattern = self.sync.event_pattern(canonical);
            let mut cx = sched!(self);
            if self.sync.delete_event_flag(&mut cx, canonical) {
                self.stamp_deleted_pattern(canonical, pattern);
            }
        }
        true
    }

    /// Capture a deleted flag's pattern for event-flag waits interrupted
    /// for callback delivery, which are off the queue at deletion.
    pub(crate) fn stamp_deleted_pattern(&mut self, uid: i32, pattern: u32) {
        for resume in &mut self.cb_wait_resumes {
            if let CbWaitKind::Event(w) = &resume.kind
                && w.uid == uid
                && !w.event_wait
            {
                resume.deleted_pattern = Some(pattern);
            }
        }
    }

    /// `sceKernelCancelEventFlag`: release the waiters with WAIT_CANCEL,
    /// report the set pattern through their `outBits`, and set the pattern.
    /// `None` when `uid` is not an event flag.
    pub fn cancel_event_flag(&mut self, uid: i32, set_pattern: u32) -> Option<i32> {
        if !self.event_flag_exists(uid) {
            return None;
        }
        let uid = self.sync.guest_uid(uid);
        let mut cx = sched!(self);
        self.sync.cancel_event_flag(&mut cx, uid, set_pattern)
    }

    /// Try to satisfy an event flag wait without blocking. On a match, applies the
    /// mode's clear op and returns the pattern AT the match (what `outBits` should
    /// report); `None` means the caller must park ([`Self::evf_block`]).
    #[inline]
    pub fn evf_try_wait(&mut self, uid: i32, bits: u32, mode: u32) -> Option<u32> {
        let uid = self.sync.guest_uid(uid);
        self.sync.evf_try_wait(uid, bits, mode)
    }

    /// Park the current thread on event flag `uid` until `bits` is satisfied under
    /// `mode` (or `timeout_us` passes; 0 = wait forever). `out_addr` is the guest
    /// `outBits` pointer the wake will write the match pattern through.
    pub fn evf_block(
        &mut self,
        uid: i32,
        bits: u32,
        mode: u32,
        out_addr: u32,
        timeout_us: u32,
        timeout_addr: u32,
        callback: bool,
    ) {
        let uid = self.sync.guest_uid(uid);
        let deadline = (timeout_us != 0).then(|| self.virtual_us + timeout_us as u64);
        self.sync.evf_block(
            uid,
            self.current,
            bits,
            mode,
            out_addr,
            deadline,
            0,
            timeout_addr,
            false,
            callback,
        )
    }

    /// Set bits on an event flag, then release every parked waiter the new pattern
    /// satisfies (in FIFO order; each match applies its clear op before the next
    /// waiter is evaluated, matching kernel release order). The preemptive
    /// counterpart of [`event_set`](Self::event_set).
    pub fn event_set_wake(&mut self, uid: i32, bits: u32) {
        let uid = self.sync.guest_uid(uid);
        let mut cx = sched!(self);
        self.sync.event_set_wake(&mut cx, uid, bits)
    }

    /// Clear an event flag's bits: keep only the bits also set in `bits` (the
    /// sceKernelClearEventFlag semantics, `pattern &= bits`).
    #[inline]
    pub fn event_clear(&mut self, uid: i32, bits: u32) {
        let uid = self.sync.guest_uid(uid);
        self.sync.event_clear(uid, bits)
    }

    /// The current bit pattern of an event flag.
    #[inline]
    pub fn event_pattern(&self, uid: i32) -> u32 {
        let uid = self.sync.guest_uid(uid);
        self.sync.event_pattern(uid)
    }

    // simple events

    /// `sceKernelCreateSimpleEvent`: an event flag whose waits are OR waits, which with
    /// [`Self::SIMPLE_EVENT_AUTO_RESET`] in `attr` also clear the matched bits when satisfied.
    /// It carries 64-bit user data from the last set.
    pub fn create_simple_event(&mut self, attr: u32, init: u32) -> i32 {
        let uid = self.new_uid();
        self.sync.create_simple_event(uid, attr, init);
        uid
    }

    /// `attr` bit of a simple event read as AUTO-RESET. A fighting title creates its task events with
    /// exactly this bit and uses each as a one-shot wake between a producer and one waiter.
    pub const SIMPLE_EVENT_AUTO_RESET: u32 = SyncObjects::SIMPLE_EVENT_AUTO_RESET;

    /// The event-flag wait mode a simple event's wait uses, or `None` if `uid` is not one.
    #[inline]
    pub fn simple_event_mode(&self, uid: i32) -> Option<u32> {
        let uid = self.sync.guest_uid(uid);
        self.sync.simple_event_mode(uid)
    }

    /// Record a simple event's user data (`sceKernelSetEvent`'s third argument).
    #[inline]
    pub fn set_simple_event_data(&mut self, uid: i32, data: u64) {
        let uid = self.sync.guest_uid(uid);
        self.sync.set_simple_event_data(uid, data)
    }

    #[inline]
    pub fn simple_event_data(&self, uid: i32) -> u64 {
        let uid = self.sync.guest_uid(uid);
        self.sync.simple_event_data(uid)
    }

    /// `sceKernelDeleteSimpleEvent`. False if `uid` is not a simple event.
    #[inline]
    pub fn delete_simple_event(&mut self, uid: i32) -> bool {
        let uid = self.sync.guest_uid(uid);
        self.sync.delete_simple_event(uid)
    }

    /// Park the current thread on a simple event or timer - [`Self::evf_block`]
    /// plus the user-data and timeout out pointers.
    #[allow(clippy::too_many_arguments)]
    pub fn simple_event_block(
        &mut self,
        uid: i32,
        bits: u32,
        mode: u32,
        out_addr: u32,
        user_data_addr: u32,
        timeout_us: u32,
        timeout_addr: u32,
        callback: bool,
    ) {
        let uid = self.sync.guest_uid(uid);
        let deadline = (timeout_us != 0).then(|| self.virtual_us + timeout_us as u64);
        self.sync.evf_block(
            uid,
            self.current,
            bits,
            mode,
            out_addr,
            deadline,
            user_data_addr,
            timeout_addr,
            true,
            callback,
        )
    }

    /// Whether the caller has a callback pending delivery.
    fn cb_pending(&mut self, owner: i32) -> bool {
        self.kcallbacks
            .has_pending(owner, self.virtual_us, crate::vita::display::VBLANK_US)
    }

    /// One absolute deadline for a whole `...CB` call: callback delivery
    /// counts against it. `None` timeout waits forever.
    fn cb_deadline(&self, timeout: Option<u32>) -> Option<u64> {
        timeout.map(|t| self.virtual_us + t as u64)
    }

    /// Write a resumed wait's remaining timeout through its timeout word.
    fn cb_write_remaining(&mut self, addr: u32, deadline: Option<u64>) {
        if addr != 0
            && let Some(deadline) = deadline
        {
            let remaining = deadline.saturating_sub(self.virtual_us).min(u32::MAX as u64);
            self.pending_stat_writes.push((addr, remaining as u32));
        }
    }

    /// Begin a `...CB` event wait: deliver one pending callback of the caller
    /// first, parking the wait for resumption. `false` when nothing is
    /// pending and the caller should evaluate the wait normally.
    #[allow(clippy::too_many_arguments)]
    pub fn cb_wait_start(
        &mut self,
        uid: i32,
        bits: u32,
        mode: u32,
        out_addr: u32,
        user_data_addr: u32,
        timeout: Option<u32>,
        timeout_addr: u32,
        event_wait: bool,
    ) -> bool {
        let uid = self.sync.guest_uid(uid);
        let owner = self.current;
        let deadline = self.cb_deadline(timeout);
        let Some(delivery) = self.kcb_deliver_one_for(owner) else {
            return false;
        };
        self.cb_wait_resumes.push(CbWaitResume {
            delivery,
            owner,
            kind: CbWaitKind::Event(EvfWaiter {
                uid,
                thid: owner,
                bits,
                mode,
                out_addr,
                deadline,
                user_data_addr,
                timeout_addr,
                event_wait,
                callback: true,
            }),
            deadline,
            deleted_pattern: None,
        });
        true
    }

    /// Begin a `WaitSemaCB`: deliver one pending callback before the count
    /// is examined. `false` when nothing is pending and the caller evaluates
    /// the wait normally.
    pub fn cb_wait_start_sema(
        &mut self,
        uid: i32,
        need: i32,
        timeout: Option<u32>,
        timeout_addr: u32,
    ) -> bool {
        let uid = self.sync.guest_uid(uid);
        let owner = self.current;
        if !self.cb_pending(owner) {
            return false;
        }
        let deadline = self.cb_deadline(timeout);
        let Some(delivery) = self.kcb_deliver_one_for(owner) else {
            return false;
        };
        self.cb_wait_resumes.push(CbWaitResume {
            delivery,
            owner,
            kind: CbWaitKind::Sema { uid, need, timeout_addr },
            deadline,
            deleted_pattern: None,
        });
        true
    }

    /// Begin a `WaitCondCB`: park first (releasing the mutex), take the
    /// waiter back out, then deliver one pending callback, so the callback
    /// runs in the wait state with the mutex released and off-queue.
    /// `false` when nothing is pending; the caller then parks normally.
    /// `true` means the caller is parked either way.
    pub fn cb_wait_start_cond(
        &mut self,
        w: &mut dyn GuestWords,
        uid: i32,
        timeout: Option<u32>,
        timeout_addr: u32,
    ) -> bool {
        let canonical = self.sync.guest_uid(uid);
        let owner = self.current;
        if !self.cb_pending(owner) {
            return false;
        }
        let mutex = self.cond_info(uid).map(|i| i.2).unwrap_or(0);
        let deadline = self.cb_deadline(timeout);
        self.cond_wait_callback(w, uid, deadline, true, timeout_addr);
        let parked = self.sync.take_cb_cond_waiter(owner, canonical);
        match self.kcb_deliver_one_for(owner) {
            Some(delivery) => {
                self.cb_wait_resumes.push(CbWaitResume {
                    delivery,
                    owner,
                    kind: CbWaitKind::Cond {
                        uid: canonical,
                        mutex,
                        timeout_addr,
                    },
                    deadline,
                    deleted_pattern: None,
                });
            }
            // Delivery could not start: the wait stays parked as queued.
            None => {
                if let Some(CbParked::Cond { index, .. }) = parked {
                    self.sync.cond_reinsert(owner, index, parked.unwrap());
                }
            }
        }
        true
    }

    /// Begin a `WaitThreadEndCB`: deliver one pending callback before the
    /// target is examined. `false` when nothing is pending or the join
    /// would not park.
    pub fn cb_wait_start_thread(
        &mut self,
        target: i32,
        stat: u32,
        timeout: Option<u32>,
        timeout_addr: u32,
    ) -> bool {
        let owner = self.current;
        if !self.join_would_block(target) || !self.cb_pending(owner) {
            return false;
        }
        let deadline = self.cb_deadline(timeout);
        let Some(delivery) = self.kcb_deliver_one_for(owner) else {
            return false;
        };
        self.cb_wait_resumes.push(CbWaitResume {
            delivery,
            owner,
            kind: CbWaitKind::Thread { target, stat, timeout_addr },
            deadline,
            deleted_pattern: None,
        });
        true
    }

    /// A callback notification landed: interrupt its owner's parked `...CB`
    /// wait, if any, so the callback runs and the wait is re-examined after.
    pub fn cb_wait_interrupt(&mut self, owner: i32) {
        // A parked CB join leaves its queue like the others.
        if let Some(idx) = self
            .join_waiters
            .iter()
            .position(|j| j.waiter == owner && j.callback)
        {
            let join = self.join_waiters.remove(idx);
            match self.kcb_deliver_one_for(owner) {
                Some(delivery) => self.cb_wait_resumes.push(CbWaitResume {
                    delivery,
                    owner,
                    kind: CbWaitKind::Thread {
                        target: join.target,
                        stat: join.stat,
                        timeout_addr: join.timeout_addr,
                    },
                    deadline: join.deadline,
                    deleted_pattern: None,
                }),
                None => {
                    let idx = idx.min(self.join_waiters.len());
                    self.join_waiters.insert(idx, join);
                }
            }
            return;
        }
        let Some(parked) = self.sync.take_cb_waiter(owner) else {
            return;
        };
        let (kind, deadline) = match parked {
            CbParked::Event(waiter, _) => {
                let deadline = waiter.deadline;
                (CbWaitKind::Event(waiter), deadline)
            }
            CbParked::Sema { uid, need, timeout_addr, deadline, .. } => {
                (CbWaitKind::Sema { uid, need, timeout_addr }, deadline)
            }
            CbParked::Cond { uid, mutex, timeout_addr, deadline, .. } => {
                (CbWaitKind::Cond { uid, mutex, timeout_addr }, deadline)
            }
        };
        match self.kcb_deliver_one_for(owner) {
            Some(delivery) => self.cb_wait_resumes.push(CbWaitResume {
                delivery,
                owner,
                kind,
                deadline,
                deleted_pattern: None,
            }),
            // Delivery could not start: restore the wait untouched.
            None => match parked {
                CbParked::Event(w, index) => self.sync.evf_reinsert(index, w),
                CbParked::Sema { index, .. } => self.sync.sema_reinsert(owner, index, parked),
                CbParked::Cond { index, .. } => self.sync.cond_reinsert(owner, index, parked),
            },
        }
    }

    /// Interrupt parked `...CB` waits whose owner gained a vblank
    /// notification by the current clock.
    pub fn cb_wait_poll(&mut self) {
        for owner in self.cb_waiter_owners_all() {
            if self.kcallbacks.has_pending(
                owner,
                self.virtual_us,
                crate::vita::display::VBLANK_US,
            ) {
                self.cb_wait_interrupt(owner);
            }
        }
    }

    /// Owners of every parked `...CB` wait.
    fn cb_waiter_owners_all(&self) -> Vec<i32> {
        let mut owners = self.sync.cb_waiter_owners();
        owners.extend(
            self.join_waiters
                .iter()
                .filter(|j| j.callback)
                .map(|j| j.waiter),
        );
        owners
    }

    /// Earliest vblank edge owed to a parked `...CB` waiter.
    pub fn cb_wait_deadline(&self) -> Option<(u64, i32)> {
        self.cb_waiter_owners_all()
            .into_iter()
            .filter_map(|owner| {
                self.kcallbacks
                    .next_vblank(owner, self.virtual_us, crate::vita::display::VBLANK_US)
                    .map(|d| (d, owner))
            })
            .min_by_key(|&(d, _)| d)
    }

    /// The delivery thread `thid` ended: resume its interrupted wait.
    /// `false` when `thid` was delivering for no `...CB` wait.
    pub fn cb_wait_resume(&mut self, thid: i32) -> bool {
        let Some(idx) = self.cb_wait_resumes.iter().position(|r| r.delivery == thid) else {
            return false;
        };
        let mut resume = self.cb_wait_resumes.remove(idx);
        let owner = resume.owner;
        // Further pending callbacks run before the wait is re-examined.
        if let Some(delivery) = self.kcb_deliver_one_for(owner) {
            resume.delivery = delivery;
            self.cb_wait_resumes.push(resume);
            return true;
        }
        let expired = resume
            .deadline
            .is_some_and(|d| d <= self.virtual_us);
        match resume.kind {
            CbWaitKind::Event(w) => self.cb_resume_event(owner, w, &resume),
            CbWaitKind::Sema { uid, need, timeout_addr } => {
                if !self.sync.sema_exists(uid) {
                    self.cb_write_remaining(timeout_addr, resume.deadline);
                    self.pending_resume_codes
                        .push((owner, SCE_KERNEL_ERROR_WAIT_DELETE));
                    push_wake!(self, owner);
                    return true;
                }
                // Satisfaction found after delivery wins over an expired
                // deadline; the count persists across the callback.
                if self.sync.sema_cb_try_resume(uid, need) {
                    self.cb_write_remaining(timeout_addr, resume.deadline);
                    push_wake!(self, owner);
                    return true;
                }
                if expired {
                    self.cb_write_remaining(timeout_addr, resume.deadline);
                    self.pending_resume_codes
                        .push((owner, SCE_KERNEL_ERROR_WAIT_TIMEOUT));
                    push_wake!(self, owner);
                    return true;
                }
                self.sema_block_for(owner, uid, need, resume.deadline, true, timeout_addr);
                true
            }
            CbWaitKind::Cond { uid, mutex, timeout_addr } => {
                if !self.sync.cond_exists(uid) {
                    // Deleted during delivery: no mutex re-acquisition.
                    self.cb_write_remaining(timeout_addr, resume.deadline);
                    self.pending_resume_codes
                        .push((owner, sync::SCE_KERNEL_ERROR_WAIT_DELETE_COND));
                    push_wake!(self, owner);
                    return true;
                }
                if expired {
                    self.cb_write_remaining(timeout_addr, resume.deadline);
                    self.pending_resume_codes
                        .push((owner, SCE_KERNEL_ERROR_WAIT_TIMEOUT));
                    // Re-acquire before returning, settled by the scheduler
                    // where guest memory is reachable; it wakes the owner.
                    self.sync.defer_mutex_acquire(mutex, owner);
                    return true;
                }
                // A signal during delivery was not recorded for this wait;
                // it queues again at the back.
                self.sync
                    .cond_reblock(uid, owner, resume.deadline, true, timeout_addr);
                true
            }
            CbWaitKind::Thread { target, stat, timeout_addr } => {
                // A target that ended and was deleted (or went dormant)
                // during delivery completes the join like a finished one;
                // only a running target requeues it.
                if self.thread_finished(target) || !self.join_would_block(target) {
                    let code = self.thread_exit_code(target).unwrap_or(0);
                    if stat != 0 {
                        self.pending_stat_writes.push((stat, code));
                    }
                    self.cb_write_remaining(timeout_addr, resume.deadline);
                    push_wake!(self, owner);
                    return true;
                }
                if expired {
                    self.cb_write_remaining(timeout_addr, resume.deadline);
                    self.pending_resume_codes
                        .push((owner, SCE_KERNEL_ERROR_WAIT_TIMEOUT));
                    push_wake!(self, owner);
                    return true;
                }
                self.join_waiters.push(JoinWaiter {
                    waiter: owner,
                    target,
                    stat,
                    callback: true,
                    deadline: resume.deadline,
                    timeout_addr,
                });
                true
            }
        }
    }

    /// Resume an interrupted event wait (see [`Self::cb_wait_resume`]).
    fn cb_resume_event(&mut self, owner: i32, w: EvfWaiter, resume: &CbWaitResume) -> bool {
        if !self.sync.evf_exists(w.uid) {
            if w.out_addr != 0 {
                self.pending_stat_writes.push((
                    w.out_addr,
                    sync::event_delete_result(&w, resume.deleted_pattern.unwrap_or(0)),
                ));
            }
            if w.user_data_addr != 0 {
                self.pending_stat_writes.push((w.user_data_addr, 0));
                self.pending_stat_writes.push((w.user_data_addr + 4, 0));
            }
            self.cb_write_remaining(w.timeout_addr, resume.deadline);
            self.pending_resume_codes
                .push((owner, SCE_KERNEL_ERROR_WAIT_DELETE));
            push_wake!(self, owner);
            return true;
        }
        // A set during delivery persists in the pattern and is found here;
        // a pulse or cancel during delivery never saw this waiter.
        // Satisfaction wins over an expired deadline.
        if let Some(at_match) = self.sync.evf_try_wait(w.uid, w.bits, w.mode) {
            if w.out_addr != 0 {
                let result = if w.event_wait {
                    at_match & w.bits
                } else {
                    at_match
                };
                self.pending_stat_writes.push((w.out_addr, result));
            }
            if w.user_data_addr != 0 {
                let d = self.sync.simple_event_data(w.uid);
                self.pending_stat_writes.push((w.user_data_addr, d as u32));
                self.pending_stat_writes
                    .push((w.user_data_addr + 4, (d >> 32) as u32));
            }
            self.cb_write_remaining(w.timeout_addr, resume.deadline);
            push_wake!(self, owner);
            return true;
        }
        if resume.deadline.is_some_and(|d| d <= self.virtual_us) {
            if w.out_addr != 0 {
                let pattern = if w.event_wait {
                    0
                } else {
                    self.sync.event_pattern(w.uid)
                };
                self.pending_stat_writes.push((w.out_addr, pattern));
            }
            self.cb_write_remaining(w.timeout_addr, resume.deadline);
            self.pending_resume_codes
                .push((owner, SCE_KERNEL_ERROR_WAIT_TIMEOUT));
            push_wake!(self, owner);
            return true;
        }
        // Queue anew at the back under the call's original deadline.
        self.sync.evf_block(
            w.uid,
            owner,
            w.bits,
            w.mode,
            w.out_addr,
            resume.deadline,
            w.user_data_addr,
            w.timeout_addr,
            w.event_wait,
            true,
        );
        true
    }

    // message pipes

    /// Create the (empty) byte FIFO of message pipe `uid`.
    #[inline]
    pub fn msg_pipe_create(&mut self, uid: i32, name: &str, attr: u32, buf_size: u32) {
        self.sync.msg_pipe_create(uid, name, attr, buf_size)
    }

    /// Message pipe `uid`'s info fields, if it is live.
    #[inline]
    pub fn msg_pipe_info(&self, uid: i32) -> Option<(&str, u32, u32, u32, u32)> {
        let uid = self.info_uid(uid);
        self.sync.msg_pipe_info(uid)
    }

    /// The live openable message pipe created with this name, if any.
    #[inline]
    pub fn msg_pipe_by_name(&self, name: &str) -> Option<i32> {
        self.sync.msg_pipe_by_name(name)
    }

    /// `sceKernelDeleteMsgPipe`: end the creating UID; opened UIDs keep the
    /// pipe live. `Some(true)` when that was the last UID and the pipe was
    /// destroyed, `Some(false)` when opened UIDs remain, `None` for an
    /// unknown or opened uid.
    pub fn delete_msg_pipe(&mut self, uid: i32) -> Option<bool> {
        if self.msg_pipe(uid).is_none() || !self.sync.is_creator_uid(uid) {
            return None;
        }
        let (canonical, last) = self.sync.take_reference(uid)?;
        if last {
            self.sync.msg_pipe_remove(canonical);
        }
        Some(last)
    }

    /// Destroy message pipe `uid`'s FIFO. Whether it existed.
    #[inline]
    pub fn msg_pipe_remove(&mut self, uid: i32) -> bool {
        let uid = self.sync.guest_uid(uid);
        self.sync.msg_pipe_remove(uid)
    }

    /// The bytes message pipe `uid` holds, or `None` if it does not exist.
    #[inline]
    pub fn msg_pipe(&self, uid: i32) -> Option<&std::collections::VecDeque<u8>> {
        let uid = self.sync.guest_uid(uid);
        self.sync.msg_pipe(uid)
    }

    /// Message pipe `uid`'s FIFO, to send into or receive from.
    #[inline]
    pub fn msg_pipe_mut(&mut self, uid: i32) -> Option<&mut std::collections::VecDeque<u8>> {
        let uid = self.sync.guest_uid(uid);
        self.sync.msg_pipe_mut(uid)
    }

    /// Park the current thread in a message-pipe receive.
    pub fn msgpipe_block(
        &mut self,
        uid: i32,
        buf: u32,
        size: u32,
        full: bool,
        result: u32,
        timeout_us: Option<u32>,
    ) {
        self.msgpipe_block_vector(uid, vec![(buf, size)], size, full, result, timeout_us)
    }

    /// Park the current thread in a vector message-pipe receive: `segs` are the
    /// `{ message, size }` destinations, filled in order, `size` their total.
    pub fn msgpipe_block_vector(
        &mut self,
        uid: i32,
        segs: Vec<(u32, u32)>,
        size: u32,
        full: bool,
        result: u32,
        timeout_us: Option<u32>,
    ) {
        let uid = self.sync.guest_uid(uid);
        let deadline = timeout_us.map(|t| self.virtual_us + t as u64);
        self.sync
            .msgpipe_block(uid, self.current, segs, size, full, result, deadline)
    }

    /// Release every receiver parked on pipe `uid` with `code` as its wait's result (the
    /// pipe was cancelled or deleted under it), returning how many there were. Nothing is
    /// written to their buffers - the wait did not complete.
    pub fn msgpipe_release(&mut self, uid: i32, code: u32) -> u32 {
        let mut cx = sched!(self);
        self.sync.msgpipe_release(&mut cx, uid, code)
    }

    /// After bytes arrive on pipe `uid`: hand them to parked receivers in FIFO order, each
    /// only when the pipe can satisfy its mode, and wake it. The receive buffer is written
    /// here, straight into guest memory - the receiver is parked, so nothing races it.
    pub fn msgpipe_service(&mut self, ctx: &mut GuestCtx, uid: i32) {
        let mut cx = sched!(self);
        self.sync.msgpipe_service(&mut cx, ctx, uid)
    }
}
