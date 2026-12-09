use super::net::{NetAttempt, NetWaitOp, NetWaiter};
use super::*;

const NET_RECHECK_US: u64 = 2_000;

// The network API the NID handlers call. The state and the logic are [`NetState`]'s
// (`host/net.rs`); every method here forwards, and composes in the scheduler where a call
// parks or wakes a thread.
impl VitaState {
    // --- SceNetAdhocMatching: the peer table that is always empty --------------

    /// Record the pool `sceNetAdhocMatchingInit` was given. `false` if it was already
    /// initialised, which the caller turns into ALREADY_INITIALIZED.
    #[inline]
    pub fn adhoc_matching_init(&mut self, pool_ptr: u32, pool_size: u32) -> bool {
        self.net.adhoc_matching_init(pool_ptr, pool_size)
    }

    /// Whether `sceNetAdhocMatchingInit` has been called.
    #[inline]
    pub fn adhoc_matching_ready(&self) -> bool {
        self.net.adhoc_matching_ready()
    }

    /// `sceNetAdhocMatchingTerm`: give the pool back and drop every context with it.
    /// `false` if the library was never initialised, which is the one way this can fail.
    ///
    /// The contexts go WITH the pool because they live in it: the memory the title lent
    /// the library at `Init` is the memory a context was carved from, so a term that left
    /// ids alive would leave them naming storage the title is free to reuse.
    #[inline]
    pub fn adhoc_matching_term(&mut self) -> bool {
        self.net.adhoc_matching_term()
    }

    /// Mint a matching context id. Ids count up from 1 in creation order, so they are a
    /// function of the guest's own call sequence and identical across runs.
    #[inline]
    pub fn adhoc_matching_create(&mut self) -> i32 {
        self.net.adhoc_matching_create()
    }

    /// Mark a context started/stopped. `None` if `id` names no live context.
    #[inline]
    pub fn adhoc_matching_set_started(&mut self, id: i32, started: bool) -> Option<()> {
        self.net.adhoc_matching_set_started(id, started)
    }

    /// Whether `id` names a live context.
    #[inline]
    pub fn adhoc_matching_live(&self, id: i32) -> bool {
        self.net.adhoc_matching_live(id)
    }

    /// Release a context. `false` if `id` names none.
    #[inline]
    pub fn adhoc_matching_delete(&mut self, id: i32) -> bool {
        self.net.adhoc_matching_delete(id)
    }

    // --- SceNet sockets ---

    /// `sceNetSocket`: allocate a descriptor. Ids start above the file-descriptor range
    /// so a socket id mistakenly passed to `sceIoClose` cannot close a file.
    #[inline]
    pub fn net_socket(&mut self, name: &str, domain: i32, ty: i32, protocol: i32) -> i32 {
        self.net.socket(name, domain, ty, protocol)
    }

    #[inline]
    pub fn net_socket_exists(&self, id: i32) -> bool {
        self.net.socket_exists(id)
    }

    #[inline]
    pub fn net_close(&mut self, id: i32) -> bool {
        let r = self.net.close(id);
        self.pump_net_waiters(true);
        r
    }

    #[inline]
    pub fn net_bind(&mut self, id: i32, ip: u32, port: u16) -> bool {
        self.net.bind(id, ip, port)
    }

    #[inline]
    pub fn net_listen(&mut self, id: i32) -> bool {
        self.net.listen(id)
    }

    #[inline]
    pub fn net_local_addr(&self, id: i32) -> Option<(u32, u16)> {
        self.net.local_addr(id)
    }

    pub fn net_bind_real(&mut self, id: i32, a: std::net::SocketAddrV4) -> Result<(), i32> {
        let r = self.net.bind_real(id, a);
        self.pump_net_waiters(true);
        r
    }
    pub fn net_connect_real(&mut self, id: i32, a: std::net::SocketAddrV4) -> Result<(), i32> {
        let r = self.net.connect_real(id, a);
        self.pump_net_waiters(true);
        r
    }
    pub fn net_send_real(
        &mut self,
        id: i32,
        d: &[u8],
        dest: Option<std::net::SocketAddrV4>,
        flags: i32,
    ) -> Result<usize, i32> {
        let r = self.net.send_real(id, d, dest, flags);
        self.pump_net_waiters(true);
        r
    }
    pub fn net_recv_real(
        &mut self,
        id: i32,
        b: &mut [u8],
        flags: i32,
    ) -> Result<(usize, Option<std::net::SocketAddrV4>), i32> {
        let r = self.net.recv_real(id, b, flags);
        self.pump_net_waiters(true);
        r
    }
    pub fn net_accept_real(
        &mut self,
        id: i32,
    ) -> Result<(i32, Option<std::net::SocketAddrV4>), i32> {
        let r = self.net.accept_real(id);
        self.pump_net_waiters(true);
        r
    }
    pub fn net_connect_start(
        &mut self,
        id: i32,
        a: std::net::SocketAddrV4,
    ) -> Result<NetAttempt<()>, i32> {
        let r = self.net.connect_start(id, a);
        self.pump_net_waiters(true);
        r
    }
    pub fn net_send_once(
        &mut self,
        id: i32,
        d: &[u8],
        dest: Option<std::net::SocketAddrV4>,
        flags: i32,
    ) -> Result<NetAttempt<usize>, i32> {
        let r = self.net.send_once(id, d, dest, flags);
        self.pump_net_waiters(true);
        r
    }
    pub fn net_recv_once(
        &mut self,
        id: i32,
        b: &mut [u8],
        flags: i32,
    ) -> Result<NetAttempt<(usize, Option<std::net::SocketAddrV4>)>, i32> {
        let r = self.net.recv_once(id, b, flags);
        self.pump_net_waiters(true);
        r
    }
    pub fn net_accept_once(
        &mut self,
        id: i32,
    ) -> Result<NetAttempt<(i32, Option<std::net::SocketAddrV4>)>, i32> {
        let r = self.net.accept_once(id);
        self.pump_net_waiters(true);
        r
    }
    pub fn net_socket_nonblocking(&self, id: i32) -> Option<bool> {
        self.net.socket_nonblocking(id)
    }
    pub fn net_socket_ty(&self, id: i32) -> Option<i32> {
        self.net.socket_ty(id)
    }
    pub fn net_socket_timeout_us(&self, id: i32, send: bool) -> Option<u64> {
        self.net.socket_timeout_us(id, send)
    }
    pub fn net_peer_addr(&mut self, id: i32) -> Option<Option<std::net::SocketAddrV4>> {
        self.net.peer_addr(id)
    }
    pub fn net_shutdown_real(&mut self, id: i32, how: i32) -> Result<(), i32> {
        let r = self.net.shutdown_real(id, how);
        self.pump_net_waiters(true);
        r
    }
    pub fn net_listen_real(&mut self, id: i32, backlog: i32) -> Result<(), i32> {
        let r = self.net.listen_real(id, backlog);
        self.pump_net_waiters(true);
        r
    }
    pub fn net_abort_real(&mut self, id: i32, flags: i32) -> Result<(), i32> {
        let r = self.net.abort_real(id, flags);
        self.pump_net_waiters(true);
        r
    }
    pub(crate) fn net_sock_info(&mut self, id: i32) -> Option<super::net::SockInfo> {
        self.net.sock_info(id)
    }
    pub(crate) fn net_sock_infos(&mut self) -> Vec<super::net::SockInfo> {
        self.net.sock_infos()
    }
    pub fn net_local_addr_real(&mut self, id: i32) -> Option<(u32, u16)> {
        self.net.poll_connect(id);
        self.net.local_addr(id)
    }

    #[inline]
    pub fn net_set_opt(
        &mut self,
        id: i32,
        level: i32,
        name: i32,
        value: u32,
        extra: u32,
    ) -> Result<(), i32> {
        self.net.set_opt(id, level, name, value, extra)
    }

    /// An option never set reads back as 0, the kernel's default for every option a
    /// title queries here. `None` means the DESCRIPTOR is bad, which is a different
    /// answer from "the option is zero" and must not be conflated.
    #[inline]
    pub fn net_get_opt(&mut self, id: i32, level: i32, name: i32) -> Result<(u32, u32), i32> {
        self.net.get_opt(id, level, name)
    }

    /// `sceNetShowNetstat`'s output: the live socket table, one line each.
    #[inline]
    pub fn net_netstat(&self) -> String {
        self.net.netstat()
    }

    /// The guest address of the CALLING thread's `sceNetErrnoLoc` slot, allocated on
    /// first use. Per thread, because two workers failing at once must not overwrite
    /// each other's reason - which is why the API hands back a location, not a value.
    pub fn net_errno_addr(&mut self) -> u32 {
        let thid = self.logical_thread(self.current);
        if let Some(addr) = self.net.errno_slot(thid) {
            return addr;
        }
        let addr = self.galloc(4, 4);
        self.net.set_errno_slot(thid, addr);
        addr
    }

    /// Record why the last SceNet call failed, where `sceNetErrnoLoc` will read it.
    pub fn net_set_errno(&mut self, code: i32) {
        let addr = self.net_errno_addr();
        if addr != 0 {
            self.pending_stat_writes.push((addr, code as u32));
        }
    }

    // --- SceHttp: the offline object graph -----------------------------------
    //
    // Real objects and real local state, no host connections. See `vita::http`.

    /// Allocate a template/connection/request. The caller has already checked that
    /// `parent` is a live object of the level above, so this only allocates.
    #[inline]
    pub fn http_create(&mut self, kind: HttpKind, parent: i32, label: &str, method: i32) -> i32 {
        self.net.http_create(kind, parent, label, method)
    }

    /// Turn one of this object's [`HttpSwitch`] settings on or off. `false` if `id` names
    /// no live object.
    #[inline]
    pub fn http_set_switch(&mut self, id: i32, which: HttpSwitch, on: bool) -> bool {
        self.net.http_set_switch(id, which, on)
    }

    /// ...and read it back. `None` if `id` names no live object.
    #[inline]
    pub fn http_switch(&self, id: i32, which: HttpSwitch) -> Option<bool> {
        self.net.http_switch(id, which)
    }

    /// `sceHttpsEnableOption` / `sceHttpsDisableOption`: the guest turned these
    /// `SCE_HTTPS_FLAG_*` bits on or off library-wide. The newest call wins per bit.
    #[inline]
    pub fn https_set_options(&mut self, flags: u32, on: bool) {
        self.net.https_set_options(flags, on)
    }

    /// The `SCE_HTTPS_FLAG_*` bits the guest turned `(on, off)`. Kept as the two sets it
    /// named rather than one word over an assumed default: no handshake ever happens to
    /// consume them, and a trace should show what the title asked for.
    #[inline]
    pub fn https_options(&self) -> (u32, u32) {
        self.net.https_options()
    }

    /// Is `id` a live object at all, of any kind?
    #[inline]
    pub fn http_exists(&self, id: i32) -> bool {
        self.net.http_exists(id)
    }

    /// Is `id` a live object of exactly `kind`?
    #[inline]
    pub fn http_is(&self, id: i32, kind: HttpKind) -> bool {
        self.net.http_is(id, kind)
    }

    /// Free `id`. Deleting a template or connection also frees everything under it,
    /// which is what the library does - the children cannot outlive the object that
    /// owns their settings, and leaving them live would let a request survive its
    /// connection and report a different error than hardware gives.
    #[inline]
    pub fn http_delete(&mut self, id: i32) -> bool {
        self.net.http_delete(id)
    }

    /// Record a connect/send/receive timeout (`which` is 0/1/2) against a live object.
    #[inline]
    pub fn http_set_timeout(&mut self, id: i32, which: usize, usec: u32) -> bool {
        self.net.http_set_timeout(id, which, usec)
    }

    /// Record a request header against a live object.
    #[inline]
    pub fn http_add_header(&mut self, id: i32, name: &str, value: &str) -> bool {
        self.net.http_add_header(id, name, value)
    }

    pub fn http_remove_header(&mut self, id: i32, name: &str) -> bool {
        self.net.http_remove_header(id, name)
    }

    /// One line per live SceHttp object, for a shutdown report or a trace: the graph
    /// the title built, and what it asked for over it.
    #[inline]
    pub fn http_report(&self) -> Vec<String> {
        self.net.http_report()
    }

    #[inline]
    pub fn net_resolver_create(&mut self) -> i32 {
        self.net.resolver_create()
    }

    #[inline]
    pub fn net_resolver_destroy(&mut self, rid: i32) -> bool {
        self.net.resolver_destroy(rid)
    }

    pub fn net_resolver_busy(&mut self, rid: i32) -> bool {
        self.net.resolver_busy(rid)
    }

    #[inline]
    pub fn net_resolver_set_error(&mut self, rid: i32, code: i32) {
        self.net.resolver_set_error(rid, code)
    }

    #[inline]
    pub fn net_resolver_error(&self, rid: i32) -> Option<i32> {
        self.net.resolver_error(rid)
    }

    pub fn net_resolver_abort(&mut self, rid: i32, flags: i32) -> bool {
        let r = self.net.resolver_abort(rid, flags);
        if r {
            self.pump_net_waiters(true);
        }
        r
    }

    pub fn net_resolver_begin(
        &mut self,
        rid: i32,
        host: &str,
        disable_ip: bool,
    ) -> Result<NetAttempt<std::net::Ipv4Addr>, i32> {
        self.net.resolver_begin(rid, host, disable_ip)
    }

    pub fn net_resolver_resolve(
        &mut self,
        rid: i32,
        host: &str,
        wait: std::time::Duration,
        retry: i32,
        disable_ip: bool,
    ) -> Result<std::net::Ipv4Addr, i32> {
        self.net
            .resolver_resolve(rid, host, wait, retry, disable_ip)
    }

    pub fn pump_net_callback_event(&mut self, event: u32) {
        if self.net.netctl_last_event == Some(event) && self.net_inet_cb.undelivered().is_none() {
            return;
        }
        if self.net.netctl_last_event != Some(event) {
            self.net_inet_cb.rearm();
        }
        self.pump_net_callback(event);
        if self.net_inet_cb.undelivered().is_none() {
            self.net.netctl_last_event = Some(event);
        }
    }

    #[inline]
    pub fn net_epoll_create(&mut self) -> i32 {
        self.net.epoll_create()
    }

    /// Latch an abort on `eid` for its next wait. `false` if `eid` names no epoll.
    #[inline]
    pub fn net_epoll_latch_abort(&mut self, eid: i32) -> bool {
        self.net.epoll_latch_abort(eid)
    }

    /// Consume a latched abort on `eid`, if there is one.
    #[inline]
    pub fn net_epoll_take_abort(&mut self, eid: i32) -> bool {
        self.net.epoll_take_abort(eid)
    }

    #[inline]
    pub fn net_epoll_exists(&self, eid: i32) -> bool {
        self.net.epoll_exists(eid)
    }

    pub fn net_epoll_destroy(&mut self, eid: i32) -> bool {
        let existed = self.net.epoll_destroy(eid);
        if existed {
            self.net_epoll_wake(eid, crate::vita::net::NET_FAIL as u32);
        }
        existed
    }

    fn net_wall_mode(&self) -> bool {
        wall_parks_served() && host_wall_us().is_some()
    }

    fn net_deadlines(&self, timeout_us: Option<u64>) -> (Option<std::time::Instant>, Option<u64>) {
        (
            timeout_us.map(|us| {
                std::time::Instant::now() + std::time::Duration::from_micros(us.min(86_400_000_000))
            }),
            timeout_us.map(|us| self.virtual_us.saturating_add(us)),
        )
    }

    fn net_register_recheck(&mut self, timeout_us: Option<u64>) {
        let recheck = timeout_us.map_or(NET_RECHECK_US, |us| us.clamp(1, NET_RECHECK_US));
        if self.net_wall_mode() {
            let now = host_wall_us().unwrap_or(0);
            self.wall_park(now.saturating_add(recheck));
        } else {
            self.sleep_park(recheck);
        }
    }

    pub fn net_park(&mut self, op: NetWaitOp, timeout_us: Option<u64>) {
        let (deadline, virtual_deadline) = self.net_deadlines(timeout_us);
        self.net.add_waiter(NetWaiter {
            thid: self.current,
            op,
            deadline,
            virtual_deadline,
        });
        self.net_register_recheck(timeout_us);
    }

    pub fn has_net_waiters(&self) -> bool {
        self.net.has_waiters()
    }

    pub fn forget_net_waiter(&mut self, thid: i32) {
        self.net.forget_waiter(thid);
    }

    pub fn net_waiter_state(&self, thid: i32) -> Option<String> {
        self.net
            .waiter_thids()
            .contains(&thid)
            .then(|| "blocked in a SceNet call".to_string())
    }

    fn push_net_errno_write(&mut self, thid: i32, code: i32) {
        let logical = self.logical_thread(thid);
        let addr = match self.net.errno_slot(logical) {
            Some(addr) => addr,
            None => {
                let addr = self.galloc(4, 4);
                if addr != 0 {
                    self.net.set_errno_slot(logical, addr);
                }
                addr
            }
        };
        if addr != 0 {
            self.pending_stat_writes.push((addr, code as u32));
        }
    }

    pub fn pump_net_waiters(&mut self, force: bool) {
        self.pump_net_waiters_at(force, None);
    }

    pub fn pump_net_waiters_at(&mut self, force: bool, wall_now: Option<u64>) {
        if !self.net.has_waiters() {
            return;
        }
        let wall_mode = self.net_wall_mode();
        let completions = self.net.pump_waiters(self.virtual_us, wall_mode, force);
        for completion in completions {
            let thid = completion.thid;
            self.sleep_waiters.retain(|&(t, _)| t != thid);
            self.wall_waiters.retain(|&(t, _)| t != thid);
            self.pending_stat_writes.extend(completion.writes);
            if let Some(errno) = completion.errno {
                self.push_net_errno_write(thid, errno);
            }
            self.pending_resume_codes.push((thid, completion.ret));
            push_wake!(self, thid);
        }
        note_next_wall_park(&self.wall_waiters);
        let thids = self.net.waiter_thids();
        if wall_mode {
            let now = wall_now.or_else(host_wall_us).unwrap_or(0);
            for thid in thids {
                match self.wall_waiters.iter_mut().find(|(t, _)| *t == thid) {
                    Some(entry) => {
                        if entry.1 <= now {
                            entry.1 = now.saturating_add(NET_RECHECK_US);
                        }
                    }
                    None => self
                        .wall_waiters
                        .push((thid, now.saturating_add(NET_RECHECK_US))),
                }
            }
            note_next_wall_park(&self.wall_waiters);
        } else {
            let now = self.virtual_us;
            for thid in thids {
                match self.sleep_waiters.iter_mut().find(|(t, _)| *t == thid) {
                    Some(entry) => {
                        if entry.1 <= now {
                            entry.1 = now.saturating_add(NET_RECHECK_US);
                        }
                    }
                    None => self
                        .sleep_waiters
                        .push((thid, now.saturating_add(NET_RECHECK_US))),
                }
            }
        }
    }

    pub fn net_epoll_park(&mut self, eid: i32, timeout_us: Option<u64>) {
        let (deadline, virtual_deadline) = self.net_deadlines(timeout_us);
        self.net
            .add_epoll_waiter_at(self.current, eid, 0, 0, deadline, virtual_deadline);
        self.net_register_recheck(timeout_us);
    }

    pub fn net_epoll_park_at(
        &mut self,
        eid: i32,
        events: u32,
        maxevents: i32,
        timeout_us: Option<u64>,
    ) {
        let (deadline, virtual_deadline) = self.net_deadlines(timeout_us);
        self.net.add_epoll_waiter_at(
            self.current,
            eid,
            events,
            maxevents,
            deadline,
            virtual_deadline,
        );
        self.net_register_recheck(timeout_us);
    }

    pub fn net_epoll_wake(&mut self, eid: i32, code: u32) -> usize {
        let woken = self.net.take_epoll_waiters(eid);
        for &thid in &woken {
            self.sleep_waiters.retain(|&(t, _)| t != thid);
            self.wall_waiters.retain(|&(t, _)| t != thid);
            if code == crate::vita::net::NET_FAIL as u32 {
                self.push_net_errno_write(thid, crate::vita::net::SCE_NET_EINTR);
            }
            self.pending_resume_codes.push((thid, code));
            push_wake!(self, thid);
        }
        note_next_wall_park(&self.wall_waiters);
        woken.len()
    }

    pub fn net_epoll_wake_ready(&mut self) {
        self.pump_net_waiters(true);
    }

    /// `SCE_NET_EPOLL_CTL_ADD` (1) / `MOD` (2) / `DEL` (3) over the registered set.
    #[inline]
    pub fn net_epoll_ready(&mut self, eid: i32, limit: usize) -> Vec<(u32, u64)> {
        self.net.epoll_ready(eid, limit)
    }
    pub fn net_epoll_control(
        &mut self,
        eid: i32,
        op: i32,
        id: i32,
        mask: u32,
        data: u64,
    ) -> Result<(), i32> {
        let r = self.net.epoll_control(eid, op, id, mask, data);
        if r.is_ok() {
            self.pump_net_waiters(true);
        }
        r
    }
}
