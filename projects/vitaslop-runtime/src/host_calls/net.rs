//! SceNet host sockets, resolvers and epolls; SceHttp and ad-hoc matching state.

enum HostSock {
    Tcp(std::net::TcpStream),
    Udp(std::net::UdpSocket),
    Listener(std::net::TcpListener),
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum SockState {
    Opened,
    Bound,
    Connecting,
    Connected,
    Listening,
}

pub(crate) struct SockInfo {
    pub(crate) id: i32,
    pub(crate) name: String,
    pub(crate) ty: i32,
    pub(crate) local: Option<std::net::SocketAddrV4>,
    pub(crate) peer: Option<std::net::SocketAddrV4>,
    pub(crate) state: i32,
}

struct Resolver {
    id: i32,
    error: i32,
    rx: Option<std::sync::mpsc::Receiver<Result<std::net::Ipv4Addr, i32>>>,
    host: Option<String>,
    result: Option<Result<std::net::Ipv4Addr, i32>>,
    discard: bool,
    aborted: bool,
    abort_preserved: bool,
}

pub(super) struct EpollWaiter {
    pub(super) thid: i32,
    pub(super) eid: i32,
    pub(super) events: u32,
    pub(super) maxevents: i32,
    pub(super) deadline: Option<std::time::Instant>,
    pub(super) virtual_deadline: Option<u64>,
}

pub enum NetAttempt<T> {
    Done(T),
    WouldBlock,
}

pub(super) struct NetCompletion {
    pub(super) thid: i32,
    pub(super) ret: u32,
    pub(super) errno: Option<i32>,
    pub(super) writes: Vec<(u32, u32)>,
}

pub enum NetWaitOp {
    Connect {
        sock: i32,
    },
    Accept {
        sock: i32,
        addr: u32,
        addrlen: u32,
        cap: usize,
        pad: [u8; 3],
    },
    Send {
        sock: i32,
        data: Vec<u8>,
        dest: Option<std::net::SocketAddrV4>,
        flags: i32,
    },
    Recv {
        sock: i32,
        buf: u32,
        len: usize,
        flags: i32,
        from: u32,
        fromlen: u32,
        cap: usize,
        pad: [u8; 3],
        from_pad: [u8; 3],
        filled: Vec<u8>,
        peer: Option<std::net::SocketAddrV4>,
    },
    Dns {
        rid: i32,
        addr: u32,
    },
}

pub(super) struct NetWaiter {
    pub(super) thid: i32,
    pub(super) op: NetWaitOp,
    pub(super) deadline: Option<std::time::Instant>,
    pub(super) virtual_deadline: Option<u64>,
}

struct NetSocket {
    id: i32,
    /// The debug name SceNet takes at creation (it names sockets, unlike BSD).
    name: String,
    domain: i32,
    ty: i32,
    protocol: i32,
    /// The address `sceNetBind` recorded, as `(network-order ip, host-order port)`.
    local: (u32, u16),
    guest_bound: bool,
    listening: bool,
    /// `(level, optname, value)` for every option the guest set, so a Get round-trips.
    options: Vec<(i32, i32, u32, u32)>,
    closed: bool,
    host: Option<HostSock>,
    peer: Option<std::net::SocketAddrV4>,
    pending: Option<(std::net::TcpStream, Option<std::net::SocketAddrV4>)>,
    state: SockState,
    nonblocking: bool,
    aborted: bool,
    shutdown_rd: bool,
    shutdown_wr: bool,
    so_error: i32,
    connect_failed: bool,
    connect_rx: Option<std::sync::mpsc::Receiver<Result<std::net::TcpStream, i32>>>,
    connect_deadline: Option<std::time::Instant>,
    rcvtimeo_us: Option<u64>,
    sndtimeo_us: Option<u64>,
}

/// Socket, resolver and epoll id ranges. Deliberately disjoint from each other and well
/// above the file-descriptor range, so an id used with the wrong API is rejected rather
/// than silently naming somebody else's object.
const NET_FD_BASE: i32 = 0x1000;
const NET_RESOLVER_BASE: i32 = 0x2000;
const NET_EPOLL_BASE: i32 = 0x3000;
const MAX_SOCKETS: usize = 1024;
const MAX_RESOLVERS: usize = 64;
const MAX_EPOLLS: usize = 64;
const MAX_EPOLL_REGISTRATIONS: usize = 256;
#[cfg(not(unix))]
const CONNECT_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(3);
const BLOCK_WAIT: std::time::Duration = std::time::Duration::from_millis(100);
pub(super) const RESOLVER_EBUSY: i32 = 0x8041_01DDu32 as i32;
pub(super) const RESOLVER_ENOSPACE: i32 = 0x8041_01DEu32 as i32;
pub(super) const RESOLVER_ETIMEDOUT: i32 = 0x8041_01E2u32 as i32;
pub(super) const RESOLVER_EFORMAT: i32 = 0x8041_01E4u32 as i32;
pub(super) const RESOLVER_ENORECORD: i32 = 0x8041_01E9u32 as i32;
pub(super) const RESOLVER_EINTERNAL: i32 = 0x8041_01DCu32 as i32;
#[cfg(target_arch = "wasm32")]
pub(super) const RESOLVER_ENODNS: i32 = 0x8041_01E1u32 as i32;
const NET_FAIL: i32 = -1;
const MSG_PEEK: i32 = 0x2;
const MSG_WAITALL: i32 = 0x40;
const MSG_DONTWAIT: i32 = 0x80;

/// Which SceHttp object an id names. The three form a strict hierarchy - a connection
/// belongs to a template, a request to a connection - and the kind is what lets a call
/// refuse an id from the wrong level instead of acting on it.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum HttpKind {
    Template,
    Connection,
    Request,
}

/// One object in the offline SceHttp graph. Like [`NetSocket`], everything recorded is
/// LOCAL state the guest itself supplied; nothing here was learned from a server,
/// because no request is ever sent. See `vita::http`.
struct HttpObject {
    id: i32,
    kind: HttpKind,
    /// The template a connection hangs off, or the connection a request hangs off; 0
    /// for a template. Kept so a delete can be reasoned about and a trace can show the
    /// graph the title built.
    parent: i32,
    /// A template's user agent, or a connection's/request's URL - whatever the guest
    /// named the object with.
    label: String,
    /// The `SceHttpMethods` value a request was created with; 0 for the other kinds.
    method: i32,
    /// Every header the guest added, in order, as `(name, value)`.
    headers: Vec<(String, String)>,
    /// Connect/send/receive timeouts in microseconds, as the guest set them. The
    /// library's own defaults until it does.
    /// Connect, send and receive timeouts, then the resolver's timeout and retry count -
    /// each recorded against the object it was set on.
    timeouts: [u32; 5],
    /// The on/off settings the guest can set and read back, indexed by [`HttpSwitch`].
    switches: [bool; 3],
    deleted: bool,
}

/// A per-object on/off setting of SceHttp: set by `sceHttpSet*`, read back by the matching
/// `sceHttpGet*`. Each is LOCAL state the guest chose, recorded and returned as given.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum HttpSwitch {
    /// `sceHttpSetCookieEnabled`. Off until the guest turns it on - the library's default.
    Cookies = 0,
    /// `sceHttpSetAuthEnabled`: answer a 401/407 through the auth callback. On by default.
    Auth = 1,
    /// `sceHttpSetAutoRedirect`: follow a 3xx without asking. On by default.
    AutoRedirect = 2,
}

/// SceHttp id ranges, one per kind and disjoint from each other and from the SceNet
/// ranges above - so an id used at the wrong level is REFUSED rather than silently
/// naming another object. Ids start at 1 within a range because `SCE_HTTP_INVALID_ID`
/// is 0 and a valid id must never collide with it.
const HTTP_TEMPLATE_BASE: i32 = 0x4000;
const HTTP_CONNECTION_BASE: i32 = 0x5000;
const HTTP_REQUEST_BASE: i32 = 0x6000;

/// The offline network's whole state. See the module docs.
#[derive(Default)]
pub(super) struct NetState {
    /// The offline SceNet socket table, its resolver and epoll handles, and the
    /// per-thread errno slots. See `vita::net` for the model.
    sockets: Vec<NetSocket>,
    /// `sceNetAdhocMatchingInit`: the pool the guest handed over, once. `None` until it
    /// does, which is what makes a later `Create` reportable as NOT_INITIALIZED rather
    /// than quietly working.
    adhoc_matching_pool: Option<(u32, u32)>,
    /// Live `sceNetAdhocMatchingCreate` contexts, as `(id, started)`. Kept so an id the
    /// guest never got cannot be stopped or deleted, and so the ids are a function of the
    /// call sequence alone (deterministic across runs).
    adhoc_matchings: Vec<(i32, bool)>,
    resolvers: Vec<Resolver>,
    socket_minted: i32,
    pub(super) netctl_last_event: Option<u32>,
    epolls: Vec<(i32, Vec<(i32, u32, u64, u32)>)>,
    /// Epolls carrying a preserved `sceNetEpollAbort`, which the next wait on them consumes.
    epoll_aborted: Vec<i32>,
    /// Threads parked in `sceNetEpollWait`, as `(thid, eid)`. A timed wait is ALSO in
    /// `sleep_waiters` (its deadline wakes it with 0 events); an untimed one waits only here.
    /// `sceNetEpollAbort` / `Destroy` wake every waiter on the epoll with EINTR.
    epoll_waiters: Vec<EpollWaiter>,
    waiters: Vec<NetWaiter>,
    last_pump: Option<std::time::Instant>,
    /// Epolls created so far, destroyed ones included, so an id is never handed out twice.
    epoll_minted: i32,
    resolver_minted: i32,
    adhoc_minted: i32,
    errno: Vec<(i32, u32)>,
    /// The offline SceHttp object graph: templates, connections and requests. See
    /// `vita::http` for what is real in it and what reports the link being down.
    http_objects: Vec<HttpObject>,
    /// The `SCE_HTTPS_FLAG_*` bits the guest turned ON and OFF (`sceHttpsEnableOption`,
    /// `sceHttpsDisableOption`). Kept as the two sets it named rather than one word over
    /// an assumed default: no handshake ever happens to consume them, and a trace should
    /// show what the title asked for, not our guess at what it started from.
    https_options: (u32, u32),
}

pub(crate) fn word_writes(addr: u32, bytes: &[u8], pad: [u8; 3]) -> Vec<(u32, u32)> {
    let mut writes = Vec::with_capacity(bytes.len().div_ceil(4));
    for (i, chunk) in bytes.chunks(4).enumerate() {
        let mut word = [0u8; 4];
        word[..chunk.len()].copy_from_slice(chunk);
        if chunk.len() < 4 {
            word[chunk.len()..].copy_from_slice(&pad[..4 - chunk.len()]);
        }
        writes.push((
            addr.wrapping_add((i as u32).wrapping_mul(4)),
            u32::from_le_bytes(word),
        ));
    }
    writes
}

fn sockaddr_writes(
    addr: u32,
    addrlen: u32,
    cap: usize,
    pad: [u8; 3],
    peer: std::net::SocketAddrV4,
) -> Vec<(u32, u32)> {
    let mut writes = Vec::new();
    if addr != 0 {
        let mut buf = [0u8; 16];
        buf[0] = 16;
        buf[1] = 2;
        buf[2..4].copy_from_slice(&peer.port().to_be_bytes());
        buf[4..8].copy_from_slice(&peer.ip().octets());
        writes.extend(word_writes(addr, &buf[..cap.min(16)], pad));
    }
    if addrlen != 0 {
        writes.push((addrlen, 16));
    }
    writes
}

impl NetState {
    // --- SceNetAdhocMatching: the peer table that is always empty ---

    pub(super) fn adhoc_matching_init(&mut self, pool_ptr: u32, pool_size: u32) -> bool {
        if self.adhoc_matching_pool.is_some() {
            return false;
        }
        self.adhoc_matching_pool = Some((pool_ptr, pool_size));
        true
    }

    pub(super) fn adhoc_matching_ready(&self) -> bool {
        self.adhoc_matching_pool.is_some()
    }

    pub(super) fn adhoc_matching_term(&mut self) -> bool {
        if self.adhoc_matching_pool.take().is_none() {
            return false;
        }
        self.adhoc_matchings.clear();
        true
    }

    pub(super) fn adhoc_matching_create(&mut self) -> i32 {
        self.adhoc_minted += 1;
        let id = self.adhoc_minted;
        self.adhoc_matchings.push((id, false));
        id
    }

    pub(super) fn adhoc_matching_set_started(&mut self, id: i32, started: bool) -> Option<()> {
        let slot = self.adhoc_matchings.iter_mut().find(|(i, _)| *i == id)?;
        slot.1 = started;
        Some(())
    }

    pub(super) fn adhoc_matching_live(&self, id: i32) -> bool {
        self.adhoc_matchings.iter().any(|(i, _)| *i == id)
    }

    pub(super) fn adhoc_matching_delete(&mut self, id: i32) -> bool {
        let before = self.adhoc_matchings.len();
        self.adhoc_matchings.retain(|(i, _)| *i != id);
        self.adhoc_matchings.len() != before
    }

    // --- SceNet: the offline socket table ---

    pub(super) fn socket(&mut self, name: &str, domain: i32, ty: i32, protocol: i32) -> i32 {
        if self.sockets.iter().filter(|s| !s.closed).count() >= MAX_SOCKETS {
            return -1;
        }
        let id = NET_FD_BASE + self.socket_minted;
        self.socket_minted += 1;
        self.sockets.push(NetSocket {
            id,
            name: name.to_string(),
            domain,
            ty,
            protocol,
            local: (0, 0),
            guest_bound: false,
            listening: false,
            options: Vec::new(),
            closed: false,
            host: None,
            peer: None,
            pending: None,
            state: SockState::Opened,
            nonblocking: false,
            aborted: false,
            shutdown_rd: false,
            shutdown_wr: false,
            so_error: 0,
            connect_failed: false,
            connect_rx: None,
            connect_deadline: None,
            rcvtimeo_us: None,
            sndtimeo_us: None,
        });
        id
    }

    fn socket_mut(&mut self, id: i32) -> Option<&mut NetSocket> {
        self.sockets.iter_mut().find(|s| s.id == id && !s.closed)
    }

    pub(super) fn socket_exists(&self, id: i32) -> bool {
        self.sockets.iter().any(|s| s.id == id && !s.closed)
    }

    pub(super) fn close(&mut self, id: i32) -> bool {
        let Some(s) = self.socket_mut(id) else {
            return false;
        };
        s.closed = true;
        s.host = None;
        s.pending = None;
        s.connect_rx = None;
        s.connect_deadline = None;
        for (_, set) in &mut self.epolls {
            set.retain(|&(sock, _, _, _)| sock != id);
        }
        if self.sockets.len() > MAX_SOCKETS {
            self.sockets.retain(|s| !s.closed);
        }
        true
    }

    pub(super) fn bind(&mut self, id: i32, ip: u32, port: u16) -> bool {
        match self.socket_mut(id) {
            Some(s) if s.state == SockState::Opened && !s.aborted => {
                s.local = (ip, port);
                s.guest_bound = true;
                s.state = SockState::Bound;
                true
            }
            _ => false,
        }
    }

    pub(super) fn listen(&mut self, id: i32) -> bool {
        self.listen_real(id, 128).is_ok()
    }

    pub(super) fn local_addr(&self, id: i32) -> Option<(u32, u16)> {
        self.sockets
            .iter()
            .find(|s| s.id == id && !s.closed)
            .map(|s| Self::host_local(s).unwrap_or(s.local))
    }

    fn host_local(s: &NetSocket) -> Option<(u32, u16)> {
        let addr = match &s.host {
            Some(HostSock::Tcp(t)) => t.local_addr().ok(),
            Some(HostSock::Udp(u)) => u.local_addr().ok(),
            Some(HostSock::Listener(l)) => l.local_addr().ok(),
            None => None,
        }?;
        match addr {
            std::net::SocketAddr::V4(v) => Some((u32::from_le_bytes(v.ip().octets()), v.port())),
            std::net::SocketAddr::V6(_) => None,
        }
    }

    fn reopen_after_connect_failure(s: &mut NetSocket) {
        if s.guest_bound {
            s.state = SockState::Bound;
        } else {
            s.local = (0, 0);
            s.state = SockState::Opened;
        }
    }

    fn poll_connect_sock(s: &mut NetSocket) {
        if s.state != SockState::Connecting {
            return;
        }
        if let Some(HostSock::Tcp(t)) = &s.host {
            if t.peer_addr().is_ok() {
                s.state = SockState::Connected;
                s.so_error = 0;
                s.connect_failed = false;
                s.connect_deadline = None;
                if let Some(local) = Self::host_local(s) {
                    s.local = local;
                }
            } else if let Ok(Some(e)) = t.take_error() {
                s.host = None;
                Self::reopen_after_connect_failure(s);
                s.so_error = Self::errno(&e);
                s.connect_failed = true;
                s.peer = None;
                s.connect_deadline = None;
            }
            return;
        }
        let Some(rx) = &s.connect_rx else {
            Self::reopen_after_connect_failure(s);
            s.so_error = 53;
            s.connect_failed = true;
            return;
        };
        match rx.try_recv() {
            Ok(Ok(stream)) => {
                s.connect_rx = None;
                s.connect_deadline = None;
                let _ = stream.set_nonblocking(true);
                s.host = Some(HostSock::Tcp(stream));
                match Self::apply_sockopts(&s.options, s.host.as_ref().unwrap()) {
                    Ok(()) => {
                        s.state = SockState::Connected;
                        s.so_error = 0;
                        s.connect_failed = false;
                    }
                    Err(e) => {
                        s.host = None;
                        Self::reopen_after_connect_failure(s);
                        s.so_error = e;
                        s.connect_failed = true;
                        s.peer = None;
                    }
                }
                if let Some(local) = Self::host_local(s) {
                    s.local = local;
                }
            }
            Ok(Err(e)) => {
                s.connect_rx = None;
                s.connect_deadline = None;
                Self::reopen_after_connect_failure(s);
                s.so_error = e;
                s.connect_failed = true;
                s.peer = None;
            }
            Err(std::sync::mpsc::TryRecvError::Empty) => {
                if s.connect_deadline
                    .is_some_and(|d| std::time::Instant::now() >= d)
                {
                    s.connect_rx = None;
                    s.connect_deadline = None;
                    Self::reopen_after_connect_failure(s);
                    s.so_error = 60;
                    s.connect_failed = true;
                    s.peer = None;
                }
            }
            Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                s.connect_rx = None;
                s.connect_deadline = None;
                Self::reopen_after_connect_failure(s);
                s.so_error = 53;
                s.connect_failed = true;
                s.peer = None;
            }
        }
    }

    pub(super) fn poll_connect(&mut self, id: i32) {
        if let Some(s) = self.socket_mut(id) {
            Self::poll_connect_sock(s);
        }
    }

    fn errno(e: &std::io::Error) -> i32 {
        use std::io::ErrorKind::*;
        match e.kind() {
            WouldBlock => 35,
            ConnectionRefused => 61,
            ConnectionReset => 54,
            ConnectionAborted => 53,
            NotConnected => 57,
            AddrInUse => 48,
            AddrNotAvailable => 49,
            BrokenPipe => 32,
            TimedOut => 60,
            InvalidInput => 22,
            Unsupported => 50,
            PermissionDenied => 13,
            _ => 50,
        }
    }

    fn wait_deadline(timeo_us: Option<u64>) -> std::time::Instant {
        let wait = match timeo_us {
            Some(us) if us > 0 => std::time::Duration::from_micros(us),
            _ => BLOCK_WAIT,
        };
        std::time::Instant::now() + wait
    }

    fn finite_timeout(timeo_us: Option<u64>) -> Option<u64> {
        timeo_us.filter(|&us| us > 0)
    }

    pub(super) fn socket_nonblocking(&self, id: i32) -> Option<bool> {
        self.sockets
            .iter()
            .find(|s| s.id == id && !s.closed)
            .map(|s| s.nonblocking)
    }

    pub(super) fn socket_ty(&self, id: i32) -> Option<i32> {
        self.sockets
            .iter()
            .find(|s| s.id == id && !s.closed)
            .map(|s| s.ty)
    }

    pub(super) fn socket_timeout_us(&self, id: i32, send: bool) -> Option<u64> {
        let s = self.sockets.iter().find(|s| s.id == id && !s.closed)?;
        Self::finite_timeout(if send { s.sndtimeo_us } else { s.rcvtimeo_us })
    }

    #[cfg(unix)]
    fn sockaddr_bytes(addr: std::net::SocketAddrV4) -> [u8; 16] {
        let mut b = [0u8; 16];
        if cfg!(any(target_os = "macos", target_os = "ios")) {
            b[0] = 16;
            b[1] = 2;
        } else {
            b[0] = 2;
        }
        b[2..4].copy_from_slice(&addr.port().to_be_bytes());
        b[4..8].copy_from_slice(&addr.ip().octets());
        b
    }

    fn local_sockopt(level: i32, name: i32) -> bool {
        level == 0xffff && matches!(name, 0x1005 | 0x1006 | 0x1100)
    }

    #[cfg(unix)]
    fn sockopt_len(level: i32, name: i32) -> u32 {
        if (level == 0xffff && name == 0x80) || (level == 0 && matches!(name, 12 | 13)) {
            8
        } else {
            4
        }
    }

    fn host_sockopt(level: i32, name: i32) -> Option<(i32, i32)> {
        #[cfg(unix)]
        {
            let apple = cfg!(any(target_os = "macos", target_os = "ios"));
            match level {
                0xffff => {
                    let host_name = match name {
                        0x4 => {
                            if apple {
                                0x4
                            } else {
                                2
                            }
                        }
                        0x8 => {
                            if apple {
                                0x8
                            } else {
                                9
                            }
                        }
                        0x20 => {
                            if apple {
                                0x20
                            } else {
                                6
                            }
                        }
                        0x80 => {
                            if apple {
                                0x80
                            } else {
                                13
                            }
                        }
                        0x100 => {
                            if apple {
                                0x100
                            } else {
                                10
                            }
                        }
                        0x200 => {
                            if apple {
                                0x200
                            } else {
                                15
                            }
                        }
                        0x800 if apple => 0x800,
                        0x1001 => {
                            if apple {
                                0x1001
                            } else {
                                7
                            }
                        }
                        0x1002 => {
                            if apple {
                                0x1002
                            } else {
                                8
                            }
                        }
                        0x1003 => {
                            if apple {
                                0x1003
                            } else {
                                19
                            }
                        }
                        0x1004 => {
                            if apple {
                                0x1004
                            } else {
                                18
                            }
                        }
                        _ => return None,
                    };
                    Some((if apple { 0xffff } else { 1 }, host_name))
                }
                0 => {
                    let host_name = match name {
                        2 => {
                            if apple {
                                2
                            } else {
                                3
                            }
                        }
                        3 => {
                            if apple {
                                3
                            } else {
                                1
                            }
                        }
                        4 => {
                            if apple {
                                4
                            } else {
                                2
                            }
                        }
                        9 if !apple => 32,
                        10 if !apple => 33,
                        11 if !apple => 34,
                        12 => {
                            if apple {
                                12
                            } else {
                                35
                            }
                        }
                        13 => {
                            if apple {
                                13
                            } else {
                                36
                            }
                        }
                        _ => return None,
                    };
                    Some((0, host_name))
                }
                6 => match name {
                    1 => Some((6, 1)),
                    2 => Some((6, 2)),
                    _ => None,
                },
                _ => None,
            }
        }
        #[cfg(not(unix))]
        {
            let _ = (level, name);
            None
        }
    }

    #[cfg(unix)]
    fn apply_host_sockopt(
        fd: i32,
        level: i32,
        name: i32,
        value: u32,
        extra: u32,
    ) -> Result<(), i32> {
        unsafe extern "C" {
            fn setsockopt(fd: i32, level: i32, name: i32, value: *const u8, len: u32) -> i32;
        }
        let (host_level, host_name) = Self::host_sockopt(level, name).ok_or(42)?;
        let mut bytes = [0u8; 8];
        bytes[..4].copy_from_slice(&value.to_ne_bytes());
        bytes[4..].copy_from_slice(&extra.to_ne_bytes());
        let len = Self::sockopt_len(level, name);
        if unsafe { setsockopt(fd, host_level, host_name, bytes.as_ptr(), len) } < 0 {
            Err(Self::errno(&std::io::Error::last_os_error()))
        } else {
            Ok(())
        }
    }

    fn apply_sockopts(options: &[(i32, i32, u32, u32)], host: &HostSock) -> Result<(), i32> {
        for &(level, name, value, extra) in options {
            if Self::local_sockopt(level, name) {
                continue;
            }
            #[cfg(unix)]
            {
                use std::os::fd::AsRawFd;
                let fd = match host {
                    HostSock::Tcp(t) => t.as_raw_fd(),
                    HostSock::Udp(u) => u.as_raw_fd(),
                    HostSock::Listener(l) => l.as_raw_fd(),
                };
                Self::apply_host_sockopt(fd, level, name, value, extra)?;
            }
            #[cfg(not(unix))]
            {
                let _ = (host, value, extra);
                return Err(42);
            }
        }
        Ok(())
    }

    #[cfg(unix)]
    fn raw_tcp_socket(s: &NetSocket) -> Result<std::net::TcpStream, i32> {
        use std::os::fd::FromRawFd;
        unsafe extern "C" {
            fn socket(domain: i32, ty: i32, protocol: i32) -> i32;
        }
        let fd = unsafe { socket(2, 1, 0) };
        if fd < 0 {
            return Err(Self::errno(&std::io::Error::last_os_error()));
        }
        let stream = unsafe { std::net::TcpStream::from_raw_fd(fd) };
        for &(level, name, value, extra) in &s.options {
            if !Self::local_sockopt(level, name) {
                Self::apply_host_sockopt(fd, level, name, value, extra)?;
            }
        }
        let _ = stream.set_nonblocking(true);
        Ok(stream)
    }

    #[cfg(unix)]
    fn raw_bind(stream: &std::net::TcpStream, addr: std::net::SocketAddrV4) -> Result<(), i32> {
        use std::os::fd::AsRawFd;
        unsafe extern "C" {
            fn bind(fd: i32, addr: *const u8, len: u32) -> i32;
        }
        let bytes = Self::sockaddr_bytes(addr);
        if unsafe { bind(stream.as_raw_fd(), bytes.as_ptr(), 16) } < 0 {
            Err(Self::errno(&std::io::Error::last_os_error()))
        } else {
            Ok(())
        }
    }

    #[cfg(unix)]
    fn raw_connect(
        stream: &std::net::TcpStream,
        addr: std::net::SocketAddrV4,
    ) -> Result<bool, i32> {
        use std::os::fd::AsRawFd;
        unsafe extern "C" {
            fn connect(fd: i32, addr: *const u8, len: u32) -> i32;
        }
        let bytes = Self::sockaddr_bytes(addr);
        if unsafe { connect(stream.as_raw_fd(), bytes.as_ptr(), 16) } == 0 {
            return Ok(true);
        }
        let e = std::io::Error::last_os_error();
        if matches!(e.raw_os_error(), Some(36 | 115)) || e.kind() == std::io::ErrorKind::WouldBlock
        {
            Ok(false)
        } else {
            Err(Self::errno(&e))
        }
    }

    #[cfg(unix)]
    fn raw_listen(stream: std::net::TcpStream, backlog: i32) -> Result<std::net::TcpListener, i32> {
        use std::os::fd::{AsRawFd, FromRawFd, IntoRawFd};
        unsafe extern "C" {
            fn listen(fd: i32, backlog: i32) -> i32;
        }
        if unsafe { listen(stream.as_raw_fd(), backlog.clamp(0, 128)) } < 0 {
            return Err(Self::errno(&std::io::Error::last_os_error()));
        }
        let listener = unsafe { std::net::TcpListener::from_raw_fd(stream.into_raw_fd()) };
        let _ = listener.set_nonblocking(true);
        Ok(listener)
    }

    pub(super) fn bind_real(&mut self, id: i32, addr: std::net::SocketAddrV4) -> Result<(), i32> {
        let s = self.socket_mut(id).ok_or(9)?;
        if s.aborted {
            return Err(53);
        }
        if s.state != SockState::Opened || s.host.is_some() {
            return Err(22);
        }
        match s.ty {
            2 => {
                let u = std::net::UdpSocket::bind(addr).map_err(|e| Self::errno(&e))?;
                let _ = u.set_nonblocking(true);
                s.host = Some(HostSock::Udp(u));
                if let Err(e) = Self::apply_sockopts(&s.options, s.host.as_ref().unwrap()) {
                    s.host = None;
                    return Err(e);
                }
            }
            1 => {
                #[cfg(unix)]
                {
                    let stream = Self::raw_tcp_socket(s)?;
                    Self::raw_bind(&stream, addr)?;
                    s.host = Some(HostSock::Tcp(stream));
                }
                #[cfg(not(unix))]
                {
                    let l = std::net::TcpListener::bind(addr).map_err(|e| Self::errno(&e))?;
                    let _ = l.set_nonblocking(true);
                    s.host = Some(HostSock::Listener(l));
                    if let Err(e) = Self::apply_sockopts(&s.options, s.host.as_ref().unwrap()) {
                        s.host = None;
                        return Err(e);
                    }
                }
            }
            _ => return Err(43),
        }
        if let Some(local) = Self::host_local(s) {
            s.local = local;
        }
        s.guest_bound = true;
        s.state = SockState::Bound;
        Ok(())
    }

    pub(super) fn listen_real(&mut self, id: i32, backlog: i32) -> Result<(), i32> {
        if backlog < 0 {
            return Err(22);
        }
        let s = self.socket_mut(id).ok_or(9)?;
        if s.aborted {
            return Err(53);
        }
        if s.ty != 1 {
            return Err(45);
        }
        match s.state {
            SockState::Listening => Ok(()),
            SockState::Opened | SockState::Bound => {
                match s.host.take() {
                    Some(HostSock::Listener(l)) => s.host = Some(HostSock::Listener(l)),
                    Some(HostSock::Tcp(stream)) => {
                        #[cfg(unix)]
                        {
                            s.host = Some(HostSock::Listener(Self::raw_listen(stream, backlog)?));
                        }
                        #[cfg(not(unix))]
                        {
                            drop(stream);
                            return Err(50);
                        }
                    }
                    Some(other) => {
                        s.host = Some(other);
                        return Err(22);
                    }
                    None => {
                        let addr = std::net::SocketAddrV4::new(
                            std::net::Ipv4Addr::from(s.local.0.to_le_bytes()),
                            s.local.1,
                        );
                        #[cfg(unix)]
                        {
                            let stream = Self::raw_tcp_socket(s)?;
                            Self::raw_bind(&stream, addr)?;
                            s.host = Some(HostSock::Listener(Self::raw_listen(stream, backlog)?));
                        }
                        #[cfg(not(unix))]
                        {
                            let _ = backlog;
                            let l =
                                std::net::TcpListener::bind(addr).map_err(|e| Self::errno(&e))?;
                            let _ = l.set_nonblocking(true);
                            s.host = Some(HostSock::Listener(l));
                            if let Err(e) =
                                Self::apply_sockopts(&s.options, s.host.as_ref().unwrap())
                            {
                                s.host = None;
                                return Err(e);
                            }
                        }
                    }
                }
                if let Some(local) = Self::host_local(s) {
                    s.local = local;
                }
                s.state = SockState::Listening;
                s.listening = true;
                Ok(())
            }
            _ => Err(22),
        }
    }

    #[cfg(all(not(unix), not(target_arch = "wasm32")))]
    fn spawn_connect(
        addr: std::net::SocketAddrV4,
    ) -> Result<std::sync::mpsc::Receiver<Result<std::net::TcpStream, i32>>, i32> {
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::Builder::new()
            .spawn(move || {
                let r = std::net::TcpStream::connect_timeout(
                    &std::net::SocketAddr::V4(addr),
                    CONNECT_TIMEOUT,
                )
                .map_err(|e| Self::errno(&e));
                let _ = tx.send(r);
            })
            .map_err(|_| 35)?;
        Ok(rx)
    }

    #[cfg(target_arch = "wasm32")]
    fn spawn_connect(
        _addr: std::net::SocketAddrV4,
    ) -> Result<std::sync::mpsc::Receiver<Result<std::net::TcpStream, i32>>, i32> {
        Err(50)
    }

    pub(super) fn connect_start(
        &mut self,
        id: i32,
        addr: std::net::SocketAddrV4,
    ) -> Result<NetAttempt<()>, i32> {
        if addr.port() == 0 || addr.ip().is_unspecified() {
            return Err(22);
        }
        self.poll_connect(id);
        let s = self.socket_mut(id).ok_or(9)?;
        if s.aborted {
            return Err(53);
        }
        if s.ty == 2 {
            if s.host.is_none() {
                let local = std::net::SocketAddrV4::new(
                    std::net::Ipv4Addr::from(s.local.0.to_le_bytes()),
                    s.local.1,
                );
                let u = std::net::UdpSocket::bind(local).map_err(|e| Self::errno(&e))?;
                let _ = u.set_nonblocking(true);
                s.host = Some(HostSock::Udp(u));
                if let Err(e) = Self::apply_sockopts(&s.options, s.host.as_ref().unwrap()) {
                    s.host = None;
                    return Err(e);
                }
                if let Some(l) = Self::host_local(s) {
                    s.local = l;
                }
            }
            if let Some(HostSock::Udp(u)) = &s.host {
                u.connect(addr).map_err(|e| Self::errno(&e))?;
            } else {
                return Err(22);
            }
            s.peer = Some(addr);
            s.state = SockState::Connected;
            s.so_error = 0;
            s.connect_failed = false;
            return Ok(NetAttempt::Done(()));
        }
        if s.ty != 1 {
            return Err(43);
        }
        match s.state {
            SockState::Connected => return Err(56),
            SockState::Connecting => return Err(37),
            SockState::Listening => return Err(22),
            SockState::Opened | SockState::Bound => {}
        }
        #[cfg(unix)]
        {
            if s.host.is_none() {
                let stream = Self::raw_tcp_socket(s)?;
                if s.state == SockState::Bound {
                    let local = std::net::SocketAddrV4::new(
                        std::net::Ipv4Addr::from(s.local.0.to_le_bytes()),
                        s.local.1,
                    );
                    Self::raw_bind(&stream, local)?;
                }
                s.host = Some(HostSock::Tcp(stream));
            }
            let Some(HostSock::Tcp(stream)) = &s.host else {
                return Err(22);
            };
            match Self::raw_connect(stream, addr) {
                Ok(true) => {
                    s.state = SockState::Connected;
                }
                Ok(false) => {
                    s.state = SockState::Connecting;
                }
                Err(e) => {
                    s.host = None;
                    s.so_error = e;
                    s.connect_failed = true;
                    return Err(e);
                }
            }
        }
        #[cfg(not(unix))]
        {
            if matches!(s.host, Some(HostSock::Listener(_))) {
                s.host = None;
            }
            let rx = Self::spawn_connect(addr)?;
            s.connect_rx = Some(rx);
            s.connect_deadline = Some(std::time::Instant::now() + CONNECT_TIMEOUT);
            s.state = SockState::Connecting;
        }
        s.peer = Some(addr);
        s.so_error = 0;
        s.connect_failed = false;
        if let Some(local) = Self::host_local(s) {
            s.local = local;
        }
        if s.state == SockState::Connected {
            Ok(NetAttempt::Done(()))
        } else {
            Ok(NetAttempt::WouldBlock)
        }
    }

    fn abort_connect(&mut self, id: i32, errno: i32) {
        if let Some(s) = self.socket_mut(id) {
            s.host = None;
            s.connect_rx = None;
            s.connect_deadline = None;
            Self::reopen_after_connect_failure(s);
            s.so_error = errno;
            s.connect_failed = true;
            s.peer = None;
        }
    }

    fn connect_attempt(&mut self, id: i32) -> Result<NetAttempt<()>, i32> {
        self.poll_connect(id);
        let s = self.socket_mut(id).ok_or(53)?;
        if s.aborted {
            return Err(53);
        }
        match s.state {
            SockState::Connected => Ok(NetAttempt::Done(())),
            SockState::Connecting => Ok(NetAttempt::WouldBlock),
            _ => Err(if s.so_error != 0 { s.so_error } else { 61 }),
        }
    }

    pub(super) fn connect_real(
        &mut self,
        id: i32,
        addr: std::net::SocketAddrV4,
    ) -> Result<(), i32> {
        match self.connect_start(id, addr)? {
            NetAttempt::Done(()) => Ok(()),
            NetAttempt::WouldBlock => {
                let (nonblocking, sndtimeo) = self
                    .sockets
                    .iter()
                    .find(|s| s.id == id && !s.closed)
                    .map(|s| (s.nonblocking, s.sndtimeo_us))
                    .unwrap_or((false, None));
                if nonblocking {
                    return Err(36);
                }
                let deadline = Self::wait_deadline(sndtimeo);
                loop {
                    match self.connect_attempt(id)? {
                        NetAttempt::Done(()) => return Ok(()),
                        NetAttempt::WouldBlock => {
                            if std::time::Instant::now() >= deadline {
                                self.abort_connect(id, 60);
                                return Err(60);
                            }
                            std::thread::sleep(std::time::Duration::from_millis(1));
                        }
                    }
                }
            }
        }
    }

    pub(super) fn send_once(
        &mut self,
        id: i32,
        data: &[u8],
        dest: Option<std::net::SocketAddrV4>,
        flags: i32,
    ) -> Result<NetAttempt<usize>, i32> {
        use std::io::Write;
        if flags & 0xc00 != 0 {
            return Err(45);
        }
        if flags & !(MSG_DONTWAIT) != 0 {
            return Err(22);
        }
        self.poll_connect(id);
        let s = self.socket_mut(id).ok_or(9)?;
        if s.aborted {
            return Err(53);
        }
        if s.shutdown_wr {
            return Err(32);
        }
        if s.ty == 2 {
            if s.host.is_none() {
                let local = std::net::SocketAddrV4::new(
                    std::net::Ipv4Addr::from(s.local.0.to_le_bytes()),
                    s.local.1,
                );
                let u = std::net::UdpSocket::bind(local).map_err(|e| Self::errno(&e))?;
                let _ = u.set_nonblocking(true);
                s.host = Some(HostSock::Udp(u));
                if let Err(e) = Self::apply_sockopts(&s.options, s.host.as_ref().unwrap()) {
                    s.host = None;
                    return Err(e);
                }
                if let Some(l) = Self::host_local(s) {
                    s.local = l;
                }
                if s.state == SockState::Opened {
                    s.state = SockState::Bound;
                }
            }
            let Some(d) = dest.or(s.peer) else {
                return Err(39);
            };
            if d.port() == 0 || d.ip().is_unspecified() {
                return Err(22);
            }
            if data.len() > 65507 {
                return Err(40);
            }
            let Some(HostSock::Udp(u)) = &mut s.host else {
                return Err(57);
            };
            return match u.send_to(data, d) {
                Ok(n) => Ok(NetAttempt::Done(n)),
                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => Ok(NetAttempt::WouldBlock),
                Err(e) => Err(Self::errno(&e)),
            };
        }
        match s.state {
            SockState::Connected => {}
            SockState::Connecting => return Ok(NetAttempt::WouldBlock),
            _ => {
                return Err(if s.connect_failed && s.so_error != 0 {
                    s.so_error
                } else {
                    57
                });
            }
        }
        if data.is_empty() {
            return Ok(NetAttempt::Done(0));
        }
        let Some(HostSock::Tcp(t)) = &mut s.host else {
            return Err(57);
        };
        match t.write(data) {
            Ok(n) => Ok(NetAttempt::Done(n)),
            Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => Ok(NetAttempt::WouldBlock),
            Err(e) => Err(Self::errno(&e)),
        }
    }

    pub(super) fn send_real(
        &mut self,
        id: i32,
        data: &[u8],
        dest: Option<std::net::SocketAddrV4>,
        flags: i32,
    ) -> Result<usize, i32> {
        let deadline = Self::wait_deadline(
            self.sockets
                .iter()
                .find(|s| s.id == id && !s.closed)
                .and_then(|s| s.sndtimeo_us),
        );
        loop {
            match self.send_once(id, data, dest, flags)? {
                NetAttempt::Done(n) => return Ok(n),
                NetAttempt::WouldBlock => {
                    if self.socket_nonblocking(id).unwrap_or(false)
                        || flags & MSG_DONTWAIT != 0
                        || std::time::Instant::now() >= deadline
                    {
                        return Err(35);
                    }
                    std::thread::sleep(std::time::Duration::from_millis(1));
                }
            }
        }
    }

    pub(super) fn recv_once(
        &mut self,
        id: i32,
        buf: &mut [u8],
        flags: i32,
    ) -> Result<NetAttempt<(usize, Option<std::net::SocketAddrV4>)>, i32> {
        use std::io::Read;
        if flags & 0xc00 != 0 {
            return Err(45);
        }
        if flags & !(MSG_PEEK | MSG_WAITALL | MSG_DONTWAIT) != 0 {
            return Err(22);
        }
        self.poll_connect(id);
        let s = self.socket_mut(id).ok_or(9)?;
        if s.aborted {
            return Err(53);
        }
        if s.shutdown_rd {
            return Ok(NetAttempt::Done((0, s.peer)));
        }
        if s.ty == 1 && s.state == SockState::Connecting {
            return Ok(NetAttempt::WouldBlock);
        }
        if s.ty == 1 && s.state != SockState::Connected {
            return Err(if s.connect_failed && s.so_error != 0 {
                s.so_error
            } else {
                57
            });
        }
        if s.ty == 2 && s.host.is_none() {
            let local = std::net::SocketAddrV4::new(
                std::net::Ipv4Addr::from(s.local.0.to_le_bytes()),
                s.local.1,
            );
            let u = std::net::UdpSocket::bind(local).map_err(|e| Self::errno(&e))?;
            let _ = u.set_nonblocking(true);
            s.host = Some(HostSock::Udp(u));
            if let Err(e) = Self::apply_sockopts(&s.options, s.host.as_ref().unwrap()) {
                s.host = None;
                return Err(e);
            }
            if let Some(l) = Self::host_local(s) {
                s.local = l;
            }
            if s.state == SockState::Opened {
                s.state = SockState::Bound;
            }
        }
        if buf.is_empty() {
            return Ok(NetAttempt::Done((0, s.peer)));
        }
        let attempt = match &mut s.host {
            Some(HostSock::Tcp(t)) => {
                if flags & MSG_PEEK != 0 {
                    t.peek(buf).map(|n| (n, s.peer))
                } else {
                    t.read(buf).map(|n| (n, s.peer))
                }
            }
            Some(HostSock::Udp(u)) => {
                let r = if flags & MSG_PEEK != 0 {
                    u.peek_from(buf)
                } else {
                    u.recv_from(buf)
                };
                r.map(|(n, a)| {
                    let v4 = match a {
                        std::net::SocketAddr::V4(v) => Some(v),
                        _ => None,
                    };
                    (n, v4)
                })
            }
            _ => return Err(57),
        };
        match attempt {
            Ok(done) => Ok(NetAttempt::Done(done)),
            Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => Ok(NetAttempt::WouldBlock),
            Err(e) => Err(Self::errno(&e)),
        }
    }

    pub(super) fn recv_real(
        &mut self,
        id: i32,
        buf: &mut [u8],
        flags: i32,
    ) -> Result<(usize, Option<std::net::SocketAddrV4>), i32> {
        let deadline = Self::wait_deadline(
            self.sockets
                .iter()
                .find(|s| s.id == id && !s.closed)
                .and_then(|s| s.rcvtimeo_us),
        );
        let mut filled = 0usize;
        let mut last_peer = None;
        loop {
            let peek = flags & MSG_PEEK != 0;
            let attempt = if peek {
                self.recv_once(id, buf, flags)
            } else {
                self.recv_once(id, &mut buf[filled..], flags)
            };
            match attempt {
                Ok(NetAttempt::Done((n, peer))) => {
                    if peer.is_some() {
                        last_peer = peer;
                    }
                    if peek {
                        if flags & MSG_WAITALL == 0
                            || n >= buf.len()
                            || n == 0
                            || self.socket_nonblocking(id).unwrap_or(false)
                            || flags & MSG_DONTWAIT != 0
                            || std::time::Instant::now() >= deadline
                        {
                            return Ok((n, peer));
                        }
                    } else {
                        filled += n;
                        if flags & MSG_WAITALL == 0
                            || filled >= buf.len()
                            || n == 0
                            || self.socket_ty(id) == Some(2)
                            || self.socket_nonblocking(id).unwrap_or(false)
                            || flags & MSG_DONTWAIT != 0
                            || std::time::Instant::now() >= deadline
                        {
                            return Ok((filled, peer));
                        }
                    }
                }
                Ok(NetAttempt::WouldBlock) => {
                    if filled > 0 {
                        return Ok((filled, last_peer));
                    }
                    if self.socket_nonblocking(id).unwrap_or(false)
                        || flags & MSG_DONTWAIT != 0
                        || std::time::Instant::now() >= deadline
                    {
                        return Err(35);
                    }
                }
                Err(e) => {
                    if filled > 0 {
                        return Ok((filled, last_peer));
                    }
                    return Err(e);
                }
            }
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    }

    pub(super) fn accept_once(
        &mut self,
        id: i32,
    ) -> Result<NetAttempt<(i32, Option<std::net::SocketAddrV4>)>, i32> {
        if self.sockets.iter().filter(|s| !s.closed).count() >= MAX_SOCKETS {
            return Err(24);
        }
        let (stream, peer, local, nonblocking, options) = {
            let s = self.socket_mut(id).ok_or(9)?;
            if s.aborted {
                return Err(53);
            }
            if s.state != SockState::Listening {
                return Err(22);
            }
            let local = Self::host_local(s).unwrap_or(s.local);
            let nonblocking = s.nonblocking;
            let options = s.options.clone();
            if s.pending.is_some() {
                let (stream, v4) = s.pending.take().unwrap();
                (stream, v4, local, nonblocking, options)
            } else {
                match &s.host {
                    Some(HostSock::Listener(l)) => match l.accept() {
                        Ok((stream, a)) => {
                            let v4 = match a {
                                std::net::SocketAddr::V4(v) => Some(v),
                                _ => None,
                            };
                            (stream, v4, local, nonblocking, options)
                        }
                        Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                            return Ok(NetAttempt::WouldBlock);
                        }
                        Err(e) => return Err(Self::errno(&e)),
                    },
                    _ => return Err(22),
                }
            }
        };
        let _ = stream.set_nonblocking(true);
        let local = match stream.local_addr() {
            Ok(std::net::SocketAddr::V4(v)) => (u32::from_le_bytes(v.ip().octets()), v.port()),
            _ => local,
        };
        let new_id = NET_FD_BASE + self.socket_minted;
        self.socket_minted += 1;
        self.sockets.push(NetSocket {
            id: new_id,
            name: String::new(),
            domain: 2,
            ty: 1,
            protocol: 6,
            local,
            guest_bound: true,
            listening: false,
            options,
            closed: false,
            host: Some(HostSock::Tcp(stream)),
            peer,
            pending: None,
            state: SockState::Connected,
            nonblocking,
            aborted: false,
            shutdown_rd: false,
            shutdown_wr: false,
            so_error: 0,
            connect_failed: false,
            connect_rx: None,
            connect_deadline: None,
            rcvtimeo_us: None,
            sndtimeo_us: None,
        });
        let applied = {
            let s = self.socket_mut(new_id).unwrap();
            Self::apply_sockopts(&s.options, s.host.as_ref().unwrap())
        };
        if let Err(e) = applied {
            self.close(new_id);
            return Err(e);
        }
        Ok(NetAttempt::Done((new_id, peer)))
    }

    pub(super) fn accept_real(
        &mut self,
        id: i32,
    ) -> Result<(i32, Option<std::net::SocketAddrV4>), i32> {
        let deadline = Self::wait_deadline(
            self.sockets
                .iter()
                .find(|s| s.id == id && !s.closed)
                .and_then(|s| s.rcvtimeo_us),
        );
        loop {
            match self.accept_once(id)? {
                NetAttempt::Done(done) => return Ok(done),
                NetAttempt::WouldBlock => {
                    if self.socket_nonblocking(id).unwrap_or(false)
                        || std::time::Instant::now() >= deadline
                    {
                        return Err(35);
                    }
                    std::thread::sleep(std::time::Duration::from_millis(1));
                }
            }
        }
    }

    pub(super) fn peer_addr(&mut self, id: i32) -> Option<Option<std::net::SocketAddrV4>> {
        self.poll_connect(id);
        self.sockets
            .iter()
            .find(|s| s.id == id && !s.closed)
            .map(|s| {
                if s.state == SockState::Connected {
                    s.peer
                } else {
                    None
                }
            })
    }

    pub(super) fn shutdown_real(&mut self, id: i32, how: i32) -> Result<(), i32> {
        if !(0..=2).contains(&how) {
            return Err(22);
        }
        self.poll_connect(id);
        let s = self.socket_mut(id).ok_or(9)?;
        if s.aborted {
            return Err(53);
        }
        if s.ty == 1 && s.state != SockState::Connected {
            return Err(57);
        }
        if s.ty == 2 && s.host.is_none() {
            return Err(57);
        }
        if how == 0 || how == 2 {
            s.shutdown_rd = true;
        }
        if how == 1 || how == 2 {
            s.shutdown_wr = true;
        }
        if let Some(HostSock::Tcp(t)) = &s.host {
            let _ = t.shutdown(match how {
                0 => std::net::Shutdown::Read,
                1 => std::net::Shutdown::Write,
                _ => std::net::Shutdown::Both,
            });
        }
        Ok(())
    }

    pub(super) fn abort_real(&mut self, id: i32, flags: i32) -> Result<(), i32> {
        if flags & !0x3 != 0 {
            return Err(22);
        }
        let s = self.socket_mut(id).ok_or(9)?;
        let abort_rd = flags & 0x1 == 0;
        let abort_wr = flags & 0x2 == 0;
        if abort_rd {
            s.shutdown_rd = true;
        }
        if abort_wr {
            s.shutdown_wr = true;
        }
        if abort_rd && abort_wr {
            if let Some(HostSock::Tcp(t)) = &s.host {
                let _ = t.shutdown(std::net::Shutdown::Both);
            }
            s.host = None;
            s.pending = None;
            s.connect_rx = None;
            s.connect_deadline = None;
            s.aborted = true;
            s.listening = false;
            s.state = SockState::Opened;
            s.peer = None;
        } else if let Some(HostSock::Tcp(t)) = &s.host {
            let _ = t.shutdown(if abort_rd {
                std::net::Shutdown::Read
            } else {
                std::net::Shutdown::Write
            });
        }
        s.so_error = 53;
        Ok(())
    }

    pub(super) fn sock_info(&mut self, id: i32) -> Option<SockInfo> {
        self.poll_connect(id);
        let s = self.sockets.iter().find(|s| s.id == id && !s.closed)?;
        Some(Self::sock_info_of(s))
    }

    pub(super) fn sock_infos(&mut self) -> Vec<SockInfo> {
        let ids: Vec<i32> = self
            .sockets
            .iter()
            .filter(|s| !s.closed)
            .map(|s| s.id)
            .collect();
        for id in ids {
            self.poll_connect(id);
        }
        self.sockets
            .iter()
            .filter(|s| !s.closed)
            .map(Self::sock_info_of)
            .collect()
    }

    fn sock_info_of(s: &NetSocket) -> SockInfo {
        let local = Self::host_local(s).map(|(ip, port)| {
            std::net::SocketAddrV4::new(std::net::Ipv4Addr::from(ip.to_le_bytes()), port)
        });
        let state = if s.aborted {
            1
        } else {
            match s.state {
                SockState::Opened => 2,
                SockState::Bound => 2,
                SockState::Listening => 3,
                SockState::Connecting => 4,
                SockState::Connected => 6,
            }
        };
        SockInfo {
            id: s.id,
            name: s.name.clone(),
            ty: s.ty,
            local,
            peer: if s.state == SockState::Connected {
                s.peer
            } else {
                None
            },
            state,
        }
    }

    pub(super) fn set_opt(
        &mut self,
        id: i32,
        level: i32,
        name: i32,
        value: u32,
        extra: u32,
    ) -> Result<(), i32> {
        let Some(s) = self.socket_mut(id) else {
            return Err(9);
        };
        if !Self::local_sockopt(level, name) {
            if Self::host_sockopt(level, name).is_none() {
                return Err(42);
            }
            if let Some(host) = &s.host {
                Self::apply_sockopts(&[(level, name, value, extra)], host)?;
            }
        }
        if level == 0xffff && name == 0x1100 {
            s.nonblocking = value != 0;
        }
        if level == 0xffff && name == 0x1005 {
            s.sndtimeo_us = Some(u64::from(value));
        }
        if level == 0xffff && name == 0x1006 {
            s.rcvtimeo_us = Some(u64::from(value));
        }
        s.options.retain(|&(l, n, _, _)| (l, n) != (level, name));
        s.options.push((level, name, value, extra));
        Ok(())
    }

    pub(super) fn get_opt(&mut self, id: i32, level: i32, name: i32) -> Result<(u32, u32), i32> {
        self.poll_connect(id);
        let s = self
            .sockets
            .iter_mut()
            .find(|s| s.id == id && !s.closed)
            .ok_or(9)?;
        if level == 0xffff && name == 0x1007 {
            let e = s.so_error;
            s.so_error = 0;
            s.connect_failed = false;
            return Ok((e as u32, 0));
        }
        if level == 0xffff && name == 0x1008 {
            return Ok((s.ty as u32, 0));
        }
        if level == 0xffff && name == 0x1100 {
            return Ok((u32::from(s.nonblocking), 0));
        }
        if level == 0xffff && name == 0x1005 {
            return Ok((s.sndtimeo_us.unwrap_or(0) as u32, 0));
        }
        if level == 0xffff && name == 0x1006 {
            return Ok((s.rcvtimeo_us.unwrap_or(0) as u32, 0));
        }
        if Self::host_sockopt(level, name).is_none() {
            return Err(42);
        }
        #[cfg(unix)]
        if let Some(host) = &s.host {
            use std::os::fd::AsRawFd;
            unsafe extern "C" {
                fn getsockopt(fd: i32, level: i32, name: i32, value: *mut u8, len: *mut u32)
                -> i32;
            }
            let fd = match host {
                HostSock::Tcp(t) => t.as_raw_fd(),
                HostSock::Udp(u) => u.as_raw_fd(),
                HostSock::Listener(l) => l.as_raw_fd(),
            };
            let (host_level, host_name) = Self::host_sockopt(level, name).unwrap();
            let mut bytes = [0u8; 8];
            let mut len = Self::sockopt_len(level, name);
            if unsafe { getsockopt(fd, host_level, host_name, bytes.as_mut_ptr(), &mut len) } < 0 {
                return Err(Self::errno(&std::io::Error::last_os_error()));
            }
            return Ok((
                u32::from_ne_bytes(bytes[..4].try_into().unwrap()),
                u32::from_ne_bytes(bytes[4..].try_into().unwrap()),
            ));
        }
        Ok(s.options
            .iter()
            .find(|&&(l, n, _, _)| (l, n) == (level, name))
            .map(|&(_, _, v, extra)| (v, extra))
            .unwrap_or((0, 0)))
    }

    pub(super) fn netstat(&self) -> String {
        use std::fmt::Write;
        let mut s = String::from("netstat:\n");
        for k in self.sockets.iter().filter(|s| !s.closed) {
            let (ip, port) = Self::host_local(k).unwrap_or(k.local);
            let b = ip.to_le_bytes();
            let _ = writeln!(
                s,
                "  fd={} name={:?} domain={} type={} proto={} local={}.{}.{}.{}:{}{}",
                k.id,
                k.name,
                k.domain,
                k.ty,
                k.protocol,
                b[0],
                b[1],
                b[2],
                b[3],
                port,
                if k.listening { " LISTEN" } else { "" }
            );
        }
        s
    }

    /// The `sceNetErrnoLoc` slot already allocated for thread `thid`, if any.
    pub(super) fn errno_slot(&self, thid: i32) -> Option<u32> {
        self.errno
            .iter()
            .find(|&&(t, _)| t == thid)
            .map(|&(_, addr)| addr)
    }

    /// Record the `sceNetErrnoLoc` slot just allocated for thread `thid`.
    pub(super) fn set_errno_slot(&mut self, thid: i32, addr: u32) {
        self.errno.push((thid, addr));
    }

    // --- SceHttp: the offline object graph ---

    pub(super) fn http_create(
        &mut self,
        kind: HttpKind,
        parent: i32,
        label: &str,
        method: i32,
    ) -> i32 {
        let base = match kind {
            HttpKind::Template => HTTP_TEMPLATE_BASE,
            HttpKind::Connection => HTTP_CONNECTION_BASE,
            HttpKind::Request => HTTP_REQUEST_BASE,
        };
        // Count objects of THIS kind, deleted ones included, so an id is never reused
        // within a run: a title that keeps a stale id must see it refused, not find it
        // pointing at somebody else's object.
        let n = self.http_objects.iter().filter(|o| o.kind == kind).count() as i32;
        let id = base + 1 + n;
        self.http_objects.push(HttpObject {
            id,
            kind,
            parent,
            label: label.to_string(),
            method,
            headers: Vec::new(),
            timeouts: [0; 5],
            switches: [false, true, true],
            deleted: false,
        });
        id
    }

    pub(super) fn http_set_switch(&mut self, id: i32, which: HttpSwitch, on: bool) -> bool {
        match self.http_object_mut(id) {
            Some(o) => {
                o.switches[which as usize] = on;
                true
            }
            None => false,
        }
    }

    pub(super) fn http_switch(&self, id: i32, which: HttpSwitch) -> Option<bool> {
        self.http_objects
            .iter()
            .find(|o| o.id == id && !o.deleted)
            .map(|o| o.switches[which as usize])
    }

    pub(super) fn https_set_options(&mut self, flags: u32, on: bool) {
        let (set, clear) = &mut self.https_options;
        if on {
            *set |= flags;
            *clear &= !flags;
        } else {
            *clear |= flags;
            *set &= !flags;
        }
    }

    pub(super) fn https_options(&self) -> (u32, u32) {
        self.https_options
    }

    fn http_object_mut(&mut self, id: i32) -> Option<&mut HttpObject> {
        self.http_objects
            .iter_mut()
            .find(|o| o.id == id && !o.deleted)
    }

    pub(super) fn http_exists(&self, id: i32) -> bool {
        self.http_objects.iter().any(|o| o.id == id && !o.deleted)
    }

    pub(super) fn http_is(&self, id: i32, kind: HttpKind) -> bool {
        self.http_objects
            .iter()
            .any(|o| o.id == id && o.kind == kind && !o.deleted)
    }

    pub(super) fn http_delete(&mut self, id: i32) -> bool {
        let Some(o) = self.http_object_mut(id) else {
            return false;
        };
        o.deleted = true;
        let mut doomed = vec![id];
        while let Some(parent) = doomed.pop() {
            let kids: Vec<i32> = self
                .http_objects
                .iter()
                .filter(|o| o.parent == parent && !o.deleted)
                .map(|o| o.id)
                .collect();
            for k in kids {
                if let Some(o) = self.http_object_mut(k) {
                    o.deleted = true;
                }
                doomed.push(k);
            }
        }
        true
    }

    pub(super) fn http_set_timeout(&mut self, id: i32, which: usize, usec: u32) -> bool {
        match self.http_object_mut(id) {
            Some(o) if which < o.timeouts.len() => {
                o.timeouts[which] = usec;
                true
            }
            _ => false,
        }
    }

    pub(super) fn http_add_header(&mut self, id: i32, name: &str, value: &str) -> bool {
        match self.http_object_mut(id) {
            Some(o) => {
                o.headers.push((name.to_string(), value.to_string()));
                true
            }
            None => false,
        }
    }

    /// Drop every header named `name` (case-insensitive, as HTTP names are) from object `id`;
    /// false when `id` names no live object.
    pub(super) fn http_remove_header(&mut self, id: i32, name: &str) -> bool {
        match self.http_object_mut(id) {
            Some(o) => {
                o.headers.retain(|(n, _)| !n.eq_ignore_ascii_case(name));
                true
            }
            None => false,
        }
    }

    pub(super) fn http_report(&self) -> Vec<String> {
        self.http_objects
            .iter()
            .filter(|o| !o.deleted)
            .map(|o| {
                format!(
                    "{:?} {:#x} parent={:#x} method={} timeouts={:?} headers={} label={:?}",
                    o.kind,
                    o.id,
                    o.parent,
                    o.method,
                    o.timeouts,
                    o.headers.len(),
                    o.label
                )
            })
            .collect()
    }

    // --- resolvers ---

    pub(super) fn resolver_create(&mut self) -> i32 {
        if self.resolvers.len() >= MAX_RESOLVERS {
            return -1;
        }
        let id = NET_RESOLVER_BASE + self.resolver_minted;
        self.resolver_minted += 1;
        self.resolvers.push(Resolver {
            id,
            error: 0,
            rx: None,
            host: None,
            result: None,
            discard: false,
            aborted: false,
            abort_preserved: false,
        });
        id
    }

    pub(super) fn resolver_destroy(&mut self, rid: i32) -> bool {
        self.resolver_reap(rid);
        if self
            .resolvers
            .iter()
            .any(|r| r.id == rid && (r.rx.is_some() || r.result.is_some()))
        {
            return false;
        }
        let before = self.resolvers.len();
        self.resolvers.retain(|r| r.id != rid);
        self.resolvers.len() != before
    }

    pub(super) fn resolver_busy(&mut self, rid: i32) -> bool {
        self.resolver_reap(rid);
        self.resolvers
            .iter()
            .any(|r| r.id == rid && (r.rx.is_some() || r.result.is_some()))
    }

    fn resolver_reap(&mut self, rid: i32) {
        let Some(r) = self.resolvers.iter_mut().find(|r| r.id == rid) else {
            return;
        };
        let arrived = match &r.rx {
            Some(rx) => match rx.try_recv() {
                Ok(result) => Some(result),
                Err(std::sync::mpsc::TryRecvError::Disconnected) => Some(Err(RESOLVER_ENORECORD)),
                Err(std::sync::mpsc::TryRecvError::Empty) => None,
            },
            None => None,
        };
        if let Some(result) = arrived {
            r.rx = None;
            if r.discard {
                r.discard = false;
                r.host = None;
                r.aborted = false;
            } else {
                r.result = Some(result);
            }
        }
    }

    fn resolver_leave(&mut self, rid: i32) {
        self.resolver_reap(rid);
        if let Some(r) = self.resolvers.iter_mut().find(|r| r.id == rid) {
            if r.result.is_some() {
                r.result = None;
                r.host = None;
                r.aborted = false;
            } else if r.rx.is_some() {
                r.discard = true;
            }
        }
    }

    pub(super) fn resolver_set_error(&mut self, rid: i32, code: i32) {
        if let Some(r) = self.resolvers.iter_mut().find(|r| r.id == rid) {
            r.error = code;
        }
    }

    pub(super) fn resolver_error(&self, rid: i32) -> Option<i32> {
        self.resolvers.iter().find(|r| r.id == rid).map(|r| r.error)
    }

    pub(super) fn resolver_abort(&mut self, rid: i32, flags: i32) -> bool {
        if !self.resolvers.iter().any(|r| r.id == rid) {
            return false;
        }
        self.resolver_reap(rid);
        let r = self.resolvers.iter_mut().find(|r| r.id == rid).unwrap();
        if r.rx.is_some() || r.result.is_some() {
            r.aborted = true;
        } else if flags & 0x1 != 0 {
            r.abort_preserved = true;
        }
        true
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn spawn_dns(
        host: String,
    ) -> Result<std::sync::mpsc::Receiver<Result<std::net::Ipv4Addr, i32>>, i32> {
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::Builder::new()
            .spawn(move || {
                use std::net::ToSocketAddrs;
                let found = (host.as_str(), 0u16)
                    .to_socket_addrs()
                    .ok()
                    .and_then(|mut it| {
                        it.find_map(|a| match a {
                            std::net::SocketAddr::V4(v) => Some(*v.ip()),
                            _ => None,
                        })
                    });
                let _ = tx.send(found.ok_or(RESOLVER_ENORECORD));
            })
            .map_err(|_| RESOLVER_ENOSPACE)?;
        Ok(rx)
    }

    #[cfg(target_arch = "wasm32")]
    fn spawn_dns(
        _host: String,
    ) -> Result<std::sync::mpsc::Receiver<Result<std::net::Ipv4Addr, i32>>, i32> {
        Err(RESOLVER_ENODNS)
    }

    pub(super) fn resolver_begin(
        &mut self,
        rid: i32,
        host: &str,
        disable_ip: bool,
    ) -> Result<NetAttempt<std::net::Ipv4Addr>, i32> {
        if !self.resolvers.iter().any(|r| r.id == rid) {
            return Err(0x8041_0109u32 as i32);
        }
        if host.is_empty() || host.len() > 255 {
            self.resolver_set_error(rid, RESOLVER_EFORMAT);
            return Err(RESOLVER_EFORMAT);
        }
        {
            let r = self.resolvers.iter_mut().find(|r| r.id == rid).unwrap();
            if r.abort_preserved {
                r.abort_preserved = false;
                r.error = RESOLVER_EINTERNAL;
                return Err(RESOLVER_EINTERNAL);
            }
        }
        self.resolver_reap(rid);
        let r = self.resolvers.iter_mut().find(|r| r.id == rid).unwrap();
        if r.aborted && r.rx.is_none() && r.result.is_none() {
            r.host = None;
            r.aborted = false;
            r.error = RESOLVER_EINTERNAL;
            return Err(RESOLVER_EINTERNAL);
        }
        if r.rx.is_some() || r.result.is_some() {
            r.error = RESOLVER_EBUSY;
            return Err(RESOLVER_EBUSY);
        }
        if !disable_ip && let Ok(ip) = host.parse::<std::net::Ipv4Addr>() {
            r.error = 0;
            return Ok(NetAttempt::Done(ip));
        }
        match Self::spawn_dns(host.to_string()) {
            Ok(rx) => {
                r.rx = Some(rx);
                r.host = Some(host.to_string());
                r.discard = false;
                r.aborted = false;
            }
            Err(e) => {
                r.error = e;
                return Err(e);
            }
        }
        Ok(NetAttempt::WouldBlock)
    }

    fn resolver_poll(&mut self, rid: i32) -> Result<NetAttempt<std::net::Ipv4Addr>, i32> {
        self.resolver_reap(rid);
        let Some(r) = self.resolvers.iter_mut().find(|r| r.id == rid) else {
            return Err(0x8041_0109u32 as i32);
        };
        if r.aborted {
            if r.rx.is_some() {
                r.discard = true;
            } else {
                r.host = None;
            }
            r.result = None;
            r.aborted = false;
            r.error = RESOLVER_EINTERNAL;
            return Err(RESOLVER_EINTERNAL);
        }
        if let Some(result) = r.result.take() {
            r.host = None;
            return match result {
                Ok(ip) => {
                    r.error = 0;
                    Ok(NetAttempt::Done(ip))
                }
                Err(e) => {
                    r.error = e;
                    Err(e)
                }
            };
        }
        if r.rx.is_some() {
            Ok(NetAttempt::WouldBlock)
        } else {
            Err(RESOLVER_ENORECORD)
        }
    }

    pub(super) fn resolver_resolve(
        &mut self,
        rid: i32,
        host: &str,
        wait: std::time::Duration,
        retry: i32,
        disable_ip: bool,
    ) -> Result<std::net::Ipv4Addr, i32> {
        match self.resolver_begin(rid, host, disable_ip)? {
            NetAttempt::Done(ip) => Ok(ip),
            NetAttempt::WouldBlock => {
                let attempts = u32::try_from(retry).unwrap_or(0).saturating_add(1);
                let total = wait
                    .checked_mul(attempts)
                    .unwrap_or(std::time::Duration::MAX);
                let deadline =
                    std::time::Instant::now() + total.min(std::time::Duration::from_secs(86_400));
                loop {
                    match self.resolver_poll(rid)? {
                        NetAttempt::Done(ip) => return Ok(ip),
                        NetAttempt::WouldBlock => {
                            if std::time::Instant::now() >= deadline {
                                self.resolver_leave(rid);
                                self.resolver_set_error(rid, RESOLVER_ETIMEDOUT);
                                return Err(RESOLVER_ETIMEDOUT);
                            }
                            std::thread::sleep(std::time::Duration::from_millis(1));
                        }
                    }
                }
            }
        }
    }

    // --- epolls ---

    pub(super) fn epoll_create(&mut self) -> i32 {
        if self.epolls.len() >= MAX_EPOLLS {
            return -1;
        }
        let id = NET_EPOLL_BASE + self.epoll_minted;
        self.epoll_minted += 1;
        self.epolls.push((id, Vec::new()));
        id
    }

    pub(super) fn epoll_latch_abort(&mut self, eid: i32) -> bool {
        if !self.epoll_exists(eid) {
            return false;
        }
        if !self.epoll_aborted.contains(&eid) {
            self.epoll_aborted.push(eid);
        }
        true
    }

    pub(super) fn epoll_take_abort(&mut self, eid: i32) -> bool {
        let before = self.epoll_aborted.len();
        self.epoll_aborted.retain(|&e| e != eid);
        self.epoll_aborted.len() != before
    }

    pub(super) fn epoll_exists(&self, eid: i32) -> bool {
        self.epolls.iter().any(|(id, _)| *id == eid)
    }

    /// Forget epoll `eid` and its latched abort. Whether it existed. Its parked waiters are
    /// the caller's to wake - see [`take_epoll_waiters`](Self::take_epoll_waiters).
    pub(super) fn epoll_destroy(&mut self, eid: i32) -> bool {
        let before = self.epolls.len();
        self.epolls.retain(|(id, _)| *id != eid);
        self.epoll_aborted.retain(|&e| e != eid);
        self.epolls.len() != before
    }

    pub(super) fn epoll_control(
        &mut self,
        eid: i32,
        op: i32,
        id: i32,
        mask: u32,
        data: u64,
    ) -> Result<(), i32> {
        if !(1..=3).contains(&op) {
            return Err(22);
        }
        if op != 3 && !self.socket_exists(id) {
            return Err(9);
        }
        let Some((_, set)) = self.epolls.iter_mut().find(|(e, _)| *e == eid) else {
            return Err(9);
        };
        match op {
            1 => {
                if set.iter().any(|(s, _, _, _)| *s == id) {
                    return Err(17);
                }
                if set.len() >= MAX_EPOLL_REGISTRATIONS {
                    return Err(12);
                }
                set.push((id, mask, data, 0));
            }
            2 => match set.iter_mut().find(|(s, _, _, _)| *s == id) {
                Some(slot) => *slot = (id, mask, data, 0),
                None => return Err(2),
            },
            _ => {
                let before = set.len();
                set.retain(|&(s, _, _, _)| s != id);
                if set.len() == before {
                    return Err(2);
                }
            }
        }
        Ok(())
    }

    #[cfg(unix)]
    fn fd_writable(fd: i32) -> bool {
        #[repr(C)]
        struct PollFd {
            fd: i32,
            events: i16,
            revents: i16,
        }
        unsafe extern "C" {
            fn poll(fds: *mut PollFd, nfds: u64, timeout: i32) -> i32;
        }
        let mut pfd = PollFd {
            fd,
            events: 4,
            revents: 0,
        };
        unsafe { poll(&mut pfd, 1, 0) > 0 && pfd.revents & 4 != 0 }
    }

    fn tcp_writable(t: &std::net::TcpStream) -> bool {
        #[cfg(unix)]
        {
            use std::os::fd::AsRawFd;
            Self::fd_writable(t.as_raw_fd())
        }
        #[cfg(not(unix))]
        {
            let _ = t;
            true
        }
    }

    fn udp_writable(u: &std::net::UdpSocket) -> bool {
        #[cfg(unix)]
        {
            use std::os::fd::AsRawFd;
            Self::fd_writable(u.as_raw_fd())
        }
        #[cfg(not(unix))]
        {
            let _ = u;
            true
        }
    }

    pub(super) fn epoll_ready(&mut self, eid: i32, limit: usize) -> Vec<(u32, u64)> {
        let Some((_, set)) = self.epolls.iter().find(|(e, _)| *e == eid).cloned() else {
            return Vec::new();
        };
        let mut out = Vec::new();
        for (id, mask, data, reported) in set {
            if out.len() >= limit {
                break;
            }
            self.poll_connect(id);
            let mut ready = 0u32;
            match self.sockets.iter_mut().find(|s| s.id == id && !s.closed) {
                None => ready |= 0x18,
                Some(s) if s.aborted => ready |= 0x18,
                Some(s) if s.connect_failed => ready |= 0x0a,
                Some(s) if s.state == SockState::Connecting => {}
                Some(s) => match &mut s.host {
                    Some(HostSock::Tcp(t)) => {
                        if s.state == SockState::Connected {
                            let mut b = [0u8; 1];
                            match t.peek(&mut b) {
                                Ok(0) => ready |= 0x11,
                                Ok(_) => ready |= 1,
                                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {}
                                Err(_) => ready |= 0x18,
                            }
                            if ready & 0x18 == 0 && !s.shutdown_wr && Self::tcp_writable(t) {
                                ready |= 2;
                            }
                        }
                    }
                    Some(HostSock::Udp(u)) => {
                        let mut b = [0u8; 1];
                        match u.peek(&mut b) {
                            Ok(_) => ready |= 1,
                            Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {}
                            Err(_) => ready |= 0x18,
                        }
                        if !s.shutdown_wr && Self::udp_writable(u) {
                            ready |= 2;
                        }
                    }
                    Some(HostSock::Listener(l)) => {
                        if s.pending.is_some() {
                            ready |= 1;
                        } else if let Ok((stream, a)) = l.accept() {
                            let v4 = match a {
                                std::net::SocketAddr::V4(v) => Some(v),
                                _ => None,
                            };
                            s.pending = Some((stream, v4));
                            ready |= 1;
                        }
                    }
                    None => {
                        if s.connect_failed {
                            ready |= 0x0a;
                        }
                    }
                },
            }
            let events = ready & (mask | 0x18);
            let deliver = if mask & 0x1_0000 != 0 {
                events & !reported
            } else {
                events
            };
            if let Some((_, set)) = self.epolls.iter_mut().find(|(e, _)| *e == eid)
                && let Some(slot) = set.iter_mut().find(|(s, _, _, _)| *s == id)
            {
                slot.3 = events;
            }
            if deliver != 0 {
                out.push((deliver, data));
            }
        }
        out
    }

    #[cfg(test)]
    pub(super) fn add_epoll_waiter(&mut self, thid: i32, eid: i32) {
        self.epoll_waiters.push(EpollWaiter {
            thid,
            eid,
            events: 0,
            maxevents: 0,
            deadline: None,
            virtual_deadline: None,
        });
    }

    pub(super) fn add_epoll_waiter_at(
        &mut self,
        thid: i32,
        eid: i32,
        events: u32,
        maxevents: i32,
        deadline: Option<std::time::Instant>,
        virtual_deadline: Option<u64>,
    ) {
        self.epoll_waiters.retain(|w| w.thid != thid);
        self.epoll_waiters.push(EpollWaiter {
            thid,
            eid,
            events,
            maxevents,
            deadline,
            virtual_deadline,
        });
    }

    pub(super) fn add_waiter(&mut self, waiter: NetWaiter) {
        self.forget_waiter(waiter.thid);
        self.waiters.push(waiter);
    }

    pub(super) fn has_waiters(&self) -> bool {
        !self.waiters.is_empty() || !self.epoll_waiters.is_empty()
    }

    pub(super) fn waiter_thids(&self) -> Vec<i32> {
        self.waiters
            .iter()
            .map(|w| w.thid)
            .chain(self.epoll_waiters.iter().map(|w| w.thid))
            .collect()
    }

    pub(super) fn forget_waiter(&mut self, thid: i32) {
        let dns: Vec<i32> = self
            .waiters
            .iter()
            .filter(|w| w.thid == thid)
            .filter_map(|w| match w.op {
                NetWaitOp::Dns { rid, .. } => Some(rid),
                _ => None,
            })
            .collect();
        self.waiters.retain(|w| w.thid != thid);
        self.epoll_waiters.retain(|w| w.thid != thid);
        for rid in dns {
            self.resolver_leave(rid);
        }
    }

    pub(super) fn take_epoll_waiters(&mut self, eid: i32) -> Vec<i32> {
        let woken: Vec<i32> = self
            .epoll_waiters
            .iter()
            .filter(|w| w.eid == eid)
            .map(|w| w.thid)
            .collect();
        self.epoll_waiters.retain(|w| w.eid != eid);
        woken
    }

    pub(super) fn pump_waiters(
        &mut self,
        virtual_now: u64,
        wall_mode: bool,
        force: bool,
    ) -> Vec<NetCompletion> {
        let now = std::time::Instant::now();
        if !force
            && self
                .last_pump
                .is_some_and(|last| now.duration_since(last) < std::time::Duration::from_millis(1))
        {
            return Vec::new();
        }
        self.last_pump = Some(now);
        let timed_out = |deadline: Option<std::time::Instant>, virtual_deadline: Option<u64>| {
            deadline.is_some_and(|d| now >= d)
                || (!wall_mode && virtual_deadline.is_some_and(|d| virtual_now >= d))
        };
        let mut out = Vec::new();
        let mut i = 0;
        while i < self.waiters.len() {
            let mut waiter = self.waiters.remove(i);
            let expired = timed_out(waiter.deadline, waiter.virtual_deadline);
            match self.attempt_waiter(&mut waiter, expired) {
                Some(completion) => out.push(completion),
                None => {
                    self.waiters.insert(i, waiter);
                    i += 1;
                }
            }
        }
        let mut i = 0;
        while i < self.epoll_waiters.len() {
            let waiter = self.epoll_waiters.remove(i);
            let ready = if waiter.events != 0 && waiter.maxevents > 0 {
                self.epoll_ready(waiter.eid, waiter.maxevents as usize)
            } else {
                Vec::new()
            };
            if !ready.is_empty() {
                let mut writes = Vec::new();
                for (n, (mask, data)) in ready.iter().enumerate() {
                    let base = waiter.events.wrapping_add((n as u32).wrapping_mul(32));
                    for off in (0..32).step_by(4) {
                        writes.push((base + off, 0));
                    }
                    writes.push((base, *mask));
                    writes.push((base + 24, *data as u32));
                    writes.push((base + 28, (*data >> 32) as u32));
                }
                out.push(NetCompletion {
                    thid: waiter.thid,
                    ret: ready.len() as u32,
                    errno: None,
                    writes,
                });
            } else if timed_out(waiter.deadline, waiter.virtual_deadline) {
                out.push(NetCompletion {
                    thid: waiter.thid,
                    ret: 0,
                    errno: None,
                    writes: Vec::new(),
                });
            } else {
                self.epoll_waiters.insert(i, waiter);
                i += 1;
            }
        }
        out
    }

    fn attempt_waiter(&mut self, waiter: &mut NetWaiter, timed_out: bool) -> Option<NetCompletion> {
        let thid = waiter.thid;
        let done = |ret: u32, errno: Option<i32>, writes: Vec<(u32, u32)>| {
            Some(NetCompletion {
                thid,
                ret,
                errno,
                writes,
            })
        };
        let fail = |errno: i32| done(NET_FAIL as u32, Some(errno), Vec::new());
        match &mut waiter.op {
            NetWaitOp::Connect { sock } => match self.connect_attempt(*sock) {
                Ok(NetAttempt::Done(())) => done(0, None, Vec::new()),
                Ok(NetAttempt::WouldBlock) => {
                    if timed_out {
                        self.abort_connect(*sock, 60);
                        fail(60)
                    } else {
                        None
                    }
                }
                Err(e) => fail(e),
            },
            NetWaitOp::Accept {
                sock,
                addr,
                addrlen,
                cap,
                pad,
            } => match self.accept_once(*sock) {
                Ok(NetAttempt::Done((id, peer))) => {
                    let writes = match peer {
                        Some(peer) => sockaddr_writes(*addr, *addrlen, *cap, *pad, peer),
                        None => Vec::new(),
                    };
                    done(id as u32, None, writes)
                }
                Ok(NetAttempt::WouldBlock) => {
                    if timed_out {
                        fail(35)
                    } else {
                        None
                    }
                }
                Err(e) => fail(e),
            },
            NetWaitOp::Send {
                sock,
                data,
                dest,
                flags,
            } => match self.send_once(*sock, data, *dest, *flags) {
                Ok(NetAttempt::Done(n)) => done(n as u32, None, Vec::new()),
                Ok(NetAttempt::WouldBlock) => {
                    if timed_out {
                        fail(35)
                    } else {
                        None
                    }
                }
                Err(e) => fail(e),
            },
            NetWaitOp::Recv {
                sock,
                buf,
                len,
                flags,
                from,
                fromlen,
                cap,
                pad,
                from_pad,
                filled,
                peer,
            } => {
                let peek = *flags & MSG_PEEK != 0;
                let waitall = *flags & MSG_WAITALL != 0;
                let want = if peek {
                    *len
                } else {
                    len.saturating_sub(filled.len())
                };
                let mut tmp = vec![0u8; want];
                let complete = |filled: &[u8], peer: Option<std::net::SocketAddrV4>| {
                    let mut writes = word_writes(*buf, filled, *pad);
                    if *from != 0
                        && let Some(peer) = peer
                    {
                        writes.extend(sockaddr_writes(*from, *fromlen, *cap, *from_pad, peer));
                    }
                    done(filled.len() as u32, None, writes)
                };
                match self.recv_once(*sock, &mut tmp, *flags) {
                    Ok(NetAttempt::Done((n, got_peer))) => {
                        if got_peer.is_some() {
                            *peer = got_peer;
                        }
                        if peek {
                            *filled = tmp[..n].to_vec();
                            if !waitall || n == 0 || filled.len() >= *len || timed_out {
                                complete(filled, *peer)
                            } else {
                                None
                            }
                        } else {
                            filled.extend_from_slice(&tmp[..n]);
                            if !waitall
                                || n == 0
                                || filled.len() >= *len
                                || self.socket_ty(*sock) == Some(2)
                                || timed_out
                            {
                                complete(filled, *peer)
                            } else {
                                None
                            }
                        }
                    }
                    Ok(NetAttempt::WouldBlock) => {
                        if timed_out {
                            if filled.is_empty() {
                                fail(35)
                            } else {
                                complete(filled, *peer)
                            }
                        } else {
                            None
                        }
                    }
                    Err(e) => {
                        if filled.is_empty() {
                            fail(e)
                        } else {
                            complete(filled, *peer)
                        }
                    }
                }
            }
            NetWaitOp::Dns { rid, addr } => match self.resolver_poll(*rid) {
                Ok(NetAttempt::Done(ip)) => {
                    done(0, None, vec![(*addr, u32::from_le_bytes(ip.octets()))])
                }
                Ok(NetAttempt::WouldBlock) => {
                    if timed_out {
                        self.resolver_leave(*rid);
                        self.resolver_set_error(*rid, RESOLVER_ETIMEDOUT);
                        done(RESOLVER_ETIMEDOUT as u32, None, Vec::new())
                    } else {
                        None
                    }
                }
                Err(e) => done(e as u32, None, Vec::new()),
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn addr(port: u16) -> std::net::SocketAddrV4 {
        std::net::SocketAddrV4::new(std::net::Ipv4Addr::LOCALHOST, port)
    }

    #[test]
    fn loopback_tcp_bind_listen_connect_accept_epoll() {
        let mut n = NetState::default();
        let listener = n.socket("l", 2, 1, 0);
        n.bind_real(listener, addr(0)).unwrap();
        assert_eq!(n.bind_real(listener, addr(0)), Err(22));
        n.listen_real(listener, 4).unwrap();
        let (_, port) = n.local_addr(listener).unwrap();
        assert_ne!(port, 0);
        let client = n.socket("c", 2, 1, 0);
        assert!(n.set_opt(client, 0xffff, 0x1100, 1, 0).is_ok());
        assert_eq!(n.connect_real(client, addr(port)), Err(36));
        let eid = n.epoll_create();
        n.epoll_control(eid, 1, client, 2, 7).unwrap();
        assert_eq!(n.epoll_control(eid, 1, client, 2, 7), Err(17));
        let mut ready = Vec::new();
        for _ in 0..200 {
            ready = n.epoll_ready(eid, usize::MAX);
            if !ready.is_empty() {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        assert_eq!(ready, vec![(2, 7)]);
        assert_eq!(n.get_opt(client, 0xffff, 0x1007), Ok((0, 0)));
        assert_eq!(n.connect_real(client, addr(port)), Err(56));
        let (accepted, peer) = n.accept_real(listener).unwrap();
        assert!(peer.is_some());
        assert_eq!(n.send_real(client, b"hi", None, 0), Ok(2));
        let mut buf = [0u8; 8];
        let mut got = 0;
        for _ in 0..200 {
            match n.recv_real(accepted, &mut buf, 0) {
                Ok((m, _)) => {
                    got = m;
                    break;
                }
                Err(35) => std::thread::sleep(std::time::Duration::from_millis(5)),
                Err(e) => panic!("recv {e}"),
            }
        }
        assert_eq!(&buf[..got], b"hi");
        let info = n.sock_info(client).unwrap();
        assert_eq!(info.state, 6);
        assert!(info.local.is_some() && info.peer.is_some());
        n.abort_real(client, 0).unwrap();
        assert_eq!(n.send_real(client, b"x", None, 0), Err(53));
        assert_eq!(n.epoll_ready(eid, usize::MAX), vec![(0x18, 7)]);
    }

    fn recv_waiter(sock: i32) -> NetWaiter {
        NetWaiter {
            thid: 7,
            op: NetWaitOp::Recv {
                sock,
                buf: 0x1000,
                len: 8,
                flags: 0,
                from: 0,
                fromlen: 0,
                cap: 0,
                pad: [0; 3],
                from_pad: [0; 3],
                filled: Vec::new(),
                peer: None,
            },
            deadline: None,
            virtual_deadline: None,
        }
    }

    fn tcp_pair(n: &mut NetState) -> (i32, i32) {
        let listener = n.socket("l", 2, 1, 0);
        n.bind_real(listener, addr(0)).unwrap();
        n.listen_real(listener, 4).unwrap();
        let (_, port) = n.local_addr(listener).unwrap();
        let client = n.socket("c", 2, 1, 0);
        assert!(n.set_opt(client, 0xffff, 0x1100, 1, 0).is_ok());
        let _ = n.connect_real(client, addr(port));
        let mut accepted = None;
        for _ in 0..200 {
            if let Ok(NetAttempt::Done((id, _))) = n.accept_once(listener) {
                accepted = Some(id);
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        (client, accepted.expect("loopback accept"))
    }

    #[test]
    fn parked_recv_waits_past_the_old_cap_and_completes_on_external_data() {
        let mut n = NetState::default();
        let (client, a) = tcp_pair(&mut n);
        n.add_waiter(recv_waiter(a));
        std::thread::sleep(std::time::Duration::from_millis(150));
        assert!(n.pump_waiters(0, true, true).is_empty(), "infinite wait");
        assert!(n.has_waiters());
        assert_eq!(n.send_real(client, b"hi", None, 0), Ok(2));
        let mut done = Vec::new();
        for _ in 0..200 {
            done = n.pump_waiters(0, true, true);
            if !done.is_empty() {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        assert_eq!(done.len(), 1);
        assert_eq!((done[0].thid, done[0].ret, done[0].errno), (7, 2, None));
        assert_eq!(
            done[0].writes,
            vec![(0x1000, u32::from_le_bytes(*b"hi\0\0"))]
        );
        assert!(!n.has_waiters());
    }

    #[test]
    fn parked_recv_and_accept_time_out_and_accept_completes() {
        let mut n = NetState::default();
        let a = n.socket("a", 2, 2, 0);
        n.bind_real(a, addr(0)).unwrap();
        let mut waiter = recv_waiter(a);
        waiter.deadline = Some(std::time::Instant::now() + std::time::Duration::from_millis(20));
        n.add_waiter(waiter);
        std::thread::sleep(std::time::Duration::from_millis(40));
        let done = n.pump_waiters(0, true, true);
        assert_eq!(done.len(), 1);
        assert_eq!((done[0].ret as i32, done[0].errno), (-1, Some(35)));

        let listener = n.socket("l", 2, 1, 0);
        n.bind_real(listener, addr(0)).unwrap();
        n.listen_real(listener, 4).unwrap();
        let (_, port) = n.local_addr(listener).unwrap();
        n.add_waiter(NetWaiter {
            thid: 8,
            op: NetWaitOp::Accept {
                sock: listener,
                addr: 0,
                addrlen: 0,
                cap: 0,
                pad: [0; 3],
            },
            deadline: None,
            virtual_deadline: None,
        });
        assert!(n.pump_waiters(0, true, true).is_empty());
        let _client = std::net::TcpStream::connect(addr(port)).unwrap();
        let mut done = Vec::new();
        for _ in 0..200 {
            done = n.pump_waiters(0, true, true);
            if !done.is_empty() {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        assert_eq!(done.len(), 1);
        assert_eq!(done[0].thid, 8);
        assert!(done[0].ret > 0 && done[0].errno.is_none());
    }

    #[test]
    fn parked_epoll_wakes_on_external_readiness_and_dns_abort_wakes() {
        let mut n = NetState::default();
        let (client, a) = tcp_pair(&mut n);
        let eid = n.epoll_create();
        n.epoll_control(eid, 1, a, 1, 42).unwrap();
        n.add_epoll_waiter_at(9, eid, 0x2000, 4, None, None);
        assert!(n.pump_waiters(0, true, true).is_empty());
        assert_eq!(n.send_real(client, b"x", None, 0), Ok(1));
        let mut done = Vec::new();
        for _ in 0..200 {
            done = n.pump_waiters(0, true, true);
            if !done.is_empty() {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        assert_eq!(done.len(), 1);
        assert_eq!((done[0].thid, done[0].ret), (9, 1));
        assert!(done[0].writes.contains(&(0x2000, 1)));
        assert!(done[0].writes.contains(&(0x2018, 42)));

        let rid = n.resolver_create();
        let (_tx, rx) = std::sync::mpsc::channel();
        let resolver = n.resolvers.iter_mut().find(|r| r.id == rid).unwrap();
        resolver.host = Some("never.example".to_string());
        resolver.rx = Some(rx);
        n.add_waiter(NetWaiter {
            thid: 10,
            op: NetWaitOp::Dns { rid, addr: 0x3000 },
            deadline: None,
            virtual_deadline: None,
        });
        assert!(n.pump_waiters(0, true, true).is_empty());
        assert!(n.resolver_abort(rid, 0));
        let done = n.pump_waiters(0, true, true);
        assert_eq!(done.len(), 1);
        assert_eq!(done[0].thid, 10);
        assert_eq!(done[0].ret, RESOLVER_EINTERNAL as u32);
        assert!(!n.has_waiters());
    }

    #[test]
    fn udp_bind_and_resolver_literal() {
        let mut n = NetState::default();
        let a = n.socket("a", 2, 2, 0);
        n.bind_real(a, addr(0)).unwrap();
        let (_, pa) = n.local_addr(a).unwrap();
        assert_ne!(pa, 0);
        assert_eq!(n.listen_real(a, 1), Err(45));
        let rid = n.resolver_create();
        assert_eq!(
            n.resolver_resolve(
                rid,
                "127.0.0.1",
                std::time::Duration::from_millis(1),
                0,
                false
            ),
            Ok(std::net::Ipv4Addr::LOCALHOST)
        );
    }
    #[test]
    fn peek_does_not_consume_and_bind_connect_keeps_port() {
        let mut n = NetState::default();
        let listener = n.socket("l", 2, 1, 0);
        n.bind_real(listener, addr(0)).unwrap();
        n.listen_real(listener, 4).unwrap();
        let (_, lport) = n.local_addr(listener).unwrap();
        assert_ne!(lport, 0);
        let client = n.socket("c", 2, 1, 0);
        n.bind_real(client, addr(0)).unwrap();
        let (_, cport) = n.local_addr(client).unwrap();
        assert_ne!(cport, 0);
        n.connect_real(client, addr(lport)).unwrap();
        let (accepted, peer) = n.accept_real(listener).unwrap();
        #[cfg(unix)]
        assert_eq!(peer.map(|p| p.port()), Some(cport));
        #[cfg(not(unix))]
        let _ = peer;
        n.send_real(client, b"hello", None, 0).unwrap();
        let mut buf = [0u8; 8];
        let mut got = 0;
        for _ in 0..200 {
            match n.recv_real(accepted, &mut buf, MSG_PEEK) {
                Ok((m, _)) => {
                    got = m;
                    break;
                }
                Err(35) => std::thread::sleep(std::time::Duration::from_millis(5)),
                Err(e) => panic!("peek {e}"),
            }
        }
        assert_eq!(&buf[..got], b"hello");
        let (m, _) = n.recv_real(accepted, &mut buf, 0).unwrap();
        assert_eq!(&buf[..m], b"hello");
    }

    #[test]
    fn blocking_recv_and_accept_are_bounded_by_guest_timeout() {
        let mut n = NetState::default();
        let listener = n.socket("l", 2, 1, 0);
        n.bind_real(listener, addr(0)).unwrap();
        n.listen_real(listener, 4).unwrap();
        assert!(n.set_opt(listener, 0xffff, 0x1006, 20_000, 0).is_ok());
        let start = std::time::Instant::now();
        assert_eq!(n.accept_real(listener), Err(35));
        assert!(start.elapsed() >= std::time::Duration::from_millis(15));
        assert!(start.elapsed() < std::time::Duration::from_secs(2));
        let udp = n.socket("u", 2, 2, 0);
        n.bind_real(udp, addr(0)).unwrap();
        assert!(n.set_opt(udp, 0xffff, 0x1006, 20_000, 0).is_ok());
        let mut buf = [0u8; 4];
        assert_eq!(n.recv_real(udp, &mut buf, 0), Err(35));
        assert_eq!(n.recv_real(udp, &mut buf, MSG_DONTWAIT), Err(35));
        assert_eq!(n.recv_real(udp, &mut buf, 0x400), Err(45));
    }

    #[test]
    fn resolver_timeout_keeps_one_inflight_lookup() {
        let mut n = NetState::default();
        let rid = n.resolver_create();
        let (tx, rx) = std::sync::mpsc::channel();
        {
            let r = n.resolvers.iter_mut().find(|r| r.id == rid).unwrap();
            r.rx = Some(rx);
            r.host = Some("example.invalid".to_string());
        }
        assert_eq!(
            n.resolver_resolve(
                rid,
                "other.invalid",
                std::time::Duration::from_millis(1),
                0,
                false
            ),
            Err(RESOLVER_EBUSY)
        );
        assert_eq!(
            n.resolver_resolve(
                rid,
                "example.invalid",
                std::time::Duration::from_millis(10),
                0,
                false
            ),
            Err(RESOLVER_EBUSY)
        );
        assert!(n.resolver_busy(rid));
        assert!(!n.resolver_destroy(rid));
        tx.send(Ok(std::net::Ipv4Addr::LOCALHOST)).unwrap();
        assert!(n.resolver_busy(rid));
        assert!(matches!(
            n.resolver_poll(rid),
            Ok(NetAttempt::Done(std::net::Ipv4Addr::LOCALHOST))
        ));
        assert!(!n.resolver_busy(rid));
        assert!(n.resolver_destroy(rid));
    }

    #[test]
    fn epoll_edge_triggered_reports_each_edge_once() {
        let mut n = NetState::default();
        let (client, accepted) = tcp_pair(&mut n);
        let eid = n.epoll_create();
        n.epoll_control(eid, 1, accepted, 1 | 0x1_0000, 9).unwrap();
        assert!(n.epoll_ready(eid, usize::MAX).is_empty());
        assert_eq!(n.send_real(client, b"x", None, 0), Ok(1));
        let mut ready = Vec::new();
        for _ in 0..200 {
            ready = n.epoll_ready(eid, usize::MAX);
            if !ready.is_empty() {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        assert_eq!(ready, vec![(1, 9)]);
        assert!(n.epoll_ready(eid, usize::MAX).is_empty());
    }

    #[test]
    fn sockopts_apply_to_host_and_refuse_unmapped() {
        let mut n = NetState::default();
        let udp = n.socket("u", 2, 2, 0);
        assert_eq!(n.set_opt(udp, 0xffff, 0x1000, 1, 0), Err(42));
        assert!(n.set_opt(udp, 0xffff, 0x1001, 8192, 0).is_ok());
        n.bind_real(udp, addr(0)).unwrap();
        #[cfg(unix)]
        assert!(n.get_opt(udp, 0xffff, 0x1001).unwrap().0 >= 8192);
        assert!(n.set_opt(udp, 0xffff, 0x8, 1, 0).is_ok());
        #[cfg(unix)]
        assert_eq!(n.get_opt(udp, 0xffff, 0x8).unwrap().0, 1);
    }

    #[test]
    fn connect_waiter_timeout_aborts_the_attempt() {
        let mut n = NetState::default();
        let client = n.socket("c", 2, 1, 0);
        let (_tx, rx) = std::sync::mpsc::channel();
        {
            let s = n.socket_mut(client).unwrap();
            s.state = SockState::Connecting;
            s.peer = Some(addr(9));
            s.connect_rx = Some(rx);
        }
        n.add_waiter(NetWaiter {
            thid: 11,
            op: NetWaitOp::Connect { sock: client },
            deadline: Some(std::time::Instant::now()),
            virtual_deadline: None,
        });
        let done = n.pump_waiters(0, true, true);
        assert_eq!(done.len(), 1);
        assert_eq!(done[0].errno, Some(60));
        assert_eq!(n.get_opt(client, 0xffff, 0x1007), Ok((60, 0)));
    }

    #[test]
    fn resolver_busy_and_abort_cover_literals_and_pending_results() {
        let mut n = NetState::default();
        let rid = n.resolver_create();
        let (tx, rx) = std::sync::mpsc::channel();
        {
            let r = n.resolvers.iter_mut().find(|r| r.id == rid).unwrap();
            r.rx = Some(rx);
            r.host = Some("example.invalid".to_string());
        }
        assert!(matches!(
            n.resolver_begin(rid, "127.0.0.1", false),
            Err(RESOLVER_EBUSY)
        ));
        assert!(n.resolver_abort(rid, 0));
        assert!(matches!(n.resolver_poll(rid), Err(RESOLVER_EINTERNAL)));
        assert!(n.resolver_busy(rid));
        tx.send(Ok(std::net::Ipv4Addr::LOCALHOST)).unwrap();
        assert!(!n.resolver_busy(rid));
        assert!(matches!(
            n.resolver_begin(rid, "127.0.0.1", false),
            Ok(NetAttempt::Done(std::net::Ipv4Addr::LOCALHOST))
        ));

        let (tx, rx) = std::sync::mpsc::channel();
        {
            let r = n.resolvers.iter_mut().find(|r| r.id == rid).unwrap();
            r.rx = Some(rx);
            r.host = Some("example.invalid".to_string());
        }
        tx.send(Ok(std::net::Ipv4Addr::LOCALHOST)).unwrap();
        assert!(n.resolver_busy(rid));
        assert!(n.resolver_abort(rid, 1));
        assert!(matches!(n.resolver_poll(rid), Err(RESOLVER_EINTERNAL)));
        assert!(matches!(
            n.resolver_begin(rid, "127.0.0.1", false),
            Ok(NetAttempt::Done(std::net::Ipv4Addr::LOCALHOST))
        ));

        let udp = n.socket("u", 2, 2, 0);
        assert_eq!(n.set_opt(udp, 0, 23, 1, 0), Err(42));
        assert_eq!(n.set_opt(udp, 0, 24, 1, 0), Err(42));

        let client = n.socket("c", 2, 1, 0);
        {
            let s = n.socket_mut(client).unwrap();
            s.state = SockState::Connecting;
            s.local = (0x0100_007f, 49152);
            s.peer = Some(addr(9));
        }
        n.abort_connect(client, 60);
        assert!(n.bind(client, 0, 0));

        for guest_bound in [false, true] {
            let client = n.socket("c", 2, 1, 0);
            let (_tx, rx) = std::sync::mpsc::channel();
            {
                let s = n.socket_mut(client).unwrap();
                s.state = SockState::Connecting;
                s.local = (0x0100_007f, 49152);
                s.guest_bound = guest_bound;
                s.peer = Some(addr(9));
                s.connect_rx = Some(rx);
                s.connect_deadline = Some(std::time::Instant::now());
            }
            n.poll_connect(client);
            let s = n.socket_mut(client).unwrap();
            assert_eq!(s.so_error, 60);
            if guest_bound {
                assert!(s.state == SockState::Bound);
                assert_eq!(s.local, (0x0100_007f, 49152));
            } else {
                assert!(s.state == SockState::Opened);
                assert_eq!(s.local, (0, 0));
            }
        }
    }
}
