/// SceNet: the BSD-sockets surface, modelled OFFLINE (see [`crate::vita::net`]).
pub const SOCKET: u32 = 0xF084_FCE3;
pub const SOCKET_CLOSE: u32 = 0x2982_2B4D;
pub const BIND: u32 = 0x1296_A94B;
pub const LISTEN: u32 = 0x7A8D_A094;
pub const ACCEPT: u32 = 0x1ADF_9BB1;
pub const CONNECT: u32 = 0x11E5_B6F6;
pub const SEND: u32 = 0xE3DD_8CD9;
pub const SENDTO: u32 = 0x52DB_31D5;
pub const SENDMSG: u32 = 0x99C5_79AE;
pub const RECV: u32 = 0x0236_43B7;
pub const RECVFROM: u32 = 0xB226_138B;
pub const SHUTDOWN: u32 = 0x69E5_0BB5;
pub const GETSOCKNAME: u32 = 0x1C66_A6DB;
pub const GETPEERNAME: u32 = 0x2348_D353;
pub const SETSOCKOPT: u32 = 0x0655_05CA;
pub const GETSOCKOPT: u32 = 0xBA65_2062;
pub const GET_SOCK_INFO: u32 = 0xB1AF_6840;
pub const SHOW_NETSTAT: u32 = 0x338E_DC2E;
pub const HTONL: u32 = 0x4C30_B03C;
pub const NTOHL: u32 = 0xD2EA_A645;
pub const HTONLL: u32 = 0x12C1_9209;
pub const NTOHLL: u32 = 0xFB33_36A6;
pub const HTONS: u32 = 0x9FA3_207B;
pub const NTOHS: u32 = 0x0784_5128;
pub const INET_PTON: u32 = 0xD5EE_B048;
pub const INET_NTOP: u32 = 0x9883_9B74;
pub const ERRNO_LOC: u32 = 0xE37F_34AA;
pub const RESOLVER_CREATE: u32 = 0x6DA2_9319;
pub const RESOLVER_DESTROY: u32 = 0x3559_F098;
pub const RESOLVER_START_NTOA: u32 = 0x1EB1_1857;
pub const RESOLVER_START_ATON: u32 = 0x0424_AE26;
pub const RESOLVER_GET_ERROR: u32 = 0x874E_F500;
pub const RESOLVER_ABORT: u32 = 0x38EB_BD57;
pub const EPOLL_CREATE: u32 = 0xF9D1_02AE;
pub const EPOLL_DESTROY: u32 = 0x7915_CAF3;
pub const EPOLL_CONTROL: u32 = 0x4C87_64AC;
pub const EPOLL_WAIT: u32 = 0x45CE_337D;
pub const EPOLL_ABORT: u32 = 0x93FC_C4E8;
/// `sceNetEpollWaitCB`: the same wait, at which the kernel also delivers the calling
/// thread's pending callbacks. A separate NID, so a title linking only this one must
/// not hard-fail; it shares [`EPOLL_WAIT`]'s handler (see `vita::net`).
pub const EPOLL_WAIT_CB: u32 = 0x92D3_E767;
/// `sceNetSocketAbort`: unblock whatever is waiting on a socket, so a worker parked
/// in a receive can be torn down.
pub const SOCKET_ABORT: u32 = 0x891C_1B9B;
/// `sceNetGetStatisticsInfo`: the stack's memory and packet counters.
pub const GET_STATISTICS_INFO: u32 = 0xA86F_8FE5;
/// `sceNetShowIfconfig` / `sceNetShowRoute`: print the interface and route tables to the
/// debug console, as [`SHOW_NETSTAT`] prints the socket table.
pub const SHOW_IFCONFIG: u32 = 0x658B_903B;
pub const SHOW_ROUTE: u32 = 0x6AB3_B74B;
