/// SceLibRudp (`0x3291_0D11`): reliable UDP over SceNet, modelled OFFLINE beside it (see
/// `vita::net`). Every value is from `vita-headers/db/360/SceLibRudp.yml`.
pub const INIT: u32 = 0x22C9_AA29;
pub const END: u32 = 0x3EA0_961E;
pub const ENABLE_INTERNAL_IO_THREAD: u32 = 0x3A49_5E69;
pub const SET_EVENT_HANDLER: u32 = 0x396A_24D6;
pub const SET_OPTION: u32 = 0xBD87_A5CA;
pub const GET_OPTION: u32 = 0xE680_05E3;
pub const CREATE_CONTEXT: u32 = 0x772C_07E8;
pub const BIND: u32 = 0x8B76_6108;
pub const INITIATE: u32 = 0x46B6_35BD;
pub const ACTIVATE: u32 = 0xF115_1D91;
pub const TERMINATE: u32 = 0x552B_2D3E;
pub const GET_CONTEXT_STATUS: u32 = 0xD620_B557;
pub const GET_STATUS: u32 = 0xD779_28C5;
pub const GET_SIZE_READABLE: u32 = 0x6B74_CA22;
pub const GET_SIZE_WRITABLE: u32 = 0xADE1_96DC;
pub const READ: u32 = 0x30A9_438E;
pub const WRITE: u32 = 0x69C9_DE15;
pub const FLUSH: u32 = 0x8D45_BA52;
pub const PROCESS_EVENTS: u32 = 0x24E3_6E39;
pub const NET_RECEIVED: u32 = 0x2C1E_736E;
pub const POLL_CREATE: u32 = 0x943D_96EC;
pub const POLL_DESTROY: u32 = 0xC9AC_BDF0;
pub const POLL_CONTROL: u32 = 0x1866_8BD8;
pub const POLL_WAIT: u32 = 0x5591_8C7C;
