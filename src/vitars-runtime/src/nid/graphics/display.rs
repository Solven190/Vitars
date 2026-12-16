/// SceDisplayUser / SceDisplay function NIDs. `SET_FRAME_BUF` is SceDisplayUser
/// (lib 0x4FAACD11); `WAIT_VBLANK_START_MULTI` is SceDisplay (lib 0x5ED8F994).
/// Dispatch is by func NID, so the two libraries are grouped by concept here.
pub const SET_FRAME_BUF: u32 = 0x7A41_0B64;
pub const WAIT_VBLANK_START_MULTI: u32 = 0xDD0A_13B8;
pub const WAIT_VBLANK_START: u32 = 0x5795_E898;
/// `sceDisplayWaitSetFrameBuf` (SceDisplay, lib 0x5ED8F994): block until the
/// frame buffer queued by `sceDisplaySetFrameBuf` has been latched at vblank.
pub const WAIT_SET_FRAME_BUF: u32 = 0x9423_560C;
pub const REGISTER_VBLANK_START_CALLBACK: u32 = 0x6BDF_4C4D;
pub const UNREGISTER_VBLANK_START_CALLBACK: u32 = 0x9843_6A80;
/// The `...Multi` and `...CB` spellings of the two waits above. `Multi` takes a vblank
/// COUNT; `CB` additionally runs the calling thread's pending callbacks while it waits.
/// Separate NIDs, so a title that links only one of them must not hard-fail on it.
pub const WAIT_SET_FRAME_BUF_MULTI: u32 = 0x7D98_64A8;
pub const WAIT_SET_FRAME_BUF_CB: u32 = 0x814C_90AF;
pub const WAIT_SET_FRAME_BUF_MULTI_CB: u32 = 0x3E79_6EF5;
pub const WAIT_VBLANK_START_CB: u32 = 0x78B4_1B92;
pub const WAIT_VBLANK_START_MULTI_CB: u32 = 0x05F2_7764;
pub const GET_VCOUNT: u32 = 0xB6FD_E0BA;
pub const GET_REFRESH_RATE: u32 = 0xA08C_A60D;
pub const GET_PRIMARY_HEAD: u32 = 0x7178_FADA;
/// `sceDisplayGetFrameBuf`: read back the framebuffer parameters the last
/// [`SET_FRAME_BUF`] declared (SceDisplayUser, lib 0x4FAACD11).
pub const GET_FRAME_BUF: u32 = 0x42AE_6BBC;
// Underscore spelling, with a required opt block carrying the size.
pub const GET_FRAME_BUF_UNDERSCORE: u32 = 0xA753_B0CA;
// Underscore spelling, with a required opt block carrying the size.
pub const SET_FRAME_BUF_UNDERSCORE: u32 = 0xF515_23CB;
