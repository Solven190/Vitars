/// SceVoice: voice chat. NIDs from `db/360/SceVoice.yml`; there is no published header
/// or wiki prototype for the library, so the shapes are read from the callsite - see
/// `vita::voice`, which models a console with no microphone and no session.
pub const INIT: u32 = 0x805C_C20F;
pub const END: u32 = 0xAC98_853E;
pub const START: u32 = 0xB2ED_725B;
pub const STOP: u32 = 0xC386_8DF6;
pub const CREATE_PORT: u32 = 0xFA4E_57B1;
pub const DELETE_PORT: u32 = 0xAE46_564D;
pub const CONNECT_IPORT_TO_OPORT: u32 = 0x698B_DAAE;
pub const DISCONNECT_IPORT_FROM_OPORT: u32 = 0x5F02_60F4;
pub const WRITE_TO_IPORT: u32 = 0x0A22_EC0E;
pub const READ_FROM_OPORT: u32 = 0x09E4_D18C;
pub const GET_PORT_INFO: u32 = 0x5933_CCFB;
pub const SET_MUTE_FLAG: u32 = 0x0B9E_4AE2;
pub const SET_VOLUME: u32 = 0xD937_69E6;
pub const GET_VOLUME: u32 = 0x875C_C80D;
pub const GET_MUTE_FLAG: u32 = 0xC913_F7E9;
pub const SET_MUTE_FLAG_ALL: u32 = 0xDB90_EAC4;
pub const GET_RESOURCE_INFO: u32 = 0x6E46_950E;
pub const SET_PORT_ATTR: u32 = 0x9B0D_3490;
pub const RESET_PORT: u32 = 0x5E1C_E910;
pub const PAUSE_PORT: u32 = 0x23C6_B16B;
