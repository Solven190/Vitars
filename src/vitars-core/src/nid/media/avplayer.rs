/// SceAvPlayer (library `0xFA10CE65`): the system movie player - see `vita::avplayer`. NIDs from
/// `db/360/SceAvPlayer.yml`.
pub const INIT: u32 = 0x4C84_7ADF;
/// `sceAvPlayerPostInit`: apply the advanced parameters to a player created by
/// `INIT`. The parameter block's layout is unpublished for this library, so the
/// handler validates the handle and applies nothing.
pub const POST_INIT: u32 = 0x3F51_D38A;
pub const ADD_SOURCE: u32 = 0xBC83_C8FD;
pub const START: u32 = 0x2ACB_4217;
pub const STOP: u32 = 0xBD35_E360;
pub const PAUSE: u32 = 0x34FD_744B;
pub const RESUME: u32 = 0x11FF_162D;
pub const CLOSE: u32 = 0x7AA2_9B2D;
pub const IS_ACTIVE: u32 = 0x2E4F_F35F;
pub const CURRENT_TIME: u32 = 0x804D_CECD;
pub const JUMP_TO_TIME: u32 = 0x5B7D_B4BC;
pub const SET_LOOPING: u32 = 0xEC10_3ADF;
pub const STREAM_COUNT: u32 = 0x2CD8_6FD6;
pub const GET_STREAM_INFO: u32 = 0x34E2_D370;
pub const ENABLE_STREAM: u32 = 0x7012_7AB8;
pub const DISABLE_STREAM: u32 = 0x1536_5ECE;
pub const GET_VIDEO_DATA: u32 = 0x8BC3_221B;
pub const GET_AUDIO_DATA: u32 = 0xA10F_C252;
