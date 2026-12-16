/// SceCtrl function NIDs.
pub const PEEK_BUFFER_POSITIVE: u32 = 0xA9C3_CED6;
/// `sceCtrlPeekBufferPositive2`: the same call in the API that also reports the extra
/// buttons of an external (PS TV) controller - the built-in pad has none of them.
pub const PEEK_BUFFER_POSITIVE2: u32 = 0x15F8_1E8C;
pub const READ_BUFFER_POSITIVE: u32 = 0x67E7_AB83;
pub const PEEK_BUFFER_NEGATIVE: u32 = 0x104E_D1A7;
pub const READ_BUFFER_NEGATIVE: u32 = 0x15F9_6FB0;
pub const SET_SAMPLING_MODE: u32 = 0xA497_B150;
pub const SET_SAMPLING_MODE_EXT: u32 = 0xB1DC_4378;
pub const GET_SAMPLING_MODE: u32 = 0xEC75_2AAF;
pub const GET_SAMPLING_MODE_EXT: u32 = 0xBD27_F830;
/// The rest of the sample calls: `Ext` (presses a dialog intercepted - none here) and the
/// `2` spellings (shoulders as L1/R1). See `vita::ctrl::shoulders_as_l1_r1`.
pub const PEEK_BUFFER_POSITIVE_EXT: u32 = 0xA594_54D3;
pub const PEEK_BUFFER_POSITIVE_EXT2: u32 = 0x860B_F292;
pub const PEEK_BUFFER_NEGATIVE2: u32 = 0x81A8_9660;
pub const READ_BUFFER_POSITIVE2: u32 = 0xC422_6A3E;
pub const READ_BUFFER_POSITIVE_EXT: u32 = 0xE2D9_9296;
pub const READ_BUFFER_POSITIVE_EXT2: u32 = 0xA717_8860;
pub const READ_BUFFER_NEGATIVE2: u32 = 0x27A0_C5FB;
/// `sceCtrlIsMultiControllerSupported`: whether external controllers
/// beyond the built-in pad are supported; see `vita::ctrl`.
pub const IS_MULTI_CONTROLLER_SUPPORTED: u32 = 0x1FFF_D965;
pub const GET_CONTROLLER_PORT_INFO: u32 = 0x324F_1B66;
