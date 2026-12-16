/// SceAudioIn: the microphone, modelled as MUTED (see [`crate::vita::audioin`]).
/// From `vita-headers/db/360/SceAudioin.yml`, library `SceAudioIn` (`0xF8DC_61A3`).
pub const OPEN_PORT: u32 = 0x39B5_0DC1;
pub const OPEN_PORT_FOR_DIAG: u32 = 0xC696_2E84;
pub const RELEASE_PORT: u32 = 0x3A61_B8C4;
pub const INPUT: u32 = 0x638A_DD2D;
/// Capture with input-device-state reporting (`psp2/audioin.h`).
pub const INPUT_WITH_INPUT_DEVICE_STATE: u32 = 0x343E_8251;
pub const GET_ADOPT: u32 = 0x566A_C433;
pub const GET_STATUS: u32 = 0x2F94_0377;
pub const GET_MIC_GAIN: u32 = 0x8611_8097;
pub const SET_MIC_GAIN: u32 = 0x0F34_DD73;
pub const GET_INPUT: u32 = 0x0810_5392;
pub const SELECT_INPUT: u32 = 0xA0EB_852F;
