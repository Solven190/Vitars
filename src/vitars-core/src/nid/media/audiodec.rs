/// SceAudiodec (library `0x2AA62046`): the guest's own audio decoder. A movie's sound
/// track goes through this. NIDs from `db/360/SceAvcodecUser.yml`.
pub const INIT_LIBRARY: u32 = 0x445C_2CEF;
pub const TERM_LIBRARY: u32 = 0x4571_9B9D;
pub const CREATE_DECODER: u32 = 0x4DFD_3AAA;
pub const DELETE_DECODER: u32 = 0xE7A2_4E16;
pub const CLEAR_CONTEXT: u32 = 0xF72F_9B64;
pub const GET_INTERNAL_ERROR: u32 = 0x883B_0CF5;
pub const GET_CONTEXT_SIZE: u32 = 0xDB71_2ABC;
pub const CREATE_DECODER_EXTERNAL: u32 = 0x5608_5DFB;
pub const DELETE_DECODER_EXTERNAL: u32 = 0xE4EA_05BB;
pub const DECODE: u32 = 0xCCDA_BA04;
/// `sceAudiodecDecodeNFrames`: several frames in one call, which is how a movie's
/// audio track is fed. The same decoder, run once per frame - see `vita::audiodec`.
pub const DECODE_N_FRAMES: u32 = 0x8018_AA9B;
