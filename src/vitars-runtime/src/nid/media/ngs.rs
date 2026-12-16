/// SceNgsUser: the NGS software synthesizer. A title creates a system, then racks
/// of voices, plays AT9/PCM sources through them, and pumps the mix each frame.
pub const SYSTEM_GET_REQUIRED_MEMORY_SIZE: u32 = 0x6CE8_B36F;
pub const SYSTEM_INIT: u32 = 0xED14_CF4A;
pub const SYSTEM_UPDATE: u32 = 0x684F_080C;
pub const SYSTEM_RELEASE: u32 = 0x4A25_BEBC;
pub const SYSTEM_SET_FLAGS: u32 = 0x64D8_0013;
pub const RACK_GET_REQUIRED_MEMORY_SIZE: u32 = 0x4773_18C0;
pub const RACK_INIT: u32 = 0x0A92_E4EC;
pub const RACK_GET_VOICE_HANDLE: u32 = 0xFE1A_98E9;
pub const VOICE_GET_STATE_DATA: u32 = 0xC9B8_C0B4;
pub const VOICE_LOCK_PARAMS: u32 = 0xAB6B_EF8F;
pub const VOICE_UNLOCK_PARAMS: u32 = 0x3D46_D8A7;
pub const VOICE_PLAY: u32 = 0xFA0A_0F34;
pub const VOICE_KEY_OFF: u32 = 0xBB13_373D;
pub const VOICE_KILL: u32 = 0x0E29_1AAD;
pub const VOICE_INIT: u32 = 0x1DDB_EBEB;
pub const VOICE_GET_INFO: u32 = 0x5551_410D;
pub const VOICE_GET_OUTPUT_PATCH: u32 = 0x01A5_2E3A;
pub const RACK_RELEASE: u32 = 0xDD5C_A10B;
pub const VOICE_DEF_GET_COMPRESSOR_BUSS: u32 = 0x0E0A_CB68;
pub const VOICE_DEF_GET_DELAY_BUSS: u32 = 0x4D70_5E3E;
pub const VOICE_DEF_GET_DISTORTION_BUSS: u32 = 0xAAD9_0DEB;
pub const VOICE_PAUSE: u32 = 0xD778_6E99;
pub const VOICE_RESUME: u32 = 0x54CF_B981;
pub const VOICE_SET_FINISHED_CALLBACK: u32 = 0x17A6_F564;
pub const VOICE_SET_MODULE_CALLBACK: u32 = 0x24E9_09A8;
pub const VOICE_BYPASS_MODULE: u32 = 0x9AB8_7E71;
pub const VOICE_GET_PARAMS_OUT_OF_RANGE: u32 = 0x4CBE_08F3;
pub const VOICE_PATCH_SET_VOLUMES_MATRIX: u32 = 0xA0F5_402D;
pub const VOICE_DEF_GET_SIMPLE_ATRAC9: u32 = 0x45CF_2A73;
pub const VOICE_DEF_GET_MASTER_BUSS: u32 = 0x79A1_21D1;
pub const VOICE_DEF_GET_REVERB_BUSS: u32 = 0x9DCF_50F5;
pub const VOICE_DEF_GET_EQ_BUSS: u32 = 0xF964_120E;
pub const PATCH_CREATE_ROUTING: u32 = 0xD668_B49C;
pub const PATCH_GET_INFO: u32 = 0x9870_3DBC;
pub const AT9_GET_SECTION_DETAILS: u32 = 0x2A9F_A501;
// Additional voice-definition getters (return an opaque definition pointer), a
// patch volume/routing edit, and the system lock/unlock (no-contention here).
pub const VOICE_DEF_GET_SIMPLE_VOICE: u32 = 0x0D53_99CF;
pub const VOICE_DEF_GET_MIXER_BUSS: u32 = 0xE0AC_8776;
pub const VOICE_DEF_GET_COMPRESSOR_SIDE_CHAIN_BUSS: u32 = 0x1AF8_3512;
pub const VOICE_DEF_GET_SCREAM_ATRAC9_VOICE: u32 = 0xCD63_A2BF;
pub const VOICE_DEF_GET_SCREAM_VOICE: u32 = 0xCE53_BC33;
/// The "template 1" voice - the stock player template - and the plain ATRAC9 voice.
/// Both are definition getters like the ones above: the pointer is opaque and only
/// its identity matters.
pub const VOICE_DEF_GET_TEMPLATE1: u32 = 0xE9B5_72B7;
pub const VOICE_DEF_GET_ATRAC9_VOICE: u32 = 0x14EF_65A0;
/// The PSP SAS-emulation voice (vita-headers SceNgsUser 3.60). First imported by a 2011
/// fighting title's audio thread at boot.
pub const VOICE_DEF_GET_SAS_EMU_VOICE: u32 = 0x1F51_C2BA;
/// The envelope buss (vita-headers SceNgsUser 3.60). First imported by a 2012 open-world
/// title.
pub const VOICE_DEF_GET_ENVELOPE_BUSS: u32 = 0xF6B6_8C31;
/// The pauser and pitch-shift busses (vita-headers SceNgsUser 3.60):
/// definition getters like the ones above, and the last two published.
pub const VOICE_DEF_GET_PAUSER_BUSS: u32 = 0x2144_85D6;
pub const VOICE_DEF_GET_PITCH_SHIFT_BUSS: u32 = 0xFBE5_15D4;
/// The SceNgsInternal twins of the voice-definition getters above
/// (`psp2/ngs_internal.h`): identical declarations, the same definitions.
pub const VOICE_DEF_GET_ATRAC9_VOICE_INTERNAL: u32 = 0xA907_D598;
pub const VOICE_DEF_GET_COMPRESSOR_BUSS_INTERNAL: u32 = 0x61DD_58F9;
pub const VOICE_DEF_GET_COMPRESSOR_SIDE_CHAIN_BUSS_INTERNAL: u32 = 0xE962_F447;
pub const VOICE_DEF_GET_DELAY_BUSS_INTERNAL: u32 = 0xAF82_77C3;
pub const VOICE_DEF_GET_DISTORTION_BUSS_INTERNAL: u32 = 0x8D01_4678;
pub const VOICE_DEF_GET_ENVELOPE_BUSS_INTERNAL: u32 = 0xE063_536C;
pub const VOICE_DEF_GET_EQ_BUSS_INTERNAL: u32 = 0x251F_58F5;
pub const VOICE_DEF_GET_MASTER_BUSS_INTERNAL: u32 = 0xE204_946B;
pub const VOICE_DEF_GET_MIXER_BUSS_INTERNAL: u32 = 0xB863_6646;
pub const VOICE_DEF_GET_PAUSER_BUSS_INTERNAL: u32 = 0x96FE_3B3C;
pub const VOICE_DEF_GET_PITCH_SHIFT_BUSS_INTERNAL: u32 = 0x1876_116F;
pub const VOICE_DEF_GET_REVERB_BUSS_INTERNAL: u32 = 0x6A63_7E1C;
pub const VOICE_DEF_GET_SAS_EMU_VOICE_INTERNAL: u32 = 0x3051_D319;
pub const VOICE_DEF_GET_SCREAM_ATRAC9_VOICE_INTERNAL: u32 = 0x1045_7017;
pub const VOICE_DEF_GET_SCREAM_VOICE_INTERNAL: u32 = 0x5E4A_DC7F;
pub const VOICE_DEF_GET_SIMPLE_ATRAC9_INTERNAL: u32 = 0x6A76_8149;
pub const VOICE_DEF_GET_SIMPLE_VOICE_INTERNAL: u32 = 0x41C1_D637;
pub const VOICE_DEF_GET_TEMPLATE1_INTERNAL: u32 = 0x1224_105B;
/// The SceNgsInternal twins of the size and voice-handle getters
/// (`psp2/ngs_internal.h`): identical declarations, the same answers.
pub const SYSTEM_GET_REQUIRED_MEMORY_SIZE_INTERNAL: u32 = 0x19FF_8A35;
pub const RACK_GET_REQUIRED_MEMORY_SIZE_INTERNAL: u32 = 0x47F1_3846;
pub const RACK_GET_VOICE_HANDLE_INTERNAL: u32 = 0x8DA7_8916;
/// `SceInt32 sceNgsSystemSetParamErrorCallback(SceNgsHSynSystem, SceNgsParamsErrorCallbackFunc)`
/// (vita-headers `ngs_internal.h`, SceNgsUser 3.60): the callback a parameter block that
/// fails validation is reported to.
pub const SYSTEM_SET_PARAM_ERROR_CALLBACK: u32 = 0x5ADD_22DC;
pub const VOICE_SET_PARAMS_BLOCK: u32 = 0xFB81_74B1;
pub const VOICE_PATCH_SET_VOLUME: u32 = 0xA3C8_07BC;
pub const VOICE_PATCH_SET_VOLUMES: u32 = 0xBD6F_57F0;
pub const PATCH_REMOVE_ROUTING: u32 = 0xD0C9_AE5A;
pub const SYSTEM_LOCK: u32 = 0xB9D9_71F2;
pub const SYSTEM_UNLOCK: u32 = 0x0A93_EA96;
