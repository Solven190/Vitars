/// SceAudio: low-level PCM audio-output ports.
pub const OUT_OPEN_PORT: u32 = 0x5BC3_41E4;
pub const OUT_OUTPUT: u32 = 0x02DB_3F5F;
pub const OUT_SET_VOLUME: u32 = 0x6416_7F11;
pub const OUT_RELEASE_PORT: u32 = 0x69E2_E6B5;
pub const OUT_GET_ADOPT: u32 = 0x12FB_1767;
/// `sceAudioOutGetRestSample`: how much of what a port was handed is still to play.
pub const OUT_GET_REST_SAMPLE: u32 = 0x9A53_70C4;
/// `sceAudioOutGetConfig`: one property of an open port's format.
pub const OUT_GET_CONFIG: u32 = 0x9C8E_DAEA;
/// `sceAudioOutSetAdoptMode`: new-port adoption behaviour.
pub const OUT_SET_ADOPT_MODE: u32 = 0xDCC9_0EDB;
/// `sceAudioOutSetEffectType`: BGM equalizer preset selection.
pub const OUT_SET_EFFECT_TYPE: u32 = 0xB41F_ACCE;
/// `sceAudioOutSetPortVolume_forUser`: private per-profile gain.
pub const OUT_SET_PORT_VOLUME_FOR_USER: u32 = 0x6584_0F3D;
