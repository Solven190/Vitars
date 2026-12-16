/// ScePvf: the Vita font library. A title creates a lib, configures em/resolution/
/// skew, and opens fonts. Handles are opaque; the surface is satisfied without a
/// glyph rasterizer (text is drawn through the captured GXM stream).
pub const NEW_LIB: u32 = 0x72E5_8672;
pub const DONE_LIB: u32 = 0xE177_17EC;
pub const SET_EM: u32 = 0xDFB6_77C5;
pub const OPEN: u32 = 0xE354_34BB;
pub const OPEN_USER_FILE: u32 = 0xD535_520F;
/// `scePvfOpenUserMemory`: the same open from bytes the title already holds, which a
/// path-based open cannot reach (a font unpacked from the title's own archive).
pub const OPEN_USER_MEMORY: u32 = 0x9E65_E4ED;
/// `scePvfClose`: drop a font handle and its cached glyphs.
pub const CLOSE: u32 = 0xD282_C23C;
pub const SET_RESOLUTION: u32 = 0xC444_4FB3;
pub const SET_CHAR_SIZE: u32 = 0xF17A_DE4D;
pub const SET_SKEW_VALUE: u32 = 0x3DD0_9BC9;
pub const GET_FONT_INFO: u32 = 0xAB0C_7CF2;
pub const GET_CHAR_INFO: u32 = 0xA88E_EDB0;
pub const GET_CHAR_IMAGE_RECT: u32 = 0x6C1B_9CAF;
pub const IS_ELEMENT: u32 = 0x9F01_8F25;
pub const GET_CHAR_GLYPH_IMAGE: u32 = 0x37DA_496A;
pub const PIXEL_TO_POINT_H: u32 = 0xF56B_5B9B;
pub const PIXEL_TO_POINT_V: u32 = 0xCDA2_82D2;
pub const POINT_TO_PIXEL_H: u32 = 0x91F0_2F9A;
pub const POINT_TO_PIXEL_V: u32 = 0x3546_5BD7;
pub const SET_ALT_CHARACTER_CODE: u32 = 0x8306_25C2;
