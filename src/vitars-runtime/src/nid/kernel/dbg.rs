/// SceLibDbg: the title's own assertion and logging handlers, and the
/// setters that configure them. These five are the library's whole surface.
pub const ASSERTION_HANDLER: u32 = 0x1AF3_678B;
pub const LOGGING_HANDLER: u32 = 0x6605_AB19;
pub const SET_BREAK_ON_ERROR_STATE: u32 = 0xED4A_00BA;
pub const SET_BREAK_ON_WARNING_STATE: u32 = 0x3DEA_ECD3;
pub const SET_MINIMUM_LOG_LEVEL: u32 = 0x9416_22FA;
