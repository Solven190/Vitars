/// SceFiber: cooperative user-level threads on guest-supplied stacks. See
/// [`crate::vita::fiber`] for the model and for the two calls whose prototypes are
/// unpublished.
pub const OPT_PARAM_INITIALIZE: u32 = 0x801A_B334;
pub const INITIALIZE_IMPL: u32 = 0xF24A_298C;
pub const INITIALIZE_WITH_INTERNAL_OPTION_IMPL: u32 = 0xC6A3_F9BB;
pub const ATTACH_CONTEXT_AND_SWITCH: u32 = 0xE00B_9AFE;
pub const FINALIZE: u32 = 0xE160_F844;
pub const GET_INFO: u32 = 0x1895_99B4;
pub const GET_SELF: u32 = 0x414D_8CA5;
pub const RETURN_TO_THREAD: u32 = 0x3B42_921F;
pub const RUN: u32 = 0x7DF2_3243;
pub const SWITCH: u32 = 0xE428_3144;
