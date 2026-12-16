/// SceLibKernel function NIDs: the user-facing clib (string/memory/print) and the
/// process/thread wrappers. NIDs are facts from the MIT vita-headers database.
/// SceCoredump: the crash-handler registration a title makes at boot (see
/// [`crate::vita::services`] for the handlers). From `vita-headers/db/360/SceCoredump.yml`,
/// library `SceCoredump` (`0xA143_A77F`); the user-data append lives in
/// `SceCoredumpNounlink` (`0x2646_E9D8`).
pub const REGISTER_COREDUMP_HANDLER: u32 = 0x031D_C61E;
pub const UNREGISTER_COREDUMP_HANDLER: u32 = 0x6037_A2C3;
pub const WRITE_USER_DATA: u32 = 0xDF33_5DCF;
