/// SceLiveAreaUtil: the title's own LiveArea gate (see [`crate::vita::livearea`]).
/// From `vita-headers/db/360/SceLiveAreaUtil.yml`, library `SceLiveAreaUtil`
/// (`0x5303_CB07`) - the db has the NIDs even though nothing published has the
/// interface.
pub const GET_FRAME_REVISION: u32 = 0xD6EE_2214;
pub const GET_FRAME_USER_DATA: u32 = 0xD6FD_367F;
/// `sceLiveAreaGetRevision`: the overall content revision of the title's gate.
pub const GET_REVISION: u32 = 0x833F_5D0A;
/// `sceLiveAreaReplaceAllSync`: replace the whole gate from a source directory.
pub const REPLACE_ALL_SYNC: u32 = 0x29C6_5C0B;
/// `sceLiveAreaEnableBgAppMode`: foreground-title selection for a
/// background companion application.
pub const ENABLE_BG_APP_MODE: u32 = 0x381D_11E6;
/// `sceLiveAreaReplaceAllForTitleSync`: replace a title's whole gate
/// from a source directory, bypassing the implicit-title allowlist.
pub const REPLACE_ALL_FOR_TITLE_SYNC: u32 = 0xB057_1F88;
