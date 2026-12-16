/// SceFios2Kernel: the kernel-side path OVERLAY layer beneath FIOS2. Titles ship
/// FIOS2's user half in their own package, so these are the floor that shipped
/// library stands on. See `vita::fios2`.
pub const OVERLAY_ADD: u32 = 0x6DBC_F0B2;
pub const OVERLAY_ADD_FOR_PROCESS: u32 = 0x2A38_1357;
pub const OVERLAY_MODIFY: u32 = 0x6D6C_DE05;
pub const OVERLAY_MODIFY_FOR_PROCESS: u32 = 0x6DF2_FC05;
pub const OVERLAY_REMOVE: u32 = 0xB492_7173;
pub const OVERLAY_REMOVE_FOR_PROCESS: u32 = 0xF827_7E07;
pub const OVERLAY_GET_INFO: u32 = 0xF44F_3505;
pub const OVERLAY_GET_INFO_FOR_PROCESS: u32 = 0xBC6B_3CC5;
pub const OVERLAY_GET_LIST: u32 = 0x9379_E2D5;
pub const OVERLAY_RESOLVE_SYNC: u32 = 0xE9AE_60FB;
pub const OVERLAY_RESOLVE_WITH_RANGE_SYNC: u32 = 0x8CCA_471A;
pub const OVERLAY_GET_RECOMMENDED_SCHEDULER: u32 = 0xB02E_0B26;
pub const OVERLAY_THREAD_IS_DISABLED: u32 = 0x629F_4FE4;
pub const OVERLAY_THREAD_SET_DISABLED: u32 = 0x3E91_72EA;
pub const DH_OPEN_SYNC: u32 = 0x5D6A_1CCE;
pub const DH_READ_SYNC: u32 = 0x2F06_ADC6;
pub const DH_STAT_SYNC: u32 = 0x759E_BEE6;
pub const DH_CHSTAT_SYNC: u32 = 0xF6A3_E335;
pub const DH_SYNC_SYNC: u32 = 0x2A97_24C9;
pub const DH_CLOSE_SYNC: u32 = 0x021B_4AF7;
/// The SceFios2Kernel `...02` spellings whose marshalling is identical to
/// the underscore forms above (same arguments, same `SceFiosOverlay`).
pub const OVERLAY_ADD_FOR_PROCESS_02: u32 = 0xB77C_366D;
pub const OVERLAY_GET_INFO_FOR_PROCESS_02: u32 = 0x111D_CCFA;
pub const OVERLAY_MODIFY_FOR_PROCESS_02: u32 = 0x6A97_6528;
pub const OVERLAY_REMOVE_FOR_PROCESS_02: u32 = 0x50A7_167C;
pub const OVERLAY_GET_RECOMMENDED_SCHEDULER_02: u32 = 0x26B9_D08A;
/// `sceFiosKernelOverlayGetList02`: the opt-block enumeration form.
pub const OVERLAY_GET_LIST_02: u32 = 0xD90F_C293;
/// The kernel resolve `...02` pair: opt-block forms whose copy
/// bound is independent of `max_path`.
pub const OVERLAY_RESOLVE_SYNC_02: u32 = 0xD76F_046A;
pub const OVERLAY_RESOLVE_WITH_RANGE_SYNC_02: u32 = 0x8DAD_1FED;
/// The thread-disable `...02` pair: same per-thread flag as the
/// underscore forms, but the setter answers 0, not the previous setting.
pub const OVERLAY_THREAD_IS_DISABLED_02: u32 = 0xD6A4_FDD6;
pub const OVERLAY_THREAD_SET_DISABLED_02: u32 = 0x7F26_D4DD;
