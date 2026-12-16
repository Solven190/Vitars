/// File IO (SceIoFilemgr). Function NIDs span SceIofilemgr (read/write/close/
/// lseek32) and SceLibKernel (open/lseek/getstat/mkdir/remove); grouped by concept
/// here since dispatch is by func NID.
pub const IO_OPEN: u32 = 0x6C60_AC61;
pub const IO_CLOSE: u32 = 0xC70B_8886;
pub const IO_READ: u32 = 0xFDB3_2293;
pub const IO_WRITE: u32 = 0x34EF_D876;
pub const IO_LSEEK: u32 = 0x99BA_173E;
pub const IO_LSEEK32: u32 = 0x4925_2B9B;
pub const IO_PREAD: u32 = 0x5231_5AD7;
pub const IO_PWRITE: u32 = 0x8FFF_F5A8;
pub const IO_GETSTAT: u32 = 0xBCA5_B623;
pub const IO_GETSTAT_BY_FD: u32 = 0x57F8_CD25;
pub const IO_CHSTAT_BY_FD: u32 = 0x6E90_3AB2;
pub const IO_MKDIR: u32 = 0x9670_D39F;
pub const IO_REMOVE: u32 = 0xE20E_D0F3;
pub const IO_DOPEN: u32 = 0xA928_3DD0;
pub const IO_DREAD: u32 = 0x9C8B_6624;
pub const IO_DCLOSE: u32 = 0x422A_221A;
pub const IO_SYNC_BY_FD: u32 = 0x1651_2F59;
// SceIofilemgr's own `_sceIo*` spellings of the calls above, with the
// same signatures; a title linking that library directly imports these.
pub const IO_OPEN_UNDERSCORE: u32 = 0xCC67_B6FD;
pub const IO_PREAD_UNDERSCORE: u32 = 0x539F_D5C4;
pub const IO_PWRITE_UNDERSCORE: u32 = 0x9654_094B;
pub const IO_GETSTAT_UNDERSCORE: u32 = 0x8E7E_11F2;
pub const IO_GETSTAT_BY_FD_UNDERSCORE: u32 = 0xE6C5_3567;
pub const IO_MKDIR_UNDERSCORE: u32 = 0x8F1A_CC32;
pub const IO_DOPEN_UNDERSCORE: u32 = 0xE6E6_14B5;
pub const IO_DREAD_UNDERSCORE: u32 = 0x8713_D662;
// The rest of SceIofilemgr's `_sceIo*` spellings: leading arguments
// identical to the sce forms, trailing option block reserved/ignored.
pub const IO_CHSTAT_UNDERSCORE: u32 = 0xD2EE_455F;
pub const IO_CHSTAT_BY_FD_UNDERSCORE: u32 = 0xE0BE_2A30;
pub const IO_REMOVE_UNDERSCORE: u32 = 0x7895_5C65;
pub const IO_RENAME_UNDERSCORE: u32 = 0x4912_F748;
pub const IO_RMDIR_UNDERSCORE: u32 = 0xFFFB_4D76;
pub const IO_SYNC_UNDERSCORE: u32 = 0x5DD8_67F7;
/// Underscore spelling: `(devname, cmd, arg, opt)`, the opt block
/// carrying the arglen, bufp and buflen the sce form takes plainly.
pub const IO_DEVCTL_UNDERSCORE: u32 = 0x515A_C017;
