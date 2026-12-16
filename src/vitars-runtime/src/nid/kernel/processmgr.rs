/// SceProcessmgr function NIDs: process parameters and the standard IO handles the
/// libc crt fetches during startup.
pub const GET_PROCESS_PARAM: u32 = 0x2BE3_E066;
pub const GET_STDIN: u32 = 0xC172_7F59;
pub const GET_STDOUT: u32 = 0xE5AA_625C;
pub const GET_STDERR: u32 = 0xFA5E_3ADA;
pub const LIBC_TIME: u32 = 0x0039_BE45;
pub const LIBC_CLOCK: u32 = 0x9E45_DA09;
/// sceKernelPowerTick: reset the idle/power-save countdown. No power management
/// off-console, so it is an accepted no-op.
pub const POWER_TICK: u32 = 0x2252_890C;
/// sceKernelPowerLock / Unlock: hold off (and release) the idle power-down - which, like
/// the tick, has nothing to act on off-console.
pub const POWER_LOCK: u32 = 0x7AA7_3378;
pub const POWER_UNLOCK: u32 = 0x466C_0CBD;
pub const GET_CURRENT_PROCESS: u32 = 0xCD24_8267;
pub const GET_REMOTE_PROCESS_TIME: u32 = 0xE6E9_FCA3;
// The Core spellings of the process-time family: same elapsed-microseconds
// clock as the plain forms, in pointer / wide / low shapes.
pub const GET_PROCESS_TIME_CORE: u32 = 0xD37A_8437;
pub const GET_PROCESS_TIME_LOW_CORE: u32 = 0xF5D0_D4C6;
pub const GET_PROCESS_TIME_WIDE_CORE: u32 = 0x89DA_0967;
/// sceKernelIsGameBudget: whether the calling process uses the
/// built-in full-game budget descriptor.
pub const IS_GAME_BUDGET: u32 = 0xCE0F_02F0;
pub const IS_CDIALOG_AVAILABLE: u32 = 0x143B_C4D6;
pub const LIBC_GETTIMEOFDAY: u32 = 0x4B87_9059;
pub const CALL_ABORT_HANDLER: u32 = 0xEB6E_50BB;
pub const LIBC_GMTIME_R: u32 = 0xBCA4_37CD;
pub const LIBC_LOCALTIME_R: u32 = 0x94F0_41ED;
pub const LIBC_MKTIME: u32 = 0x890B_DC39;
/// _sceKernelExitProcessForUser: raw user export that
/// terminates the calling process and does not return.
pub const EXIT_PROCESS_FOR_USER: u32 = 0xC053_DC6B;
