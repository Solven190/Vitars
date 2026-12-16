/// Lightweight synchronization (SceLibKernel LwMutex/LwCond): mutexes and condition
/// variables whose state lives in a caller-provided work area rather than a kernel
/// object. Bring-up model matches the heavyweight primitives - uncontended success
/// in the single-thread-of-control mode (see [`crate::vita::sync`]).
pub const CREATE_LW_MUTEX: u32 = 0xDA6E_C8EF;
/// Underscore spellings, same signatures as the sce forms.
pub const CREATE_LW_MUTEX_UNDERSCORE: u32 = 0xB84E_F718;
/// Double-underscore spelling: `(work, name, attr, opt)`, the opt block
/// carrying the initial count the sce form takes as a plain argument.
pub const CREATE_LW_MUTEX_DOUBLE_UNDERSCORE: u32 = 0x4BB3_154A;
pub const DELETE_LW_MUTEX: u32 = 0x244E_76D2;
pub const DELETE_LW_MUTEX_UNDERSCORE: u32 = 0x9126_2C5F;
pub const LOCK_LW_MUTEX: u32 = 0x46E7_BE7B;
pub const LOCK_LW_MUTEX_UNDERSCORE: u32 = 0x9C57_2180;
pub const LOCK_LW_MUTEX_CB: u32 = 0x3148_C6B6;
/// SceLibKernel's second export of the same call (Vita3K `sceKernelLockLwMutex_0`, which
/// forwards to the one implementation). Imported by a 2011 fighting title at its first call.
pub const LOCK_LW_MUTEX_0: u32 = 0xA781_9967;
pub const TRY_LOCK_LW_MUTEX: u32 = 0xA6A2_C915;
/// The old-SDK ("_16XX") import NID of the same call.
pub const TRY_LOCK_LW_MUTEX_16XX: u32 = 0x9EF7_98C1;
pub const UNLOCK_LW_MUTEX: u32 = 0x91FA_6614;
pub const UNLOCK_LW_MUTEX2: u32 = 0x120A_FC8C;
/// The unlock twin of [`LOCK_LW_MUTEX_0`] (Vita3K `sceKernelUnlockLwMutex_0`).
pub const UNLOCK_LW_MUTEX_0: u32 = 0x499E_A781;
pub const CREATE_LW_COND: u32 = 0x48C7_EAE6;
pub const DELETE_LW_COND: u32 = 0x721F_6CB3;
pub const WAIT_LW_COND: u32 = 0xE187_8282;
pub const WAIT_LW_COND_CB: u32 = 0x8FA5_4B07;
pub const SIGNAL_LW_COND: u32 = 0x3AC6_3B9A;
pub const SIGNAL_LW_COND_ALL: u32 = 0xE524_1A0C;
/// Underscore spellings, same signatures as the sce forms.
pub const DELETE_LW_COND_UNDERSCORE: u32 = 0x75FC_F058;
pub const WAIT_LW_COND_UNDERSCORE: u32 = 0x18C6_5756;
pub const WAIT_LW_COND_CB_UNDERSCORE: u32 = 0x72DB_B96B;
pub const SIGNAL_LW_COND_UNDERSCORE: u32 = 0xC37F_6983;
pub const SIGNAL_LW_COND_ALL_UNDERSCORE: u32 = 0x07D2_584A;
pub const SIGNAL_LW_COND_TO: u32 = 0xFC1A_48EB;
pub const GET_LW_MUTEX_INFO: u32 = 0xF7D8_F1FC;
pub const GET_LW_COND_INFO: u32 = 0xE4DF_36A0;
pub const GET_LW_MUTEX_INFO_BY_ID: u32 = 0x4846_613D;
pub const GET_LW_COND_INFO_BY_ID: u32 = 0x971F_1DE8;
