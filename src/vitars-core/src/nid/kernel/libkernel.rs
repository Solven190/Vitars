// clib print family.
pub const CLIB_ABORT: u32 = 0x2F2C_6046;
pub const CLIB_LOOK_CTYPE_TABLE: u32 = 0xD8EB_BB7E;
/// Plain `look_ctype_table` as exported by SceSysmem.
pub const LOOK_CTYPE_TABLE_SYSMEM: u32 = 0xCDF7_F155;
pub const CLIB_PRINTF: u32 = 0xFA26_BC62;
pub const CLIB_VPRINTF: u32 = 0x5EA3_B6CE;
pub const CLIB_DPRINTF: u32 = 0x4340_EF77;
pub const CLIB_VDPRINTF: u32 = 0xABC6_893C;
pub const CLIB_SNPRINTF: u32 = 0x8CBA_03D5;
/// `sceClibSnprintfChk`: snprintf with the destination size checked.
pub const CLIB_SNPRINTF_CHK: u32 = 0xC2E1_A945;
/// Plain `snprintf` as exported by SceSysmem.
pub const SNPRINTF_SYSMEM: u32 = 0xAE7A_8981;
pub const CLIB_VSNPRINTF: u32 = 0xFA6B_E467;
/// `sceClibVsnprintfChk`: vsnprintf with the destination size checked.
pub const CLIB_VSNPRINTF_CHK: u32 = 0xB628_786B;
/// Plain `vsnprintf` as exported by SceSysmem.
pub const VSNPRINTF_SYSMEM: u32 = 0x3DDB_E2E1;
// clib memory/string family (pure, everything uses them).
pub const CLIB_MEMCPY: u32 = 0x14E9_DBD7;
/// `sceClibMemcpyChk`: memcpy with the destination size checked.
pub const CLIB_MEMCPY_CHK: u32 = 0x1F94_EF45;
/// Plain `memcpy` as exported by SceSysmem.
pub const MEMCPY_SYSMEM: u32 = 0x40C8_8316;
/// `sceClibMemcpy_safe`: memcpy that tolerates overlapping ranges.
pub const CLIB_MEMCPY_SAFE: u32 = 0x2E3B_02A1;
/// `__stack_chk_fail`: a stack-protector canary check failed - the guest smashed a frame.
pub const STACK_CHK_FAIL: u32 = 0x3769_1BF8;
/// `sceLibSspStackChkFail`: the SceLibSsp alias of `__stack_chk_fail`, same entry point.
pub const LIBSSP_STACK_CHK_FAIL: u32 = 0x39AD_080B;
pub const CLIB_MEMMOVE: u32 = 0x7367_53C8;
/// `sceClibMemmoveChk`: memmove with the destination size checked.
pub const CLIB_MEMMOVE_CHK: u32 = 0xA180_68FC;
/// Plain `memmove` as exported by SceSysmem.
pub const MEMMOVE_SYSMEM: u32 = 0x6CC9_C1A1;
pub const CLIB_MEMSET: u32 = 0x6329_80D7;
/// `sceClibMemsetChk`: memset with the destination size checked.
pub const CLIB_MEMSET_CHK: u32 = 0xD19B_6DC5;
/// Plain `memset` as exported by SceSysmem.
pub const MEMSET_SYSMEM: u32 = 0x0AB9_BF5C;
pub const CLIB_MEMCMP: u32 = 0x9CC2_BFDF;
/// Plain `memcmp` as exported by SceSysmem.
pub const MEMCMP_SYSMEM: u32 = 0xF939_E83D;
pub const CLIB_STRNLEN: u32 = 0xAC59_5E68;
/// Plain `strlen` as exported by SceSysmem.
pub const STRLEN_SYSMEM: u32 = 0xCFC6_A9AC;
/// Plain `strnlen` as exported by SceSysmem.
pub const STRNLEN_SYSMEM: u32 = 0xCD4B_D884;
pub const CLIB_STRNCPY: u32 = 0xC458_D60A;
/// `sceClibStrcpyChk`: strcpy bounded by the destination size.
pub const CLIB_STRCPY_CHK: u32 = 0xB9B6_B05A;
/// `sceClibStrncpyChk`: strncpy with the destination size checked.
pub const CLIB_STRNCPY_CHK: u32 = 0x9CBE_1475;
/// Plain `strncpy` as exported by SceSysmem.
pub const STRNCPY_SYSMEM: u32 = 0x6D28_6146;
pub const CLIB_STRNCMP: u32 = 0x660D_1F6D;
pub const CLIB_STRCMP: u32 = 0xA2FB_4D9D;
/// Plain `strcmp` as exported by SceSysmem.
pub const STRCMP_SYSMEM: u32 = 0x0B33_BC43;
/// Plain `strncmp` as exported by SceSysmem.
pub const STRNCMP_SYSMEM: u32 = 0x12CE_E649;
pub const CLIB_STRRCHR: u32 = 0x6E72_8AAE;
pub const CLIB_STRNCASECMP: u32 = 0xB54C_0BE4;
pub const CLIB_STRNCAT: u32 = 0xA37E_6383;
/// `sceClibStrcatChk`: strcat with the destination size checked.
pub const CLIB_STRCAT_CHK: u32 = 0x0F28_A495;
/// `sceClibStrncatChk`: strncat with the destination size checked.
pub const CLIB_STRNCAT_CHK: u32 = 0x489E_BEDF;
/// Plain `strncat` as exported by SceLibc.
pub const STRNCAT_LIBC: u32 = 0xFBA6_9BC2;
/// Plain `strncat` as exported by SceSysmem.
pub const STRNCAT_SYSMEM: u32 = 0xA1D1_C32C;
pub const CLIB_STRLCPY: u32 = 0x2CDF_CD1C;
/// `sceClibStrlcpyChk`: strlcpy with the destination size checked.
pub const CLIB_STRLCPY_CHK: u32 = 0xAC6C_F5DB;
pub const CLIB_STRLCAT: u32 = 0x70CB_C2D5;
/// `sceClibStrlcatChk`: strlcat with the destination size checked.
pub const CLIB_STRLCAT_CHK: u32 = 0x4CCB_60A9;
pub const CLIB_STRTOLL: u32 = 0x2E58_1B88;
/// Plain `strtol` as exported by SceSysmem.
pub const STRTOL_SYSMEM: u32 = 0xAB77_C5AA;
/// Plain `strtoll` as exported by SceSysmem.
pub const STRTOLL_SYSMEM: u32 = 0x87AA_AFA2;
/// Plain `strtoul` as exported by SceSysmem.
pub const STRTOUL_SYSMEM: u32 = 0x4E50_42DA;
pub const CLIB_STRCHR: u32 = 0x6140_76B7;
/// Plain `strchr` as exported by SceSysmem.
pub const STRCHR_SYSMEM: u32 = 0x3846_3759;
/// Plain `memchr` as exported by SceSysmem.
pub const MEMCHR_SYSMEM: u32 = 0x60DA_EA30;
pub const CLIB_STRSTR: u32 = 0xE265_498B;
/// Plain `strstr` as exported by SceSysmem.
pub const STRSTR_SYSMEM: u32 = 0x1304_A69D;
pub const CLIB_MEMCHR: u32 = 0x407D_6153;
pub const CLIB_TOLOWER: u32 = 0x4C54_71BC;
/// Plain `tolower` as exported by SceSysmem.
pub const TOLOWER_SYSMEM: u32 = 0x0021_DAF9;
pub const CLIB_TOUPPER: u32 = 0xB033_5388;
/// Plain `toupper` as exported by SceSysmem.
pub const TOUPPER_SYSMEM: u32 = 0xA685_DCB1;
// clib memory spaces: a general allocator over a block of the title's own memory.
pub const CLIB_MSPACE_CREATE: u32 = 0x3B9E_301A;
pub const CLIB_MSPACE_DESTROY: u32 = 0xAE1A_21EC;
pub const CLIB_MSPACE_MALLOC: u32 = 0x86EF_7680;
pub const CLIB_MSPACE_FREE: u32 = 0x9C56_B4D1;
pub const CLIB_MSPACE_MEMALIGN: u32 = 0x3C84_7D57;
pub const CLIB_MSPACE_CALLOC: u32 = 0x6783_74AD;
pub const CLIB_MSPACE_REALLOC: u32 = 0x7748_91D6;
pub const CLIB_MSPACE_REALLOCALIGN: u32 = 0x586A_C68D;
pub const CLIB_MSPACE_MALLOC_USABLE_SIZE: u32 = 0x46A0_2279;
pub const CLIB_MSPACE_IS_HEAP_EMPTY: u32 = 0xD1D5_9701;
pub const CLIB_MSPACE_MALLOC_STATS: u32 = 0x8CC1_D38E;
pub const CLIB_MSPACE_MALLOC_STATS_FAST: u32 = 0x738E_0322;
// Thread-local storage: a per-thread pointer slot indexed by key.
pub const GET_TLS_ADDR: u32 = 0xB295_EB61;
/// `sceKernelGetEventFlagInfo`: an event flag's attributes and current pattern.
pub const GET_EVENT_FLAG_INFO: u32 = 0x8BA4_C0C1;
// Message pipes: a byte FIFO between threads.
pub const CREATE_MSG_PIPE: u32 = 0x0A10_C1C8;
pub const SEND_MSG_PIPE: u32 = 0x0CA7_1EA2;
pub const SEND_MSG_PIPE_CB: u32 = 0xA5CA_74AC;
pub const RECEIVE_MSG_PIPE: u32 = 0x4E81_DD5C;
pub const RECEIVE_MSG_PIPE_CB: u32 = 0x33AF_829B;
pub const TRY_SEND_MSG_PIPE: u32 = 0xDFC6_70E0;
pub const TRY_RECEIVE_MSG_PIPE: u32 = 0x5615_B006;
pub const SEND_MSG_PIPE_VECTOR: u32 = 0x94D5_06F7;
pub const SEND_MSG_PIPE_VECTOR_CB: u32 = 0x9C6F_7F79;
pub const RECEIVE_MSG_PIPE_VECTOR: u32 = 0x9F89_9087;
pub const RECEIVE_MSG_PIPE_VECTOR_CB: u32 = 0xBE5B_3E27;
pub const TRY_SEND_MSG_PIPE_VECTOR: u32 = 0x60DB_346F;
pub const TRY_RECEIVE_MSG_PIPE_VECTOR: u32 = 0x86EC_C0FF;
/// `sceKernelGetMsgPipeInfo`: a message pipe's creation and live state.
pub const GET_MSG_PIPE_INFO: u32 = 0x4046_D16B;
pub const GET_THREAD_TLS_ADDR: u32 = 0xBACA_6891;
pub const GET_RANDOM_NUMBER: u32 = 0xB270_0165;
/// `_sceKernelGetRandomNumber`, with a trailing parameter block.
pub const GET_RANDOM_NUMBER_UNDERSCORE: u32 = 0xC37E_818C;
// Process/thread timing and status.
pub const GET_PROCESS_TIME: u32 = 0x4C46_72BF;
pub const GET_PROCESS_TIME_WIDE: u32 = 0xB110_C123;
pub const GET_THREAD_EXIT_STATUS: u32 = 0xD5DC_26C4;
// process control.
pub const EXIT_PROCESS: u32 = 0x7595_D9AA;
// thread wrappers (user-facing; the ThreadMgr primitives back them).
pub const CREATE_THREAD: u32 = 0xC5C1_1EE7;
pub const START_THREAD: u32 = 0xF08D_E149;
pub const WAIT_THREAD_END: u32 = 0xDDB3_95A9;
/// Underscore spellings, same signatures as the sce forms.
pub const START_THREAD_UNDERSCORE: u32 = 0xC30B_1745;
pub const WAIT_THREAD_END_UNDERSCORE: u32 = 0xEA5C_52F5;
pub const WAIT_THREAD_END_CB_UNDERSCORE: u32 = 0xFA3D_4491;
pub const GET_THREAD_ID: u32 = 0x0FB9_72F9;
/// An unnamed SceLibKernel export the title imports (present in no vita-headers
/// revision, any firmware). Serviced as a clib no-op success (return 0) so the
/// call is handled rather than left as an unimplemented gap.
pub const UNKNOWN_023EAA62: u32 = 0x023E_AA62;
// Thread and semaphore introspection.
pub const GET_THREAD_INFO: u32 = 0x8D9C_5461;
pub const GET_SEMA_INFO: u32 = 0x595D_3FA6;
pub const GET_MUTEX_INFO: u32 = 0x9A6C_43CA;
pub const GET_COND_INFO: u32 = 0x6864_DCE2;
pub const GET_TIMER_INFO: u32 = 0x7E35_E10A;
/// `sceKernelSetTimerTime`: set a timer's count, returning the previous count
/// through the same pointer.
pub const SET_TIMER_TIME: u32 = 0xFFAD_717F;
pub const GET_TIMER_BASE: u32 = 0x1F59_E04D;
pub const CANCEL_TIMER: u32 = 0x9CCF_768C;
/// `sceKernelSetTimerEvent`: arm a timer event after a relative interval.
pub const SET_TIMER_EVENT: u32 = 0x621D_293B;
/// `sceKernelGetTimerEventRemainingTime`: counts before the armed event.
pub const GET_TIMER_EVENT_REMAINING_TIME: u32 = 0x75B1_EB3E;
// Per-thread signals (sceKernelSendSignal's counterpart).
pub const WAIT_SIGNAL: u32 = 0xADCA_94E5;
// Callback-processing variants of the blocking waits. Same wait, plus a point at
// which the kernel delivers pending callbacks to the calling thread.
pub const WAIT_SEMA_CB: u32 = 0x1746_92B4;
pub const WAIT_THREAD_END_CB: u32 = 0xC549_41ED;
// Process/module queries.
pub const GET_PROCESS_TIME_LOW: u32 = 0xE9F9_73B1;
pub const GET_OPEN_PS_ID: u32 = 0x261E_2C34;
/// `_sceKernelGetOpenPsId`, same 16-byte id pointer as the sce form.
pub const GET_OPEN_PS_ID_UNDERSCORE: u32 = 0x6E28_3E2E;
pub const GET_MODULE_INFO_BY_ADDR: u32 = 0xD11A_5103;
pub const GET_MODULE_INFO: u32 = 0x3658_5DAF;
pub const GET_MODULE_ID_BY_ADDR: u32 = 0xF579_8C7C;
/// `sceKernelLoadStartModule`: load a module file and start it. This engine has
/// no kernel-module loader, so it always fails (see `vita::libkernel`).
pub const LOAD_START_MODULE: u32 = 0x2DCC_4AFA;
/// `_sceKernelLoadStartModule`, without the trailing option/status.
pub const LOAD_START_MODULE_UNDERSCORE: u32 = 0x6064_7592;
pub const CALL_MODULE_EXIT: u32 = 0x15E2_A45D;
/// The ARM EABI divide-by-zero hooks. Both return their argument unchanged.
pub const AEABI_IDIV0: u32 = 0x4373_B548;
pub const AEABI_LDIV0: u32 = 0xFB23_5848;
// The ARM EABI integer division helpers the compiler calls on a core
// with no hardware divide.
pub const AEABI_IDIV: u32 = 0x38D6_2D60;
pub const AEABI_IDIVMOD: u32 = 0x6710_4054;
pub const AEABI_UIDIV: u32 = 0xFB31_1F87;
pub const AEABI_UIDIVMOD: u32 = 0xC333_91D1;
pub const AEABI_LDIVMOD: u32 = 0x6CBB_0E84;
pub const AEABI_ULDIVMOD: u32 = 0xCDF7_708E;
// The same division helpers as exported by SceSysmem.
pub const AEABI_IDIV_SYSMEM: u32 = 0x2518_CD9E;
pub const AEABI_IDIVMOD_SYSMEM: u32 = 0xAC86_B4BA;
pub const AEABI_UIDIV_SYSMEM: u32 = 0xA9FF_1205;
pub const AEABI_UIDIVMOD_SYSMEM: u32 = 0xA46C_B7DE;
pub const AEABI_LDIVMOD_SYSMEM: u32 = 0x7554_AB04;
pub const AEABI_ULDIVMOD_SYSMEM: u32 = 0x9D14_8CDE;
// The remaining ARM EABI helpers: 64-bit multiply, shifts and compares,
// and float/double to 64-bit integer conversions.
pub const AEABI_LMUL: u32 = 0x141B_C4CE;
pub const AEABI_LLSL: u32 = 0xA5DB_3A86;
pub const AEABI_LLSR: u32 = 0xCBDA_815C;
pub const AEABI_LASR: u32 = 0x21FF_67B9;
pub const AEABI_LCMP: u32 = 0x0D4F_0635;
pub const AEABI_ULCMP: u32 = 0x317B_3774;
// The same 64-bit helpers as exported by SceSysmem.
pub const AEABI_LMUL_SYSMEM: u32 = 0xFEE5_E751;
pub const AEABI_LLSL_SYSMEM: u32 = 0x72D3_1F9D;
pub const AEABI_LLSR_SYSMEM: u32 = 0xE46C_47E6;
pub const AEABI_LASR_SYSMEM: u32 = 0x1D89_F6C0;
pub const AEABI_LCMP_SYSMEM: u32 = 0x7090_77A1;
pub const AEABI_ULCMP_SYSMEM: u32 = 0xFE90_0DE8;
pub const AEABI_F2LZ: u32 = 0xAA1F_1B50;
pub const AEABI_F2ULZ: u32 = 0x609C_A961;
pub const AEABI_D2LZ: u32 = 0x5024_AB91;
pub const AEABI_D2ULZ: u32 = 0x6BB8_38EF;
// File operations SceLibKernel re-exports on top of SceIofilemgr.
pub const IO_CHSTAT: u32 = 0x2948_2F7F;
pub const IO_DEVCTL: u32 = 0x04B3_0CB2;
pub const IO_IOCTL: u32 = 0x54AB_ACFA;
pub const IO_RENAME: u32 = 0xF737_E369;
pub const IO_RMDIR: u32 = 0xE9F9_1EC8;
pub const IO_SYNC: u32 = 0x98AC_ED6D;
/// `sceKernelGetRWLockInfo`: a reader/writer lock's attributes and live holders.
pub const GET_RW_LOCK_INFO: u32 = 0x079A_573B;
/// `sceKernelBacktraceSelf`: walk the calling thread's own stack.
pub const BACKTRACE_SELF: u32 = 0xD16C_03B0;
/// `sceKernelBacktrace`: walk another thread's stack (or the caller's).
pub const BACKTRACE: u32 = 0x8940_37E8;
/// Underscore spelling: `(thread_id, buffer, size, args)`, the args
/// block carrying the num_frames and mode the sce form takes plainly.
pub const BACKTRACE_UNDERSCORE: u32 = 0xBF37_1A98;
/// `sceKernelCancelMsgPipe`: release every thread waiting on a message pipe.
pub const CANCEL_MSG_PIPE: u32 = 0xEF14_BA37;
// Game-program query and its underscore spelling.
pub const SBL_ACMGR_IS_GAME_PROGRAM: u32 = 0x963F_4A99;
pub const SBL_ACMGR_IS_GAME_PROGRAM_UNDERSCORE: u32 = 0x3C17_A7F7;
