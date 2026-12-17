/// SceThreadmgr function NIDs: thread-manager primitives not wrapped in
/// SceLibKernel.
pub const DELAY_THREAD: u32 = 0x4B67_5D05;
pub const DELETE_MSG_PIPE: u32 = 0xE78B_CCF7;
/// `sceKernelCloseMsgPipe`: release a reference to a message pipe.
pub const CLOSE_MSG_PIPE: u32 = 0x1305_A065;
/// `sceKernelOpenMsgPipe`: resolve a message pipe by name.
pub const OPEN_MSG_PIPE: u32 = 0x0E1C_B9F6;
pub const EXIT_DELETE_THREAD: u32 = 0x1D17_DECF;
pub const DELETE_THREAD: u32 = 0x1BBD_E3D9;
pub const EXIT_THREAD: u32 = 0x0C8A_38E1;
pub const GET_PROCESS_ID: u32 = 0x9DCB_4B7A;
pub const GET_THREAD_CURRENT_PRIORITY: u32 = 0x0141_4F0B;
/// The same call as SceLibKernel exports it - a title imports whichever its SDK linked.
pub const GET_THREAD_CURRENT_PRIORITY_LIBKERNEL: u32 = 0xC53A_9848;
/// `sceKernelRegisterThreadEventHandler` (exported by SceLibKernel) and its inverse
/// (by SceThreadmgr): a function the kernel calls on the thread a START or EXIT event
/// is about. A C library registers one to free each ending thread's TLS.
pub const REGISTER_THREAD_EVENT_HANDLER: u32 = 0x6D8C_0F13;
/// Underscore spelling: `(name, thid, mask, opt)`, the opt block
/// carrying the handler and common the sce form takes as plain arguments.
pub const REGISTER_THREAD_EVENT_HANDLER_UNDERSCORE: u32 = 0xCE6B_49D8;
pub const UNREGISTER_THREAD_EVENT_HANDLER: u32 = 0x2C8E_D6F0;
/// CPU affinity: RECORDED, not obeyed - this scheduler interleaves on one baton, so
/// there is no placement to honour. Kept so the getter agrees with the setter and with
/// `sceKernelGetThreadInfo`. See `vita::threadmgr`.
pub const CHANGE_THREAD_CPU_AFFINITY_MASK: u32 = 0x1512_9174;
pub const GET_THREAD_CPU_AFFINITY_MASK: u32 = 0xF1AE_5654;
/// Underscore spelling, same signature as the sce form.
pub const GET_THREAD_CPU_AFFINITY_MASK_UNDERSCORE: u32 = 0x212E_6C35;
/// `sceKernelCloseSema`: releases a reference to a semaphore; references are not
/// counted here, so the object stays live. See `vita::sync::close_sema`.
pub const CLOSE_SEMA: u32 = 0xA2D8_1F9E;
/// `sceKernelCloseEventFlag`: releases a reference to an event flag, like
/// `CLOSE_SEMA`.
pub const CLOSE_EVENT_FLAG: u32 = 0x9A68_F547;
/// `sceKernelChangeThreadVfpException`: changes the calling thread's VFP
/// exception mask, in FPSCR cumulative-bit positions. Recorded for the
/// getter; Cortex-A9 trap enables are unimplemented, so nothing traps.
pub const CHANGE_THREAD_VFP_EXCEPTION: u32 = 0xCC18_FBAE;
/// `sceKernelGetCurrentThreadVfpException`: the calling thread's VFP
/// exception mask.
pub const GET_CURRENT_THREAD_VFP_EXCEPTION: u32 = 0xA37A_6057;
pub const CHANGE_THREAD_PRIORITY: u32 = 0xBD01_39F2;
pub const CHANGE_THREAD_PRIORITY2: u32 = 0xC5FF_CA61;
/// SceLibKernel's `...Mask2`: the mask, with 0 ("default") answered as the user set.
pub const GET_THREAD_CPU_AFFINITY_MASK2: u32 = 0x8C57_AC2A;
/// `sceKernelDelayThreadCB`: the same timed sleep as `DELAY_THREAD`, at which the
/// kernel also delivers the calling thread's pending callbacks.
pub const DELAY_THREAD_CB: u32 = 0x9C01_80E1;
pub const SEND_SIGNAL: u32 = 0xD4C3_67B2;
/// `SceUID sceKernelOpenTimer(const char *name)`: resolve an EXISTING timer by the
/// name it was created with. Not a create, the same way `OPEN_SEMA` is not.
pub const OPEN_TIMER: u32 = 0xB6E2_86E7;
/// `sceKernelCloseTimer`: release a reference to a timer, like `CLOSE_SEMA`.
pub const CLOSE_TIMER: u32 = 0xACE6_0E4A;
/// `int sceKernelStartTimer(SceUID timerId)`: begin counting. A timer is created
/// stopped, so a title that never calls this must read a count of zero.
pub const START_TIMER: u32 = 0x4809_1E0C;
/// `SceUInt64 sceKernelGetTimerTimeWide(SceUID timerId)`: the count in microseconds
/// RETURNED as a 64-bit value in r0:r1, not written through a pointer. A football
/// title reads its frame timer this way at boot.
pub const GET_TIMER_TIME_WIDE: u32 = 0x3EFD_3165;
/// `SceUInt64 sceKernelGetTimerBaseWide(SceUID timerId)`: the reference process
/// time RETURNED as a 64-bit value in r0:r1; 0 while stopped.
pub const GET_TIMER_BASE_WIDE: u32 = 0x5DBC_1960;
/// `int sceKernelSetTimerTimeWide(SceUID timerId, SceUInt64 time)`: set the count
/// from the aligned register pair r2:r3, no previous count written back.
pub const SET_TIMER_TIME_WIDE: u32 = 0x273B_4A4D;
/// `int sceKernelStopTimer(SceUID timerId)`: stop counting, banking what it counted.
/// `int sceKernelDeleteTimer(SceUID timerId)`: release the uid.
///
/// Both NIDs are the ones the SDK's own stubs emit, taken from
/// `db/360/SceKernelThreadMgr.yml`. The henkaku wiki lists a DIFFERENT pair for the
/// user-side spellings (`0x075B1329`, `0x746F3290`); linking a C conformance case
/// against the real stubs is what caught it, and the wiki's are not what a title
/// built with the SDK imports.
pub const STOP_TIMER: u32 = 0x869E_9F20;
pub const DELETE_TIMER: u32 = 0xAB1E_42C4;
/// `_sceKernelSetTimerEvent`: the ThreadMgr spelling of the same arm call.
pub const SET_TIMER_EVENT: u32 = 0xE2C0_BFEF;
/// `_sceKernelGetTimerEventRemainingTime`: the ThreadMgr spelling.
pub const GET_TIMER_EVENT_REMAINING_TIME: u32 = 0x215F_D24D;
/// `int sceKernelCheckCallback(void)`: run the calling thread's pending callbacks.
/// See `vita::threadmgr::check_callback` for why the honest answer here is "none
/// were pending" rather than a stub.
pub const CHECK_CALLBACK: u32 = 0xE53E_41F6;
pub const CREATE_CALLBACK: u32 = 0xB19C_F7E9;
pub const CLEAR_EVENT: u32 = 0x7B2A_4B28;
pub const DELETE_CALLBACK: u32 = 0xD469_676B;
pub const NOTIFY_CALLBACK: u32 = 0xA468_3592;
pub const CANCEL_CALLBACK: u32 = 0x3074_1EF2;
pub const GET_CALLBACK_COUNT: u32 = 0x0386_44D5;
pub const GET_CALLBACK_INFO: u32 = 0x88DD_1BC8;
/// Underscore spelling: `(mutex_id, info, opt)`, the opt block
/// carrying the info size to copy to and from the info block.
pub const GET_MUTEX_INFO_UNDERSCORE: u32 = 0xE8CC_3DF0;
/// Underscore spelling: `(thread_id, info, opt)`, the opt block
/// carrying the info size to copy to and from the info block.
pub const GET_THREAD_INFO_UNDERSCORE: u32 = 0xB373_D8A1;
