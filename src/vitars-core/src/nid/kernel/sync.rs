/// Synchronization primitives (mutex, semaphore, event flag) and system time.
/// Function NIDs span SceLibKernel (the create/lock/wait wrappers) and
/// SceThreadmgr (unlock/signal/set/clear/delete); dispatch is by func NID, so
/// they are grouped by concept here rather than by module.
pub const CREATE_MUTEX: u32 = 0xED53_334A;
/// Underscore spellings, same signatures as the sce forms.
pub const CREATE_MUTEX_UNDERSCORE: u32 = 0x9266_7AE5;
pub const LOCK_MUTEX: u32 = 0x1D8D_7945;
pub const LOCK_MUTEX_UNDERSCORE: u32 = 0x7FA9_45AD;
/// `sceKernelLockMutexCB`: the same lock, additionally a callback-delivery point.
/// A separate NID, so a title that links only this spelling must not hard-fail.
pub const LOCK_MUTEX_CB: u32 = 0x2BDA_A524;
pub const LOCK_MUTEX_CB_UNDERSCORE: u32 = 0xDB9F_5333;
pub const TRY_LOCK_MUTEX: u32 = 0x72FC_1F54;
pub const UNLOCK_MUTEX: u32 = 0x1A37_2EC8;
pub const DELETE_MUTEX: u32 = 0xCB78_710D;
/// `sceKernelCloseMutex`: release this thread's REFERENCE to a mutex, as opposed to
/// `DELETE_MUTEX`'s destruction of the object. References are not counted here, so
/// close drops nothing - and a title that only ever closes (never deletes) must not
/// lose the object under its other threads.
pub const CLOSE_MUTEX: u32 = 0x03E2_3AF6;
/// `sceKernelOpenMutex`: resolve a live openable mutex by creation name.
pub const OPEN_MUTEX: u32 = 0x52E1_7182;
/// `int sceKernelCancelMutex(SceUID mutexid, int newCount, int *numWaitThreads)`:
/// release every waiter with `SCE_KERNEL_ERROR_WAIT_CANCEL` and reset the lock to
/// `newCount` for the caller (free at or below zero).
pub const CANCEL_MUTEX: u32 = 0x2144_890D;
pub const CREATE_SEMA: u32 = 0x1BD6_7366;
/// `sceKernelCreateSema_16XX`: the pre-3.60 firmware NID for the same call the
/// SDK later re-exported as `CREATE_SEMA`. Titles built against an older SDK
/// import this one; it dispatches to the identical handler.
pub const CREATE_SEMA_16XX: u32 = 0x297A_A2AE;
/// Reader/writer locks: create and the two blocking locks are SceLibKernel wrappers, the
/// rest SceThreadmgr.
pub const CREATE_RW_LOCK: u32 = 0x8667_951D;
/// Underscore spellings, same signatures as the sce forms.
pub const CREATE_RW_LOCK_UNDERSCORE: u32 = 0xB187_7F5E;
pub const DELETE_RW_LOCK: u32 = 0xE736_49CA;
/// `sceKernelOpenRWLock`: resolve a live openable reader/writer lock by name.
pub const OPEN_RW_LOCK: u32 = 0xCE51_0196;
/// `sceKernelCloseRWLock`: release a reference to a reader/writer lock.
pub const CLOSE_RW_LOCK: u32 = 0xFD5B_D5C1;
pub const LOCK_READ_RW_LOCK: u32 = 0xFA67_0F0F;
pub const LOCK_READ_RW_LOCK_UNDERSCORE: u32 = 0x7EB9_E8B5;
pub const LOCK_WRITE_RW_LOCK: u32 = 0x67A1_87BB;
pub const LOCK_WRITE_RW_LOCK_UNDERSCORE: u32 = 0x8019_1FAA;
/// `sceKernelLockReadRWLockCB` / `sceKernelLockWriteRWLockCB`: the same locks,
/// additionally callback-delivery points.
pub const LOCK_READ_RW_LOCK_CB: u32 = 0x2D4A_62B7;
pub const LOCK_READ_RW_LOCK_CB_UNDERSCORE: u32 = 0x5D86_D763;
pub const LOCK_WRITE_RW_LOCK_CB: u32 = 0xA477_7082;
pub const LOCK_WRITE_RW_LOCK_CB_UNDERSCORE: u32 = 0xDBD0_9B09;
pub const TRY_LOCK_READ_RW_LOCK: u32 = 0xEFDD_A456;
pub const TRY_LOCK_WRITE_RW_LOCK: u32 = 0x206C_BB66;
pub const UNLOCK_READ_RW_LOCK: u32 = 0x3EF9_1145;
pub const UNLOCK_WRITE_RW_LOCK: u32 = 0xB415_1397;
/// `int sceKernelCancelRWLock(SceUID rwLockId, SceUInt32 *pNumReadWaitThreads,
/// SceUInt32 *pNumWriteWaitThreads, SceInt32 flag)`: release every waiter with
/// `SCE_KERNEL_ERROR_WAIT_CANCEL` and reset the lock; flag 1 leaves the caller
/// holding it for writing.
pub const CANCEL_RW_LOCK: u32 = 0x190C_A94B;
/// `sceKernelOpenSema`: resolve an EXISTING openable semaphore by name. Not a
/// create - two modules share one semaphore this way.
pub const OPEN_SEMA: u32 = 0xCBE2_35C7;
pub const WAIT_SEMA: u32 = 0x0C7B_834B;
/// Underscore spellings, same signatures as the sce forms.
pub const WAIT_SEMA_UNDERSCORE: u32 = 0x4538_9B6B;
pub const WAIT_SEMA_CB_UNDERSCORE: u32 = 0xF8E0_6784;
pub const SIGNAL_SEMA: u32 = 0xE6B7_61D1;
pub const POLL_SEMA: u32 = 0x866E_F048;
pub const DELETE_SEMA: u32 = 0xDB32_948A;
/// `int sceKernelCancelSema(SceUID semaId, int setCount, int *numWaitThreads)`: reset
/// the count (`setCount` < 0 means the initial count) and release every waiter with
/// `SCE_KERNEL_ERROR_WAIT_CANCEL`.
pub const CANCEL_SEMA: u32 = 0x66D6_BF05;
pub const CANCEL_SEMA_UNDERSCORE: u32 = 0x1CAF_805D;
/// The virtual timer family. A timer is a stopwatch the guest starts, stops and
/// reads; the two spellings below are the SceLibKernel ones, and `SceThreadmgr`
/// exports its own NIDs for `Open` and `Start` (see [`super::threadmgr`]).
///
/// vitasdk publishes the NIDs but no header for these, so the prototypes come from
/// the henkaku wiki's SceLibKernel/SceKernelThreadMgr pages:
///   `SceUID sceKernelCreateTimer(const char *name, SceUInt32 attr, const SceKernelTimerOptParam *opt)`
///   `int    sceKernelGetTimerTime(SceUID timerId, SceUInt64 *time)`
pub const CREATE_TIMER: u32 = 0x2255_B2A5;
pub const CREATE_TIMER_UNDERSCORE: u32 = 0x79BA_0A6D;
pub const GET_TIMER_TIME: u32 = 0x381D_C300;
pub const CREATE_EVENT_FLAG: u32 = 0x8516_D040;
/// Underscore spellings, same signatures as the sce forms.
pub const CREATE_EVENT_FLAG_UNDERSCORE: u32 = 0x38AA_5E8E;
/// `int sceKernelCancelEventFlag(SceUID evid, unsigned int setPattern,
/// int *numWaitThreads)`: release every waiter with
/// `SCE_KERNEL_ERROR_WAIT_CANCEL` and set the pattern to `setPattern`.
pub const CANCEL_EVENT_FLAG: u32 = 0x2A12_D9B7;
pub const CANCEL_EVENT_FLAG_UNDERSCORE: u32 = 0xF76F_3056;
pub const SET_EVENT_FLAG: u32 = 0xEC94_DFF7;
pub const WAIT_EVENT_FLAG: u32 = 0x83C0_E2AF;
/// `sceKernelWaitEventFlagCB`: identical to `WAIT_EVENT_FLAG` but also pumps the
/// calling thread's async callbacks while blocked. Same 5-arg signature; we have
/// no user-callback delivery to pump, so it shares the plain wait handler - the
/// crucial behaviour is that it actually BLOCKS until the bits are set (a stub
/// that returns success immediately lets a thread race past the worker it waits on).
pub const WAIT_EVENT_FLAG_CB: u32 = 0xE737_B1DF;
pub const WAIT_EVENT_FLAG_CB_UNDERSCORE: u32 = 0x401E_0C68;
/// `sceKernelPollEventFlag`: the non-blocking `WAIT_EVENT_FLAG`. Reports
/// `SCE_KERNEL_ERROR_EVF_COND` instead of parking when the pattern does not satisfy.
pub const POLL_EVENT_FLAG: u32 = 0x1FBB_0FE1;
pub const POLL_EVENT_FLAG_UNDERSCORE: u32 = 0xDAB1_B1C8;
pub const CLEAR_EVENT_FLAG: u32 = 0x4CB8_7CA7;
pub const DELETE_EVENT_FLAG: u32 = 0x5840_162C;
/// `sceKernelOpenEventFlag`: resolve a live openable event flag by name.
pub const OPEN_EVENT_FLAG: u32 = 0xBC19_F8A1;

// --- SIMPLE EVENTS: create/delete/set/wait/poll are dispatched since a fighting title CALLS them and its
// call sites pin the argument positions (see `vita::sync::create_simple_event`); poll is
// wait's non-blocking analogue. The history below is why the rest (open/close/cancel)
// still are not. ---
//
// A simple event is the kernel's other bit-pattern primitive: an object holding a
// pattern that `SET_EVENT` ORs into and `WAIT_EVENT` blocks on. It looks like the
// event FLAG with a smaller API, and it was implemented that way and then REVERTED,
// because the argument positions are a guess:
//
// * No allowed source on this machine publishes a prototype. The vitasdk headers have
//   no `SimpleEvent` anywhere; the NID db carries names and NIDs and nothing else.
// * A Vita event carries 64-bit USER DATA that `sceKernelSetEvent` sets and the wait
//   reports, which - if real - puts a `pUserData` pointer where the obvious reading
//   puts the TIMEOUT. Reading a timeout from a pointer that is actually user data
//   parks a thread on a nonsense deadline: a HANG, which is the one failure mode this
//   runtime must never produce silently.
// * Nothing exercises it. One title imports all four and never calls one - an
//   unimplemented NID is FATAL, and the title drives a full race - so there is no
//   evidence to check a guess against and no benefit to offset the risk.
//
// **Leaving them unhandled is the fix, not the omission.** The unimplemented-NID path
// is fatal AND dumps r0-r3, the first stack words and what each pointer-looking
// argument points at - which is precisely the evidence a signature needs. The first
// title that really calls one will print its own prototype.
pub const CREATE_SIMPLE_EVENT: u32 = 0xE6DB_2494;
pub const DELETE_SIMPLE_EVENT: u32 = 0x208C_FE28;
pub const OPEN_SIMPLE_EVENT: u32 = 0x4E1E_4DF8;
pub const CLOSE_SIMPLE_EVENT: u32 = 0xFEF4_CA53;
pub const SET_EVENT: u32 = 0x3242_18CD;
pub const WAIT_EVENT: u32 = 0x120F_03AF;
pub const WAIT_EVENT_CB: u32 = 0xA049_0795;
pub const POLL_EVENT: u32 = 0x241F_3634;
pub const CANCEL_EVENT: u32 = 0x603A_B770;

pub const GET_SYSTEM_TIME_WIDE: u32 = 0xF4EE_4FA9;
// Condition variables (SceLibKernel create/wait + SceThreadmgr signal/delete).
pub const CREATE_COND: u32 = 0x5057_2FDA;
/// Underscore spellings, same signatures as the sce forms.
pub const CREATE_COND_UNDERSCORE: u32 = 0xCC14_FA59;
pub const WAIT_COND: u32 = 0xC88D_44AD;
pub const WAIT_COND_UNDERSCORE: u32 = 0x0407_95C7;
pub const WAIT_COND_CB: u32 = 0x4CE4_2CE2;
pub const WAIT_COND_CB_UNDERSCORE: u32 = 0x452B_0AB3;
pub const SIGNAL_COND: u32 = 0x6ED2_E2DC;
pub const SIGNAL_COND_ALL: u32 = 0xC2E7_AC22;
pub const SIGNAL_COND_TO: u32 = 0x1269_F4EC;
pub const DELETE_COND: u32 = 0x879E_6EBD;
/// `sceKernelOpenCond`: resolve a live openable condition variable by name.
pub const OPEN_COND: u32 = 0x76BD_A02F;
/// `sceKernelCloseCond`: release a reference to a condition variable.
pub const CLOSE_COND: u32 = 0x15C6_90E0;
