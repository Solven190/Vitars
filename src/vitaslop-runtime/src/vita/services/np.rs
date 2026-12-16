//! SceNpManager / SceNpBasic / SceNpAuth / SceNpActivity / SceNpSnsFacebook:
//! the offline account surface.

use super::*;

/// The NP manager's "not signed up" error: what its identity calls answer on a console with
/// no account (the manager's block is 0x80550501..0x8055050B). The libraries with no sign-in
/// code of their own (auth, message, activity) answer with it too: what they lack is the
/// account the manager would hand them.
pub(in crate::vita) const NP_MANAGER_ERROR_SIGNOUT: i32 = 0x8055_050Au32 as i32;

/// `SCE_NP_MATCHING2_ERROR_NOT_NP_SIGN_IN`: matching2's own "no account / not signed in".
pub(in crate::vita) const NP_MATCHING2_ERROR_NOT_NP_SIGN_IN: i32 = 0x8055_0C34u32 as i32;

/// int sceNpRegisterServiceStateCallback(SceNpServiceStateCallback cb, void *userdata)
/// Records the callback so [`np_check_callback`] can deliver the one-time offline
/// (signed-out) service state a title's boot state machine waits for.
#[hostcall]
pub(in crate::vita) fn np_register_service_state_callback(
    _ctx: &mut GuestCtx,
    st: &mut VitaState,
    cb: Ptr,
    userdata: Ptr,
) -> i32 {
    st.set_np_service_callback(cb.addr(), userdata.addr());
    tracing::debug!(target: "vitaslop::cb", cb = format_args!("{:#x}", cb.addr()), userdata = format_args!("{:#x}", userdata.addr()), "npRegisterServiceStateCallback");
    0
}

/// SceNpServiceState: the account/service sign-in state. Off-console there is no
/// PSN account, so the faithful state is signed-out - a title then takes its
/// offline path (local play) instead of waiting on an online session. The enum
/// (0=UNKNOWN, 1=SIGNED_OUT, 2=SIGNED_IN, 3=ONLINE) is passed as the callback's
/// first argument; verified against the game's own handler, which does
/// `switch(state)` on it.
const SCE_NP_SERVICE_STATE_SIGNED_OUT: u32 = 1;

/// int sceNpCheckCallback(void)
/// The per-frame pump for the NP service-state callback. Delivers the callback
/// once with the signed-out state, so a title gating its boot on the PSN sign-in
/// notification proceeds to its offline menu. The callback receives the state enum
/// in its first argument and the registered userdata as its `this` (see the ABI
/// note on [`VitaState::pump_np_callback`]).
pub(in crate::vita) fn np_check_callback(ctx: &mut GuestCtx, st: &mut VitaState) {
    st.pump_np_callback(SCE_NP_SERVICE_STATE_SIGNED_OUT);
    ctx.ret(0);
}

/// int sceNpBasicGetFriendListEntryCount(SceUInt32 *count)
/// The number of PSN friends in the local NpBasic cache. Off-console there is no PSN
/// session and no friend list, so the faithful count is zero: a title enumerating
/// friends then retrieves none rather than reading stack garbage as a bogus count and
/// walking a friend array that was never filled. The kernel writes the count out-param;
/// an unwritten one would leave the title's loop bound undefined.
#[hostcall]
pub(in crate::vita) fn np_basic_get_friend_list_entry_count(
    ctx: &mut GuestCtx,
    _st: &mut VitaState,
    count: Ptr,
) -> i32 {
    if !count.is_null() {
        ctx.write_u32(count.addr(), 0);
    }
    0
}

// --- SceCommonDialog families -------------------------------------------------
//
// System-drawn dialogs (trophy setup, message boxes, the network check, savedata
// UI, ...). Off-console there is no system UI to draw, so the offline model is a
// dialog that completes ON ITS OWN: `Init` opens it, `GetStatus` reports RUNNING
// for [`dialog_running_us`] of guest time and FINISHED after that, and `Term`
// closes it. A title that opens one at boot (e.g. the trophy-setup dialog) and
// busy-waits on its status proceeds instead of spinning forever on a dialog no one
// can dismiss. `GetStatus` on a family that was never opened reports NONE, so a
// state machine polling before `Init` is not tricked into seeing a phantom close.

/// int sceNpGetServiceState(SceNpServiceState *state)
///
/// The account sign-in state, as an out-parameter rather than through the callback
/// `sceNpCheckCallback` pumps. Same answer as that callback carries: SIGNED_OUT.
#[hostcall]
pub(in crate::vita) fn np_get_service_state(ctx: &mut GuestCtx, _st: &mut VitaState, state: Ptr) -> i32 {
    if !state.is_null() {
        ctx.write_u32(state.addr(), SCE_NP_SERVICE_STATE_SIGNED_OUT);
    }
    0
}

/// int sceNpBasicGetFriendListEntries(SceUInt32 startIndex, SceNpId *npIds,
///     SceUInt32 numEntries, SceUInt32 *retrieved)
///
/// Retrieve friends from the local NpBasic cache. Signed out there is no cache and no
/// friends, so ZERO entries are retrieved - and `retrieved` is written, because it is
/// the loop bound the caller then walks `npIds` with.
#[hostcall]
pub(in crate::vita) fn np_basic_get_friend_list_entries(
    ctx: &mut GuestCtx,
    _st: &mut VitaState,
    _start: u32,
    _np_ids: Ptr,
    _num: u32,
    retrieved: Ptr,
) -> i32 {
    if !retrieved.is_null() {
        ctx.write_u32(retrieved.addr(), 0);
    }
    0
}

/// int sceNpBasicGetGameJoinablePresence(const SceNpCommunicationId *commId,
///     SceNpBasicJoinablePresence *presence)
///
/// Whether this title's session is joinable by a friend. There is no session, so the
/// presence struct is zeroed (not joinable) rather than left as the caller's stack.
#[hostcall]
pub(in crate::vita) fn np_basic_get_game_joining_presence(
    ctx: &mut GuestCtx,
    _st: &mut VitaState,
    _comm_id: Ptr,
    presence: Ptr,
) -> i32 {
    if !presence.is_null() {
        // `SceNpBasicJoinablePresence` is a status word plus a 0x80-byte session blob.
        ctx.write_bytes(presence.addr(), &[0u8; 0x84]);
    }
    0
}

/// int sceNpBasicSetInGamePresence(const SceNpBasicInGamePresence *presence)
/// int sceNpBasicUnregisterHandler(void)
///
/// Publishing "what I am doing right now" to friends, and tearing the handler down.
/// Signed out, presence goes nowhere - and it is not an error to set it: the console
/// accepts it and simply has no one to show it to.
#[hostcall]
pub(in crate::vita) fn np_basic_presence_ok(_st: &mut VitaState) -> i32 {
    0
}

/// int sceNpAuthDestroyRequest(int reqId)
/// Destroying a request that was never created is harmless and succeeds.
#[hostcall]
pub(in crate::vita) fn np_auth_destroy_request(_st: &mut VitaState) -> i32 {
    0
}

/// The SceNpAuth surface: `CreateStartRequest`, `DestroyRequest`, `GetTicket`,
/// `GetTicketParam`, `GetEntitlementById`, `GetEntitlementIdList`.
///
/// A ticket is a SIGNED assertion from Sony's authentication service that a particular
/// account owns a particular entitlement, and a title hands it to its own server. There
/// is no account, no service and no signing key here - a fabricated ticket would be
/// both a forgery and useless - so every call reports signed-out. The auth block has no
/// sign-in code of its own, so that is the manager's "not signed up": the account a ticket
/// would be issued for is the one missing.
///
/// `DestroyRequest` is the exception: tearing down a request that was never created is
/// harmless, and refusing it would leave a title looping on cleanup.
#[hostcall]
pub(in crate::vita) fn np_auth_signed_out(_st: &mut VitaState) -> i32 {
    NP_MANAGER_ERROR_SIGNOUT
}

/// int sceNpActivityPostStatus(...)
///
/// Post an entry to the account's activity feed. Posting requires an account, and there
/// is none, so this reports signed-out - nothing leaves the machine, and nothing is invented
/// on the way back. The activity library has no error block of its own; the missing account
/// is the manager's, so is the code.
#[hostcall]
pub(in crate::vita) fn np_activity_post_status(_st: &mut VitaState) -> i32 {
    NP_MANAGER_ERROR_SIGNOUT
}

// --- SceNpSnsFacebook: the programmatic share requests ------------------------
//
// The Facebook share API is the request half of the sharing the dialog half
// already covers (`DialogFamily::NpSnsFacebook`): a title that linked an account
// through the dialog creates a request, fetches a token for it, and posts. The
// request/response SHAPES are unpublished - no header declares them, no reference
// implements them, and the one public inventory that lists them says outright that
// no credible prototypes were found - so no out-parameter is ever written here:
// writing through a guessed layout could corrupt guest memory. What is modelled
// is the lifecycle a title can observe without one: request ids are allocated and
// tracked, dropping one forgets it, and the token fetch reports signed-out,
// because there is no linked account to fetch a token for. The Facebook library
// has no error block of its own; the missing account is the manager's, so is the
// code - the same reasoning as [`np_activity_post_status`].

/// int sceNpSnsFacebookCreateRequest(...)
///
/// Allocate a share request and hand back its id. Local handle setup, in the
/// same shape as the commerce context creation: it succeeds, because nothing
/// about creating the handle needs an account or a network.
#[hostcall]
pub(in crate::vita) fn np_sns_facebook_create_request(st: &mut VitaState) -> i32 {
    st.np.facebook_create_request() as i32
}

/// int sceNpSnsFacebookDeleteRequest(SceNpSnsFacebookRequestId requestId)
///
/// Drop a request. The id is forgotten; dropping one that was never issued, or
/// already dropped, is not an error - there is no established code for it, and
/// the request is gone either way.
#[hostcall]
pub(in crate::vita) fn np_sns_facebook_delete_request(st: &mut VitaState, request_id: u32) -> i32 {
    st.np.facebook_drop_request(request_id);
    0
}

/// int sceNpSnsFacebookAbortRequest(SceNpSnsFacebookRequestId requestId)
///
/// Cancel a request that is still in flight. With no network there is nothing in
/// flight - a request here is only an id in the set - so cancelling it is the same
/// observable act as deleting it: the id is forgotten. An id that was never issued,
/// or already dropped, is not an error, for the same reason as the delete above.
#[hostcall]
pub(in crate::vita) fn np_sns_facebook_abort_request(st: &mut VitaState, request_id: u32) -> i32 {
    st.np.facebook_drop_request(request_id);
    0
}

/// int sceNpSnsFacebookGetLongAccessToken(...)
///
/// The long-lived access token for a linked Facebook account. No account is
/// linked - the dialog half of this library completes with nothing chosen - so
/// there is no token to fetch, and the call reports signed-out. The
/// out-parameters are left exactly as the caller prepared them: their layout is
/// unpublished, so nothing can be written safely, and a zeroed caller buffer
/// reads as "no token", which is the truth here.
#[hostcall]
pub(in crate::vita) fn np_sns_facebook_get_long_access_token(_st: &mut VitaState) -> i32 {
    NP_MANAGER_ERROR_SIGNOUT
}
