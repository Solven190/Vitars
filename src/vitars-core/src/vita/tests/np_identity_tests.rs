use super::*;
use crate::host_calls::VitaState;
use crate::world::DeterministicWorld;
use crate::{SliceMemory, VFP_ARG_COUNT};
use crate::REG_COUNT;

/// The NP manager's identity calls answer a console with no account in the MANAGER's own
/// "not signed up" code and write nothing - not another library's code, which a title does not
/// read as signed out (one title's hub then refused every tap on the screen it asks to tap).
#[test]
fn manager_identity_calls_answer_not_signed_up_in_their_own_code() {
    for nid in [
        sv_nid::NP_MANAGER_GET_NP_ID,
        sv_nid::NP_MANAGER_GET_ACCOUNT_REGION,
        sv_nid::NP_MANAGER_GET_CONTENT_RATING_FLAG,
        sv_nid::NP_MANAGER_GET_CHAT_RESTRICTION_FLAG,
        sv_nid::NP_MANAGER_GET_CACHED_PARAM,
    ] {
        let mut regs = [0u32; REG_COUNT];
        regs[..4].copy_from_slice(&[0x100, 0x200, 0x300, 0]);
        let mut vfp = [0u32; VFP_ARG_COUNT];
        let mut bytes = vec![0xa5u8; 4096];
        let mut st = VitaState::new(0, 4096, Box::new(DeterministicWorld::default()));
        {
            let mut mem = SliceMemory(&mut bytes);
            let mut ctx = crate::host_calls::GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            assert!(matches!(
                dispatch(0, nid, &mut ctx, &mut st),
                SvcOutcome::Continue
            ));
        }
        assert_eq!(regs[0], 0x8055_050A, "{}", crate::nid::name(nid));
        assert!(
            bytes.iter().all(|&b| b == 0xa5),
            "{} wrote its output",
            crate::nid::name(nid)
        );
    }
}

/// Call one NID through `dispatch` with pointer-looking arguments and return r0, asserting
/// the call wrote nothing.
fn call(nid: u32) -> u32 {
    let mut regs = [0u32; REG_COUNT];
    regs[..4].copy_from_slice(&[0x100, 0x200, 0x300, 0x400]);
    let mut vfp = [0u32; VFP_ARG_COUNT];
    let mut bytes = vec![0xa5u8; 4096];
    let mut st = VitaState::new(0, 4096, Box::new(DeterministicWorld::default()));
    {
        let mut mem = SliceMemory(&mut bytes);
        let mut ctx = crate::host_calls::GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
        assert!(matches!(
            dispatch(0, nid, &mut ctx, &mut st),
            SvcOutcome::Continue
        ));
    }
    assert!(
        bytes.iter().all(|&b| b == 0xa5),
        "{} wrote its output",
        crate::nid::name(nid)
    );
    regs[0]
}

/// Every NP library answers a console with no account in ITS OWN block's sign-in code. The
/// NP-utility "invalid id" these all used to share is no library's sign-in answer; libraries
/// without a block of their own (auth, message, activity) answer with the manager's, since
/// the account is what they lack.
#[test]
fn each_np_library_answers_signed_out_in_its_own_code() {
    const MANAGER_SIGNOUT: u32 = 0x8055_050A;
    const COMMUNITY_NO_LOGIN: u32 = 0x8055_0705;
    // The community polls answer NOT_INITIALIZED in a fresh state: no request was ever
    // issued, so there is no operation whose completion they could report.
    const COMMUNITY_NOT_INITIALIZED: u32 = 0x8055_0702;
    const MATCHING2_NOT_NP_SIGN_IN: u32 = 0x8055_0C34;
    const BASIC_SIGNED_OUT: u32 = 0x8055_1D06;
    let table: &[(u32, u32)] = &[
        (sv_nid::NP_AUTH_CREATE_START_REQUEST, MANAGER_SIGNOUT),
        (sv_nid::NP_AUTH_GET_TICKET, MANAGER_SIGNOUT),
        (sv_nid::NP_AUTH_GET_TICKET_PARAM, MANAGER_SIGNOUT),
        (sv_nid::NP_AUTH_GET_ENTITLEMENT_BY_ID, MANAGER_SIGNOUT),
        (sv_nid::NP_AUTH_GET_ENTITLEMENT_ID_LIST, MANAGER_SIGNOUT),
        (sv_nid::NP_ACTIVITY_POST_STATUS, MANAGER_SIGNOUT),
        (sv_nid::NP_MESSAGE_SYNC_MESSAGE, MANAGER_SIGNOUT),
        (sv_nid::NP_MESSAGE_GET_ATTACHED_DATA, MANAGER_SIGNOUT),
        (
            sv_nid::NP_MESSAGE_SET_ATTACHED_DATA_USED_FLAG,
            MANAGER_SIGNOUT,
        ),
        (sv_nid::NP_BASIC_SEND_IN_GAME_DATA_MESSAGE, BASIC_SIGNED_OUT),
        (sv_nid::NP_TUS_CREATE_REQUEST, COMMUNITY_NO_LOGIN),
        (sv_nid::NP_SCORE_CREATE_TITLE_CTX, COMMUNITY_NO_LOGIN),
        (sv_nid::NP_SCORE_CREATE_REQUEST, COMMUNITY_NO_LOGIN),
        (sv_nid::NP_SCORE_RECORD_SCORE, COMMUNITY_NO_LOGIN),
        (sv_nid::NP_SCORE_RECORD_SCORE_ASYNC, COMMUNITY_NO_LOGIN),
        (sv_nid::NP_SCORE_GET_RANKING_BY_RANGE, COMMUNITY_NO_LOGIN),
        (
            sv_nid::NP_SCORE_GET_RANKING_BY_RANGE_ASYNC,
            COMMUNITY_NO_LOGIN,
        ),
        (sv_nid::NP_SCORE_GET_RANKING_BY_NP_ID, COMMUNITY_NO_LOGIN),
        (
            sv_nid::NP_SCORE_GET_RANKING_BY_NP_ID_ASYNC,
            COMMUNITY_NO_LOGIN,
        ),
        (sv_nid::NP_SCORE_POLL_ASYNC, COMMUNITY_NOT_INITIALIZED),
        (sv_nid::NP_SCORE_WAIT_ASYNC, COMMUNITY_NOT_INITIALIZED),
        (
            sv_nid::NP_MATCHING2_CREATE_CONTEXT,
            MATCHING2_NOT_NP_SIGN_IN,
        ),
        (sv_nid::NP_MATCHING2_CONTEXT_START, MATCHING2_NOT_NP_SIGN_IN),
        (
            sv_nid::NP_MATCHING2_REGISTER_CONTEXT_CALLBACK,
            MATCHING2_NOT_NP_SIGN_IN,
        ),
        (
            sv_nid::NP_MATCHING2_REGISTER_ROOM_EVENT_CALLBACK,
            MATCHING2_NOT_NP_SIGN_IN,
        ),
        (
            sv_nid::NP_MATCHING2_REGISTER_ROOM_MESSAGE_CALLBACK,
            MATCHING2_NOT_NP_SIGN_IN,
        ),
        (
            sv_nid::NP_MATCHING2_SET_DEFAULT_REQUEST_OPT_PARAM,
            MATCHING2_NOT_NP_SIGN_IN,
        ),
        (
            sv_nid::NP_MATCHING2_GET_SERVER_LOCAL,
            MATCHING2_NOT_NP_SIGN_IN,
        ),
        (
            sv_nid::NP_MATCHING2_GET_WORLD_INFO_LIST,
            MATCHING2_NOT_NP_SIGN_IN,
        ),
        (sv_nid::NP_MATCHING2_SEARCH_ROOM, MATCHING2_NOT_NP_SIGN_IN),
        (
            sv_nid::NP_MATCHING2_CREATE_JOIN_ROOM,
            MATCHING2_NOT_NP_SIGN_IN,
        ),
        (sv_nid::NP_MATCHING2_JOIN_ROOM, MATCHING2_NOT_NP_SIGN_IN),
        (
            sv_nid::NP_MATCHING2_SEND_ROOM_MESSAGE,
            MATCHING2_NOT_NP_SIGN_IN,
        ),
        (sv_nid::NP_MATCHING2_LEAVE_ROOM, MATCHING2_NOT_NP_SIGN_IN),
        (
            sv_nid::NP_MATCHING2_GRANT_ROOM_OWNER,
            MATCHING2_NOT_NP_SIGN_IN,
        ),
        (
            sv_nid::NP_MATCHING2_KICKOUT_ROOM_MEMBER,
            MATCHING2_NOT_NP_SIGN_IN,
        ),
        (
            sv_nid::NP_MATCHING2_GET_ROOM_DATA_EXTERNAL_LIST,
            MATCHING2_NOT_NP_SIGN_IN,
        ),
        (
            sv_nid::NP_MATCHING2_SET_ROOM_DATA_EXTERNAL,
            MATCHING2_NOT_NP_SIGN_IN,
        ),
        (
            sv_nid::NP_MATCHING2_SET_ROOM_DATA_INTERNAL,
            MATCHING2_NOT_NP_SIGN_IN,
        ),
        (
            sv_nid::NP_MATCHING2_SET_ROOM_MEMBER_DATA_INTERNAL,
            MATCHING2_NOT_NP_SIGN_IN,
        ),
        (
            sv_nid::NP_MATCHING2_REGISTER_SIGNALING_CALLBACK,
            MATCHING2_NOT_NP_SIGN_IN,
        ),
        (
            sv_nid::NP_MATCHING2_SIGNALING_GET_CONNECTION_STATUS,
            MATCHING2_NOT_NP_SIGN_IN,
        ),
        (
            sv_nid::NP_MATCHING2_SIGNALING_GET_CONNECTION_INFO,
            MATCHING2_NOT_NP_SIGN_IN,
        ),
        (sv_nid::NP_TUS_CREATE_TITLE_CTX, COMMUNITY_NO_LOGIN),
        (sv_nid::NP_TUS_GET_DATA_ASYNC, COMMUNITY_NO_LOGIN),
        (sv_nid::NP_TUS_SET_DATA_ASYNC, COMMUNITY_NO_LOGIN),
        (sv_nid::NP_TUS_DELETE_MULTI_SLOT_DATA, COMMUNITY_NO_LOGIN),
        (sv_nid::NP_TUS_DELETE_MULTI_SLOT_DATA_ASYNC, COMMUNITY_NO_LOGIN),
        (sv_nid::NP_TUS_POLL_ASYNC, COMMUNITY_NOT_INITIALIZED),
        (sv_nid::NP_TUS_WAIT_ASYNC, COMMUNITY_NOT_INITIALIZED),
        (np_nid::NP_WORD_FILTER_POLL_ASYNC, COMMUNITY_NOT_INITIALIZED),
        (np_nid::NP_WORD_FILTER_WAIT_ASYNC, COMMUNITY_NOT_INITIALIZED),
        (
            crate::nid::np::NP_BASIC_JOIN_GAME_ACK_RESPONSE_SEND,
            BASIC_SIGNED_OUT,
        ),
    ];
    for &(nid, want) in table {
        assert_eq!(call(nid), want, "{}", crate::nid::name(nid));
    }
    // Tearing down what was never created still succeeds (no cleanup loops).
    assert_eq!(call(sv_nid::NP_AUTH_DESTROY_REQUEST), 0);
    assert_eq!(call(sv_nid::NP_TUS_DELETE_REQUEST), 0);
    assert_eq!(call(sv_nid::NP_TUS_ABORT_REQUEST), 0);
    // The party library comes up and down locally; every question about a party is the
    // no-party answer.
    for nid in [
        party_nid::INIT,
        party_nid::REGISTER_HANDLER,
        party_nid::CHECK_CALLBACK,
        party_nid::TERM,
    ] {
        assert_eq!(call(nid), 0, "{}", crate::nid::name(nid));
    }
    for nid in [
        party_nid::GET_STATE,
        party_nid::GET_MEMBERS,
        party_nid::GET_MEMBER_INFO,
        party_nid::GET_MEMBER_VOICE_INFO,
    ] {
        assert_eq!(call(nid), 0x8055_2506, "{}", crate::nid::name(nid));
    }
}
