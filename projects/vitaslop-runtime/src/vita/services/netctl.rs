//! SceNetCtl: host network-control state.

use super::*;

use super::common::SCE_COMMON_DIALOG_ERROR_NOT_FINISHED;

/// SceNetCtl connection state: disconnected (no link).
const SCE_NETCTL_STATE_DISCONNECTED: u32 = 0;

/// int sceNetCtlInetGetState(int *state)
/// Always disconnected: there is no network link.
#[hostcall]
pub(in crate::vita) fn netctl_inet_get_state(
    ctx: &mut GuestCtx,
    st: &mut VitaState,
    state: Ptr,
) -> i32 {
    if state.is_null() {
        SCE_NET_CTL_ERROR_EINVAL
    } else {
        let value = match st.world.poll_network() {
            Some(n) if n.connected && n.ip != 0 => 3,
            _ => SCE_NETCTL_STATE_DISCONNECTED,
        };
        ctx.write_u32(state.addr(), value);
        0
    }
}

/// `SCE_NET_CTL_ERROR_NOT_CONNECTED` - no network link to describe (psdevwiki error codes).
const SCE_NET_CTL_ERROR_NOT_CONNECTED: i32 = 0x8041_2108u32 as i32;
const SCE_NET_CTL_ERROR_EINVAL: i32 = 0x8041_0116u32 as i32;

/// int sceNetCtlInetGetInfo(SceNetCtlInfoType code, SceNetCtlInfo *info)
#[hostcall]
pub(in crate::vita) fn netctl_inet_get_info(
    ctx: &mut GuestCtx,
    st: &mut VitaState,
    code: u32,
    info: Ptr,
) -> i32 {
    netctl_inet_get_info_inner(ctx, st, code, info)
}
fn netctl_inet_get_info_inner(ctx: &mut GuestCtx, st: &mut VitaState, code: u32, info: Ptr) -> i32 {
    if info.is_null() || !(1..=22).contains(&code) {
        return SCE_NET_CTL_ERROR_EINVAL;
    }
    if let Some(net) = st.world.poll_network()
        && net.connected
        && net.ip != 0
    {
        match code {
            15 => {
                let b = net.ip.to_le_bytes();
                let text = format!("{}.{}.{}.{}", b[0], b[1], b[2], b[3]);
                let mut buf = [0u8; 16];
                buf[..text.len()].copy_from_slice(text.as_bytes());
                ctx.write_bytes(info.addr(), &buf);
                return 0;
            }
            5 => {
                ctx.write_u32(info.addr(), if net.wifi { 1 } else { 2 });
                return 0;
            }
            3 => {
                ctx.write_bytes(info.addr(), &NET_MAC_ADDRESS);
                return 0;
            }
            20 => {
                ctx.write_u32(info.addr(), 0);
                return 0;
            }
            _ => {}
        }
    }
    SCE_NET_CTL_ERROR_NOT_CONNECTED
}

/// int sceNetCtlAdhocGetInAddr(SceNetInAddr *inaddr)
/// The ad-hoc interface's IP address. There is no ad-hoc link off-console, so this reports
/// NOT_CONNECTED and leaves the output untouched, for the same reason
/// [`netctl_inet_get_info`] does: writing 0.0.0.0 beside an error is a lie a caller that
/// ignores the return code cannot detect.
#[hostcall]
pub(in crate::vita) fn netctl_adhoc_get_in_addr(
    _ctx: &mut GuestCtx,
    _st: &mut VitaState,
    inaddr: Ptr,
) -> i32 {
    if inaddr.is_null() {
        SCE_NET_CTL_ERROR_EINVAL
    } else {
        SCE_NET_CTL_ERROR_NOT_CONNECTED
    }
}

/// int sceNetCtlAdhocGetState(int *state)
/// The ad-hoc link state, reported DISCONNECTED for the same reason
/// [`netctl_inet_get_state`] is: there is no radio here.
#[hostcall]
pub(in crate::vita) fn netctl_adhoc_get_state(
    ctx: &mut GuestCtx,
    _st: &mut VitaState,
    state: Ptr,
) -> i32 {
    if state.is_null() {
        SCE_NET_CTL_ERROR_EINVAL
    } else {
        ctx.write_u32(state.addr(), SCE_NETCTL_STATE_DISCONNECTED);
        0
    }
}

/// int sceNetCtlAdhocGetPeerList(unsigned int *buflen, void *buf)
///
/// The devices sharing this ad-hoc network. There is no radio here, so the list is EMPTY -
/// which is a real console state (a title that is first to a lobby sees exactly this), not
/// a failure, so it succeeds.
///
/// The API is the usual two-call shape: `buf == NULL` asks for the size needed, a non-null
/// `buf` fills it. Both answers are the same here - zero peers - so `*buflen` is set to 0
/// either way and `buf` is never written. Reporting a non-zero length and leaving the
/// buffer untouched would hand the caller stack garbage to iterate as peers.
#[hostcall]
pub(in crate::vita) fn netctl_adhoc_get_peer_list(
    ctx: &mut GuestCtx,
    _st: &mut VitaState,
    buflen: Ptr,
    _buf: Ptr,
) -> i32 {
    if buflen.is_null() {
        SCE_NET_CTL_ERROR_EINVAL
    } else {
        ctx.write_u32(buflen.addr(), 0);
        0
    }
}

/// int sceNetCtlAdhocDisconnect(void)
/// Leave the ad-hoc network. Reported as success rather than an error, because success is
/// what the caller is asking for: its postcondition - not connected - already holds. This
/// is a teardown path, and a title that gets an error tearing down a link it never had
/// tends to treat it as a failure to clean up rather than as "there was nothing to do".
#[hostcall]
pub(in crate::vita) fn netctl_adhoc_disconnect(_ctx: &mut GuestCtx, _st: &mut VitaState) -> i32 {
    0
}

/// int sceNetCtlInetRegisterCallback(SceNetCtlCallback func, void *arg, int *cid)
/// Records the callback so [`net_check_callback`] can deliver the one-time offline
/// state, and hands back a callback id.
#[hostcall]
pub(in crate::vita) fn netctl_register_callback(
    ctx: &mut GuestCtx,
    st: &mut VitaState,
    func: Ptr,
    arg: Ptr,
    cid: Ptr,
) -> i32 {
    if func.is_null() {
        SCE_NET_CTL_ERROR_EINVAL
    } else {
        st.set_net_inet_callback(func.addr(), arg.addr());
        if !cid.is_null() {
            ctx.write_u32(cid.addr(), 0);
        }
        0
    }
}

/// SceNetCtlState the callback reports: no link off-console.
const SCE_NETCTL_STATE_DISCONNECTED_EVT: u32 = 0;

/// int sceNetCtlCheckCallback(void)
/// The per-frame pump. Delivers the registered inet callback once with the
/// disconnected state, so a title waiting for its network-state notification
/// before leaving its boot screen proceeds. The callback runs on its own fiber
/// under the preemptive scheduler (see [`VitaState::pump_net_callback`]).
#[hostcall]
pub(in crate::vita) fn net_check_callback(_ctx: &mut GuestCtx, st: &mut VitaState) -> i32 {
    let evt = match st.world.poll_network() {
        Some(n) if n.connected && n.ip != 0 => 3,
        _ => SCE_NETCTL_STATE_DISCONNECTED_EVT,
    };
    st.net_epoll_wake_ready();
    st.pump_net_callback_event(evt);
    0
}

/// int sceNetCtlAdhocRegisterCallback(SceNetCtlCallback func, void *arg, int *cid)
/// Ad-hoc (device-to-device) networking has no peers off-console. Registration
/// succeeds and hands back a callback id through `cid`; the callback never fires
/// (there is no ad-hoc state change to deliver), so the title stays on its offline
/// path. An unwritten `cid` would leave the title's later unregister on stack garbage.
#[hostcall]
pub(in crate::vita) fn netctl_adhoc_register_callback(
    ctx: &mut GuestCtx,
    _st: &mut VitaState,
    func: Ptr,
    _arg: Ptr,
    cid: Ptr,
) -> i32 {
    if func.is_null() {
        SCE_NET_CTL_ERROR_EINVAL
    } else {
        if !cid.is_null() {
            ctx.write_u32(cid.addr(), 0);
        }
        0
    }
}

// ---------------------------------------------------------------------------
// SceNpTrophy
//
// A title's trophy set is not online state: every count, grade, name, description and
// icon a game can ask for is shipped inside the title itself, at
// `sce_sys/trophy/<NPCOMMID>/TROPHY.TRP` (see [`crate::trophy`]). So these handlers report
// the title's OWN data, not an invented set. The only part a console adds is the
// per-account unlock ledger, which for a fresh offline profile is empty and grows during
// the run as the title unlocks trophies - so unlock counts start at zero and a title's
// unlock-then-read-back path is faithful.
//
// An earlier version of this file reported a defined but EMPTY set on the reasoning that
// trophies have no backing service off-console. That was wrong twice over: the data was
// there all along, and a zero-trophy set is not something every title accepts - one read
// it as a failed cache load and respawned its trophy thread about 74,000 times until the
// guest heap was exhausted.
// ---------------------------------------------------------------------------

/// int sceNetCtlInetGetResult(int eventType, int *errorCode) /
/// int sceNetCtlAdhocGetResult(int eventType, int *errorCode)
///
/// The error code of the last asynchronous NetCtl operation of `eventType`. Nothing
/// here ever starts one - the network is modelled offline and every NetCtl call
/// completes synchronously - so there is no failure to report and the code is 0.
#[hostcall]
pub(in crate::vita) fn net_ctl_get_result(
    ctx: &mut GuestCtx,
    _st: &mut VitaState,
    _event_type: i32,
    error_code: Ptr,
) -> i32 {
    if error_code.is_null() {
        SCE_NET_CTL_ERROR_EINVAL
    } else {
        ctx.write_u32(error_code.addr(), 0);
        0
    }
}

/// int sceNetCtlGetNatInfo(SceNetCtlNatInfo *natinfo)
///
/// The NAT type the console discovered by talking STUN to a server. There is no link to
/// carry that conversation, so there is nothing discovered and this reports NOT_CONNECTED -
/// the same answer [`netctl_inet_get_info`] gives, which it must, since a title that asks
/// both about one interface cannot be told it is down and then handed a NAT type.
///
/// The struct is left UNTOUCHED for the reason that one gives: a written `nat_type` of 0
/// beside an error reads as a real answer to a caller that ignores the return code, and NAT
/// type 1 (open) is the value a title would act on most eagerly.
#[hostcall]
pub(in crate::vita) fn netctl_get_nat_info(
    _ctx: &mut GuestCtx,
    _st: &mut VitaState,
    natinfo: Ptr,
) -> i32 {
    if natinfo.is_null() {
        SCE_NET_CTL_ERROR_EINVAL
    } else {
        SCE_NET_CTL_ERROR_NOT_CONNECTED
    }
}

/// int sceNetCheckDialogGetPS3ConnectInfo(SceNetCheckDialogPS3ConnectInfo *info)
///
/// The net-check dialog can pair the console with a PS3 over ad-hoc; this reads back the
/// details of that pairing. The dialog here completes without connecting to anything (there
/// is no radio and no PS3), so there is no pairing to describe and it reports NOT_FINISHED,
/// which is the dialog library's own code for "there is no result here".
///
/// The info struct is left as the caller prepared it, for the same reason
/// [`netctl_inet_get_info`] leaves its output alone: a zeroed PS3 address is an address.
#[hostcall]
pub(in crate::vita) fn net_check_dialog_get_ps3_connect_info(
    _ctx: &mut GuestCtx,
    _st: &mut VitaState,
    _info: Ptr,
) -> i32 {
    SCE_COMMON_DIALOG_ERROR_NOT_FINISHED
}

// --- SceLibJson: the C++ JSON library (`sce::Json`) ----------------------------
//
// Guest layouts, from the public header (`psp2/json.h`): the member lists there
// are the layout. Sizes are ARM 32-bit (pointers 4, `double`/`int64` 8-aligned).
//
// Value (24 bytes): parent `Value*` @0, null-access callback `cb` @4, payload
// union @8 (bool / int64 / uint64 / double / `String*` / `Array*` / `Object*`),
// `unused[4]` @16, `ValueType` @20 (0 null, 1 bool, 2 int, 3 uint, 4 real,
// 5 string, 6 array, 7 object). The header has no member for the callback's
// userData, so it is kept in `unused` @16: the only spare word, and a field the
// header itself calls unused.
// String (4 bytes): `implData` @0, pointing at a guest block holding the length
// @0, the capacity @4, and the NUL-terminated bytes @8 (`c_str` is impl+8).
// Array (4 bytes): `implData` @0, pointing at count @0, capacity @4, and the
// address of the `Value` elements @8 (24 bytes each).
// Object (4 bytes): `implData` @0, pointing at count @0, capacity @4, and the
// address of the `Pair` elements @8. Pair (32 bytes): key `String` @0,
// `unused[4]` @4, value `Value` @8.
// Array::iterator / Object::iterator (4 bytes): `implData` @0, pointing at the
// container address @0 and the element index @4.
// InitParameter (12 bytes): allocator @0, userData @4, bufSize @8.
// MemAllocator: only a vtable pointer @0; the constructor writes 0 there and
// the derived class overwrites it, as a base constructor leaves it for the
// derived one to set. Initializer has no members.
//
// ABI (ARM AAPCS, Itanium C++): `this` is r0. A method returning a reference
// returns its address in r0. `begin`/`end` return an iterator by value, and a
// class with a user-declared destructor is returned in memory under Itanium, so
// they take the hidden sret pointer in r0 with `this` in r1 and return sret in
// r0. A by-value iterator parameter (`operator!=`) is likewise passed as a
// pointer to a copy, in r1. A 64-bit argument after `this` starts on an even
// register, so `Value(int64_t)` reads its value from r2:r3. `getInteger` and
// `getUInteger` return references, so they return an address in r0, never an
// r0+r1 pair.
//
// Storage: every implementation block lives in guest memory from
// `VitaState::galloc` (the engine bump allocator, no free: destructors are
// no-ops). The `Value`/`String`/`Array`/`Object` shells themselves live where
// the title put them and are read and written through `GuestCtx`. A copied
// value deep-copies its container, so no two guest objects share one block.
// A null source reads as the default of its kind (an empty string, array or
// object, a null value). A null `this` on an int-returning call answers
// `JSON_ERROR_MEM_ALLOC`: this library's error enum has no invalid-argument
// code. The six typed getters can call back into the title (the null-access
// callback), so their dispatch arms are on `FAST_EXCLUDED`: the fast trap
// cannot suspend for a guest call.
//
// Two spellings differ from the header: `clear` and `serialize` are const in
// the export table (and in the NID db) though the header declares them
// non-const, and `Object::operator[]` is non-const as the header says. The
// NIDs decide the dispatch either way; the handlers take `this` in r0 in
// both cases.

/// The Wi-Fi MAC this console reports. A Vita has one whether or not it is connected, so an
/// offline answer is still an address - and, like `libkernel::OPEN_PS_ID`, what matters is that
/// it is STABLE across boots and runs (a title may key a local profile or an ad-hoc identity on
/// it) and plausible: a LOCALLY ADMINISTERED unicast address (first octet 0x02), so it can never
/// collide with a vendor-assigned one. The last five octets spell "vitas".
const NET_MAC_ADDRESS: [u8; 6] = [0x02, 0x76, 0x69, 0x74, 0x61, 0x73];

/// `SCE_NET_EINVAL` - a null address to write into.
const SCE_NET_ERROR_EINVAL: u32 = 0x8041_0116;

/// int sceNetGetMacAddress(SceNetEtherAddr *addr, int flags)
///
/// First called by a 2011 fighting title at its title screen. `flags` selects nothing a title
/// can observe here (there is one interface), so it is read and ignored.
#[hostcall]
pub(in crate::vita) fn net_get_mac_address(
    ctx: &mut GuestCtx,
    _st: &mut VitaState,
    addr: Ptr,
    _flags: i32,
) -> i32 {
    if addr.is_null() {
        SCE_NET_ERROR_EINVAL as i32
    } else {
        ctx.write_bytes(addr.addr(), &NET_MAC_ADDRESS);
        0
    }
}
