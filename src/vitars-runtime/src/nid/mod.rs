//! NID constants and name resolution for the modules the cube uses. NIDs are
//! facts from the MIT vita-headers database. Grouped by module to mirror that
//! database and keep the handler files organized the same way.
//!
//! Dispatch matches on the function NID (globally unique), so a library-NID
//! mismatch cannot misroute a call; the library NID is carried only for logging.

/// Library NIDs (for logging and grouping).
pub mod lib {
    pub const SCE_GXM: u32 = 0xF76B_66BD;
    pub const SCE_DISPLAY_USER: u32 = 0x4FAA_CD11;
    pub const SCE_CTRL: u32 = 0xD197_E3C7;
    pub const SCE_SYSMEM: u32 = 0x37FE_725A;
    /// SceLibKernel: the user-facing libc/clib and process/thread wrappers
    /// (sceClib*, sceKernelExitProcess, sceKernelCreateThread, ...).
    pub const SCE_LIB_KERNEL: u32 = 0xCAE9_ACE6;
    /// SceThreadmgr: the thread-manager primitives (sceKernelDelayThread, ...).
    pub const SCE_THREADMGR: u32 = 0x859A_24B1;
    /// SceIofilemgr: the file IO library (sceIoRead/Write/Close/Lseek32). Note the
    /// user-facing sceIoOpen/Lseek/Getstat/Mkdir/Remove live under SceLibKernel;
    /// dispatch is by func NID, so the split is only cosmetic.
    pub const SCE_IO_FILEMGR: u32 = 0xF2FF_276E;
    /// SceNgsUser: the NGS software synthesizer (voices, racks, patches).
    pub const SCE_NGS: u32 = 0xB015_98D9;
    /// SceAudio: the low-level PCM audio-output ports (sceAudioOut*).
    pub const SCE_AUDIO: u32 = 0x438B_B957;
    /// SceCoredump: the crash-handler registration (`sceCoredump*`).
    pub const SCE_COREDUMP: u32 = 0xA143_A77F;
    /// SceCoredumpNounlink: the user-data append the handler calls.
    pub const SCE_COREDUMP_NOUNLINK: u32 = 0x2646_E9D8;
    /// SceLiveAreaUtil: the title's own LiveArea gate (`sceLiveArea*`).
    pub const SCE_LIVEAREA_UTIL: u32 = 0x5303_CB07;
    /// ScePhotoExport: exporting images into the photo library.
    pub const SCE_PHOTO_EXPORT: u32 = 0x7916_6BD9;
    /// SceNpSnsFacebook: the Facebook share requests (`sceNpSnsFacebook*`).
    pub const SCE_NP_SNS_FACEBOOK: u32 = 0x1EF5_01B8;
    /// SceLibSsl: the TLS library (`sceSsl*`).
    pub const SCE_LIB_SSL: u32 = 0xCAF5_F2E9;
    /// SceLibJson: the JSON library (`sce::Json::*`).
    pub const SCE_LIB_JSON: u32 = 0x0854_B69C;
}

#[path = "graphics/gxm.rs"]
pub mod gxm;
#[path = "graphics/display.rs"]
pub mod display;
#[path = "input/ctrl.rs"]
pub mod ctrl;
#[path = "kernel/sysmem.rs"]
pub mod sysmem;
#[path = "kernel/coredump.rs"]
pub mod coredump;
#[path = "kernel/libkernel.rs"]
pub mod libkernel;
#[path = "kernel/fios2.rs"]
pub mod fios2;
#[path = "kernel/fiber.rs"]
pub mod fiber;
#[path = "kernel/dmac.rs"]
pub mod dmac;
#[path = "network/net.rs"]
pub mod net;
#[path = "network/rudp.rs"]
pub mod rudp;
#[path = "network/np_party.rs"]
pub mod np_party;
#[path = "network/http.rs"]
pub mod http;
#[path = "input/ime.rs"]
pub mod ime;
#[path = "network/np.rs"]
pub mod np;
#[path = "system/json.rs"]
pub mod json;
#[path = "system/livearea.rs"]
pub mod livearea;
#[path = "media/audioin.rs"]
pub mod audioin;
#[path = "media/pgf.rs"]
pub mod pgf;
#[path = "system/xml.rs"]
pub mod xml;
#[path = "kernel/dbg.rs"]
pub mod dbg;
#[path = "graphics/razor.rs"]
pub mod razor;
#[path = "kernel/processmgr.rs"]
pub mod processmgr;
#[path = "system/services.rs"]
pub mod services;
#[path = "kernel/lwsync.rs"]
pub mod lwsync;
#[path = "kernel/atomic.rs"]
pub mod atomic;
#[path = "kernel/threadmgr.rs"]
pub mod threadmgr;
#[path = "media/voice.rs"]
pub mod voice;
#[path = "media/pvf.rs"]
pub mod pvf;
#[path = "kernel/iofilemgr.rs"]
pub mod iofilemgr;
#[path = "kernel/sync.rs"]
pub mod sync;
#[path = "media/ngs.rs"]
pub mod ngs;
#[path = "media/audio.rs"]
pub mod audio;
#[path = "media/videodec.rs"]
pub mod videodec;
#[path = "media/avplayer.rs"]
pub mod avplayer;
#[path = "media/audiodec.rs"]
pub mod audiodec;
#[path = "media/audioenc.rs"]
pub mod audioenc;
#[path = "system/paf.rs"]
pub mod paf;

mod name;

pub use name::{name, UNKNOWN_NAME};
