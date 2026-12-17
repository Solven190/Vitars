/// System and online-service NIDs the boot path touches (SceSysmodule, SceNet,
/// SceNetCtl, SceHttp, SceSsl, SceNpManager, SceNpBasic, SceRtc, SceFios2, and the
/// libult object manager). Off-console these have no backing service, so they are
/// serviced as "initialized but offline": init succeeds, connection state reads as
/// disconnected, and callback registration succeeds without ever firing.
// SceSysmodule, public and internal modules alike: already linked in
// off-console, so load/unload/is-loaded share one lifecycle.
pub const SYSMODULE_IS_LOADED: u32 = 0x5309_9B7A;
pub const SYSMODULE_IS_LOADED_INTERNAL: u32 = 0x09A4_AF1D;
pub const SYSMODULE_LOAD_MODULE_INTERNAL: u32 = 0x2399_BF45;
pub const SYSMODULE_LOAD_MODULE_INTERNAL_WITH_ARG: u32 = 0xC3C2_6339;
pub const SYSMODULE_UNLOAD_MODULE_INTERNAL: u32 = 0xFF20_6B19;
pub const SYSMODULE_UNLOAD_MODULE_INTERNAL_WITH_ARG: u32 = 0xA2F4_0C4C;
// SceNet / SceNetCtl.
pub const NET_INIT: u32 = 0xEB03_E265;
pub const NET_CTL_INIT: u32 = 0x495C_A1DB;
/// `int sceNetGetMacAddress(SceNetEtherAddr *addr, int flags)` - see `services::netctl::net_get_mac_address`.
pub const NET_GET_MAC_ADDRESS: u32 = 0x06C0_5518;
pub const NET_CTL_INET_GET_STATE: u32 = 0x6D26_AC68;
pub const NET_CTL_INET_GET_INFO: u32 = 0xB26D_07F3;
pub const NET_CTL_INET_REGISTER_CALLBACK: u32 = 0xEAEE_6185;
pub const NET_CTL_CHECK_CALLBACK: u32 = 0xDFFC_3ED4;
// SceHttp / SceSsl.
pub const HTTP_INIT: u32 = 0x2149_26D9;
pub const SSL_INIT: u32 = 0x3C73_3316;
// SceNpManager / SceNpBasic.
pub const NP_INIT: u32 = 0x04D9_F484;
pub const NP_REGISTER_SERVICE_STATE_CALLBACK: u32 = 0x4423_9C35;
pub const NP_CHECK_CALLBACK: u32 = 0x3B0A_E9A9;
pub const NP_BASIC_INIT: u32 = 0xEFB9_1A99;
pub const NP_BASIC_REGISTER_HANDLER: u32 = 0x26E6_E048;
pub const NP_BASIC_CHECK_CALLBACK: u32 = 0x2014_6AEC;
pub const NP_BASIC_GET_FRIEND_LIST_ENTRY_COUNT: u32 = 0xDF41_F308;
// SceRtc.
pub const RTC_GET_CURRENT_CLOCK: u32 = 0x70FD_E8F1;
pub const RTC_GET_CURRENT_CLOCK_LOCAL_TIME: u32 = 0x0572_EDDC;
pub const RTC_GET_CURRENT_TICK: u32 = 0x23F7_9274;
/// `sceRtcGetAccumulativeTime`: the current tick returned as a 64-bit VALUE in r0:r1,
/// no pointer - the PSP-era form of `RTC_GET_CURRENT_TICK`, same unit and epoch.
pub const RTC_GET_ACCUMULATIVE_TIME: u32 = 0x258B_E8EC;
/// `sceRtcGetTickResolution`: ticks per second in the unit every other SceRtc
/// entry point speaks. Ours must agree with what `RTC_GET_CURRENT_TICK` writes.
pub const RTC_GET_TICK_RESOLUTION: u32 = 0x8113_13B3;
pub const RTC_GET_TICK: u32 = 0xF2B2_38E2;
pub const RTC_GET_TIME64_T: u32 = 0xC995_DE02;
/// `sceRtcGetTime_t`: the 32-bit `time_t` sibling of `RTC_GET_TIME64_T`.
pub const RTC_GET_TIME_T: u32 = 0x8DE6_FEB7;
/// `sceRtcGetWin32FileTime`: a broken-down time as a Windows FILETIME (100 ns units since
/// 1601-01-01 UTC).
pub const RTC_GET_WIN32_FILE_TIME: u32 = 0x8A95_E119;
pub const RTC_GET_CURRENT_NETWORK_TICK: u32 = 0xCDDD_25FE;
pub const RTC_SET_TICK: u32 = 0xCD89_F464;
pub const RTC_CONVERT_UTC_TO_LOCAL_TIME: u32 = 0x1282_C436;
pub const RTC_CONVERT_LOCAL_TIME_TO_UTC: u32 = 0x0A05_E201;
// Underscore SceRtc spellings, same signatures as the sce forms.
pub const RTC_GET_CURRENT_CLOCK_UNDERSCORE: u32 = 0x2494_7354;
pub const RTC_GET_CURRENT_CLOCK_LOCAL_TIME_UNDERSCORE: u32 = 0x41A6_C861;
pub const RTC_GET_CURRENT_TICK_UNDERSCORE: u32 = 0x247E_E33B;
pub const RTC_GET_CURRENT_NETWORK_TICK_UNDERSCORE: u32 = 0x06F7_34FE;
pub const RTC_CONVERT_UTC_TO_LOCAL_TIME_UNDERSCORE: u32 = 0x1E61_DDA4;
pub const RTC_CONVERT_LOCAL_TIME_TO_UTC_UNDERSCORE: u32 = 0x0FC8_AC41;
// The sceRtcTickAdd* family. The count is a 64-bit SceLong64 for the first four and a
// plain int for the rest - see `rtc_tick_add_fixed`, where that distinction is read.
pub const RTC_TICK_ADD_TICKS: u32 = 0x4559_E2DB;
pub const RTC_TICK_ADD_MICROSECONDS: u32 = 0xAE26_D920;
pub const RTC_TICK_ADD_SECONDS: u32 = 0x979A_FD79;
pub const RTC_TICK_ADD_MINUTES: u32 = 0x4C35_8871;
pub const RTC_TICK_ADD_HOURS: u32 = 0x6F19_3F55;
pub const RTC_TICK_ADD_DAYS: u32 = 0x58DE_3C70;
pub const RTC_TICK_ADD_WEEKS: u32 = 0xE713_C640;
pub const RTC_TICK_ADD_MONTHS: u32 = 0x6321_B4AA;
pub const RTC_TICK_ADD_YEARS: u32 = 0xDF6C_3E1B;
// SceMotion.
pub const MOTION_GET_STATE: u32 = 0xBDB3_2767;
// SceFios2 overlay + libult object manager.
pub const FIOS_OVERLAY_GET_LIST: u32 = 0x1DD8_08D1;
pub const FIOS_OVERLAY_THREAD_SET_DISABLED: u32 = 0x7032_1220;
pub const FIOS_OVERLAY_GET_RECOMMENDED_SCHEDULER: u32 = 0xF5C1_F928;
/// The rest of the user-side `...02` overlay calls: the same arguments and the same
/// `SceFiosOverlay` (0x258 bytes) as the kernel calls they front.
pub const FIOS_OVERLAY_ADD_FOR_PROCESS: u32 = 0x6C4B_E9CD;
pub const FIOS_OVERLAY_GET_INFO_FOR_PROCESS: u32 = 0xAB7B_4213;
pub const FIOS_OVERLAY_MODIFY_FOR_PROCESS: u32 = 0xCA38_8053;
pub const FIOS_OVERLAY_REMOVE_FOR_PROCESS: u32 = 0xE5D1_B6F5;
pub const FIOS_OVERLAY_RESOLVE_SYNC: u32 = 0x9C3A_AAF0;
pub const FIOS_OVERLAY_RESOLVE_WITH_RANGE_SYNC: u32 = 0x61C4_AAC4;
pub const FIOS_OVERLAY_THREAD_IS_DISABLED: u32 = 0x23B8_DB1D;
pub const ULOBJ_REGISTER_PROTOCOL_REVISION: u32 = 0x50F2_F2AA;
/// _sceUlobjMgrStopSupportingUserlevelObject: no registry here.
pub const ULOBJ_STOP_SUPPORTING_USERLEVEL_OBJECT: u32 = 0xEF09_284B;
/// sceSblQafManagerDeleteQafTokenForUser: the legacy QAF token delete
/// that FW 3.60 turned into a constant refusal.
pub const SBL_QAF_DELETE_TOKEN_FOR_USER: u32 = 0xD542_583F;
/// _sceErrorHistoryGetError: one error-history slot, empty here.
pub const ERROR_HISTORY_GET_ERROR: u32 = 0xF16D_F981;
/// _sceErrorHistoryUpdateSequenceInfo: no entry here to update.
pub const ERROR_HISTORY_UPDATE_SEQUENCE_INFO: u32 = 0x6FBE_4BDC;
/// _sceErrorHistoryClearError: clearing the empty history here.
pub const ERROR_HISTORY_CLEAR_ERROR: u32 = 0xC88F_479E;
/// _sceErrorHistorySetDefaultFormat: records the default network status here.
pub const ERROR_HISTORY_SET_DEFAULT_FORMAT: u32 = 0xB94D_AA2F;
/// sceLsdbClose: closing the shared AppDB connection, already closed here.
pub const LSDB_CLOSE: u32 = 0x8A28_8259;
/// sceLsdbIconLayoutClose: icon-layout close at open count zero here.
pub const LSDB_ICON_LAYOUT_CLOSE: u32 = 0xE05F_71CB;
/// sceLsdbParseVersion: exact NN.NN version-string parsing.
pub const LSDB_PARSE_VERSION: u32 = 0x19BA_5A0A;
/// sceLsdbParseVersion2: identical to sceLsdbParseVersion.
pub const LSDB_PARSE_VERSION2: u32 = 0x8717_2F61;
/// sceLsdbQueryContextTestAndClearFlag: detached context here.
pub const LSDB_QUERY_CONTEXT_TEST_AND_CLEAR_FLAG: u32 = 0x9249_13DF;
/// sceLsdbQueryContextEnd: detached cleanup, returns the context.
pub const LSDB_QUERY_CONTEXT_END: u32 = 0xE210_1B03;
/// sceLsdbQueryContextEnd2: identical cleanup to the first form.
pub const LSDB_QUERY_CONTEXT_END2: u32 = 0xD13C_E1CD;
/// sceLsdbAppDatabaseEnd: releases the wrapper token, returns it.
pub const LSDB_APP_DATABASE_END: u32 = 0x56D8_DCF0;
/// sceLsdbAppDatabaseEnd2: identical release to the first form.
pub const LSDB_APP_DATABASE_END2: u32 = 0x571A_CD2D;
/// sceLsdbQueryGetConfigInt64: detached context answers the default.
pub const LSDB_QUERY_GET_CONFIG_INT64: u32 = 0x61F1_7FDA;
/// sceLsdbGetConfigInt64FromDatabase: shared database closed here.
pub const LSDB_GET_CONFIG_INT64_FROM_DATABASE: u32 = 0x3358_7611;
/// sceLsdbSetContentRatingCallback: stores and returns the callback.
pub const LSDB_SET_CONTENT_RATING_CALLBACK: u32 = 0xAADC_DCFC;
/// sceLsdbGetLiveAreaActivityDisabled: ATTRIBUTE bit 15 absent here, answers 0.
pub const LSDB_GET_LIVEAREA_ACTIVITY_DISABLED: u32 = 0x85B7_A172;
/// sceLsdbGetLiveAreaPreviewDisabled: ATTRIBUTE bit 16 absent here, answers 0.
pub const LSDB_GET_LIVEAREA_PREVIEW_DISABLED: u32 = 0xC80B_07C3;
/// sceLsdbGetParentalLevel: PARENTAL_LEVEL absent here, answers -1.
pub const LSDB_GET_PARENTAL_LEVEL: u32 = 0x226B_12F7;
/// sceLsdbGetBootable: BOOTABLE absent here, answers -1.
pub const LSDB_GET_BOOTABLE: u32 = 0x46BF_2766;
/// sceLsdbGetExtendedMemoryMode: ATTRIBUTE absent here, answers 0.
pub const LSDB_GET_EXTENDED_MEMORY_MODE: u32 = 0x4315_3457;
/// sceLsdbGetType: no game_plugin interface here, answers 0.
pub const LSDB_GET_TYPE: u32 = 0xDEC3_58E4;
/// sceLsdbIsLiveAreaActivitySupported: type is never 1 here, answers 0.
pub const LSDB_IS_LIVEAREA_ACTIVITY_SUPPORTED: u32 = 0xF432_5AD0;
/// sceLsdbAppInfoExists: closed or detached database, answers 0.
pub const LSDB_APP_INFO_EXISTS: u32 = 0x76EC_65E3;
/// sceLsdbQueryAppInfoExists: closed or detached database, answers 0.
pub const LSDB_QUERY_APP_INFO_EXISTS: u32 = 0x9B5A_BE3E;
/// sceLsdbAppDatabaseBeginTransaction: database never open here, answers invalid handle.
pub const LSDB_APP_DATABASE_BEGIN_TRANSACTION: u32 = 0xC525_B99E;
/// sceLsdbAppDatabaseEndTransaction: database never open here, answers invalid handle.
pub const LSDB_APP_DATABASE_END_TRANSACTION: u32 = 0xF406_822E;
/// sceLsdbQueryContextOpen: shared AppDB never open here, answers invalid handle.
pub const LSDB_QUERY_CONTEXT_OPEN: u32 = 0xE90B_81CD;
/// sceLsdbNewEventDatabaseOpen: shared AppDB never open here, answers invalid handle.
pub const LSDB_NEW_EVENT_DATABASE_OPEN: u32 = 0x4C13_7FCC;
/// sceLsdbGetLiveAreaCompatibilityMode: no compatibility title here, answers the unspecified mode.
pub const LSDB_GET_LIVEAREA_COMPATIBILITY_MODE: u32 = 0xBE72_A404;
/// sceLsdbUnregisterAppInfoObserver: clears both observer fields, answers 0.
pub const LSDB_UNREGISTER_APP_INFO_OBSERVER: u32 = 0x5FCA_F61C;
/// sceLsdbLiveAreaFrameGetItem: indexed liveitem from a parsed frame, or NULL.
pub const LSDB_LIVEAREA_FRAME_GET_ITEM: u32 = 0x92D3_A2EA;
/// sceAVConfigMuteOn: turns mute on, answers 0.
pub const AVCONFIG_MUTE_ON: u32 = 0xA16F_1898;
/// sceSblQafManagerIsAllowKernelDebugForUser: QA flag unset here, answers 0.
pub const SBL_QAF_IS_ALLOW_KERNEL_DEBUG_FOR_USER: u32 = 0x11D3_0766;
/// sceSblQafMgrIsAllowAllDebugMenuDisplay: QA flag unset here, answers 0.
pub const SBL_QAF_IS_ALLOW_ALL_DEBUG_MENU_DISPLAY: u32 = 0x6684_3305;
/// sceSblQafMgrIsAllowForceUpdate: QA flag unset here, answers 0.
pub const SBL_QAF_IS_ALLOW_FORCE_UPDATE: u32 = 0x63F2_9BA0;
/// sceSblQafMgrIsAllowLimitedDebugMenuDisplay: QA flag unset here, answers 0.
pub const SBL_QAF_IS_ALLOW_LIMITED_DEBUG_MENU_DISPLAY: u32 = 0xC456_212D;
/// sceSblQafMgrIsAllowMinimumDebugMenuDisplay: QA flag unset here, answers 0.
pub const SBL_QAF_IS_ALLOW_MINIMUM_DEBUG_MENU_DISPLAY: u32 = 0xA156_BBD2;
/// sceSblQafMgrIsAllowNonQAPup: QA flag unset here, answers 0.
pub const SBL_QAF_IS_ALLOW_NON_QA_PUP: u32 = 0xB562_1615;
/// sceSblQafMgrIsAllowNpFullTest: QA flag unset here, answers 0.
pub const SBL_QAF_IS_ALLOW_NP_FULL_TEST: u32 = 0x7216_8C6E;
/// sceSblQafMgrIsAllowNpTest: QA flag unset here, answers 0.
pub const SBL_QAF_IS_ALLOW_NP_TEST: u32 = 0xA9EB_CBAC;
/// sceSblQafMgrIsAllowRemoteSysmoduleLoad: QA flag unset here, answers 0.
pub const SBL_QAF_IS_ALLOW_REMOTE_SYSMODULE_LOAD: u32 = 0xF45A_A706;
/// sceSblQafMgrIsAllowScreenShotAlways: QA flag unset here, answers 0.
pub const SBL_QAF_IS_ALLOW_SCREEN_SHOT_ALWAYS: u32 = 0xD22A_8731;
/// sceSblUsInformUpdateOngoing: no system-root callback here.
pub const SBL_US_INFORM_UPDATE_ONGOING: u32 = 0xD0CB_50AC;
/// sceShaccCgReleaseCompiler: no compiler exists here.
pub const SHACCCG_RELEASE_COMPILER: u32 = 0x95F5_7A23;
/// sceCompatIsPocketStationTitle: Vita title here, never PocketStation.
pub const COMPAT_IS_POCKET_STATION_TITLE: u32 = 0x7DCF_BCCE;
// SceAppUtil: app utility init + system parameters (language, button assign, ...).
pub const APPUTIL_INIT: u32 = 0xDAFF_E671;
pub const APPUTIL_SYSTEM_PARAM_GET_INT: u32 = 0x5DFB_9CA0;
pub const APPUTIL_APP_PARAM_GET_INT: u32 = 0xCD7F_D67A;
pub const LIVE_AREA_GET_STATUS: u32 = 0x7FE5_B83F;
pub const LIVE_AREA_UPDATE_FRAME_ASYNC: u32 = 0xD330_285D;
/// The synchronous spelling of the tile update - same no-op off-console.
pub const LIVE_AREA_UPDATE_FRAME_SYNC: u32 = 0xCFCE_DE95;
pub const APPUTIL_DRM_OPEN: u32 = 0x2DB7_BE3B;
pub const APPUTIL_DRM_CLOSE: u32 = 0x6A14_0498;
pub const APPUTIL_SAVEDATA_SLOT_GET_PARAM: u32 = 0x93F0_D89F;
pub const APPUTIL_SAVEDATA_SLOT_CREATE: u32 = 0x7E8F_E96A;
pub const APPUTIL_SAVEDATA_SLOT_SET_PARAM: u32 = 0x9863_0136;
pub const APPUTIL_SAVEDATA_SLOT_DELETE: u32 = 0x266A_7646;
/// `sceAppUtilSaveDataSlotSearch`: find existing (or empty) save slots in a range.
pub const APPUTIL_SAVEDATA_SLOT_SEARCH: u32 = 0xE605_7A85;
pub const APPUTIL_SAVEDATA_DATA_SAVE: u32 = 0x6076_47BA;
pub const APPUTIL_SAVE_SAFE_MEMORY: u32 = 0x9D8A_C677;
pub const APPUTIL_LOAD_SAFE_MEMORY: u32 = 0x3424_D772;
pub const APPUTIL_SAVEDATA_DATA_REMOVE: u32 = 0xD1C6_AB8E;
pub const APPUTIL_SAVEDATA_GET_QUOTA: u32 = 0xC560_E716;
pub const APPUTIL_RECEIVE_APP_EVENT: u32 = 0xEE0D_BED9;
pub const APPUTIL_APP_EVENT_PARSE_NEAR_GIFT: u32 = 0x7738_0601;
pub const APPUTIL_APP_EVENT_PARSE_NP_BASIC_JOINABLE_PRESENCE: u32 = 0x28C7_D4F6;
pub const APPUTIL_APP_EVENT_PARSE_NP_INVITE_MESSAGE: u32 = 0xA249_6814;
pub const APPUTIL_APP_EVENT_PARSE_LIVE_AREA: u32 = 0x0F4E_E55F;
pub const APPUTIL_APP_EVENT_PARSE_NP_APP_DATA_MESSAGE: u32 = 0x6BED_9B58;
pub const APPUTIL_APP_EVENT_PARSE_SCREENSHOT_NOTIFICATION: u32 = 0x2AF4_2D6A;
/// `sceAppUtilPspSaveDataLoad`: import a PSP savedata into the title. NID from
/// `db/360/SceAppUtil.yml`; the prototype is unpublished, so the handler takes
/// only the one argument the call site shows and reads nothing through it.
pub const APPUTIL_PSP_SAVE_DATA_LOAD: u32 = 0x7402_C6EA;
/// `sceAppUtilPhotoMount` / `sceAppUtilPhotoUmount`: mount and unmount the photo
/// library as `photo0:`, and the music and cache mounts beside them. NIDs from
/// `db/360/SceAppUtil.yml`; all six take no arguments (`psp2/apputil.h`).
pub const APPUTIL_PHOTO_MOUNT: u32 = 0xEE85_804D;
pub const APPUTIL_PHOTO_UMOUNT: u32 = 0x9651_B941;
pub const APPUTIL_MUSIC_MOUNT: u32 = 0xB5ED_CBFF;
pub const APPUTIL_MUSIC_UMOUNT: u32 = 0xA7FE_1BF7;
pub const APPUTIL_CACHE_MOUNT: u32 = 0x0AA5_6143;
pub const APPUTIL_CACHE_UMOUNT: u32 = 0x72D2_6BF4;
// SceNetCtl async results, SceAppMgr, SceRtc, SceMotion, and the one-call services.
pub const NET_CTL_INET_GET_RESULT: u32 = 0x6B20_EC02;
pub const NET_CTL_ADHOC_GET_RESULT: u32 = 0x7AE0_ED19;
pub const APPMGR_LOAD_EXEC: u32 = 0xE677_4ABC;
// Underscore spelling, with opt_param that must be null and a required opt.
pub const APPMGR_LOAD_EXEC_UNDERSCORE: u32 = 0xDC2F_23E0;
pub const APPMGR_RECEIVE_SYSTEM_EVENT: u32 = 0x10B5_765F;
// Underscore spellings, same signatures as the sce forms.
pub const APPMGR_RECEIVE_SYSTEM_EVENT_UNDERSCORE: u32 = 0x7240_375B;
pub const RTC_SET_TIME64_T: u32 = 0xA6C3_6B6A;
pub const MOTION_SET_DEADBAND: u32 = 0x917E_A390;
pub const MOTION_SET_ANGLE_THRESHOLD: u32 = 0xDACB_2A41;
pub const MOTION_GET_ANGLE_THRESHOLD: u32 = 0x499B_6C87;
/// SceAppMgr's memory budget report.
pub const APP_MGR_GET_BUDGET_INFO: u32 = 0x5F00_F261;
/// SceSharedFb: the shell's framebuffer, which a system-mode homebrew draws into
/// directly instead of owning display buffers of its own.
pub const SHARED_FB_OPEN: u32 = 0xB358_E1B6;
pub const SHARED_FB_CLOSE: u32 = 0x33DA_3428;
pub const SHARED_FB_BEGIN: u32 = 0x7206_7C6B;
pub const SHARED_FB_END: u32 = 0xFC5A_62B6;
pub const SHARED_FB_GET_INFO: u32 = 0x8199_54FB;
pub const MOTION_SET_TILT_CORRECTION: u32 = 0xAF09_FCDB;
pub const MOTION_GET_DEADBAND: u32 = 0x112E_0EAE;
pub const MOTION_GET_TILT_CORRECTION: u32 = 0xC165_2201;
pub const MOTION_ROTATE_YAW: u32 = 0x20F0_0078;
/// `sceRtcGetDayOfWeek` and the RFC 3339 formatter (local time - which is UTC here).
pub const RTC_GET_DAY_OF_WEEK: u32 = 0x2F35_31EB;
pub const RTC_FORMAT_RFC3339_LOCAL_TIME: u32 = 0x7422_50A9;
/// The rest of the SceRtcUser calendar arithmetic: each a pure function of its
/// arguments over the same proleptic-Gregorian construction as the members above.
pub const RTC_FORMAT_RFC3339: u32 = 0xCCEA_2B54;
/// `sceRtcFormatRFC2822LocalTime`: the same tick, as an RFC 2822 (mail) date in local time.
pub const RTC_FORMAT_RFC2822_LOCAL_TIME: u32 = 0x42CA_8EB5;
/// `sceRtcFormatRFC2822`: the same mail date at a caller-named zone offset.
pub const RTC_FORMAT_RFC2822: u32 = 0x147F_2138;
pub const RTC_GET_DAYS_IN_MONTH: u32 = 0x49EB_4556;
pub const RTC_IS_LEAP_YEAR: u32 = 0xF17F_D8B5;
pub const RTC_CHECK_VALID: u32 = 0xD762_2935;
pub const RTC_COMPARE_TICK: u32 = 0xC738_5158;
pub const RTC_SET_TIME_T: u32 = 0x3A33_2F81;
pub const RTC_SET_WIN32_FILE_TIME: u32 = 0xA79A_8846;
pub const RTC_GET_DOS_TIME: u32 = 0x92AB_EBAF;
pub const RTC_SET_DOS_TIME: u32 = 0xF8B2_2B07;
/// `sceAppMgrAcquireBgmPort`: claim the shared background-music port.
pub const APPMGR_ACQUIRE_BGM_PORT: u32 = 0xAFCE_AB96;
/// `sceAppMgrReleaseBgmPort`: give it back. The pair has to exist together - a title
/// that acquires on one screen and releases on the next would hard-fail at the
/// release having been told the acquire worked.
pub const APPMGR_RELEASE_BGM_PORT: u32 = 0xF371_7E37;
/// `_sceRazorCpuWriteFiberUltPkt`: a marker packet for the CPU profiler.
pub const RAZOR_CPU_WRITE_FIBER_ULT_PKT: u32 = 0x409D_966A;
/// SceUlobjDbg, the ULT object debugger. Unnamed on the henkaku wiki's NID list; the
/// ROLES are read off the two call sites in `libult.suprx`, which is the only module
/// that imports them - see the dispatch group. Registration and its counterpart.
pub const ULOBJ_DBG_REGISTER: u32 = 0xD7F0_F610;
pub const ULOBJ_DBG_UNREGISTER: u32 = 0xF9C0_F5DA;
pub const SHUTTER_SOUND_PLAY: u32 = 0x7FFB_6D79;
pub const PHOTO_EXPORT_FROM_DATA: u32 = 0x7051_2321;
/// `scePhotoExportFromFile`: export the image at a guest path into the photo library.
pub const PHOTO_EXPORT_FROM_FILE: u32 = 0x84FD_9FC5;
/// `scePhotoExportIsAvailableFromFile`: whether the file at a guest path can be exported.
pub const PHOTO_EXPORT_IS_AVAILABLE_FROM_FILE: u32 = 0x5655_F971;
/// `scePhotoExportIsAvailableFromData`: whether an in-memory image can be exported.
pub const PHOTO_EXPORT_IS_AVAILABLE_FROM_DATA: u32 = 0xE6E6_AFD5;
// SceNp: service state, the friend/presence surface, lookup requests and the
// authentication (ticket / entitlement) surface. All modelled OFFLINE.
pub const NP_GET_SERVICE_STATE: u32 = 0x5406_0DF6;
pub const NP_ACTIVITY_POST_STATUS: u32 = 0xBC7F_DC77;
pub const NP_BASIC_UNREGISTER_HANDLER: u32 = 0x050A_E072;
pub const NP_BASIC_SET_IN_GAME_PRESENCE: u32 = 0x51D7_5562;
pub const NP_BASIC_GET_GAME_JOINING_PRESENCE: u32 = 0x8632_49CB;
pub const NP_BASIC_GET_FRIEND_LIST_ENTRIES: u32 = 0xFF07_E787;
pub const NP_LOOKUP_CREATE_TITLE_CTX: u32 = 0x5110_E17E;
pub const NP_LOOKUP_DELETE_REQUEST: u32 = 0x8B60_8BF6;
pub const NP_LOOKUP_USER_PROFILE_ASYNC: u32 = 0xE528_5E0F;
pub const NP_LOOKUP_POLL_ASYNC: u32 = 0xFCDB_A234;
pub const NP_AUTH_CREATE_START_REQUEST: u32 = 0xED42_079F;
pub const NP_AUTH_DESTROY_REQUEST: u32 = 0x14FC_18AF;
pub const NP_AUTH_GET_TICKET: u32 = 0x5960_8D1C;
pub const NP_AUTH_GET_TICKET_PARAM: u32 = 0xC1E2_3E01;
pub const NP_AUTH_GET_ENTITLEMENT_BY_ID: u32 = 0xF938_42F0;
pub const NP_AUTH_GET_ENTITLEMENT_ID_LIST: u32 = 0x3377_CD37;
// SceAppMgr: app-lifecycle state poll (system/app event counts, overlay flag).
pub const APP_MGR_GET_APP_STATE: u32 = 0x5E86_319A;
pub const APP_MGR_GET_APP_STATE_DOUBLE_UNDERSCORE: u32 = 0x210C_0046;
pub const APP_MGR_IS_GAME_PROGRAM: u32 = 0xFFF8_F7F0;
/// `sceAppMgrSetNetworkDisconnectionWarningDialogState`: whether the system may warn
/// when the network drops during this title.
pub const APP_MGR_SET_NETWORK_DISCONNECTION_WARNING_DIALOG_STATE: u32 = 0xE352_B29C;
// Underscore spelling, with a trailing opt_param that must be null.
pub const APP_MGR_SET_NETWORK_DISCONNECTION_WARNING_DIALOG_STATE_UNDERSCORE: u32 = 0xD4B0_CDB4;
// SceNpScore / SceNpManager: online leaderboards and account identity.
pub const NP_SCORE_INIT: u32 = 0x0433_069F;
pub const NP_SCORE_TERM: u32 = 0x2050_F98F;
pub const NP_SCORE_CREATE_TITLE_CTX: u32 = 0x5685_F225;
pub const NP_MANAGER_GET_NP_ID: u32 = 0x3C94_B4B4;
pub const NP_MANAGER_GET_ACCOUNT_REGION: u32 = 0xFE83_5967;
pub const NP_MANAGER_GET_CONTENT_RATING_FLAG: u32 = 0xAF00_73B2;
pub const NP_MANAGER_GET_CHAT_RESTRICTION_FLAG: u32 = 0x60C5_75B1;
// SceNpUtility: online player lookup (NP id -> profile). No PSN session off-console.
pub const NP_LOOKUP_CREATE_REQUEST: u32 = 0x9E42_E922;
// SceNpMessage: server message sync - unreachable off-console (signed out).
pub const NP_MESSAGE_SYNC_MESSAGE: u32 = 0x35BE_21C5;
// SceNpTus: title user storage (online cloud stats) request - no session off-console.
pub const NP_TUS_CREATE_REQUEST: u32 = 0x99DC_7420;
// SceNpCommerce2: PS Store content check - store unreachable off-console (signed out).
pub const NP_COMMERCE2_START_EMPTY_STORE_CHECK: u32 = 0x7132_EAA5;
// The async store request's result poll - offline the request failed to reach the
// server, so the poll reports the signed-out failure and the store check concludes.
pub const NP_COMMERCE2_CREATE_SESSION_GET_RESULT: u32 = 0xAEE8_D3DF;
pub const NP_COMMERCE2_CREATE_CTX: u32 = 0x123E_55F4;
pub const NP_COMMERCE2_CREATE_SESSION_CREATE_REQ: u32 = 0xFDB3_9774;
pub const NP_COMMERCE2_CREATE_SESSION_START: u32 = 0xBBDD_F866;
// SceCommonDialog: the per-frame pump plus each dialog family's
// Init/GetStatus/GetResult/Term lifecycle (see `services::common_dialog::dialog_*`).
pub const COMMON_DIALOG_UPDATE: u32 = 0x9053_0F2F;
pub const MSG_DIALOG_INIT: u32 = 0x755F_F270;
pub const MSG_DIALOG_GET_STATUS: u32 = 0x4107_019E;
pub const MSG_DIALOG_GET_RESULT: u32 = 0xBB3B_FC89;
pub const MSG_DIALOG_TERM: u32 = 0x81AC_F695;
/// `sceMsgDialogClose`: dismiss a running message dialog from the title's own side.
pub const MSG_DIALOG_CLOSE: u32 = 0xC296_D396;
pub const NP_PROFILE_DIALOG_INIT: u32 = 0x5E0A_FDF8;
pub const NP_PROFILE_DIALOG_GET_STATUS: u32 = 0xFDFE_6042;
pub const NP_PROFILE_DIALOG_GET_RESULT: u32 = 0x749C_AFFC;
pub const NP_PROFILE_DIALOG_ABORT: u32 = 0x2B02_BE3F;
pub const NP_PROFILE_DIALOG_TERM: u32 = 0x04B6_3D6F;
pub const PHOTO_IMPORT_DIALOG_INIT: u32 = 0x73EE_7C9C;
pub const PHOTO_IMPORT_DIALOG_GET_STATUS: u32 = 0x0322_06D8;
pub const PHOTO_IMPORT_DIALOG_GET_RESULT: u32 = 0xD855_414C;
pub const PHOTO_IMPORT_DIALOG_ABORT: u32 = 0x4B12_5581;
pub const PHOTO_IMPORT_DIALOG_TERM: u32 = 0x7FE5_BD77;
pub const PHOTO_REVIEW_DIALOG_INIT: u32 = 0xCD99_0375;
pub const PHOTO_REVIEW_DIALOG_GET_STATUS: u32 = 0xF4F6_00CA;
pub const PHOTO_REVIEW_DIALOG_GET_RESULT: u32 = 0xFFA3_5858;
pub const PHOTO_REVIEW_DIALOG_ABORT: u32 = 0x74FF_2A8B;
pub const PHOTO_REVIEW_DIALOG_TERM: u32 = 0xC700_B2DF;
/// `sceCameraImportDialog{Init,GetStatus,GetResult,Abort,Term}`: a football title opens the
/// camera picker at boot to offer a face capture.
pub const CAMERA_IMPORT_DIALOG_INIT: u32 = 0xE525_BDB0;
pub const CAMERA_IMPORT_DIALOG_GET_STATUS: u32 = 0x86AE_7314;
pub const CAMERA_IMPORT_DIALOG_GET_RESULT: u32 = 0x7B33_9AA2;
pub const CAMERA_IMPORT_DIALOG_ABORT: u32 = 0x8852_B9A4;
pub const CAMERA_IMPORT_DIALOG_TERM: u32 = 0x8ED0_C83C;
pub const NET_CHECK_DIALOG_INIT: u32 = 0xA38A_4A0D;
pub const NET_CHECK_DIALOG_GET_STATUS: u32 = 0x8027_292A;
pub const NET_CHECK_DIALOG_GET_RESULT: u32 = 0xB05F_CE9E;
pub const NET_CHECK_DIALOG_TERM: u32 = 0x8BE5_1C15;
pub const SAVEDATA_DIALOG_INIT: u32 = 0xBF52_48FA;
pub const SAVEDATA_DIALOG_GET_STATUS: u32 = 0x6E25_8046;
pub const SAVEDATA_DIALOG_GET_SUB_STATUS: u32 = 0xBA05_42CA;
pub const SAVEDATA_DIALOG_GET_RESULT: u32 = 0xB2FF_576E;
pub const SAVEDATA_DIALOG_CONTINUE: u32 = 0x1919_2C8B;
pub const SAVEDATA_DIALOG_FINISH: u32 = 0x6C49_924B;
pub const SAVEDATA_DIALOG_SUB_CLOSE: u32 = 0x415D_6068;
pub const SAVEDATA_DIALOG_TERM: u32 = 0x2192_A10A;
pub const NP_MESSAGE_DIALOG_INIT: u32 = 0x4535_A358;
pub const NP_MESSAGE_DIALOG_GET_STATUS: u32 = 0x2A0D_060F;
pub const NP_MESSAGE_DIALOG_GET_RESULT: u32 = 0x7EC9_5C61;
pub const NP_MESSAGE_DIALOG_ABORT: u32 = 0x47AB_6D04;
pub const NP_MESSAGE_DIALOG_TERM: u32 = 0x7AB5_0F63;
pub const MSG_DIALOG_ABORT: u32 = 0x0CC6_6115;
// SceIme: the on-screen keyboard dialog.
pub const IME_DIALOG_INIT: u32 = 0x1E70_43BF;
pub const IME_DIALOG_GET_STATUS: u32 = 0xCF04_31FD;
pub const IME_DIALOG_GET_RESULT: u32 = 0x2EB3_D046;
pub const IME_DIALOG_ABORT: u32 = 0x594A_220E;
pub const IME_DIALOG_TERM: u32 = 0x838A_3AF4;
pub const NP_TROPHY_SETUP_DIALOG_INIT: u32 = 0x9E2C_02C9;
pub const NP_TROPHY_SETUP_DIALOG_GET_STATUS: u32 = 0xC3A5_9547;
pub const NP_TROPHY_SETUP_DIALOG_TERM: u32 = 0xA810_82DD;
pub const STORE_CHECKOUT_DIALOG_INIT: u32 = 0x52EC_D8A5;
pub const STORE_CHECKOUT_DIALOG_GET_STATUS: u32 = 0x7004_BB2E;
pub const STORE_CHECKOUT_DIALOG_GET_RESULT: u32 = 0x07ED_1E26;
pub const STORE_CHECKOUT_DIALOG_TERM: u32 = 0xB787_F4B0;
pub const NP_SNS_FACEBOOK_DIALOG_INIT: u32 = 0x6821_F09B;
pub const NP_SNS_FACEBOOK_DIALOG_GET_STATUS: u32 = 0x1476_50E8;
pub const NP_SNS_FACEBOOK_DIALOG_GET_RESULT_LONG_TOKEN: u32 = 0xA868_2304;
/// SceTwDialog: the Twitter share dialog, the same lifecycle as the other
/// common-dialog families (see `services::common_dialog::DialogFamily::TwDialog`).
pub const TW_DIALOG_INIT: u32 = 0x93E5_1B04;
pub const TW_DIALOG_GET_STATUS: u32 = 0xD5A6_B473;
pub const TW_DIALOG_GET_RESULT: u32 = 0x87F3_F43E;
pub const TW_DIALOG_ABORT: u32 = 0x9BEB_B77B;
pub const TW_DIALOG_TERM: u32 = 0x2702_905B;
/// `sceGameCustomDataDialog{Init,GetStatus,GetResult,Term}`: the game-custom-data
/// dialog (see `services::common_dialog::DialogFamily::GameCustomData`).
pub const GAME_CUSTOM_DATA_DIALOG_INIT: u32 = 0x23C9_840E;
pub const GAME_CUSTOM_DATA_DIALOG_GET_STATUS: u32 = 0x114F_831A;
pub const GAME_CUSTOM_DATA_DIALOG_GET_RESULT: u32 = 0xC2B3_9806;
pub const GAME_CUSTOM_DATA_DIALOG_TERM: u32 = 0xE183_B9F3;
/// `sceInvitationDialog{Init,GetStatus,GetResult,Term}`: the invitation dialog
/// (see `services::common_dialog::DialogFamily::Invitation`).
pub const INVITATION_DIALOG_INIT: u32 = 0x8723_A5F2;
pub const INVITATION_DIALOG_GET_STATUS: u32 = 0x5B73_5F60;
pub const INVITATION_DIALOG_GET_RESULT: u32 = 0xEA14_FB1E;
pub const INVITATION_DIALOG_TERM: u32 = 0x4136_382C;
/// The rest of the common-dialog lifecycle: progress-bar updates on an open message or
/// save-data dialog (nothing is drawn, so they succeed), and the aborts/terms that close
/// a family the way its own Term does.
pub const MSG_DIALOG_PROGRESS_BAR_INC: u32 = 0x7BE0_E08B;
pub const MSG_DIALOG_PROGRESS_BAR_SET_MSG: u32 = 0x0150_A451;
pub const MSG_DIALOG_PROGRESS_BAR_SET_VALUE: u32 = 0x9CDA_5E0D;
pub const SAVEDATA_DIALOG_PROGRESS_BAR_INC: u32 = 0xBDE0_0A83;
pub const SAVEDATA_DIALOG_PROGRESS_BAR_SET_VALUE: u32 = 0x5C32_2D1E;
pub const NET_CHECK_DIALOG_ABORT: u32 = 0x2D8E_DF09;
pub const NP_FRIEND_LIST_DIALOG_ABORT: u32 = 0x58FA_2062;
pub const NP_SNS_FACEBOOK_DIALOG_ABORT: u32 = 0x7E22_AD33;
pub const NP_SNS_FACEBOOK_DIALOG_TERM: u32 = 0xDE1F_3928;
pub const NP_TROPHY_SETUP_DIALOG_ABORT: u32 = 0xDC34_6979;
// SceTouch.
pub const TOUCH_SET_SAMPLING_STATE: u32 = 0x1B9C_5D14;
pub const TOUCH_GET_SAMPLING_STATE: u32 = 0x2653_1526;
pub const TOUCH_READ: u32 = 0x169A_1D58;
pub const TOUCH_PEEK: u32 = 0xFF08_2DF0;
pub const TOUCH_GET_PANEL_INFO: u32 = 0x10A2_CA25;
pub const TOUCH_ENABLE_TOUCH_FORCE: u32 = 0xB183_70C2;
pub const TOUCH_DISABLE_TOUCH_FORCE: u32 = 0x4119_4411;
// SceCamera: the two hardware cameras. Modelled as NOT PRESENT (see `vita::camera`);
// the prototypes and this NID set are published in `psp2/camera.h`.
pub const CAMERA_OPEN: u32 = 0xA462_F801;
pub const CAMERA_CLOSE: u32 = 0xCD6E_1CFC;
pub const CAMERA_START: u32 = 0xA8FE_AE35;
pub const CAMERA_STOP: u32 = 0x1DD9_C9CE;
pub const CAMERA_READ: u32 = 0x79B5_C2DE;
pub const CAMERA_GET_REVERSE: u32 = 0x44F6_043F;
pub const CAMERA_SET_REVERSE: u32 = 0x1175_F477;
pub const CAMERA_SET_BACKLIGHT: u32 = 0xAE07_1044;
pub const CAMERA_SET_WHITE_BALANCE: u32 = 0x4D45_14AC;
pub const CAMERA_IS_ACTIVE: u32 = 0x103A_75B8;
pub const CAMERA_GET_ANTI_FLICKER: u32 = 0x9FDA_CB99;
pub const CAMERA_GET_AUTO_CONTROL_HOLD: u32 = 0x06A2_1BBB;
pub const CAMERA_GET_BACKLIGHT: u32 = 0x8DD1_292B;
pub const CAMERA_GET_BRIGHTNESS: u32 = 0x85D5_951D;
pub const CAMERA_GET_CONTRAST: u32 = 0x8FBE_84BE;
pub const CAMERA_GET_DEVICE_LOCATION: u32 = 0x274E_F751;
pub const CAMERA_GET_EV: u32 = 0x8B5E_6147;
pub const CAMERA_GET_EFFECT: u32 = 0x7E8E_F3B2;
pub const CAMERA_GET_EXPOSURE_CEILING: u32 = 0x5FA5_B1BB;
pub const CAMERA_GET_GAIN: u32 = 0x2C36_D6F3;
pub const CAMERA_GET_ISO: u32 = 0x4EBD_5C68;
pub const CAMERA_GET_IMAGE_QUALITY: u32 = 0xE2AC_7BCE;
pub const CAMERA_GET_NIGHTMODE: u32 = 0x12B6_FF26;
pub const CAMERA_GET_NOISE_REDUCTION: u32 = 0xFEB9_9ACC;
pub const CAMERA_GET_SATURATION: u32 = 0x624F_7653;
pub const CAMERA_GET_SHARPNESS: u32 = 0xAA72_C3DC;
pub const CAMERA_GET_SHARPNESS_OFF: u32 = 0x34CC_AF85;
pub const CAMERA_GET_WHITE_BALANCE: u32 = 0xDBFF_A1DA;
pub const CAMERA_GET_ZOOM: u32 = 0x06D3_816C;
pub const CAMERA_SET_ANTI_FLICKER: u32 = 0xE312_958A;
pub const CAMERA_SET_AUTO_CONTROL_HOLD: u32 = 0x3A0D_ABBD;
pub const CAMERA_SET_BRIGHTNESS: u32 = 0x98D7_1588;
pub const CAMERA_SET_CONTRAST: u32 = 0x06FB_2900;
pub const CAMERA_SET_EV: u32 = 0x62AF_F0B8;
pub const CAMERA_SET_EFFECT: u32 = 0xE9D2_CFB1;
pub const CAMERA_SET_EXPOSURE_CEILING: u32 = 0x04F3_4BEE;
pub const CAMERA_SET_GAIN: u32 = 0xE65C_FE86;
pub const CAMERA_SET_ISO: u32 = 0x3CF6_30A1;
pub const CAMERA_SET_IMAGE_QUALITY: u32 = 0x75C4_300B;
pub const CAMERA_SET_NIGHTMODE: u32 = 0x3F26_233E;
pub const CAMERA_SET_NOISE_REDUCTION: u32 = 0xF9B7_9556;
pub const CAMERA_SET_SATURATION: u32 = 0xF9F7_CA3D;
pub const CAMERA_SET_SHARPNESS: u32 = 0xD1A5_BB0B;
pub const CAMERA_SET_SHARPNESS_OFF: u32 = 0x4B54_05C8;
pub const CAMERA_SET_ZOOM: u32 = 0xF746_4216;
// SceLibLocation: the positioning service, backed by the HOST's own location
// provider (see `vita::location`) - absent on every native host so far.
// Prototypes: `psp2/location.h`; NIDs: `db/360/SceLibLocation.yml`.
// The callback START entry points and SetGpsEmulationFile are deliberately
// absent - see the module docs. The stop pair answers not-running.
pub const LOCATION_OPEN: u32 = 0xDD27_1661;
pub const LOCATION_CLOSE: u32 = 0x14FE_76E8;
pub const LOCATION_STOP_LOCATION_CALLBACK: u32 = 0xED37_8700;
pub const LOCATION_STOP_HEADING_CALLBACK: u32 = 0x92E5_3F94;
pub const LOCATION_REOPEN: u32 = 0xB1F5_5065;
pub const LOCATION_GET_METHOD: u32 = 0x188C_E004;
pub const LOCATION_CONFIRM: u32 = 0xC895_E567;
pub const LOCATION_CONFIRM_GET_STATUS: u32 = 0x730F_F842;
pub const LOCATION_CONFIRM_GET_RESULT: u32 = 0xFF01_6C13;
pub const LOCATION_CONFIRM_ABORT: u32 = 0xE3CB_F875;
pub const LOCATION_GET_LOCATION: u32 = 0x15BC_27C8;
pub const LOCATION_GET_LOCATION_WITH_TIMEOUT: u32 = 0x16F4_1ED0;
pub const LOCATION_CANCEL_GET_LOCATION: u32 = 0x7150_3251;
pub const LOCATION_GET_HEADING: u32 = 0x4E9E_5ED9;
pub const LOCATION_GET_PERMISSION: u32 = 0x4826_22C6;
pub const LOCATION_DENY_APPLICATION: u32 = 0x8AAF_3FBD;
// LOCATION_INIT is declared further down, with the device-service inits it was
// first grouped with. It keeps its original home so this block stays additive.
pub const LOCATION_TERM: u32 = 0x1E80_199A;
pub const LOCATION_SET_THREAD_PARAMETER: u32 = 0xAA02_6B53;
// SceJpegEnc: the hardware JPEG encoder. Setup only - see `vita::jpegenc` for why
// Encode/Csc are deliberately left unimplemented. Prototypes: `psp2/jpegenc.h`.
pub const JPEGENC_GET_CONTEXT_SIZE: u32 = 0x2B55_844D;
pub const JPEGENC_INIT: u32 = 0x88DA_92B4;
/// `sceJpegEncoderInitWithParam(context, const SceJpegEncoderInitParam *)` - `Init` with its
/// arguments in a 0x1C-byte struct.
pub const JPEGENC_INIT_WITH_PARAM: u32 = 0x2E8F_E45D;
/// `sceJpegEncoderSetHeaderMode(context, int mode)`.
pub const JPEGENC_SET_HEADER_MODE: u32 = 0x2F58_B12C;
pub const JPEGENC_END: u32 = 0xC87A_A849;
pub const JPEGENC_SET_OUTPUT_ADDR: u32 = 0x25D5_2D97;
pub const JPEGENC_SET_COMPRESSION_RATIO: u32 = 0xB2B8_28EC;
pub const JPEGENC_SET_VALID_REGION: u32 = 0x9511_F3BC;
pub const JPEGENC_CSC: u32 = 0x824A_7D4F;
/// `sceJpegArmEncoderInit(context, width, height, format, out, size)`.
pub const JPEGENCARM_INIT: u32 = 0x8C23_875A;
/// `sceJpegArmEncoderSetHeaderMode(context, mode)`: the ARM encoder's header mode.
pub const JPEGENCARM_SET_HEADER_MODE: u32 = 0x6D24_A669;
/// `sceJpegArmEncoderSetCompressionRatio(context, ratio)`: the ARM encoder's ratio.
pub const JPEGENCARM_SET_COMPRESSION_RATIO: u32 = 0x32B8_E159;
pub const JPEGENC_ENCODE: u32 = 0xC60D_E94C;
// SceJpeg: MJPEG decoder lifecycle only - see `vita::jpeg`.
pub const JPEG_INIT_MJPEG: u32 = 0xB030_773B;
pub const JPEG_INIT_MJPEG_WITH_PARAM: u32 = 0x5181_63A7;
pub const JPEG_FINISH_MJPEG: u32 = 0x6284_2598;
/// `sceJpegGetOutputInfo(jpegData, jpegSize, format, mode, out)`. The DECODE half of
/// SceJpegUser: prototypes from vitasdk `psp2/jpeg.h`, NIDs from the henkaku wiki's
/// `SceAvcodecUser` export list. See `vita::jpeg`.
pub const JPEG_GET_OUTPUT_INFO: u32 = 0x353B_A9B0;
/// `sceJpegDecodeMJpegYCbCr(jpegData, jpegSize, mode, out, outSize, work, workSize)`.
pub const JPEG_DECODE_MJPEG_YCBCR: u32 = 0x2A76_9BD8;
/// `sceJpegMJpegCsc(rgba, yuv, yuvSize, imageWidth, format, sampling)`.
pub const JPEG_MJPEG_CSC: u32 = 0xC238_0E3A;
/// `sceJpegCsc(...)`: the non-MJpeg twin, with no published prototype - see `vita::jpeg`.
pub const JPEG_CSC: u32 = 0x6263_AEC2;
/// `sceJpegDecodeMJpeg(jpeg, jpegSize, rgba, rgbaSize, mode, temp, tempSize, coef,
/// coefSize)`: straight to RGBA. No local prototype - read from its call site; see
/// `vita::jpeg::decode_mjpeg`.
pub const JPEG_DECODE_MJPEG: u32 = 0x6215_B095;
// SceSystemGesture: gesture recognition layered on top of the touch panels. The NID
// db names these; vitasdk ships no header for the library, so the prototypes and
// layouts come from the clean-room fact sheet (a third-party declaration of the SDK's
// public types, cross-checked against the calling titles' own code) - see
// `vita::gesture`.
pub const SYSTEM_GESTURE_INIT_PRIMITIVE_TOUCH_RECOGNIZER: u32 = 0x6078_A08B;
pub const SYSTEM_GESTURE_FINALIZE_PRIMITIVE_TOUCH_RECOGNIZER: u32 = 0xB387_5104;
pub const SYSTEM_GESTURE_RESET_PRIMITIVE_TOUCH_RECOGNIZER: u32 = 0xFD5A_6504;
pub const SYSTEM_GESTURE_GET_PRIMITIVE_TOUCH_EVENTS: u32 = 0xC750_D3DA;
pub const SYSTEM_GESTURE_GET_PRIMITIVE_TOUCH_EVENTS_COUNT: u32 = 0xBAB8_ECCB;
pub const SYSTEM_GESTURE_GET_PRIMITIVE_TOUCH_EVENT_BY_INDEX: u32 = 0xE057_7765;
pub const SYSTEM_GESTURE_UPDATE_PRIMITIVE_TOUCH_RECOGNIZER: u32 = 0xDF4C_665A;
pub const SYSTEM_GESTURE_CREATE_TOUCH_RECOGNIZER: u32 = 0xC336_7370;
pub const SYSTEM_GESTURE_UPDATE_TOUCH_RECOGNIZER: u32 = 0x851F_B144;
pub const SYSTEM_GESTURE_GET_TOUCH_EVENTS_COUNT: u32 = 0x13AD_2218;
pub const SYSTEM_GESTURE_GET_TOUCH_EVENT_BY_INDEX: u32 = 0x7472_4147;
pub const SYSTEM_GESTURE_GET_TOUCH_RECOGNIZER_INFORMATION: u32 = 0xF0DB_1AE5;
pub const SYSTEM_GESTURE_RESET_TOUCH_RECOGNIZER: u32 = 0x0D94_1B90;
pub const SYSTEM_GESTURE_GET_PRIMITIVE_TOUCH_EVENT_BY_PRIMITIVE_ID: u32 = 0x4805_64C9;
// SceSysmodule load: off-console the requested module is already linked in, so a
// load request just reports success.
pub const SYSMODULE_LOAD_MODULE: u32 = 0x79A0_160A;
// SceAppUtil: fetch a system-parameter string (e.g. the account username).
pub const APPUTIL_SYSTEM_PARAM_GET_STRING: u32 = 0x6E6A_A267;
// SceScreenShot: the OS screenshot feature (enable/disable + overlay/param,
// notification, capture). Off console there is nothing to capture and no
// screenshot event to deliver, so each call succeeds with no effect.
pub const SCREENSHOT_DISABLE: u32 = 0x50AE_9FF9;
pub const SCREENSHOT_ENABLE: u32 = 0x76E6_74D1;
pub const SCREENSHOT_SET_PARAM: u32 = 0x05DB_59C7;
pub const SCREENSHOT_SET_OVERLAY_IMAGE: u32 = 0x7061_665B;
pub const SCREENSHOT_ENABLE_NOTIFICATION: u32 = 0x8166_33FE;
pub const SCREENSHOT_CAPTURE: u32 = 0xD509_FB08;
// SceNpTrophy: a title's trophy set is its OWN shipped data (`sce_sys/trophy/
// <NPCOMMID>/TROPHY.TRP`), so every query reports it faithfully; only the unlock
// ledger is console state, and off-console it starts empty and grows during the run.
pub const NP_TROPHY_INIT: u32 = 0x3451_6838;
pub const NP_TROPHY_TERM: u32 = 0xBFE0_F28F;
pub const NP_TROPHY_CREATE_CONTEXT: u32 = 0xC49F_D33F;
pub const NP_TROPHY_DESTROY_CONTEXT: u32 = 0x56F5_CBA5;
pub const NP_TROPHY_CREATE_HANDLE: u32 = 0x4EBC_6977;
pub const NP_TROPHY_DESTROY_HANDLE: u32 = 0xFF14_2071;
pub const NP_TROPHY_ABORT_HANDLE: u32 = 0xD55C_6F4C;
pub const NP_TROPHY_GET_GAME_INFO: u32 = 0xBA2B_7F2A;
pub const NP_TROPHY_GET_GAME_ICON: u32 = 0xFE38_2529;
pub const NP_TROPHY_GET_GROUP_INFO: u32 = 0x087B_0535;
pub const NP_TROPHY_GET_GROUP_ICON: u32 = 0x1B8C_3192;
pub const NP_TROPHY_GET_TROPHY_INFO: u32 = 0xA4AD_DD91;
pub const NP_TROPHY_GET_TROPHY_ICON: u32 = 0x94BA_B8D0;
pub const NP_TROPHY_GET_TROPHY_UNLOCK_STATE: u32 = 0xC8D2_A4DE;
pub const NP_TROPHY_UNLOCK_TROPHY: u32 = 0xB397_AA24;
// SceNp* subsystem inits with no backing service off-console: succeed so the
// title proceeds (SceNpActivity/SceNpCommon-auth/SceNpUtility-lookup/SceNpTus).
pub const NP_ACTIVITY_INIT: u32 = 0xE0FF_EE97;
pub const NP_AUTH_INIT: u32 = 0x441D_8B4E;
pub const NP_LOOKUP_INIT: u32 = 0x9246_A673;
pub const NP_TUS_INIT: u32 = 0xB214_1F8D;
// SceNpMessage: in-game messaging subsystem init (succeeds offline; no messages then).
pub const NP_MESSAGE_INIT_WITH_PARAM: u32 = 0x26AF_5306;
// SceNpMessage: subsystem teardown (the title tears messaging down after its offline
// sync fails); a cleanup call that just succeeds.
pub const NP_MESSAGE_TERM: u32 = 0x3802_30A1;
// Subsystem TEARDOWN across the online stack. A title that finds itself offline
// unwinds everything it brought up, so these arrive in a burst. Terminating a
// subsystem that has no backing service genuinely succeeds - there is nothing to
// fail - and the same goes for unregistering a callback that never fired and for
// deleting a title context that only ever held local bookkeeping.
pub const NP_TERM: u32 = 0x19E4_0AE1;
pub const NP_UNREGISTER_SERVICE_STATE_CALLBACK: u32 = 0xD9E6_E56C;
pub const NP_BASIC_TERM: u32 = 0x389B_CB3B;
pub const NP_ACTIVITY_TERM: u32 = 0x9EA4_901F;
pub const NP_AUTH_TERM: u32 = 0x6093_B689;
pub const NP_LOOKUP_TERM: u32 = 0x0158_B61B;
pub const NP_LOOKUP_DELETE_TITLE_CTX: u32 = 0x33B6_4699;
pub const NP_TUS_TERM: u32 = 0x7EDC_33B3;
pub const NP_TUS_DELETE_TITLE_CTX: u32 = 0xD53D_3692;
pub const NP_SCORE_DELETE_TITLE_CTX: u32 = 0xF52E_A88A;
pub const NP_MATCHING2_INIT: u32 = 0xEBB1_FE74;
pub const NP_MATCHING2_TERM: u32 = 0x0124_641C;
// The rest of SceNpMatching2 - the lobby/room surface. Every one of these needs a
// matching-server SESSION, which starts at `CreateContext`; see the dispatch group.
pub const NP_MATCHING2_CREATE_CONTEXT: u32 = 0xADF5_78E1;
pub const NP_MATCHING2_DESTROY_CONTEXT: u32 = 0x368A_A759;
pub const NP_MATCHING2_CONTEXT_START: u32 = 0xBB2E_7559;
pub const NP_MATCHING2_CONTEXT_STOP: u32 = 0x5064_54DE;
pub const NP_MATCHING2_ABORT_CONTEXT_START: u32 = 0xF284_7E3B;
pub const NP_MATCHING2_REGISTER_CONTEXT_CALLBACK: u32 = 0xF9E3_5566;
pub const NP_MATCHING2_REGISTER_ROOM_EVENT_CALLBACK: u32 = 0xF486_991B;
pub const NP_MATCHING2_REGISTER_ROOM_MESSAGE_CALLBACK: u32 = 0xFA51_949B;
pub const NP_MATCHING2_SET_DEFAULT_REQUEST_OPT_PARAM: u32 = 0xF3A4_3C50;
pub const NP_MATCHING2_GET_SERVER_LOCAL: u32 = 0x65C0_FEED;
pub const NP_MATCHING2_GET_WORLD_INFO_LIST: u32 = 0xC086_B560;
pub const NP_MATCHING2_SEARCH_ROOM: u32 = 0xD48B_AF13;
pub const NP_MATCHING2_CREATE_JOIN_ROOM: u32 = 0x818A_9499;
pub const NP_MATCHING2_JOIN_ROOM: u32 = 0x33F7_D5AE;
pub const NP_MATCHING2_SEND_ROOM_MESSAGE: u32 = 0x7B90_8D99;
// The rest of the room surface, and signaling: each names a context (and most a room
// or a member) that only a signed-in account could have created.
pub const NP_MATCHING2_LEAVE_ROOM: u32 = 0xC8B0_C9EE;
pub const NP_MATCHING2_GRANT_ROOM_OWNER: u32 = 0x8645_8025;
pub const NP_MATCHING2_KICKOUT_ROOM_MEMBER: u32 = 0xA802_1394;
pub const NP_MATCHING2_GET_ROOM_DATA_EXTERNAL_LIST: u32 = 0x5BE8_B86F;
pub const NP_MATCHING2_SET_ROOM_DATA_EXTERNAL: u32 = 0x8F88_AC7E;
pub const NP_MATCHING2_SET_ROOM_DATA_INTERNAL: u32 = 0x9478_4A8C;
pub const NP_MATCHING2_SET_ROOM_MEMBER_DATA_INTERNAL: u32 = 0xD309_6C55;
// The rest of the room surface: the member and room data reads, the user info list,
// the room chat send and the user info write - each names a room only a signed-in
// account could have joined (see the dispatch group).
pub const NP_MATCHING2_GET_ROOM_MEMBER_DATA_INTERNAL: u32 = 0x28C6_43B7;
pub const NP_MATCHING2_GET_USER_INFO_LIST: u32 = 0x7852_1326;
pub const NP_MATCHING2_GET_ROOM_DATA_INTERNAL: u32 = 0xC61C_79EE;
pub const NP_MATCHING2_SEND_ROOM_CHAT_MESSAGE: u32 = 0xE0BE_0510;
pub const NP_MATCHING2_SET_USER_INFO: u32 = 0xF049_BEC1;
pub const NP_MATCHING2_REGISTER_SIGNALING_CALLBACK: u32 = 0x1C60_BC5B;
pub const NP_MATCHING2_SIGNALING_GET_CONNECTION_STATUS: u32 = 0x4E4C_55BD;
pub const NP_MATCHING2_SIGNALING_GET_CONNECTION_INFO: u32 = 0x2059_8618;
/// `sceNpMatching2SignalingGetLocalNetInfo`: this console's own addresses as signaling
/// sees them - needs no context, only a network.
pub const NP_MATCHING2_SIGNALING_GET_LOCAL_NET_INFO: u32 = 0x7931_0806;
/// `sceNpMatching2GetMemoryInfo`: the pool `sceNpMatching2Init` was handed.
pub const NP_MATCHING2_GET_MEMORY_INFO: u32 = 0x7BD3_9E50;
// SceNpTus: the title-user-storage request surface, beside `NP_TUS_CREATE_REQUEST`.
pub const NP_TUS_CREATE_TITLE_CTX: u32 = 0xF1D9_529E;
pub const NP_TUS_GET_DATA_ASYNC: u32 = 0x883A_C44A;
pub const NP_TUS_SET_DATA_ASYNC: u32 = 0x9FAB_A1E5;
pub const NP_TUS_POLL_ASYNC: u32 = 0xC003_C588;
pub const NP_TUS_WAIT_ASYNC: u32 = 0x3907_A8BC;
pub const NP_TUS_DELETE_REQUEST: u32 = 0xB46B_5D7F;
pub const NP_TUS_ABORT_REQUEST: u32 = 0x2C5F_1162;
// SceNpTus: the title-user-storage data surface, on top of the request surface above.
// Every one of these reads or writes data that lives on the server, so each reports
// the community block's NO_LOGIN (see `vita::np`).
pub const NP_TUS_DELETE_MULTI_SLOT_DATA_ASYNC: u32 = 0x0CFA_C523;
pub const NP_TUS_DELETE_MULTI_SLOT_DATA: u32 = 0xF6D2_4DF7;
pub const NP_TUS_SET_MULTI_SLOT_VARIABLE_VUSER_ASYNC: u32 = 0x2E9A_7FD0;
pub const NP_TUS_SET_DATA: u32 = 0x33E2_9819;
pub const NP_TUS_GET_MULTI_SLOT_VARIABLE: u32 = 0x5EB0_5C7A;
pub const NP_TUS_SET_DATA_VUSER: u32 = 0x6A17_5F75;
pub const NP_TUS_GET_DATA: u32 = 0x9677_BDD6;
pub const NP_TUS_SET_MULTI_SLOT_VARIABLE_VUSER: u32 = 0x9A1E_4472;
pub const NP_TUS_SET_MULTI_SLOT_VARIABLE: u32 = 0xA3F0_0EE6;
pub const NP_TUS_ADD_AND_GET_VARIABLE_VUSER_ASYNC: u32 = 0xBB5E_5E29;
pub const NP_TUS_GET_DATA_VUSER: u32 = 0xCCB9_E791;
pub const NP_TSS_GET_DATA: u32 = 0xD8D5_CABA;
pub const NP_TSS_GET_SMALL_STORAGE_ASYNC: u32 = 0xEA58_8F23;
pub const NP_TUS_GET_MULTI_SLOT_VARIABLE_VUSER_ASYNC: u32 = 0xF918_87EC;
pub const NP_TUS_GET_MULTI_SLOT_VARIABLE_VUSER: u32 = 0xFE92_D6CB;
// SceNpScore: the leaderboard request surface, on top of the title context that
// `NP_SCORE_CREATE_TITLE_CTX` already reports signed out.
pub const NP_SCORE_CREATE_REQUEST: u32 = 0xD30D_1993;
pub const NP_SCORE_DELETE_REQUEST: u32 = 0xFFF2_4BB1;
/// `sceNpScoreAbortRequest(reqId)`: cancel a request's outstanding operation.
pub const NP_SCORE_ABORT_REQUEST: u32 = 0xA7E9_3CE1;
pub const NP_SCORE_RECORD_SCORE: u32 = 0x320C_0277;
pub const NP_SCORE_RECORD_SCORE_ASYNC: u32 = 0x24B0_9634;
pub const NP_SCORE_GET_RANKING_BY_RANGE: u32 = 0x427D_3412;
pub const NP_SCORE_GET_RANKING_BY_RANGE_ASYNC: u32 = 0xC45E_3FCD;
pub const NP_SCORE_GET_RANKING_BY_NP_ID: u32 = 0xBAE5_5B34;
pub const NP_SCORE_GET_RANKING_BY_NP_ID_ASYNC: u32 = 0x45CD_1D00;
pub const NP_SCORE_POLL_ASYNC: u32 = 0x9F2A_7AC9;
pub const NP_SCORE_WAIT_ASYNC: u32 = 0x3173_3BF3;
// SceNpScore: the board and game-data surface, on top of the ranking surface above.
// Every one of these reads or writes data that lives on the server, so each reports
// the community block's NO_LOGIN (see `vita::np`).
pub const NP_SCORE_GET_BOARD_INFO: u32 = 0x00F9_0E7B;
pub const NP_SCORE_RECORD_GAME_DATA_ASYNC: u32 = 0x4057_3917;
pub const NP_SCORE_GET_FRIENDS_RANKING: u32 = 0x4F79_5659;
pub const NP_SCORE_GET_FRIENDS_RANKING_ASYNC: u32 = 0x7090_ED11;
pub const NP_SCORE_GET_GAME_DATA_ASYNC: u32 = 0xCE41_6993;
pub const HTTP_TERM: u32 = 0xC907_6666;
pub const SSL_TERM: u32 = 0x03CE_6E3A;
pub const NET_TERM: u32 = 0xEA3C_C286;
pub const NET_CTL_TERM: u32 = 0xCD18_8648;
pub const NET_CTL_INET_UNREGISTER_CALLBACK: u32 = 0xD0C3_BF3F;
pub const NETCTL_ADHOC_UNREGISTER_CALLBACK: u32 = 0xA447_1E10;
pub const SYSMODULE_UNLOAD_MODULE: u32 = 0x31D8_7805;
pub const APPUTIL_SHUTDOWN: u32 = 0xB220_B00B;
// SceNpCommerce2: PS Store commerce subsystem init (succeeds offline; no store then).
pub const NP_COMMERCE2_INIT: u32 = 0xC73F_209A;
// SceNpSnsFacebook: social-network integration; the library init succeeds offline
// (no online SNS features are then available, and the title stays on its offline path).
pub const NP_SNS_FACEBOOK_INIT: u32 = 0x8055_7AA0;
/// SceNpSnsFacebook request API: create / delete / abort a share request, and fetch
/// the long-lived token it needs. The request ids are host-allocated (see
/// `services::np::np_sns_facebook_create_request`); the tokens are never available
/// offline, so the getter reports signed-out.
pub const NP_SNS_FACEBOOK_CREATE_REQUEST: u32 = 0x9CF1_BC76;
pub const NP_SNS_FACEBOOK_DELETE_REQUEST: u32 = 0xA537_FF90;
pub const NP_SNS_FACEBOOK_ABORT_REQUEST: u32 = 0x32FB_2721;
pub const NP_SNS_FACEBOOK_GET_LONG_ACCESS_TOKEN: u32 = 0xA3C9_041D;
pub const NP_SNS_FACEBOOK_TERM: u32 = 0xA71E_6847;
// SceLibLocation / SceMotion / SceNetCtl(adhoc) / ScePower: device-service inits
// and config that succeed with a neutral/offline result.
pub const LOCATION_INIT: u32 = 0x09C4_F674;
pub const MOTION_START_SAMPLING: u32 = 0x2803_4AC9;
pub const NETCTL_ADHOC_REGISTER_CALLBACK: u32 = 0xFFA9_D594;
pub const NETCTL_ADHOC_GET_IN_ADDR: u32 = 0x7118_C99D;
pub const NETCTL_ADHOC_GET_STATE: u32 = 0x0961_A561;
/// `sceNetCtlAdhocGetPeerList`: EMPTY offline, which is a real console state.
pub const NETCTL_ADHOC_GET_PEER_LIST: u32 = 0x7758_6C59;
/// `sceMotionMagnetometerOn`: enable magnetometer sampling. Accepted like
/// `MOTION_START_SAMPLING` - see the group it dispatches with.
pub const MOTION_MAGNETOMETER_ON: u32 = 0x122A_79F8;
pub const MOTION_MAGNETOMETER_OFF: u32 = 0xC1A7_395A;
pub const MOTION_GET_MAGNETOMETER_STATE: u32 = 0x3D48_13AE;
pub const MOTION_GET_SENSOR_STATE: u32 = 0x47D6_79EA;
pub const MOTION_RESET: u32 = 0x0FD2_CDA2;
pub const MOTION_STOP_SAMPLING: u32 = 0xAF32_CB1D;
pub const MOTION_GET_BASIC_ORIENTATION: u32 = 0x4F28_BFE0;
pub const MOTION_GET_DEVICE_LOCATION: u32 = 0x047F_060A;
pub const MOTION_GET_GYRO_BIAS_CORRECTION: u32 = 0xE8A2_8DA5;
pub const MOTION_SET_GYRO_BIAS_CORRECTION: u32 = 0xA4A7_E6E2;
pub const NETCTL_ADHOC_DISCONNECT: u32 = 0xED43_B79A;
// SceNetAdhocMatching: peer discovery over the ad-hoc radio. Modelled as a radio that
// is present and finds NOBODY - see `vita::net`, and `NETCTL_ADHOC_GET_PEER_LIST`,
// which already reports an empty peer list for the same reason.
pub const ADHOC_MATCHING_INIT: u32 = 0x8E0E_0EAE;
pub const ADHOC_MATCHING_CREATE: u32 = 0x7BAD_7EA2;
pub const ADHOC_MATCHING_START: u32 = 0xF13E_17BE;
pub const ADHOC_MATCHING_STOP: u32 = 0x63AB_B632;
pub const ADHOC_MATCHING_DELETE: u32 = 0x7BCD_D889;
pub const ADHOC_MATCHING_SELECT_TARGET: u32 = 0x9A6B_1D0F;
pub const POWER_SET_CONFIGURATION_MODE: u32 = 0x3CE1_87B6;
// ScePower clock control: homebrew sets the four clocks at start and may read
// them back, so each setter is HELD and each getter reads the held value.
pub const POWER_SET_ARM_CLOCK: u32 = 0x74DB_5AE5;
pub const POWER_SET_BUS_CLOCK: u32 = 0xB8D7_B3FB;
pub const POWER_SET_GPU_CLOCK: u32 = 0x717D_B06C;
pub const POWER_SET_GPU_XBAR_CLOCK: u32 = 0xA773_9DBE;
pub const POWER_GET_ARM_CLOCK: u32 = 0xABC6_F88F;
pub const POWER_GET_BUS_CLOCK: u32 = 0x478F_E6F5;
pub const POWER_GET_GPU_CLOCK: u32 = 0x1B04_A1D6;
pub const POWER_GET_GPU_XBAR_CLOCK: u32 = 0x0A75_0DEE;
pub const POWER_IS_POWER_ONLINE: u32 = 0x8744_0F5E;
pub const POWER_IS_BATTERY_EXIST: u32 = 0x0AFD_0D8B;
pub const POWER_IS_BATTERY_CHARGING: u32 = 0x1E49_0401;
pub const POWER_IS_LOW_BATTERY: u32 = 0xD307_5926;
pub const POWER_IS_SUSPEND_REQUIRED: u32 = 0x78A1_A796;
pub const POWER_GET_BATTERY_LIFE_PERCENT: u32 = 0x2085_D15D;
pub const POWER_GET_BATTERY_TEMP: u32 = 0x28E1_2023;
pub const POWER_GET_BATTERY_VOLT: u32 = 0x483C_E86B;
pub const POWER_GET_BATTERY_REMAIN_CAPACITY: u32 = 0x94F5_A53F;
pub const POWER_GET_BATTERY_FULL_CAPACITY: u32 = 0xFD18_A0FF;
pub const POWER_SET_USING_WIRELESS: u32 = 0x4D69_5C1F;
pub const POWER_GET_USING_WIRELESS: u32 = 0xD541_FF03;
pub const POWER_REQUEST_DISPLAY_ON: u32 = 0x3EA7_5C88;
pub const POWER_REQUEST_DISPLAY_OFF: u32 = 0x160E_B506;
pub const POWER_REQUEST_COLD_RESET: u32 = 0x0442_D852;
pub const POWER_REQUEST_STANDBY: u32 = 0x2B7C_7CF4;
pub const POWER_REQUEST_SUSPEND: u32 = 0xAC32_C9CC;
// SceCommonDialog: shared config for the dialog families, plus the trophy-setup
// dialog's result read.
pub const COMMON_DIALOG_SET_CONFIG_PARAM: u32 = 0xBECD_35C8;
pub const COMMON_DIALOG_IS_RUNNING: u32 = 0x043A_353E;
/// An UNNAMED SceCommonDialog family (`0xE537_816C`): five exports present in the NID
/// databases only as `SceCommonDialog_<nid>`. The roles are read off a title's call sites
/// - see `services::common_dialog::DialogFamily::UnnamedTerms`.
pub const COMMON_DIALOG_UNNAMED_TERMS_INIT: u32 = 0x3362_6E2C;
pub const COMMON_DIALOG_UNNAMED_TERMS_GET_STATUS: u32 = 0xB7D4_C911;
pub const COMMON_DIALOG_UNNAMED_TERMS_GET_RESULT: u32 = 0xD185_8A78;
pub const COMMON_DIALOG_UNNAMED_TERMS_TERM: u32 = 0xBEBA_EF25;
pub const COMMON_DIALOG_UNNAMED_TERMS_ABORT: u32 = 0xB55C_F0E3;
pub const NP_TROPHY_SETUP_DIALOG_GET_RESULT: u32 = 0xE370_69D5;
/// SceMp4: opening a movie container. Names and NIDs are facts from the henkaku
/// wiki's `SceMp4` page (the vitasdk NID db has no entry for this library).
pub const MP4_OPEN_FILE: u32 = 0x0547_4AF0;
/// SceMp4: begin streaming the opened file. A title that ignores a failed
/// [`MP4_OPEN_FILE`] reaches this anyway, so it needs its own honest failure.
pub const MP4_START_FILE_STREAMING: u32 = 0x30E4_9E4D;
/// SceMp4: release the streaming session opened above.
pub const MP4_CLOSE_FILE: u32 = 0x9206_23C8;
/// SceMp4, unnamed on the henkaku wiki's 3.60 NID list. Its ROLE is recovered from
/// the one call site: the title's movie teardown calls
/// `sceMp4CloseFile(handle)` and then this, as `f(handle, &unit)` over the same unit
/// struct its `GetNextUnit` family fills, before freeing its own two buffers. That is
/// a buffer release - the 0.945 name list has a `sceMp4ReleaseBuffer` with no 3.60 NID
/// beside it, which fits, but the mapping is inference so the constant is named by NID.
pub const MP4_RELEASE_BUFFER_7B4832FE: u32 = 0x7B48_32FE;
/// SceMp4, unnamed on the henkaku wiki's 3.60 NID list. ROLE recovered from its one
/// call site: the caller zeroes a 0x158-byte struct, passes it as the third argument,
/// and branches on the first two words - it is the FRAME FETCH. See
/// `vita::video::mp4_get_next_unit` for the field map and what in it is inferred.
pub const MP4_GET_NEXT_UNIT_8BE0E3D3: u32 = 0x8BE0_E3D3;
/// The same function under the NID a fighting title links - the henkaku wiki names it
/// `sceMp4GetStreamInfo` - and that title's consumer copies the result field for field
/// exactly as the first title's does (+0x08/+0x0c -> +0x60/+0x64, +0x30 -> +0x78, the
/// halfwords to +0x6e/+0x70, the bytes to +0x6c/+0x6d, +0x20 -> +0x20).
pub const MP4_GET_STREAM_INFO: u32 = 0xD5B2_6179;
/// Unnamed; read as stop-streaming - see `vita::video::mp4_stop_file_streaming`.
pub const MP4_STOP_FILE_STREAMING_C05DFF01: u32 = 0xC05D_FF01;
/// SceMp4, unnamed on the henkaku wiki's 3.60 NID list, but the 0.945 NAME list has a
/// `sceMp4EnableStream` with no 3.60 NID beside it and the call sites fit it exactly:
/// two one-line thunks that differ only in a trailing `1` and `0` over
/// `f(handle, stream, flag)`.
pub const MP4_ENABLE_STREAM_609E57AD: u32 = 0x609E_57AD;
/// SceMp4 trick play and seeking - see `vita::video::mp4_get_sync_unit` and
/// `mp4_jump_pts`.
pub const MP4_GET_NEXT_SYNC_UNIT: u32 = 0x32A1_5788;
pub const MP4_GET_PREV_SYNC_UNIT: u32 = 0x40C6_4DC0;
pub const MP4_JUMP_PTS: u32 = 0x9667_6BA0;
pub const MP4_PTS_TO_TIME: u32 = 0xA7C0_9746;
pub const MP4_TIME_TO_PTS: u32 = 0x6B69_F900;
pub const MP4_FLUSH_FILE_READER: u32 = 0xD287_1F1C;
/// Unnamed; the counterpart of [`MP4_FLUSH_FILE_READER`] - see
/// `vita::video::mp4_resume_file_reader`.
pub const MP4_RESUME_FILE_READER_CB91CEBC: u32 = 0xCB91_CEBC;
pub const MP4_SET_AVAILABLE_BW: u32 = 0x94E1_305D;
pub const MP4_GET_AVAILABLE_BW: u32 = 0xEFE2_99C9;
/// Unnamed, arguments past the handle unknown - see `vita::video::mp4_a870587f`.
pub const MP4_A870587F: u32 = 0xA870_587F;
/// SceMp4, unnamed on the henkaku wiki's 3.60 NID list. The 0.945 NAME list has a
/// `sceMp4Reset` with no 3.60 NID beside it, and the call site fits: the demux thread
/// logs "Looping back to start of the file", calls this, and asks for the next unit
/// again - so it rewinds the stream.
pub const MP4_RESET_40351E1A: u32 = 0x4035_1E1A;
/// SceMp4. Names and NIDs for these come from the henkaku wiki's `SceMp4` page.
pub const MP4_GET_NEXT_UNIT: u32 = 0x20A0_1112;
pub const MP4_GET_NEXT_UNIT_DATA: u32 = 0xD092_A066;
/// An unnamed SceNearUtil export the title imports ("near" is the offline-social
/// app; present in no vita-headers revision). Serviced as an offline success.
pub const NEAR_UTIL_UNKNOWN_A412E9CA: u32 = 0xA412_E9CA;
/// Another unnamed SceNearUtil export (an action title's near thread). Eight arguments; the
/// caller tests the result `> 0` and skips its handling otherwise - a count of near
/// results - so the offline answer is 0: nothing nearby.
pub const NEAR_UTIL_UNKNOWN_49A97D5F: u32 = 0x49A9_7D5F;
/// The REST of the unnamed SceNearUtil surface that title imports (13 in all, every call site
/// in one component, 0x81282162..0x81283870). The readable sites treat 0 / an untouched
/// out-parameter as "nothing": a status tested `== 1`, a loop that continues on non-zero, a
/// count tested `> 0`. With no Near peers anywhere, that IS the offline answer - the same
/// one [`NEAR_UTIL_UNKNOWN_A412E9CA`] already gives.
pub const NEAR_UTIL_UNKNOWN_1AA394BA: u32 = 0x1AA3_94BA;
pub const NEAR_UTIL_UNKNOWN_1AE3EC1C: u32 = 0x1AE3_EC1C;
pub const NEAR_UTIL_UNKNOWN_69EE6FB3: u32 = 0x69EE_6FB3;
pub const NEAR_UTIL_UNKNOWN_76C4807C: u32 = 0x76C4_807C;
pub const NEAR_UTIL_UNKNOWN_8095FDEF: u32 = 0x8095_FDEF;
pub const NEAR_UTIL_UNKNOWN_88540CEC: u32 = 0x8854_0CEC;
pub const NEAR_UTIL_UNKNOWN_9B3F2DCE: u32 = 0x9B3F_2DCE;
pub const NEAR_UTIL_UNKNOWN_9FB9277B: u32 = 0x9FB9_277B;
pub const NEAR_UTIL_UNKNOWN_BF2BBE1F: u32 = 0xBF2B_BE1F;
pub const NEAR_UTIL_UNKNOWN_CA742B97: u32 = 0xCA74_2B97;
pub const NEAR_UTIL_UNKNOWN_E608000B: u32 = 0xE608_000B;
/// `sceRtcParseRFC3339(SceRtcTick *utc, const char *pszDateTime)`: the inverse of
/// [`RTC_FORMAT_RFC3339_LOCAL_TIME`]. A real parse - see `vita::services::rtc::rtc_parse_rfc3339`.
pub const RTC_PARSE_RFC3339: u32 = 0x2D18_AEEC;
/// The by-EVENT-ID sibling of [`SYSTEM_GESTURE_GET_TOUCH_EVENT_BY_INDEX`].
pub const SYSTEM_GESTURE_GET_TOUCH_EVENT_BY_EVENT_ID: u32 = 0x5570_B83E;
/// The whole-buffer sibling of [`SYSTEM_GESTURE_GET_TOUCH_EVENT_BY_INDEX`].
pub const SYSTEM_GESTURE_GET_TOUCH_EVENTS: u32 = 0x789D_867C;
/// Move a recognizer's watched rectangle without recreating it.
pub const SYSTEM_GESTURE_UPDATE_TOUCH_RECOGNIZER_RECTANGLE: u32 = 0xA9DB_29F6;
/// `sceNetCtlGetNatInfo(SceNetCtlNatInfo *)`: the STUN-discovered NAT type. There is
/// no link to run STUN over, so it reports NOT_CONNECTED like the rest of SceNetCtl.
pub const NET_CTL_GET_NAT_INFO: u32 = 0x4DDD_6149;
/// The rest of SceNetAdhocMatching's surface: teardown, and the two calls that name a
/// PEER. See the dispatch group and `vita::net` - the radio works and nobody is there.
pub const ADHOC_MATCHING_TERM: u32 = 0x6E19_5CD1;
pub const ADHOC_MATCHING_CANCEL_TARGET: u32 = 0x04FF_010C;
pub const ADHOC_MATCHING_CANCEL_TARGET_WITH_OPT: u32 = 0x54F6_534D;
pub const ADHOC_MATCHING_SEND_DATA: u32 = 0x83C0_E435;
/// The member list and the advertised "hello" payload. Registered with the rest of the
/// family rather than left to hard-fail: their handlers exist for the same model
/// (`vita::net`), and a family half-registered is a family whose behaviour depends on
/// which call a title happens to reach first.
pub const ADHOC_MATCHING_GET_MEMBERS: u32 = 0x85B2_3CEB;
pub const ADHOC_MATCHING_SET_HELLO_OPT: u32 = 0x659D_4B04;
/// `sceAppUtilStoreBrowse`: leave the game and open the PS Store app at a product.
/// There is no store and no shell to switch to off-console.
pub const APPUTIL_STORE_BROWSE: u32 = 0x85FA_94EE;
/// `sceAppUtilLaunchWebBrowser`: leave the game and open the browser app.
/// There is no browser and no shell to switch to off-console.
pub const APPUTIL_LAUNCH_WEB_BROWSER: u32 = 0xF19D_0423;
/// `sceAppUtilBgdlGetStatus`: the state of background (PS Store) downloads for this title.
/// There is no store off-console, so nothing is ever downloading.
pub const APPUTIL_BGDL_GET_STATUS: u32 = 0x96F4_78D6;
/// `sceBgAppUtilStartBgApp`: start the background application.
pub const BGAPP_START: u32 = 0x7C35_25B5;
/// SceNpBasic: send a title-defined message to another player. Needs a PSN session.
pub const NP_BASIC_SEND_IN_GAME_DATA_MESSAGE: u32 = 0x7A50_20A5;
/// SceNpManager: the cached sign-in parameters of the local account. No account
/// off-console, so this reports signed out like the rest of the identity surface.
pub const NP_MANAGER_GET_CACHED_PARAM: u32 = 0x43DC_48A1;
/// SceNpUtility: resolve an online id to an NP id, against the lookup service.
pub const NP_LOOKUP_NP_ID_ASYNC: u32 = 0x5387_BABB;
/// SceNpMessage: the paramless init (the `WithParam` spelling is
/// [`NP_MESSAGE_INIT_WITH_PARAM`]), and the two calls that read a message's
/// ATTACHMENT - of which there are none, there being no messages off-console.
pub const NP_MESSAGE_INIT: u32 = 0x258D_A4AC;
pub const NP_MESSAGE_GET_ATTACHED_DATA: u32 = 0x7E69_7F98;
pub const NP_MESSAGE_SET_ATTACHED_DATA_USED_FLAG: u32 = 0xF533_A73A;
/// `sceSaveDataDialogAbort`: dismiss a running save-data dialog from the title's side.
pub const SAVEDATA_DIALOG_ABORT: u32 = 0x013E_7F74;
/// The friend-list picker: a dialog family of its own (`DialogFamily::NpFriendList`).
/// It lists PSN friends, of which there are none off-console, so it opens and closes
/// with nothing chosen - the same shape as the NP profile card.
pub const NP_FRIEND_LIST_DIALOG_INIT: u32 = 0x93FC_FEC6;
pub const NP_FRIEND_LIST_DIALOG_GET_STATUS: u32 = 0x1FD5_D373;
pub const NP_FRIEND_LIST_DIALOG_GET_RESULT: u32 = 0xD29F_E607;
pub const NP_FRIEND_LIST_DIALOG_TERM: u32 = 0x4A88_0C6A;
/// `sceNetCheckDialogGetPS3ConnectInfo`: the PS3 pairing details the net-check dialog
/// collects. Nothing was paired, so it reports the dialog's own "no result" error.
pub const NET_CHECK_DIALOG_GET_PS3_CONNECT_INFO: u32 = 0x3946_7634;
// The rest of SceNpCommerce2 - the PS Store product surface. `NP_COMMERCE2_INIT` and
// the context/session-request creations are already above; these are the teardown
// calls (which genuinely succeed - nothing was created against a server), and the
// product-info fetch and its accessors, every one of which needs the store.
pub const NP_COMMERCE2_TERM: u32 = 0xB999_58AE;
pub const NP_COMMERCE2_DESTROY_CTX: u32 = 0x6CD2_7BD0;
pub const NP_COMMERCE2_DESTROY_REQ: u32 = 0xA446_4754;
pub const NP_COMMERCE2_DESTROY_GET_PRODUCT_INFO_RESULT: u32 = 0xADF3_BD5B;
pub const NP_COMMERCE2_INIT_GET_PRODUCT_INFO_RESULT: u32 = 0x118E_1C5E;
pub const NP_COMMERCE2_INIT_GET_PRODUCT_INFO_LIST_RESULT: u32 = 0x2918_6E27;
pub const NP_COMMERCE2_GET_SESSION_INFO: u32 = 0xF6F2_3623;
pub const NP_COMMERCE2_GET_PRODUCT_INFO_CREATE_REQ: u32 = 0xB0AF_F6C9;
pub const NP_COMMERCE2_GET_PRODUCT_INFO_START: u32 = 0xC594_ADC2;
pub const NP_COMMERCE2_GET_PRODUCT_INFO_GET_RESULT: u32 = 0x3639_22BA;
pub const NP_COMMERCE2_GET_PRODUCT_INFO_LIST_CREATE_REQ: u32 = 0xE81B_8BAD;
pub const NP_COMMERCE2_GET_PRODUCT_INFO_LIST_START: u32 = 0x18BD_C4BD;
pub const NP_COMMERCE2_GET_PRODUCT_INFO_LIST_GET_RESULT: u32 = 0x4DFB_CDD6;
pub const NP_COMMERCE2_GET_GAME_PRODUCT_INFO: u32 = 0xA308_B496;
pub const NP_COMMERCE2_GET_GAME_PRODUCT_INFO_FROM_GET_PRODUCT_INFO_LIST_RESULT: u32 =
    0x0550_C016;
pub const NP_COMMERCE2_GET_GAME_SKU_INFO_FROM_GAME_PRODUCT_INFO: u32 = 0x3B7C_81A5;
pub const NP_COMMERCE2_GET_PRICE: u32 = 0x88D2_36DF;
// SceNpCommerce2: the category catalogue surface, beside the product-info surface
// above. Every one of these needs the store session, so each reports NOT_SIGNIN
// (see `vita::np`); the destroy call releases a result object, as its product-info
// sibling does.
pub const NP_COMMERCE2_GET_GAME_PRODUCT_INFO_FROM_CONTENT_INFO: u32 = 0x021D_C797;
pub const NP_COMMERCE2_GET_CONTENT_RATING_DESCRIPTOR: u32 = 0x315B_9BD0;
pub const NP_COMMERCE2_INIT_GET_CATEGORY_CONTENTS_RESULT: u32 = 0x5135_EA31;
pub const NP_COMMERCE2_GET_CATEGORY_INFO_FROM_CONTENT_INFO: u32 = 0x56B8_0FAF;
pub const NP_COMMERCE2_GET_CATEGORY_CONTENTS_CREATE_REQ: u32 = 0x5CF6_65E0;
pub const NP_COMMERCE2_GET_CATEGORY_CONTENTS_START: u32 = 0x774F_88D0;
pub const NP_COMMERCE2_GET_CONTENT_RATING_INFO_FROM_GAME_PRODUCT_INFO: u32 = 0x7894_DCDF;
pub const NP_COMMERCE2_DESTROY_GET_CATEGORY_CONTENTS_RESULT: u32 = 0x9CD4_63F8;
pub const NP_COMMERCE2_GET_CATEGORY_INFO: u32 = 0xB88D_B7C2;
pub const NP_COMMERCE2_GET_CATEGORY_CONTENTS_GET_RESULT: u32 = 0xC47C_DB59;
pub const NP_COMMERCE2_GET_CONTENT_INFO: u32 = 0xDE45_F84F;
