/// SceHttp: the HTTP client surface, modelled OFFLINE (see [`crate::vita::http`]).
/// Every value here is from `vita-headers/db/360/SceLibHttp.yml`, library `SceHttp`
/// (`0xE8F1_5CDE`).
pub const CREATE_TEMPLATE: u32 = 0x6224_1DAB;
pub const DELETE_TEMPLATE: u32 = 0xEC85_ECFB;
pub const CREATE_CONNECTION_WITH_URL: u32 = 0xC616_C200;
pub const CREATE_CONNECTION: u32 = 0xAEB3_307E;
pub const CREATE_REQUEST: u32 = 0xB028_4270;
pub const SET_AUTH_INFO_CALLBACK: u32 = 0xE0A3_A88D;
pub const SET_REDIRECT_CALLBACK: u32 = 0x4E08_167D;
pub const GET_ALL_RESPONSE_HEADERS: u32 = 0x11F6_C27F;
pub const PARSE_RESPONSE_HEADER: u32 = 0x03A6_C89E;
pub const URI_BUILD: u32 = 0x4766_4424;
pub const URI_PARSE: u32 = 0x1D45_F24E;
pub const DELETE_CONNECTION: u32 = 0xF0F6_5C15;
pub const CREATE_REQUEST_WITH_URL: u32 = 0xBD5D_A1D0;
/// The `2` forms take the method as a STRING ("GET", "POST", ...).
pub const CREATE_REQUEST2: u32 = 0x857D_9242;
pub const CREATE_REQUEST_WITH_URL2: u32 = 0x1B6B_7983;
pub const DELETE_REQUEST: u32 = 0x3D3D_29AD;
pub const SET_CONNECT_TIMEOUT: u32 = 0x237C_A86E;
pub const SET_SEND_TIMEOUT: u32 = 0x8AE3_F008;
pub const SET_RECV_TIMEOUT: u32 = 0x94BF_196E;
pub const SET_RESOLVE_TIMEOUT: u32 = 0x8455_B5B3;
pub const SET_RESOLVE_RETRY: u32 = 0x9AB5_6EA7;
pub const SET_REQUEST_CONTENT_LENGTH: u32 = 0x37C3_0C90;
pub const URI_ESCAPE: u32 = 0x1DA2_A673;
/// `sceHttpUriUnescape`: the percent-decoding inverse of [`URI_ESCAPE`].
pub const URI_UNESCAPE: u32 = 0x1274_D318;
pub const ADD_REQUEST_HEADER: u32 = 0x7B51_B122;
pub const REMOVE_REQUEST_HEADER: u32 = 0x5EB5_F548;
pub const SEND_REQUEST: u32 = 0x9CA5_8B99;
pub const ABORT_REQUEST: u32 = 0xEA61_662F;
pub const GET_STATUS_CODE: u32 = 0x2707_1691;
pub const GET_RESPONSE_CONTENT_LENGTH: u32 = 0xF580_D304;
pub const READ_DATA: u32 = 0x7EDE_3979;
pub const SSL_LOAD_CERT: u32 = 0xAE8D_7C33;
pub const SSL_SET_SSL_CALLBACK: u32 = 0xA092_6037;
pub const SSL_GET_SSL_ERROR: u32 = 0x2B79_BDE0;
pub const SSL_UNLOAD_CERT: u32 = 0x8577_833F;
pub const SSL_ENABLE_OPTION: u32 = 0x9FBE_2869;
pub const SSL_DISABLE_OPTION: u32 = 0xC6D6_0403;
pub const GET_LAST_ERRNO: u32 = 0x9A68_C3DE;
// Per-object switches, each with its getter - see `vita::http::set_switch`.
pub const SET_AUTH_ENABLED: u32 = 0x11EC_42D0;
pub const GET_AUTH_ENABLED: u32 = 0x6727_874C;
pub const SET_AUTO_REDIRECT: u32 = 0x3489_1C3F;
pub const GET_AUTO_REDIRECT: u32 = 0x6EAD_73EB;
// The cookie jar. Enabling cookies and registering the receive callback are LOCAL
// settings on the template/connection/request; reading a cookie back asks the jar,
// which is empty because no response was ever received. See `vita::http`.
pub const SET_COOKIE_ENABLED: u32 = 0xAEE5_73A3;
/// The getter half of [`SET_COOKIE_ENABLED`]. Registered with it so the setting can
/// be read back the way the library reads it back, rather than being written into a
/// field nothing ever asks for.
pub const GET_COOKIE_ENABLED: u32 = 0x1B6E_F66E;
pub const SET_COOKIE_RECV_CALLBACK: u32 = 0xD4F3_2A23;
/// The send-side counterpart of [`SET_COOKIE_RECV_CALLBACK`]: the hook the
/// library calls with the cookie header a request is about to carry.
pub const SET_COOKIE_SEND_CALLBACK: u32 = 0x11C0_3867;
pub const GET_COOKIE: u32 = 0x7022_0BFA;
/// `sceHttpGetMemoryPoolStats`: the pool `sceHttpInit` was handed, and how much of it is
/// in use.
pub const GET_MEMORY_POOL_STATS: u32 = 0xF98C_DFA9;
/// `sceSslGetMemoryPoolStats` (SceSsl, `0xCAF5_F2E9`, `vita-headers/db/360/SceLibSsl.yml`):
/// the same question of `sceSslInit`'s pool.
pub const SSL_GET_MEMORY_POOL_STATS: u32 = 0xBD20_3262;
/// `sceSslGetSerialNumber` (SceSsl, `0xCAF5_F2E9`): the serial number of a
/// loaded certificate, as a binary blob plus its length.
pub const SSL_GET_SERIAL_NUMBER: u32 = 0x901C_5C15;
