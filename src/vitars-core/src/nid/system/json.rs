/// SceLibJson: the C++ JSON library (see `vita::services`).
/// From `vita-headers/db/360/SceLibJson.yml`, library `SceLibJson`
/// (`0x0854_B69C`). The names below are the db's spellings: twelve of the
/// sixty-three arrived in the game's log with a spurious const qualifier
/// (`_ZNK` where the db and the header have plain `_ZN`, e.g. the two
/// default constructors and `clear`/`serialize`); the NIDs match the db
/// exactly, so the db spelling is what is recorded here.
pub const VALUE_GET_ARRAY: u32 = 0x0009_26DB;
pub const VALUE_CTOR_ARRAY: u32 = 0x0E91_7571;
pub const ARRAY_END: u32 = 0x0F53_3297;
pub const OBJECT_BEGIN: u32 = 0x192F_E2BF;
pub const VALUE_CTOR_I64: u32 = 0x1B23_D989;
pub const ARRAY_PUSH_BACK: u32 = 0x21AE_1E00;
pub const ARRAY_ITER_INC: u32 = 0x2441_3A1E;
pub const STRING_COMPARE_CSTR: u32 = 0x267A_86A3;
pub const OBJECT_ITER_DTOR: u32 = 0x2A47_D045;
pub const OBJECT_ITER_CTOR: u32 = 0x2E89_608C;
pub const INITIALIZER_TERMINATE: u32 = 0x30AD_8C6A;
pub const STRING_C_STR: u32 = 0x327D_74CE;
pub const ARRAY_ITER_ARROW: u32 = 0x33BE_3C5D;
pub const VALUE_SET_NULL_ACCESS_CALLBACK: u32 = 0x349F_2D89;
pub const VALUE_GET_UINTEGER: u32 = 0x35EA_AEDA;
pub const STRING_LENGTH: u32 = 0x35F9_74C1;
pub const MEM_ALLOCATOR_NOTIFY_ERROR: u32 = 0x38C5_1D0C;
pub const VALUE_TO_STRING: u32 = 0x3974_8AF8;
pub const VALUE_INDEX_UINT: u32 = 0x3CE5_DEC7;
pub const OBJECT_DTOR: u32 = 0x3CF6_AF04;
pub const MEM_ALLOCATOR_DTOR: u32 = 0x47A5_6DF5;
pub const OBJECT_ITER_ASSIGN: u32 = 0x52D0_81C4;
pub const INITIALIZER_CTOR: u32 = 0x5405_EE04;
pub const ARRAY_ITER_NE: u32 = 0x5467_A38D;
pub const PARSER_PARSE_BUF: u32 = 0x59B1_A5B8;
pub const MEM_ALLOCATOR_CTOR: u32 = 0x5EC4_F6CB;
pub const OBJECT_ASSIGN: u32 = 0x63E9_610C;
pub const VALUE_GET_INTEGER: u32 = 0x6861_C3CC;
pub const STRING_CTOR: u32 = 0x6921_25B6;
pub const VALUE_ASSIGN: u32 = 0x705E_D2BB;
pub const STRING_CTOR_CSTR: u32 = 0x7070_3FC7;
pub const VALUE_CTOR: u32 = 0x7A9D_ECC0;
pub const OBJECT_ITER_NE: u32 = 0x7B74_D109;
pub const VALUE_GET_BOOLEAN: u32 = 0x7DDF_CAE2;
pub const ARRAY_CTOR: u32 = 0x8090_B2D1;
pub const ARRAY_ITER_DEREF: u32 = 0x81EF_83DC;
pub const ARRAY_BEGIN: u32 = 0x8207_4D93;
pub const ARRAY_ITER_DTOR: u32 = 0x866C_0131;
pub const VALUE_SET_OBJECT: u32 = 0x8725_FD85;
pub const OBJECT_INDEX: u32 = 0x8F2E_1720;
pub const OBJECT_ITER_ARROW: u32 = 0x8FA7_8056;
pub const VALUE_SET_TYPE: u32 = 0x925E_89F8;
pub const ARRAY_SIZE: u32 = 0x9DC0_7B95;
pub const STRING_SIZE: u32 = 0xA15F_63C1;
pub const INITIALIZER_DTOR: u32 = 0xA19A_A8B4;
pub const INITIALIZER_INITIALIZE: u32 = 0xA3EA_44E9;
pub const VALUE_GET_TYPE: u32 = 0xA95E_F0EC;
pub const ARRAY_DTOR: u32 = 0xAA0C_1A25;
pub const OBJECT_ITER_INC: u32 = 0xAEC3_AD59;
pub const OBJECT_CTOR: u32 = 0xB669_382C;
pub const STRING_DTOR: u32 = 0xB70F_12A8;
pub const VALUE_CTOR_STRING: u32 = 0xB758_2884;
pub const VALUE_GET_STRING: u32 = 0xBC33_91BE;
pub const STRING_ASSIGN: u32 = 0xC3D2_2030;
pub const VALUE_CLEAR: u32 = 0xC981_3AC7;
pub const OBJECT_END: u32 = 0xCB50_C919;
pub const VALUE_SERIALIZE: u32 = 0xCFC4_D75F;
pub const VALUE_INDEX_CSTR: u32 = 0xD5B3_E509;
pub const OBJECT_CTOR_COPY: u32 = 0xD707_0313;
pub const VALUE_DTOR: u32 = 0xE076_48EC;
pub const VALUE_CTOR_OBJECT: u32 = 0xE1DF_AB01;
pub const VALUE_COUNT: u32 = 0xF14E_07A2;
pub const VALUE_GET_OBJECT: u32 = 0xF793_E30D;
