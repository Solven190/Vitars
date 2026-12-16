/// `SceLibXml`: the C++ XML library (see [`crate::vita::sce_xml`]). Every name here is
/// the DEMANGLED form of the symbol the NID belongs to, so the constant's name carries
/// the signature: `..._EY` takes an `unsigned long long`, `..._EPKNS0_6StringEb` a
/// `const String*` and a `bool`. From `vita-headers/db/360/SceLibXml.yml`, library
/// `SceLibXml` (`0xC2B2_2E99`).
/// `sce::Xml::MemAllocator::MemAllocator()` / `~MemAllocator()`
pub const MEM_ALLOCATOR_CTOR: u32 = 0xE982_E681;
pub const MEM_ALLOCATOR_DTOR: u32 = 0x1BE0_22EA;
/// `sce::Xml::Initializer::Initializer()` / `~Initializer()` / `initialize(const InitParameter*)`
pub const INITIALIZER_CTOR: u32 = 0xBF13_FDE6;
pub const INITIALIZER_DTOR: u32 = 0xB454_7C88;
pub const INITIALIZER_INITIALIZE: u32 = 0xECFA_6A2A;
/// `sce::Xml::Dom::DocumentBuilder::...`
pub const BUILDER_CTOR: u32 = 0x7024_92EA;
pub const BUILDER_DTOR: u32 = 0x19D0_E024;
pub const BUILDER_INITIALIZE: u32 = 0xBBAC_FE87;
pub const BUILDER_GET_DOCUMENT: u32 = 0x1A29_526B;
pub const BUILDER_SET_RESOLVE_ENTITY: u32 = 0xA243_1C2B;
pub const BUILDER_SET_SKIP_IGNORABLE_TEXT: u32 = 0xB8C4_D13C;
pub const BUILDER_SET_SKIP_IGNORABLE_WHITESPACE: u32 = 0xF351_D753;
pub const BUILDER_PARSE: u32 = 0x7744_DD14;
/// `sce::Xml::Dom::Document::...`
pub const DOCUMENT_DTOR: u32 = 0xFB20_7925;
pub const DOCUMENT_GET_ROOT: u32 = 0xB34D_9672;
pub const DOCUMENT_GET_FIRST_CHILD: u32 = 0x3028_E05D;
pub const DOCUMENT_GET_SIBLING: u32 = 0xE3D0_A78A;
pub const DOCUMENT_GET_FIRST_ATTR: u32 = 0xEC85_6072;
pub const DOCUMENT_GET_NODE_NAME: u32 = 0x471A_22E8;
pub const DOCUMENT_GET_NODE_TYPE: u32 = 0x62D3_CB44;
pub const DOCUMENT_GET_TEXT: u32 = 0x36AC_FF5E;
/// `sce::Xml::Dom::Node::...`
pub const NODE_CTOR: u32 = 0x088C_100E;
pub const NODE_DTOR: u32 = 0x8F2E_B967;
pub const NODE_GET_NODE_NAME: u32 = 0xE126_9956;
pub const NODE_GET_NODE_VALUE: u32 = 0x4F2D_5541;
/// `sce::Xml::String::String()`
pub const STRING_CTOR: u32 = 0xA175_02C1;
