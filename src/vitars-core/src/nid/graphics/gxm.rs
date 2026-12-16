/// SceGxm function NIDs.
pub const INITIALIZE: u32 = 0xB0F1_E4EC;
/// The "vsh" entry a system-mode homebrew uses: the same initialisation.
pub const VSH_INITIALIZE: u32 = 0xA04F_5FAC;
pub const TERMINATE: u32 = 0xB627_DE66;
pub const MAP_MEMORY: u32 = 0xC61E_34FC;
pub const MAP_VERTEX_USSE_MEMORY: u32 = 0xFA43_7510;
pub const MAP_FRAGMENT_USSE_MEMORY: u32 = 0x0084_02C6;
pub const CREATE_CONTEXT: u32 = 0xE84C_E5B4;
pub const DESTROY_CONTEXT: u32 = 0xEDDC_5FB2;
pub const CREATE_RENDER_TARGET: u32 = 0x207A_F96B;
pub const DESTROY_RENDER_TARGET: u32 = 0x0B94_C50A;
pub const COLOR_SURFACE_INIT: u32 = 0xED0F_6E25;
/// `sceGxmColorSurfaceInitDisabled`: a colour surface that writes nothing, which is
/// what a depth-only pass (a shadow map, a z-prepass) binds.
pub const COLOR_SURFACE_INIT_DISABLED: u32 = 0x6136_39FA;
pub const DEPTH_STENCIL_SURFACE_INIT: u32 = 0xCA9D_41D1;
pub const DEPTH_STENCIL_SURFACE_INIT_DISABLED: u32 = 0xA41D_B0D6;
pub const SYNC_OBJECT_CREATE: u32 = 0x6A60_13E1;
pub const SYNC_OBJECT_DESTROY: u32 = 0x889A_E88C;
pub const SHADER_PATCHER_CREATE: u32 = 0x0503_2658;
pub const SHADER_PATCHER_DESTROY: u32 = 0xEAA5_B100;
pub const PROGRAM_CHECK: u32 = 0xED8B_6C69;
pub const SHADER_PATCHER_REGISTER_PROGRAM: u32 = 0x2B52_8462;
pub const SHADER_PATCHER_UNREGISTER_PROGRAM: u32 = 0xF103_AF8A;
/// The same teardown, with the patcher's "this program is still referenced" check
/// skipped: a title that drops a whole shader set at once uses it so it need not
/// release every derived program first. Nothing here reference-counts registrations,
/// so it is exactly the unforced form.
pub const SHADER_PATCHER_FORCE_UNREGISTER_PROGRAM: u32 = 0x630D_4B2E;
/// The TRANSFER ENGINE: a fixed-function rectangle move with no scene and no shader.
pub const TRANSFER_COPY: u32 = 0x6231_2BF8;
pub const TRANSFER_DOWNSCALE: u32 = 0xD10F_7EAD;
pub const SHADER_PATCHER_CREATE_VERTEX_PROGRAM: u32 = 0xB7BB_A6D5;
pub const SHADER_PATCHER_CREATE_FRAGMENT_PROGRAM: u32 = 0x4ED2_E49D;
/// `sceGxmShaderPatcherCreateMaskUpdateFragmentProgram`: the patcher's own fragment
/// program for updating the depth/stencil surface's mask bit (see `vita::gxm`).
pub const SHADER_PATCHER_CREATE_MASK_UPDATE_FRAGMENT_PROGRAM: u32 = 0xA443_3427;
pub const SHADER_PATCHER_RELEASE_VERTEX_PROGRAM: u32 = 0xAC1F_F2DA;
/// The patcher's own reference counts, which a title reads to decide whether a
/// program is still shared before releasing it. `psp2/gxm.h` publishes both.
pub const SHADER_PATCHER_GET_VERTEX_PROGRAM_REF_COUNT: u32 = 0xA1A1_6FF6;
pub const SHADER_PATCHER_GET_FRAGMENT_PROGRAM_REF_COUNT: u32 = 0x2C55_50F0;
pub const SHADER_PATCHER_RELEASE_FRAGMENT_PROGRAM: u32 = 0xBE27_43D1;
/// `sceGxmShaderPatcherAddRef{Vertex,Fragment}Program`: one more
/// reference to a live patched program. `psp2/gxm.h` publishes both.
pub const SHADER_PATCHER_ADD_REF_VERTEX_PROGRAM: u32 = 0x0FD1_E589;
pub const SHADER_PATCHER_ADD_REF_FRAGMENT_PROGRAM: u32 = 0x4CD2_D19F;
/// The `SceGxmProgram*` a patched program was created from.
pub const VERTEX_PROGRAM_GET_PROGRAM: u32 = 0xBC52_320E;
pub const FRAGMENT_PROGRAM_GET_PROGRAM: u32 = 0xE0E3_B3F8;
pub const PROGRAM_FIND_PARAMETER_BY_NAME: u32 = 0x2777_94C4;
pub const SHADER_PATCHER_GET_PROGRAM_FROM_ID: u32 = 0xA949_A803;
pub const PROGRAM_PARAMETER_GET_RESOURCE_INDEX: u32 = 0x5C79_D59A;
pub const PROGRAM_GET_PARAMETER_COUNT: u32 = 0xD5D5_FCCD;
pub const PROGRAM_GET_PARAMETER: u32 = 0x06FF_9151;
pub const PROGRAM_PARAMETER_GET_CATEGORY: u32 = 0x1997_DC17;
pub const PROGRAM_PARAMETER_GET_TYPE: u32 = 0x7B90_23C3;
pub const PROGRAM_PARAMETER_GET_COMPONENT_COUNT: u32 = 0xBD29_98D1;
pub const PROGRAM_PARAMETER_GET_CONTAINER_INDEX: u32 = 0xBB58_267D;
pub const PROGRAM_PARAMETER_GET_ARRAY_SIZE: u32 = 0xDBA8_D061;
pub const PROGRAM_PARAMETER_GET_NAME: u32 = 0x6AF8_8A5D;
pub const PROGRAM_PARAMETER_IS_REG_FORMAT: u32 = 0x871E_5009;
pub const PROGRAM_PARAMETER_GET_INDEX: u32 = 0x6E61_DDF5;
pub const BEGIN_SCENE: u32 = 0x8734_FF4E;
pub const END_SCENE: u32 = 0xFE30_0E2F;
pub const SET_VERTEX_PROGRAM: u32 = 0x31FF_8ABD;
pub const SET_FRAGMENT_PROGRAM: u32 = 0xAD2F_48D9;
pub const RESERVE_VERTEX_DEFAULT_UNIFORM_BUFFER: u32 = 0x9711_8913;
pub const SET_UNIFORM_DATA_F: u32 = 0x65DD_0C84;
pub const SET_VERTEX_STREAM: u32 = 0x895D_F2E9;
pub const DRAW: u32 = 0xBC05_9AFC;
pub const DRAW_INSTANCED: u32 = 0x14C4_E7D3;
pub const PAD_HEARTBEAT: u32 = 0x3D25_FCE9;
pub const DISPLAY_QUEUE_ADD_ENTRY: u32 = 0xEC5C_26B5;
pub const DISPLAY_QUEUE_FINISH: u32 = 0xB98C_5B0D;
pub const FINISH: u32 = 0x0733_D8AE;
// Fragment textures.
pub const SET_FRAGMENT_TEXTURE: u32 = 0x29C3_4DF5;
pub const TEXTURE_INIT_LINEAR: u32 = 0x4811_AECB;
pub const TEXTURE_INIT_LINEAR_STRIDED: u32 = 0x6679_BEF0;
pub const TEXTURE_INIT_SWIZZLED: u32 = 0xD572_D547;
pub const TEXTURE_INIT_SWIZZLED_ARBITRARY: u32 = 0x5DBF_BA2C;
pub const TEXTURE_INIT_TILED: u32 = 0xE6F0_DB27;
pub const TEXTURE_SET_DATA: u32 = 0x8558_14C4;
pub const TEXTURE_SET_FORMAT: u32 = 0xFC94_3596;
pub const TEXTURE_SET_MAG_FILTER: u32 = 0xFA69_5FD7;
pub const TEXTURE_SET_MIN_FILTER: u32 = 0x4167_64E3;
pub const TEXTURE_SET_MIP_FILTER: u32 = 0x1CA9_FE0B;
pub const TEXTURE_SET_U_ADDR_MODE: u32 = 0x4281_763E;
pub const TEXTURE_SET_V_ADDR_MODE: u32 = 0x126C_DAA3;
pub const TEXTURE_GET_DATA: u32 = 0x5341_BD46;
pub const TEXTURE_GET_WIDTH: u32 = 0x126A_3EB3;
pub const TEXTURE_GET_HEIGHT: u32 = 0x5420_A086;
pub const TEXTURE_GET_FORMAT: u32 = 0xE868_D2B3;
pub const SET_FRAGMENT_UNIFORM_BUFFER: u32 = 0xEA0F_C310;
pub const SET_VERTEX_UNIFORM_BUFFER: u32 = 0xC680_15E4;
pub const RESERVE_FRAGMENT_DEFAULT_UNIFORM_BUFFER: u32 = 0x7B1F_ABB6;
/// `sceGxmSet{Vertex,Fragment}DefaultUniformBuffer(context, bufferData)` - see
/// `VitaState::set_default_uniform_buffer`.
pub const SET_VERTEX_DEFAULT_UNIFORM_BUFFER: u32 = 0xC697_CAE5;
pub const SET_FRAGMENT_DEFAULT_UNIFORM_BUFFER: u32 = 0xA824_EB24;
// Fixed-function pipeline state setters (see `vita::gxm` render-state handlers).
pub const SET_CULL_MODE: u32 = 0xE1CA_72AE;
pub const SET_TWO_SIDED_ENABLE: u32 = 0x0DE9_AEB7;
pub const SET_FRONT_DEPTH_FUNC: u32 = 0x14BD_831F;
pub const SET_FRONT_DEPTH_BIAS: u32 = 0xAAA9_7F81;
pub const SET_BACK_DEPTH_BIAS: u32 = 0x17B3_BF86;
/// Named by the henkaku wiki's SceGxm export list and the dev wiki's VSH exports;
/// prototypes from vita-headers `gxm.h`.
pub const SET_W_CLAMP_ENABLE: u32 = 0x1BF8_B853;
pub const SET_W_CLAMP_VALUE: u32 = 0xD096_336E;
pub const SET_W_BUFFER_ENABLE: u32 = 0xEED8_6975;
pub const SET_BACK_DEPTH_FUNC: u32 = 0xB042_A4D2;
pub const SET_FRONT_DEPTH_WRITE_ENABLE: u32 = 0xF32C_BF34;
pub const SET_FRONT_FRAGMENT_PROGRAM_ENABLE: u32 = 0x5759_58A8;
pub const SET_BACK_FRAGMENT_PROGRAM_ENABLE: u32 = 0xE26B_4834;
pub const SET_FRONT_POINT_LINE_WIDTH: u32 = 0x0675_2183;
pub const SET_FRONT_POLYGON_MODE: u32 = 0xFD93_209D;
pub const SET_FRONT_STENCIL_REF: u32 = 0x8FA6_FE44;
pub const SET_FRONT_STENCIL_FUNC: u32 = 0xB864_5A9A;
/// `sceGxmSetBackStencilFunc`: the two-sided counterpart, applied when
/// `sceGxmSetTwoSidedEnable` is on. Recorded unconditionally - see `vita::gxm`.
pub const SET_BACK_STENCIL_FUNC: u32 = 0x1A68_C8D2;
pub const SET_VIEWPORT: u32 = 0x3EB3_380B;
pub const SET_VIEWPORT_ENABLE: u32 = 0x814F_61EB;
pub const SET_REGION_CLIP: u32 = 0x70C8_6868;
/// `sceGxmSetValidationEnable`: debug-version validation toggle.
pub const SET_VALIDATION_ENABLE: u32 = 0x8C6A_24C9;
// Surface / texture / parameter getters and sampler-state setters.
pub const COLOR_SURFACE_GET_FORMAT: u32 = 0xF3C1_C6C6;
pub const COLOR_SURFACE_GET_TYPE: u32 = 0x52FD_E962;
pub const COLOR_SURFACE_IS_ENABLED: u32 = 0x0E0E_BB57;
pub const COLOR_SURFACE_SET_CLIP: u32 = 0x8645_6F7B;
pub const COLOR_SURFACE_GET_CLIP: u32 = 0x07DF_EE4B;
pub const COLOR_SURFACE_SET_FORMAT: u32 = 0x5F9A_3A16;
pub const COLOR_SURFACE_GET_GAMMA_MODE: u32 = 0xEE0B_4DF0;
pub const COLOR_SURFACE_SET_DITHER_MODE: u32 = 0x4502_7BAB;
pub const COLOR_SURFACE_GET_DITHER_MODE: u32 = 0x200A_96E1;
pub const TEXTURE_GET_TYPE: u32 = 0xF65D_4917;
/// `_sceGxmProgramParameterGetSemantic` (the exported user variant).
pub const PROGRAM_PARAMETER_GET_SEMANTIC: u32 = 0xAAFD_61D5;
/// `sceGxmProgramParameterGetSemantic` - the public spelling, same signature.
pub const PROGRAM_PARAMETER_GET_SEMANTIC_PUBLIC: u32 = 0xE6D9_C4CE;
pub const PROGRAM_PARAMETER_GET_SEMANTIC_INDEX: u32 = 0xB85C_C13E;
pub const TEXTURE_INIT_CUBE: u32 = 0x11DC_8DC9;
pub const TEXTURE_SET_U_ADDR_MODE_SAFE: u32 = 0x8699_ECF4;
pub const TEXTURE_SET_V_ADDR_MODE_SAFE: u32 = 0xFA22_F6CC;
pub const TEXTURE_SET_LOD_BIAS: u32 = 0xB65E_E6F7;
// Color-surface getters/setters beyond format.
pub const COLOR_SURFACE_GET_DATA: u32 = 0x2DB6_026C;
pub const COLOR_SURFACE_GET_STRIDE_IN_PIXELS: u32 = 0xF33D_9980;
pub const COLOR_SURFACE_SET_GAMMA_MODE: u32 = 0xF5C8_9643;
// Render-target sizing + GPU notification region.
pub const GET_RENDER_TARGET_MEM_SIZE: u32 = 0xB291_C959;
pub const GET_NOTIFICATION_REGION: u32 = 0x8BDE_825A;
// Program reflection: default uniform-buffer size + fragment-program pass type.
pub const PROGRAM_GET_DEFAULT_UNIFORM_BUFFER_SIZE: u32 = 0x8FA3_F9C3;
pub const FRAGMENT_PROGRAM_GET_PASS_TYPE: u32 = 0xCE0B_0A76;
// Texture getters (read back the sticky sampler/format state).
pub const TEXTURE_GET_MIPMAP_COUNT_UNSAFE: u32 = 0x4CC4_2929;
/// The checked variant of the above. GXM ships `Safe`/`Unsafe` pairs of several
/// getters that differ only in whether the argument is validated, so both read the
/// same field and share one handler here - but they are DIFFERENT NIDs, and a title
/// linking the one we did not register gets a hard failure.
pub const TEXTURE_GET_MIPMAP_COUNT: u32 = 0xF7B7_B1E4;
pub const TEXTURE_GET_STRIDE: u32 = 0xB0BD_52F3;
pub const TEXTURE_GET_LOD_BIAS: u32 = 0x2DE5_5DA5;
pub const TEXTURE_GET_U_ADDR_MODE_SAFE: u32 = 0xC037_DA83;
/// The unchecked spellings of the two getters above - same field, same answer.
pub const TEXTURE_GET_U_ADDR_MODE: u32 = 0x2AE2_2788;
pub const TEXTURE_GET_V_ADDR_MODE: u32 = 0x4613_6CA9;
pub const TEXTURE_GET_MIP_FILTER: u32 = 0xCE94_CA15;
pub const TEXTURE_GET_V_ADDR_MODE_SAFE: u32 = 0xD2F0_D9C1;
pub const TEXTURE_GET_MAG_FILTER: u32 = 0xAE7F_BB51;
pub const TEXTURE_GET_MIN_FILTER: u32 = 0x9206_66C6;
pub const TEXTURE_GET_GAMMA_MODE: u32 = 0xF23F_CE81;
pub const TEXTURE_SET_GAMMA_MODE: u32 = 0xA6D9_F4DA;
// Precomputed draw family: bundle a vertex program + streams + draw params into a
// guest-owned block, then replay it via sceGxmDrawPrecomputed.
pub const GET_PRECOMPUTED_DRAW_SIZE: u32 = 0x41BB_D792;
pub const PRECOMPUTED_DRAW_INIT: u32 = 0xA197_F096;
pub const PRECOMPUTED_DRAW_SET_PARAMS: u32 = 0x884D_0D08;
pub const PRECOMPUTED_DRAW_SET_VERTEX_STREAM: u32 = 0x6C93_6214;
pub const DRAW_PRECOMPUTED: u32 = 0xED3F_78B8;
// Precomputed vertex/fragment state: build (size/init/setters) + bind.
pub const GET_PRECOMPUTED_VERTEX_STATE_SIZE: u32 = 0x9D83_CA3B;
pub const GET_PRECOMPUTED_FRAGMENT_STATE_SIZE: u32 = 0x85DE_8506;
pub const PRECOMPUTED_VERTEX_STATE_INIT: u32 = 0xBE93_7F8D;
pub const PRECOMPUTED_FRAGMENT_STATE_INIT: u32 = 0xE297_D7AF;
pub const PRECOMPUTED_VERTEX_STATE_SET_DEFAULT_UNIFORM_BUFFER: u32 = 0x34BF_64E3;
pub const PRECOMPUTED_FRAGMENT_STATE_SET_DEFAULT_UNIFORM_BUFFER: u32 = 0x9123_6858;
pub const PRECOMPUTED_VERTEX_STATE_GET_DEFAULT_UNIFORM_BUFFER: u32 = 0xBE5A_68EF;
pub const PRECOMPUTED_FRAGMENT_STATE_GET_DEFAULT_UNIFORM_BUFFER: u32 = 0xCECB_584A;
pub const PRECOMPUTED_VERTEX_STATE_SET_TEXTURE: u32 = 0x6A29_EB06;
pub const PRECOMPUTED_FRAGMENT_STATE_SET_TEXTURE: u32 = 0x2911_8BF1;
pub const SET_PRECOMPUTED_VERTEX_STATE: u32 = 0xB762_6A93;
pub const SET_PRECOMPUTED_FRAGMENT_STATE: u32 = 0xF895_2750;
// Depth/stencil surface: the whole struct layout is published (`SceGxmDepthStencilSurface`,
// 0x14 bytes), so these setters write the real fields rather than a shadow.
pub const DEPTH_STENCIL_SURFACE_SET_BACKGROUND_DEPTH: u32 = 0x32F2_80F0;
pub const DEPTH_STENCIL_SURFACE_SET_BACKGROUND_STENCIL: u32 = 0xF5D3_F3E8;
pub const DEPTH_STENCIL_SURFACE_SET_FORCE_LOAD_MODE: u32 = 0x0C44_ACD7;
pub const DEPTH_STENCIL_SURFACE_SET_FORCE_STORE_MODE: u32 = 0x12AA_A7AF;
// Back-face render state (the front-face counterparts are above).
pub const SET_BACK_DEPTH_WRITE_ENABLE: u32 = 0xC18B_706B;
pub const SET_BACK_POLYGON_MODE: u32 = 0xF66E_C6FE;
// Occlusion queries.
pub const SET_VISIBILITY_BUFFER: u32 = 0x7767_EC49;
pub const SET_FRONT_VISIBILITY_TEST_ENABLE: u32 = 0x3045_9117;
pub const SET_FRONT_VISIBILITY_TEST_INDEX: u32 = 0x1262_5C34;
pub const SET_FRONT_VISIBILITY_TEST_OP: u32 = 0xD0E3_CD9A;
/// The BACK-face twins of the three above - see `VitaState::back_visibility`.
pub const SET_BACK_VISIBILITY_TEST_ENABLE: u32 = 0x17CF_46B9;
pub const SET_BACK_VISIBILITY_TEST_INDEX: u32 = 0xAE78_86FE;
pub const SET_BACK_VISIBILITY_TEST_OP: u32 = 0xC83F_0AB3;
// Unmapping: the inverse of the three map calls.
pub const UNMAP_MEMORY: u32 = 0x828C_68E8;
pub const UNMAP_VERTEX_USSE_MEMORY: u32 = 0x0991_34F5;
pub const UNMAP_FRAGMENT_USSE_MEMORY: u32 = 0x80CC_EDBB;
// Colour surface: the scale mode `Init` takes, and a data-pointer rebind.
pub const COLOR_SURFACE_GET_SCALE_MODE: u32 = 0x6E3F_A74D;
pub const COLOR_SURFACE_SET_SCALE_MODE: u32 = 0x6B96_EDF7;
pub const SET_YUV_PROFILE: u32 = 0xB329_17F0;
pub const COLOR_SURFACE_SET_DATA: u32 = 0x537C_A400;
// Reflection + render-target/notification.
pub const PROGRAM_GET_TYPE: u32 = 0x04BB_3C59;
pub const PROGRAM_GET_FRAGMENT_PROGRAM_INPUTS: u32 = 0xC692_4709;
/// `sceGxmProgramGetSize`: the byte length the container header declares.
pub const PROGRAM_GET_SIZE: u32 = 0xBF5E_2090;
/// `sceGxmPrecomputedDrawSetParamsInstanced`: `SetParams` plus an index wrap, the
/// same extra argument `sceGxmDrawInstanced` takes.
pub const PRECOMPUTED_DRAW_SET_PARAMS_INSTANCED: u32 = 0x3A7B_1633;
pub const PROGRAM_FIND_PARAMETER_BY_SEMANTIC: u32 = 0x7FFF_DD7A;
/// `sceGxmProgramFindParameterBySemantic`: the public export of the same lookup.
pub const PROGRAM_FIND_PARAMETER_BY_SEMANTIC_PUBLIC: u32 = 0x633C_AA54;
pub const RENDER_TARGET_GET_DRIVER_MEM_BLOCK: u32 = 0x4955_3737;
pub const NOTIFICATION_WAIT: u32 = 0x9F44_8E79;
// Vertex-stage texture bind, cube-arbitrary init, paletted textures.
pub const SET_VERTEX_TEXTURE: u32 = 0x16C9_D339;
/// `sceGxmSetVertexTexture` under its PUBLIC NID (a football title imports this one;
/// `_sceGxmSetVertexTexture` above is the underscored export). Same handler.
pub const SET_VERTEX_TEXTURE_PUBLIC: u32 = 0x9EB4_380F;
/// `sceGxmShaderPatcherGet{Buffer,VertexUsse,FragmentUsse}MemAllocated(patcher,
/// unsigned int *out)`: how much of the patcher's pools is in use. This patcher
/// allocates nothing from the guest's pools, so zero is its truthful answer.
pub const SHADER_PATCHER_GET_BUFFER_MEM_ALLOCATED: u32 = 0xC694_D039;
pub const SHADER_PATCHER_GET_VERTEX_USSE_MEM_ALLOCATED: u32 = 0x7D2F_83C1;
pub const SHADER_PATCHER_GET_FRAGMENT_USSE_MEM_ALLOCATED: u32 = 0x3C9D_DB4A;
/// `unsigned int sceGxmShaderPatcherGetHostMemAllocated(patcher)` - the RETURN value, not an
/// out-param. This patcher never calls the guest's host-alloc callback, so 0 is exact.
pub const SHADER_PATCHER_GET_HOST_MEM_ALLOCATED: u32 = 0x9DBB_C71C;
/// `sceGxmTransferFinish(void)`: wait for every transfer-unit job. `sceGxmTransferCopy`
/// / `Downscale` are NOT implemented (a call is a hard failure that names it), so there
/// is never a job to wait for and 0 is exact.
pub const TRANSFER_FINISH: u32 = 0x4522_9C39;
pub const TEXTURE_INIT_CUBE_ARBITRARY: u32 = 0xE3DF_5E3B;
pub const TEXTURE_SET_PALETTE: u32 = 0xDD6A_ABFA;
pub const TEXTURE_GET_PALETTE: u32 = 0x0D18_9C30;
// Precomputed: the whole-array setters and the non-default uniform-buffer slots.
pub const PRECOMPUTED_DRAW_SET_ALL_VERTEX_STREAMS: u32 = 0xB6C6_F571;
pub const PRECOMPUTED_FRAGMENT_STATE_SET_ALL_TEXTURES: u32 = 0xC383_DE39;
pub const PRECOMPUTED_VERTEX_STATE_SET_ALL_TEXTURES: u32 = 0xC40C_9127;
/// The old-SDK import NID of the same call.
pub const PRECOMPUTED_VERTEX_STATE_SET_ALL_TEXTURES_16XX: u32 = 0x8FF6_8274;
pub const PRECOMPUTED_FRAGMENT_STATE_SET_ALL_UNIFORM_BUFFERS: u32 = 0x5A78_3DC3;
pub const PRECOMPUTED_FRAGMENT_STATE_SET_UNIFORM_BUFFER: u32 = 0xB452_F1FB;
pub const PRECOMPUTED_VERTEX_STATE_SET_ALL_UNIFORM_BUFFERS: u32 = 0x0389_861D;
pub const PRECOMPUTED_VERTEX_STATE_SET_UNIFORM_BUFFER: u32 = 0xDBF9_7ED6;
/// The shader patcher's USER DATA slot: one opaque word GXM keeps beside the patcher
/// on the title's behalf (typically its allocator's `this`). Published in `psp2/gxm.h`
/// as a `(patcher, void *userData)` pair with the getter below.
pub const SHADER_PATCHER_SET_USER_DATA: u32 = 0xF9B8_FCFD;
pub const SHADER_PATCHER_GET_USER_DATA: u32 = 0x96A7_E6DD;
/// `sceGxmWaitEvent`: block until the GPU has finished the work submitted before it.
/// No published prototype - see `vita::gxm::wait_event` for what is and is not known.
pub const WAIT_EVENT: u32 = 0x8BD9_4593;
/// The two-sided counterpart of [`SET_FRONT_STENCIL_REF`], applied when
/// `sceGxmSetTwoSidedEnable` is on.
pub const SET_BACK_STENCIL_REF: u32 = 0x866A_0517;
/// `sceGxmProgramIsFragColorUsed`: whether a fragment program READS the frame buffer
/// it is writing (programmable blending). Answered from the program itself - see
/// `vita::gxm::program_is_frag_color_used`.
pub const PROGRAM_IS_FRAG_COLOR_USED: u32 = 0x104F_23F4;
/// `sceGxmProgramIsDiscardUsed` - see `vita::gxm::program_is_discard_used`.
pub const PROGRAM_IS_DISCARD_USED: u32 = 0x029B_4F1C;
/// `sceGxmProgramIsDepthReplaceUsed` - see `vita::gxm::program_is_depth_replace_used`.
pub const PROGRAM_IS_DEPTH_REPLACE_USED: u32 = 0x8961_3EF2;
/// `sceGxmProgramIsSpriteCoordUsed` - see `vita::gxm::program_is_sprite_coord_used`.
pub const PROGRAM_IS_SPRITE_COORD_USED: u32 = 0xE63C_53D8;
/// The texture's minimum mip LEVEL, which unlike every other sampler field is split
/// across control words 2 and 3 (`psp2/gxm.h`'s `lod_min0`/`lod_min1`).
pub const TEXTURE_SET_LOD_MIN: u32 = 0xB79E_43DD;
pub const TEXTURE_GET_LOD_MIN: u32 = 0xBE52_4A2C;
/// The setter half of [`TEXTURE_GET_MIPMAP_COUNT`]'s field.
pub const TEXTURE_SET_MIPMAP_COUNT: u32 = 0xD2DC_4643;
pub const TEXTURE_SET_STRIDE: u32 = 0x58D0_EB0A;
pub const TEXTURE_SET_WIDTH: u32 = 0x2EA1_78BE;
pub const TEXTURE_SET_HEIGHT: u32 = 0xAEE7_FDD1;
/// The underscore-prefixed exports of the same two setters.
pub const TEXTURE_SET_WIDTH_INTERNAL: u32 = 0x5A69_0B60;
pub const TEXTURE_SET_HEIGHT_INTERNAL: u32 = 0x1B20_D5DF;
pub const TEXTURE_GET_NORMALIZE_MODE: u32 = 0x512B_B86C;
pub const TEXTURE_SET_NORMALIZE_MODE: u32 = 0xCE8D_DAD0;
pub const TEXTURE_VALIDATE: u32 = 0x5331_BED3;
pub const DEPTH_STENCIL_SURFACE_GET_BACKGROUND_DEPTH: u32 = 0x269B_56BE;
pub const DEPTH_STENCIL_SURFACE_GET_BACKGROUND_MASK: u32 = 0x85D4_DEFE;
pub const DEPTH_STENCIL_SURFACE_GET_BACKGROUND_STENCIL: u32 = 0xAAFC_062B;
pub const DEPTH_STENCIL_SURFACE_GET_FORCE_LOAD_MODE: u32 = 0x2F5C_C20C;
pub const DEPTH_STENCIL_SURFACE_GET_FORCE_STORE_MODE: u32 = 0x544A_A05A;
pub const DEPTH_STENCIL_SURFACE_GET_FORMAT: u32 = 0x8504_038D;
pub const DEPTH_STENCIL_SURFACE_GET_STRIDE_IN_SAMPLES: u32 = 0x1162_8789;
pub const DEPTH_STENCIL_SURFACE_IS_ENABLED: u32 = 0x0822_00E1;
pub const DEPTH_STENCIL_SURFACE_SET_BACKGROUND_MASK: u32 = 0xF28A_688A;
pub const PROGRAM_PARAMETER_IS_SAMPLER_CUBE: u32 = 0xF7AA_978B;
pub const CREATE_DEFERRED_CONTEXT: u32 = 0x249D_5B00;
pub const DESTROY_DEFERRED_CONTEXT: u32 = 0xD6A2_FF2F;
pub const BEGIN_COMMAND_LIST: u32 = 0x944D_3F83;
pub const END_COMMAND_LIST: u32 = 0x36D8_5916;
pub const EXECUTE_COMMAND_LIST: u32 = 0xE8E1_39DD;
pub const SET_DEFERRED_CONTEXT_VDM_BUFFER: u32 = 0x0B9D_13CE;
pub const SET_DEFERRED_CONTEXT_VERTEX_BUFFER: u32 = 0x27CA_D127;
pub const SET_DEFERRED_CONTEXT_FRAGMENT_BUFFER: u32 = 0xC6B3_FCD0;
pub const GET_DEFERRED_CONTEXT_VDM_BUFFER: u32 = 0xAD8C_2EBA;
pub const GET_DEFERRED_CONTEXT_VERTEX_BUFFER: u32 = 0x8763_2B9C;
pub const GET_DEFERRED_CONTEXT_FRAGMENT_BUFFER: u32 = 0xFA08_1D05;
pub const PUSH_USER_MARKER: u32 = 0x3276_C475;
pub const POP_USER_MARKER: u32 = 0x4FA0_73A6;
pub const SET_USER_MARKER: u32 = 0xC7A8_CB77;
/// `sceGxmBeginSceneEx`: `sceGxmBeginScene` with the depth/stencil surface split into
/// the one the scene LOADS from and the one it STORES to - see `vita::gxm::begin_scene_ex`.
pub const BEGIN_SCENE_EX: u32 = 0x4709_CF5A;
/// `sceGxmMidSceneFlush` - see `vita::gxm::mid_scene_flush`.
pub const MID_SCENE_FLUSH: u32 = 0x2B5C_0444;
/// `_sceGxmMidSceneFlush`, same signature as the sce form.
pub const MID_SCENE_FLUSH_UNDERSCORE: u32 = 0x51FE_0899;
/// `sceGxmTransferFill` - see `vita::gxm::transfer_fill`.
pub const TRANSFER_FILL: u32 = 0x69DD_FF5E;
/// `sceGxmProgramIsNativeColorUsed` - see `vita::gxm::program_is_native_color_used`.
pub const PROGRAM_IS_NATIVE_COLOR_USED: u32 = 0xA429_7E57;
