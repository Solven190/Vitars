/// SceSysmem (kernel memory) function NIDs.
pub const ALLOC_MEM_BLOCK: u32 = 0xB9D5_EBDE;
pub const GET_MEM_BLOCK_BASE: u32 = 0xB8EF_5818;
pub const FREE_MEM_BLOCK: u32 = 0xA91E_15EE;
/// SceDebugLed's user-mode export, declared in the same module as the kernel's
/// `ksceKernelSetGPO` and sharing its NID.
pub const SET_GPO: u32 = 0x78E7_02D3;
/// SceDebugLed's invoke pair: call a debug LED handler if one is registered.
/// Registration is a driver-only export, so none can be registered here.
pub const DEBUG_LED_INVOKE_HANDLE0: u32 = 0x2B6E_ABAD;
pub const DEBUG_LED_INVOKE_HANDLE1: u32 = 0x0E6B_9890;
/// Resolve an address back to the memory block that contains it.
pub const FIND_MEM_BLOCK_BY_ADDR: u32 = 0xA33B_99D1;
/// ...and describe that block (base, size, cacheability, access, type).
pub const GET_MEM_BLOCK_INFO_BY_ADDR: u32 = 0x4010_AD65;
pub const GET_MEM_BLOCK_INFO_BY_RANGE: u32 = 0x006F_3DB4;
pub const CHECK_MODEL_CAPABILITY: u32 = 0x0144_FBD9;
pub const GET_MODEL: u32 = 0xD0D4_F729;
pub const GET_MODEL_FOR_CDIALOG: u32 = 0xA2CB_322F;
pub const IS_PS_VITA_TV: u32 = 0x1453_A5E5;
/// The one CPU guest threads run on; see `vita::libkernel::get_cpu_id`.
pub const GET_CPU_ID: u32 = 0x2704_CFEE;
/// `sceKernelGetFreeMemorySize`: what is left in each user partition.
pub const GET_FREE_MEMORY_SIZE: u32 = 0x87CC_580B;
/// The JIT interface: a block meant for code the process generates, and the calls that
/// switch it between writable and executable and flush it.
pub const ALLOC_MEM_BLOCK_FOR_VM: u32 = 0xE2D7_E137;
pub const OPEN_VM_DOMAIN: u32 = 0x9CA3_EB2B;
pub const CLOSE_VM_DOMAIN: u32 = 0xD6CA_56CA;
pub const SYNC_VM_DOMAIN: u32 = 0x19D2_A81A;
