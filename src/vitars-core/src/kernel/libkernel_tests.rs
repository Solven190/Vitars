use super::*;

#[cfg(test)]
mod atomic_tests {
    //! `sceKernelAtomic*` against guest memory: the value each form returns (new vs old,
    //! sign-extended), and that a narrow store leaves the rest of its word alone.
    use super::*;
    use crate::{SliceMemory, VFP_ARG_COUNT};
    use crate::REG_COUNT;

    const WORD: u32 = 0x100;

    /// Run one op on a fresh context over `bytes`; returns (r0, outcome was Continue).
    fn op(bytes: &mut [u8], o: AtomicOp, bits: u32, args: [u32; 3]) -> (u32, bool) {
        let mut regs = [0u32; REG_COUNT];
        regs[..3].copy_from_slice(&args);
        let mut vfp = [0u32; VFP_ARG_COUNT];
        let mut mem = SliceMemory(bytes);
        let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
        let out = atomic(&mut ctx, o, bits);
        (ctx.regs[0], matches!(out, SvcOutcome::Continue))
    }

    fn word(bytes: &[u8]) -> u32 {
        u32::from_le_bytes(bytes[WORD as usize..WORD as usize + 4].try_into().unwrap())
    }

    fn set_word(bytes: &mut [u8], v: u32) {
        bytes[WORD as usize..WORD as usize + 4].copy_from_slice(&v.to_le_bytes());
    }

    #[test]
    fn thirty_two_bit_forms_return_new_or_old_as_named() {
        let mut b = vec![0u8; 0x200];
        set_word(&mut b, 10);
        assert_eq!(op(&mut b, AtomicOp::AddAndGet, 32, [WORD, 5, 0]).0, 15);
        assert_eq!(op(&mut b, AtomicOp::GetAndSub, 32, [WORD, 3, 0]).0, 15);
        assert_eq!(word(&b), 12);
        assert_eq!(op(&mut b, AtomicOp::GetAndClear, 32, [WORD, 4, 0]).0, 12);
        assert_eq!(word(&b), 8);
        assert_eq!(op(&mut b, AtomicOp::OrAndGet, 32, [WORD, 3, 0]).0, 11);
        assert_eq!(op(&mut b, AtomicOp::XorAndGet, 32, [WORD, 1, 0]).0, 10);
        assert_eq!(
            op(&mut b, AtomicOp::GetAndSet, 32, [WORD, 0xFFFF_FFFF, 0]).0,
            10
        );
        assert_eq!(op(&mut b, AtomicOp::AndAndGet, 32, [WORD, 0xF0, 0]).0, 0xF0);
    }

    #[test]
    fn compare_and_set_and_add_unless_store_only_on_their_condition() {
        let mut b = vec![0u8; 0x200];
        set_word(&mut b, 7);
        // A mismatch returns the current value and stores nothing.
        assert_eq!(op(&mut b, AtomicOp::CompareAndSet, 32, [WORD, 6, 99]).0, 7);
        assert_eq!(word(&b), 7);
        assert_eq!(op(&mut b, AtomicOp::CompareAndSet, 32, [WORD, 7, 99]).0, 7);
        assert_eq!(word(&b), 99);
        // AddUnless: false (nothing added) when the store holds `cmpv`.
        assert_eq!(op(&mut b, AtomicOp::AddUnless, 32, [WORD, 1, 99]).0, 0);
        assert_eq!(word(&b), 99);
        assert_eq!(op(&mut b, AtomicOp::AddUnless, 32, [WORD, 1, 5]).0, 1);
        assert_eq!(word(&b), 100);
    }

    #[test]
    fn narrow_stores_touch_only_their_bytes_and_sign_extend() {
        let mut b = vec![0u8; 0x200];
        set_word(&mut b, 0x1122_3344);
        // Byte 2 (0x22) + 0x70 = 0x92, a negative SceInt8: returned sign-extended.
        assert_eq!(
            op(&mut b, AtomicOp::AddAndGet, 8, [WORD + 2, 0x70, 0]).0,
            0xFFFF_FF92
        );
        assert_eq!(word(&b), 0x1192_3344);
        // The high halfword, wrapping: 0x1192 - 0x1193 = 0xFFFF = -1.
        assert_eq!(
            op(&mut b, AtomicOp::SubAndGet, 16, [WORD + 2, 0x1193, 0]).0,
            0xFFFF_FFFF
        );
        assert_eq!(word(&b), 0xFFFF_3344);
        // The low byte's CompareAndSet compares only its own bits.
        assert_eq!(
            op(&mut b, AtomicOp::CompareAndSet, 8, [WORD, 0x44, 0x55]).0,
            0x44
        );
        assert_eq!(word(&b), 0xFFFF_3355);
        // ClearMask is void: it changes the store and leaves r0 as the call left it.
        op(&mut b, AtomicOp::ClearMask, 16, [WORD, 0x3300, 0]);
        assert_eq!(word(&b), 0xFFFF_0055);
    }

    #[test]
    fn a_null_or_misaligned_store_stops_the_run() {
        let mut b = vec![0u8; 0x200];
        assert!(!op(&mut b, AtomicOp::AddAndGet, 32, [0, 1, 0]).1);
        assert!(!op(&mut b, AtomicOp::AddAndGet, 32, [WORD + 2, 1, 0]).1);
        assert!(!op(&mut b, AtomicOp::AddAndGet, 16, [WORD + 1, 1, 0]).1);
        assert!(op(&mut b, AtomicOp::AddAndGet, 8, [WORD + 3, 1, 0]).1);
    }
}

#[cfg(test)]
mod clib_search_tests {
    use super::*;
    use crate::world::DeterministicWorld;
    use crate::{SliceMemory, VFP_ARG_COUNT};
    use crate::REG_COUNT;

    #[test]
    fn clib_search_and_case_forms_follow_c_semantics() {
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        let mut b = vec![0u8; 0x400];
        b[0x100..0x10a].copy_from_slice(b"AbcaBC\0xyz");
        b[0x120..0x123].copy_from_slice(b"BC\0");
        b[0x140..0x141].copy_from_slice(b"\0");
        b[0x160..0x165].copy_from_slice(b"dst\0\0");
        b[0x180..0x186].copy_from_slice(b"append");
        let mut run = |b: &mut [u8], nid: u32, args: [u32; 3]| {
            let mut regs = [0u32; REG_COUNT];
            regs[..3].copy_from_slice(&args);
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(b);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let outcome = super::super::super::dispatch(0, nid, &mut ctx, &mut st);
            assert!(matches!(outcome, SvcOutcome::Continue), "{nid:#010x}");
            ctx.regs[0]
        };
        // sceClibStrchr: first match, terminator, and absence.
        assert_eq!(run(&mut b, 0x6140_76B7, [0x100, b'c' as u32, 0]), 0x102);
        assert_eq!(run(&mut b, 0x6140_76B7, [0x100, 0, 0]), 0x106);
        assert_eq!(run(&mut b, 0x6140_76B7, [0x100, b'z' as u32, 0]), 0);
        // sceClibStrstr: substring, empty needle, and absence.
        assert_eq!(run(&mut b, 0xE265_498B, [0x100, 0x120, 0]), 0x104);
        assert_eq!(run(&mut b, 0xE265_498B, [0x100, 0x140, 0]), 0x100);
        assert_eq!(run(&mut b, 0xE265_498B, [0x120, 0x100, 0]), 0);
        // sceClibMemchr searches raw bytes only within the given length.
        assert_eq!(run(&mut b, 0x407D_6153, [0x100, 0, 10]), 0x106);
        assert_eq!(run(&mut b, 0x407D_6153, [0x100, b'x' as u32, 6]), 0);
        // sceClibStrncat appends at most len bytes and always terminates.
        assert_eq!(run(&mut b, 0xA37E_6383, [0x160, 0x180, 3]), 0x160);
        assert_eq!(&b[0x160..0x168], b"dstapp\0\0");
        // sceClibTolower / sceClibToupper fold ASCII and leave other bytes alone.
        assert_eq!(run(&mut b, 0x4C54_71BC, [b'Q' as u32, 0, 0]), b'q' as u32);
        assert_eq!(run(&mut b, 0xB033_5388, [b'q' as u32, 0, 0]), b'Q' as u32);
        assert_eq!(run(&mut b, 0x4C54_71BC, [0xC3, 0, 0]), 0xC3);
        assert_eq!(run(&mut b, 0xB033_5388, [b'7' as u32, 0, 0]), b'7' as u32);
    }
}

#[cfg(test)]
mod clib_strl_tests {
    use super::*;
    use crate::world::DeterministicWorld;
    use crate::{SliceMemory, VFP_ARG_COUNT};
    use crate::REG_COUNT;

    #[test]
    fn strl_forms_bound_and_terminate() {
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        let mut b = vec![0xEEu8; 0x400];
        b[0x100..0x108].copy_from_slice(b"abcdefg\0");
        b[0x140..0x145].copy_from_slice(b"xy\0zz");
        b[0x180..0x184].copy_from_slice(b"abcd");
        let mut run = |b: &mut [u8], nid: u32, args: [u32; 3]| {
            let mut regs = [0u32; REG_COUNT];
            regs[..3].copy_from_slice(&args);
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(b);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let outcome = super::super::super::dispatch(0, nid, &mut ctx, &mut st);
            assert!(matches!(outcome, SvcOutcome::Continue), "{nid:#010x}");
            ctx.regs[0]
        };
        assert_eq!(run(&mut b, 0x2CDF_CD1C, [0x140, 0x100, 4]), 7);
        assert_eq!(&b[0x140..0x147], b"abc\0z\xee\xee");
        assert_eq!(run(&mut b, 0x2CDF_CD1C, [0x140, 0x100, 0]), 7);
        assert_eq!(&b[0x140..0x144], b"abc\0");
        assert_eq!(run(&mut b, 0x70CB_C2D5, [0x140, 0x100, 6]), 10);
        assert_eq!(&b[0x140..0x147], b"abcab\0\xee");
        assert_eq!(run(&mut b, 0x70CB_C2D5, [0x180, 0x100, 4]), 11);
        assert_eq!(&b[0x180..0x184], b"abcd");
    }
}

#[cfg(test)]
mod clib_chk_tests {
    use super::*;
    use crate::world::DeterministicWorld;
    use crate::{SliceMemory, VFP_ARG_COUNT};
    use crate::REG_COUNT;

    #[test]
    fn chk_forms_check_capacity_then_run_the_plain_form() {
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        let mut b = vec![0xEEu8; 0x400];
        b[0x100..0x108].copy_from_slice(b"abcdefg\0");
        b[0x140..0x145].copy_from_slice(b"xy\0zz");
        b[0x180..0x185].copy_from_slice(b"ab\0zz");
        b[0x1c0..0x1c4].copy_from_slice(b"abcd");
        b[0x200..0x208].copy_from_slice(b"n=%d\0\0\0\0");
        let mut run = |b: &mut [u8], nid: u32, args: [u32; 6]| -> (bool, u32) {
            let mut regs = [0u32; REG_COUNT];
            regs[..4].copy_from_slice(&args[..4]);
            regs[13] = 0x3c0;
            b[0x3c0..0x3c4].copy_from_slice(&args[4].to_le_bytes());
            b[0x3c4..0x3c8].copy_from_slice(&args[5].to_le_bytes());
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(b);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let outcome = super::super::super::dispatch(0, nid, &mut ctx, &mut st);
            (matches!(outcome, SvcOutcome::Continue), ctx.regs[0])
        };
        // Memory forms: capacity below the byte count stops before writing.
        assert_eq!(run(&mut b, 0x1F94_EF45, [0x140, 0x100, 3, 3, 0, 0]), (true, 0x140));
        assert_eq!(&b[0x140..0x145], b"abczz");
        assert!(!run(&mut b, 0x1F94_EF45, [0x140, 0x100, 4, 3, 0, 0]).0);
        assert_eq!(&b[0x140..0x145], b"abczz");
        assert!(!run(&mut b, 0xA180_68FC, [0x101, 0x100, 4, 3, 0, 0]).0);
        assert_eq!(run(&mut b, 0xA180_68FC, [0x101, 0x100, 3, 3, 0, 0]), (true, 0x101));
        assert_eq!(&b[0x100..0x105], b"aabce");
        assert!(!run(&mut b, 0xD19B_6DC5, [0x140, b'Q' as u32, 2, 1, 0, 0]).0);
        assert_eq!(run(&mut b, 0xD19B_6DC5, [0x140, b'Q' as u32, 2, 2, 0, 0]), (true, 0x140));
        assert_eq!(&b[0x140..0x144], b"QQcz");
        // StrcpyChk copies through strncpy(capacity): a source filling the
        // capacity exactly leaves no terminator, as the firmware check allows.
        b[0x100..0x108].copy_from_slice(b"abcdefg\0");
        assert_eq!(run(&mut b, 0xB9B6_B05A, [0x140, 0x100, 4, 0, 0, 0]), (true, 0x140));
        assert_eq!(&b[0x140..0x145], b"abcdz");
        assert_eq!(run(&mut b, 0xB9B6_B05A, [0x140, 0x180, 4, 0, 0, 0]), (true, 0x140));
        assert_eq!(&b[0x140..0x145], b"ab\0\0z");
        // StrncpyChk and StrncatChk compare count with capacity only.
        assert!(!run(&mut b, 0x9CBE_1475, [0x140, 0x100, 5, 4, 0, 0]).0);
        assert_eq!(run(&mut b, 0x9CBE_1475, [0x140, 0x180, 4, 4, 0, 0]), (true, 0x140));
        assert_eq!(&b[0x140..0x145], b"ab\0\0z");
        assert!(!run(&mut b, 0x489E_BEDF, [0x180, 0x100, 5, 4, 0, 0]).0);
        assert_eq!(run(&mut b, 0x489E_BEDF, [0x180, 0x100, 2, 4, 0, 0]), (true, 0x180));
        assert_eq!(&b[0x180..0x186], b"abab\0\xee");
        // StrcatChk checks the used length and the source against the room left.
        b[0x180..0x186].copy_from_slice(b"ab\0zzz");
        assert!(!run(&mut b, 0x0F28_A495, [0x180, 0x100, 8, 0, 0, 0]).0);
        assert_eq!(&b[0x180..0x186], b"ab\0zzz");
        assert!(!run(&mut b, 0x0F28_A495, [0x1c0, 0x180, 4, 0, 0, 0]).0);
        b[0x1e0..0x1e4].copy_from_slice(b"abc\0");
        assert!(!run(&mut b, 0x0F28_A495, [0x180, 0x1e0, 5, 0, 0, 0]).0);
        assert_eq!(run(&mut b, 0x0F28_A495, [0x180, 0x140, 5, 0, 0, 0]), (true, 0x180));
        assert_eq!(&b[0x180..0x186], b"abab\0z");
        // Strl forms compare their count with capacity, then bound as usual.
        assert!(!run(&mut b, 0xAC6C_F5DB, [0x140, 0x100, 5, 4, 0, 0]).0);
        assert_eq!(run(&mut b, 0xAC6C_F5DB, [0x140, 0x100, 4, 4, 0, 0]), (true, 7));
        assert_eq!(&b[0x140..0x145], b"abc\0z");
        assert!(!run(&mut b, 0x4CCB_60A9, [0x140, 0x100, 5, 4, 0, 0]).0);
        assert_eq!(run(&mut b, 0x4CCB_60A9, [0x140, 0x100, 6, 6, 0, 0]), (true, 10));
        assert_eq!(&b[0x140..0x147], b"abcab\0\xee");
        // Print forms compare size with destinationSize; flags are ignored.
        assert!(!run(&mut b, 0xC2E1_A945, [0x140, 8, 1, 7, 0x200, 42]).0);
        assert_eq!(
            run(&mut b, 0xC2E1_A945, [0x140, 8, 1, 8, 0x200, 42]),
            (true, 4)
        );
        assert_eq!(&b[0x140..0x146], b"n=42\0\0");
        // A 64-bit variadic argument pads from the odd tail word to even.
        b[0x210..0x217].copy_from_slice(b"v=%lld\0");
        b[0x3c8..0x3cc].copy_from_slice(&42u32.to_le_bytes());
        b[0x3cc..0x3d0].copy_from_slice(&1u32.to_le_bytes());
        assert_eq!(
            run(&mut b, 0xC2E1_A945, [0x140, 16, 0, 16, 0x210, 0xdead]),
            (true, 12)
        );
        assert_eq!(&b[0x140..0x14d], b"v=4294967338\0");
        b[0x300..0x304].copy_from_slice(&7u32.to_le_bytes());
        assert!(!run(&mut b, 0xB628_786B, [0x140, 8, 0, 7, 0x200, 0x300]).0);
        assert_eq!(
            run(&mut b, 0xB628_786B, [0x140, 8, 0, 8, 0x200, 0x300]),
            (true, 3)
        );
        assert_eq!(&b[0x140..0x145], b"n=7\09");
    }
}

#[cfg(test)]
mod clib_strtoll_tests {
    use super::*;
    use crate::world::DeterministicWorld;
    use crate::{SliceMemory, VFP_ARG_COUNT};
    use crate::REG_COUNT;

    #[test]
    fn strtoll_parses_bases_signs_and_saturates() {
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        let mut b = vec![0u8; 0x400];
        let put = |b: &mut [u8], at: usize, s: &[u8]| {
            b[at..at + s.len()].copy_from_slice(s);
            b[at + s.len()] = 0;
        };
        put(&mut b, 0x100, b"  -0x1Fz");
        put(&mut b, 0x140, b"9223372036854775808");
        put(&mut b, 0x180, b"-9223372036854775809");
        put(&mut b, 0x1c0, b"  +1012");
        put(&mut b, 0x200, b"xyz");
        put(&mut b, 0x240, b"010");
        put(&mut b, 0x280, b"0x");
        let mut run = |b: &mut [u8], args: [u32; 3]| {
            let mut regs = [0u32; REG_COUNT];
            regs[..3].copy_from_slice(&args);
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(b);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let outcome = super::super::super::dispatch(0, 0x2E58_1B88, &mut ctx, &mut st);
            assert!(matches!(outcome, SvcOutcome::Continue));
            ((ctx.regs[1] as u64) << 32 | ctx.regs[0] as u64) as i64
        };
        let end = |b: &[u8]| u32::from_le_bytes(b[0x300..0x304].try_into().unwrap());
        assert_eq!(run(&mut b, [0x100, 0x300, 0]), -31);
        assert_eq!(end(&b), 0x107);
        assert_eq!(run(&mut b, [0x140, 0x300, 10]), i64::MAX);
        assert_eq!(end(&b), 0x153);
        assert_eq!(run(&mut b, [0x180, 0x300, 10]), i64::MIN);
        assert_eq!(end(&b), 0x194);
        assert_eq!(run(&mut b, [0x1c0, 0x300, 2]), 5);
        assert_eq!(end(&b), 0x1c6);
        assert_eq!(run(&mut b, [0x200, 0x300, 10]), 0);
        assert_eq!(end(&b), 0x200);
        assert_eq!(run(&mut b, [0x240, 0, 0]), 8);
        assert_eq!(run(&mut b, [0x280, 0x300, 0]), 0);
        assert_eq!(end(&b), 0x281);
        assert_eq!(run(&mut b, [0x240, 0x300, 1]), 0);
        assert_eq!(end(&b), 0x240);
    }
}

#[cfg(test)]
mod aeabi_div_tests {
    use super::*;
    use crate::world::DeterministicWorld;
    use crate::{SliceMemory, VFP_ARG_COUNT};
    use crate::REG_COUNT;

    #[test]
    fn aeabi_division_helpers_follow_rtabi() {
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        let mut b = vec![0u8; 0x400];
        let mut run = |b: &mut [u8], nid: u32, args: [u32; 4]| {
            let mut regs = [0u32; REG_COUNT];
            regs[..4].copy_from_slice(&args);
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(b);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let outcome = super::super::super::dispatch(0, nid, &mut ctx, &mut st);
            assert!(matches!(outcome, SvcOutcome::Continue), "{nid:#010x}");
            [ctx.regs[0], ctx.regs[1], ctx.regs[2], ctx.regs[3]]
        };
        // __aeabi_idiv / __aeabi_idivmod: truncating quotient, remainder
        // takes the dividend's sign.
        assert_eq!(
            run(&mut b, 0x38D6_2D60, [(-7i32) as u32, 2, 0, 0])[0],
            (-3i32) as u32
        );
        assert_eq!(
            run(&mut b, 0x6710_4054, [(-7i32) as u32, 2, 0, 0])[..2],
            [(-3i32) as u32, (-1i32) as u32]
        );
        assert_eq!(
            run(&mut b, 0x6710_4054, [7, (-2i32) as u32, 0, 0])[..2],
            [(-3i32) as u32, 1]
        );
        // INT_MIN / -1 wraps to INT_MIN with remainder 0.
        assert_eq!(
            run(&mut b, 0x6710_4054, [0x8000_0000, 0xFFFF_FFFF, 0, 0])[..2],
            [0x8000_0000, 0]
        );
        // __aeabi_uidiv / __aeabi_uidivmod.
        assert_eq!(
            run(&mut b, 0xFB31_1F87, [0xFFFF_FFFF, 3, 0, 0])[0],
            0x5555_5555
        );
        assert_eq!(run(&mut b, 0xC333_91D1, [10, 3, 0, 0])[..2], [3, 1]);
        // Division by zero: the RTABI div0 value (0, or the type's extreme
        // on the dividend's side) and the dividend as remainder.
        assert_eq!(
            run(&mut b, 0x6710_4054, [5, 0, 0, 0])[..2],
            [0x7FFF_FFFF, 5]
        );
        assert_eq!(
            run(&mut b, 0x6710_4054, [(-5i32) as u32, 0, 0, 0])[..2],
            [0x8000_0000, (-5i32) as u32]
        );
        assert_eq!(run(&mut b, 0x6710_4054, [0, 0, 0, 0])[..2], [0, 0]);
        assert_eq!(
            run(&mut b, 0xC333_91D1, [5, 0, 0, 0])[..2],
            [0xFFFF_FFFF, 5]
        );
        assert_eq!(run(&mut b, 0x38D6_2D60, [5, 0, 0, 0])[0], 0x7FFF_FFFF);
        // __aeabi_ldivmod / __aeabi_uldivmod: quotient in r0:r1,
        // remainder in r2:r3.
        let lo = |v: i64| v as u32;
        let hi = |v: i64| (v >> 32) as u32;
        assert_eq!(
            run(&mut b, 0x6CBB_0E84, [lo(-7), hi(-7), 2, 0]),
            [lo(-3), hi(-3), lo(-1), hi(-1)]
        );
        assert_eq!(
            run(
                &mut b,
                0x6CBB_0E84,
                [0, 0x8000_0000, 0xFFFF_FFFF, 0xFFFF_FFFF]
            ),
            [0, 0x8000_0000, 0, 0]
        );
        assert_eq!(
            run(&mut b, 0x6CBB_0E84, [lo(-5), hi(-5), 0, 0]),
            [0, 0x8000_0000, lo(-5), hi(-5)]
        );
        assert_eq!(run(&mut b, 0xCDF7_708E, [10, 0, 3, 0]), [3, 0, 1, 0]);
        assert_eq!(
            run(&mut b, 0xCDF7_708E, [5, 0, 0, 0]),
            [0xFFFF_FFFF, 0xFFFF_FFFF, 5, 0]
        );
    }

    #[test]
    fn aeabi_long_long_and_conversion_helpers_follow_rtabi() {
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        let mut b = vec![0u8; 0x400];
        let mut run = |b: &mut [u8], nid: u32, args: [u32; 4]| {
            let mut regs = [0u32; REG_COUNT];
            regs[..4].copy_from_slice(&args);
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(b);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let outcome = super::super::super::dispatch(0, nid, &mut ctx, &mut st);
            assert!(matches!(outcome, SvcOutcome::Continue), "{nid:#010x}");
            [ctx.regs[0], ctx.regs[1], ctx.regs[2], ctx.regs[3]]
        };
        let pair = |v: u64| [v as u32, (v >> 32) as u32];
        let two = |a: u64, c: u64| [pair(a)[0], pair(a)[1], pair(c)[0], pair(c)[1]];
        // __aeabi_lmul: wrapping 64-bit product in r0:r1.
        assert_eq!(
            run(&mut b, 0x141B_C4CE, two(0x1_0000_0001, 3))[..2],
            pair(0x3_0000_0003)
        );
        assert_eq!(
            run(&mut b, 0x141B_C4CE, two(u64::MAX, u64::MAX))[..2],
            pair(1)
        );
        assert_eq!(
            run(&mut b, 0x141B_C4CE, two(0x8000_0000_0000_0000, u64::MAX))[..2],
            pair(0x8000_0000_0000_0000)
        );
        // __aeabi_llsl / llsr / lasr: value in r0:r1, count in r2. A count
        // of 64 or more (a negative count reads the same way) shifts the
        // value out entirely; lasr keeps the sign.
        let shift = |v: u64, n: i32| [pair(v)[0], pair(v)[1], n as u32, 0];
        assert_eq!(run(&mut b, 0xA5DB_3A86, shift(1, 63))[..2], pair(1 << 63));
        assert_eq!(
            run(&mut b, 0xA5DB_3A86, shift(0xFFFF_FFFF, 32))[..2],
            pair(0xFFFF_FFFF_0000_0000)
        );
        assert_eq!(run(&mut b, 0xA5DB_3A86, shift(1, 64))[..2], pair(0));
        assert_eq!(run(&mut b, 0xA5DB_3A86, shift(1, -1))[..2], pair(0));
        assert_eq!(
            run(&mut b, 0xCBDA_815C, shift(0x8000_0000_0000_0000, 63))[..2],
            pair(1)
        );
        assert_eq!(
            run(&mut b, 0xCBDA_815C, shift(u64::MAX - 7, 2))[..2],
            pair(0x3FFF_FFFF_FFFF_FFFE)
        );
        assert_eq!(run(&mut b, 0xCBDA_815C, shift(u64::MAX, 64))[..2], pair(0));
        assert_eq!(
            run(&mut b, 0x21FF_67B9, shift(u64::MAX - 7, 2))[..2],
            pair(u64::MAX - 1)
        );
        assert_eq!(
            run(&mut b, 0x21FF_67B9, shift(0x8000_0000_0000_0000, 63))[..2],
            pair(u64::MAX)
        );
        assert_eq!(
            run(&mut b, 0x21FF_67B9, shift(u64::MAX, 64))[..2],
            pair(u64::MAX)
        );
        assert_eq!(
            run(&mut b, 0x21FF_67B9, shift(0x7FFF_FFFF_FFFF_FFFF, 64))[..2],
            pair(0)
        );
        // __aeabi_lcmp / ulcmp: -1, 0 or 1 in r0.
        assert_eq!(run(&mut b, 0x0D4F_0635, two(u64::MAX, 1))[0], u32::MAX);
        assert_eq!(run(&mut b, 0x0D4F_0635, two(5, 5))[0], 0);
        assert_eq!(run(&mut b, 0x0D4F_0635, two(6, 5))[0], 1);
        assert_eq!(
            run(
                &mut b,
                0x0D4F_0635,
                two(0x8000_0000_0000_0000, 0x7FFF_FFFF_FFFF_FFFF)
            )[0],
            u32::MAX
        );
        assert_eq!(run(&mut b, 0x317B_3774, two(u64::MAX, 1))[0], 1);
        assert_eq!(run(&mut b, 0x317B_3774, two(5, 5))[0], 0);
        assert_eq!(run(&mut b, 0x317B_3774, two(0, u64::MAX))[0], u32::MAX);
        // __aeabi_f2lz / f2ulz: the float's bits arrive in r0 (the RTABI
        // core-register convention, not s0), the result returns in r0:r1.
        // Truncation toward zero, NaN to 0, saturation at the extremes.
        let farg = |v: f32| [v.to_bits(), 0, 0, 0];
        assert_eq!(
            run(&mut b, 0xAA1F_1B50, farg(-2.9))[..2],
            pair(u64::MAX - 1)
        );
        assert_eq!(run(&mut b, 0xAA1F_1B50, farg(f32::NAN))[..2], pair(0));
        assert_eq!(
            run(&mut b, 0xAA1F_1B50, farg(f32::INFINITY))[..2],
            pair(0x7FFF_FFFF_FFFF_FFFF)
        );
        assert_eq!(
            run(&mut b, 0xAA1F_1B50, farg(f32::NEG_INFINITY))[..2],
            pair(0x8000_0000_0000_0000)
        );
        assert_eq!(
            run(&mut b, 0xAA1F_1B50, farg(1e30))[..2],
            pair(0x7FFF_FFFF_FFFF_FFFF)
        );
        assert_eq!(run(&mut b, 0x609C_A961, farg(-1.5))[..2], pair(0));
        assert_eq!(run(&mut b, 0x609C_A961, farg(3.9))[..2], pair(3));
        assert_eq!(
            run(&mut b, 0x609C_A961, farg(f32::INFINITY))[..2],
            pair(u64::MAX)
        );
        assert_eq!(run(&mut b, 0x609C_A961, farg(f32::NAN))[..2], pair(0));
        // __aeabi_d2lz / d2ulz: the double's bits arrive in r0:r1.
        let darg = |v: f64| [pair(v.to_bits())[0], pair(v.to_bits())[1], 0, 0];
        assert_eq!(
            run(&mut b, 0x5024_AB91, darg(-2.9))[..2],
            pair(u64::MAX - 1)
        );
        assert_eq!(
            run(&mut b, 0x5024_AB91, darg(4611686018427387904.0))[..2],
            pair(1 << 62)
        );
        assert_eq!(
            run(&mut b, 0x5024_AB91, darg(-9223372036854775808.0))[..2],
            pair(0x8000_0000_0000_0000)
        );
        assert_eq!(
            run(&mut b, 0x5024_AB91, darg(1e30))[..2],
            pair(0x7FFF_FFFF_FFFF_FFFF)
        );
        assert_eq!(run(&mut b, 0x5024_AB91, darg(f64::NAN))[..2], pair(0));
        assert_eq!(run(&mut b, 0x6BB8_38EF, darg(-0.5))[..2], pair(0));
        assert_eq!(
            run(&mut b, 0x6BB8_38EF, darg(9223372036854775808.0))[..2],
            pair(0x8000_0000_0000_0000)
        );
        assert_eq!(
            run(&mut b, 0x6BB8_38EF, darg(18446744073709551616.0))[..2],
            pair(u64::MAX)
        );
        assert_eq!(
            run(&mut b, 0x6BB8_38EF, darg(f64::NEG_INFINITY))[..2],
            pair(0)
        );
    }
}

#[cfg(test)]
mod clib_abort_ctype_tests {
    use super::*;
    use crate::world::DeterministicWorld;
    use crate::{SliceMemory, VFP_ARG_COUNT};
    use crate::REG_COUNT;

    #[test]
    fn abort_is_fatal_and_ctype_lookup_classifies_ascii() {
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        let mut b = vec![0u8; 0x400];
        let mut run = |b: &mut [u8], nid: u32, arg: u32| {
            let mut regs = [0u32; REG_COUNT];
            regs[0] = arg;
            regs[14] = 0x1234;
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(b);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let outcome = super::super::super::dispatch(0, nid, &mut ctx, &mut st);
            (outcome, ctx.regs[0])
        };
        for (ch, class) in [
            (0, 0x20),
            (b'\t' as u32, 0x08),
            (b' ' as u32, 0x18),
            (b'!' as u32, 0x10),
            (b'5' as u32, 0x04),
            (b'A' as u32, 0x41),
            (b'G' as u32, 0x01),
            (b'a' as u32, 0x42),
            (b'g' as u32, 0x02),
            (127, 0x20),
            (128, 0),
            (u32::MAX, 0),
        ] {
            let (outcome, got) = run(&mut b, 0xD8EB_BB7E, ch);
            assert!(matches!(outcome, SvcOutcome::Continue), "{ch}");
            assert_eq!(got, class, "{ch}");
        }
        let (outcome, _) = run(&mut b, 0x2F2C_6046, 0);
        assert!(matches!(
            outcome,
            SvcOutcome::Fatal(message) if message.starts_with("sceClibAbort:")
        ));
        let summary = st.faults.summary();
        assert!(summary.contains("guest abort"), "{summary}");
        assert!(summary.contains("at 0x00001234: sceClibAbort:"), "{summary}");
    }
}

#[cfg(test)]
mod clib_dprintf_tests {
    use super::*;
    use crate::world::DeterministicWorld;
    use crate::{SliceMemory, VFP_ARG_COUNT};
    use crate::REG_COUNT;

    #[test]
    fn dprintf_forms_write_to_the_named_descriptor() {
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        let mut b = vec![0u8; 0x400];
        b[0x100..0x109].copy_from_slice(b"n=%d %s\n\0");
        b[0x140..0x143].copy_from_slice(b"ok\0");
        b[0x180..0x186].copy_from_slice(b"v=%d\n\0");
        b[0x1c0..0x1c4].copy_from_slice(&7u32.to_le_bytes());
        let run = |st: &mut VitaState, b: &mut [u8], nid: u32, args: [u32; 4]| {
            let mut regs = [0u32; REG_COUNT];
            regs[..4].copy_from_slice(&args);
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(b);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let outcome = super::super::super::dispatch(0, nid, &mut ctx, st);
            assert!(matches!(outcome, SvcOutcome::Continue), "{nid:#010x}");
            ctx.regs[0]
        };

        assert_eq!(run(&mut st, &mut b, 0x4340_EF77, [2, 0x100, 42, 0x140]), 8);
        assert_eq!(st.capture.stderr, b"n=42 ok\n");
        assert_eq!(run(&mut st, &mut b, 0xABC6_893C, [1, 0x180, 0x1c0, 0]), 4);
        assert_eq!(st.capture.stdout, b"v=7\n");
        assert_eq!(run(&mut st, &mut b, 0x4340_EF77, [0x7777, 0x100, 1, 0x140]), 0x8001_0009);
        assert_eq!(st.capture.stdout, b"v=7\n");
        assert_eq!(st.capture.stderr, b"n=42 ok\n");
    }
}

#[cfg(test)]
mod clib_mspace_tests {
    use super::*;
    use crate::world::DeterministicWorld;
    use crate::{SliceMemory, VFP_ARG_COUNT};
    use crate::REG_COUNT;

    #[test]
    fn remaining_mspace_forms_allocate_report_and_refuse() {
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        let mut b = vec![0u8; 0x4000];
        b[0x1000..0x1800].fill(0xAA);
        b[0x80..0x90].fill(0x5A);
        let mut run = |b: &mut [u8], nid: u32, args: [u32; 4]| {
            let mut regs = [0u32; REG_COUNT];
            regs[..4].copy_from_slice(&args);
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(b);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let outcome = super::super::super::dispatch(0, nid, &mut ctx, &mut st);
            assert!(matches!(outcome, SvcOutcome::Continue), "{nid:#010x}");
            ctx.regs[0]
        };
        let word = |b: &[u8], a: usize| u32::from_le_bytes(b[a..a + 4].try_into().unwrap());

        assert_eq!(run(&mut b, 0x3B9E_301A, [0x1000, 0x800, 0, 0]), 0x1000);
        assert_eq!(run(&mut b, 0xD1D5_9701, [0x1000, 0, 0, 0]), 1);

        let p = run(&mut b, 0x6783_74AD, [0x1000, 4, 8, 0]) as usize;
        assert_ne!(p, 0);
        assert!(b[p..p + 32].iter().all(|&x| x == 0));
        assert_eq!(run(&mut b, 0x46A0_2279, [p as u32, 0, 0, 0]), 32);
        assert_eq!(run(&mut b, 0xD1D5_9701, [0x1000, 0, 0, 0]), 0);
        for i in 0..32 {
            b[p + i] = i as u8;
        }
        run(&mut b, 0x8CC1_D38E, [0x1000, 0x80, 0, 0]);
        assert_eq!(
            [
                word(&b, 0x80),
                word(&b, 0x84),
                word(&b, 0x88),
                word(&b, 0x8c)
            ],
            [0x800, 0x800, 32, 32]
        );

        let q = run(&mut b, 0x7748_91D6, [0x1000, p as u32, 64, 0]) as usize;
        assert_ne!(q, 0);
        assert_eq!(&b[q..q + 32], &(0u8..32).collect::<Vec<_>>()[..]);
        assert_eq!(run(&mut b, 0x46A0_2279, [q as u32, 0, 0, 0]), 64);

        let r = run(&mut b, 0x586A_C68D, [0x1000, q as u32, 48, 256]) as usize;
        assert_ne!(r, 0);
        assert_eq!(r % 256, 0);
        assert_eq!(&b[r..r + 32], &(0u8..32).collect::<Vec<_>>()[..]);

        assert_eq!(run(&mut b, 0x6783_74AD, [0x1000, 0x4000_0001, 4, 0]), 0);
        assert_eq!(run(&mut b, 0x7748_91D6, [0x1000, 0x3000, 16, 0]), 0);
        assert_eq!(run(&mut b, 0x7748_91D6, [0x1000, r as u32, 0x1_0000, 0]), 0);
        assert_eq!(run(&mut b, 0x46A0_2279, [r as u32, 0, 0, 0]), 48);
        assert_eq!(run(&mut b, 0x6783_74AD, [0x1000, 1, 0xFFFF_FFFF, 0]), 0);
        assert_eq!(run(&mut b, 0x7748_91D6, [0x1000, r as u32, 0xFFFF_FFFF, 0]), 0);
        assert_eq!(
            run(&mut b, 0x586A_C68D, [0x1000, r as u32, 16, 0x8000_0001]),
            0
        );
        assert_eq!(
            run(&mut b, 0x586A_C68D, [0x1000, r as u32, 16, 0x8000_0000]),
            0
        );
        assert_eq!(run(&mut b, 0x46A0_2279, [r as u32, 0, 0, 0]), 48);
        run(&mut b, 0x8CC1_D38E, [0x1000, 0xFFFF_FFF8, 0, 0]);
        assert_eq!(run(&mut b, 0x46A0_2279, [0, 0, 0, 0]), 0);
        assert_eq!(run(&mut b, 0x46A0_2279, [0x3000, 0, 0, 0]), 0);
        assert_eq!(run(&mut b, 0xD1D5_9701, [0x9999, 0, 0, 0]), 0);
        b[0x80..0x90].fill(0x5A);
        run(&mut b, 0x738E_0322, [0x9999, 0x80, 0, 0]);
        assert!(b[0x80..0x90].iter().all(|&x| x == 0x5A));

        run(&mut b, 0x9C56_B4D1, [0x1000, r as u32, 0, 0]);
        assert_eq!(run(&mut b, 0xD1D5_9701, [0x1000, 0, 0, 0]), 1);
        run(&mut b, 0x738E_0322, [0x1000, 0x80, 0, 0]);
        assert_eq!(
            [word(&b, 0x80), word(&b, 0x84), word(&b, 0x8c)],
            [0x800, 0x800, 0]
        );
        assert!(word(&b, 0x88) >= 64);

        let s = run(&mut b, 0x7748_91D6, [0x1000, 0, 16, 0]);
        assert_ne!(s, 0);
        assert_eq!(run(&mut b, 0x7748_91D6, [0x1000, s, 0, 0]), 0);
        assert_eq!(run(&mut b, 0xD1D5_9701, [0x1000, 0, 0, 0]), 1);
        assert_eq!(run(&mut b, 0x3B9E_301A, [0xFFFF_FFF0, 0x20, 0, 0]), 0);
        assert_eq!(run(&mut b, 0x3B9E_301A, [1, 0xFFFF_FFFE, 0, 0]), 1);
        assert_eq!(run(&mut b, 0x6783_74AD, [1, 1, 0xFFFF_FFFE, 0]), 0);
    }
}

#[cfg(test)]
mod msg_pipe_tests {
    use super::*;
    use crate::world::DeterministicWorld;
    use crate::{SliceMemory, VFP_ARG_COUNT};
    use crate::REG_COUNT;

    const COUNTS: u32 = 0x100;

    fn call(
        st: &mut VitaState,
        bytes: &mut [u8],
        f: fn(&mut GuestCtx, &mut VitaState),
        args: &[u32],
    ) -> u32 {
        let mut regs = [0u32; REG_COUNT];
        regs[..args.len()].copy_from_slice(args);
        let mut vfp = [0u32; VFP_ARG_COUNT];
        let mut mem = SliceMemory(bytes);
        let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
        f(&mut ctx, st);
        ctx.regs[0]
    }

    /// The backtrace is the caller's own frame - `sp` and the return address - counted, with
    /// the depth (or SCE_OK under DONT_EXCEED) returned; a buffer too small for a frame gets
    /// none.
    #[test]
    fn backtrace_self_reports_the_callers_frame() {
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        let mut b = vec![0u8; 0x400];
        let mut run = |b: &mut [u8], args: [u32; 4]| {
            let mut regs = [0u32; REG_COUNT];
            regs[..4].copy_from_slice(&args);
            regs[13] = 0x3F0;
            regs[14] = 0x8100_1235;
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(b);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            backtrace_self(&mut ctx, &mut st);
            ctx.regs[0]
        };
        let w = |b: &[u8], a: usize| u32::from_le_bytes(b[a..a + 4].try_into().unwrap());
        assert_eq!(run(&mut b, [0x100, 0x100, 0x200, 0]), 1);
        assert_eq!((w(&b, 0x100), w(&b, 0x104), w(&b, 0x200)), (0x3F0, 0x8100_1235, 1));
        assert_eq!(run(&mut b, [0x100, 0x100, 0x200, 2]), 0, "DONT_EXCEED returns SCE_OK");
        assert_eq!(run(&mut b, [0, 0x100, 0x200, 0]), SCE_KERNEL_ERROR_INVALID_ARGUMENT);
    }

    /// `sceKernelBacktraceSelf`, dispatched by its raw NID: the published
    /// declaration allows a null buffer when the size is zero and an
    /// optional frame-count pointer, and requires a non-null buffer to
    /// hold at least one frame.
    #[test]
    fn backtrace_self_honours_published_buffer_rules() {
        const BACKTRACE_SELF: u32 = 0xD16C_03B0;
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        let mut b = vec![0u8; 0x400];
        let mut run = |b: &mut [u8], args: [u32; 4]| {
            let mut regs = [0u32; REG_COUNT];
            regs[..4].copy_from_slice(&args);
            regs[13] = 0x3F0;
            regs[14] = 0x8100_1235;
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(b);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let out = super::super::super::dispatch(0, BACKTRACE_SELF, &mut ctx, &mut st);
            assert!(matches!(out, SvcOutcome::Continue));
            regs[0]
        };
        let w = |b: &[u8], a: usize| u32::from_le_bytes(b[a..a + 4].try_into().unwrap());
        let put = |b: &mut [u8], a: usize, v: u32| {
            b[a..a + 4].copy_from_slice(&v.to_le_bytes());
        };
        // Null buffer, zero size: depth only, zero frames written.
        put(&mut b, 0x200, 0xDEAD_BEEF);
        assert_eq!(run(&mut b, [0, 0, 0x200, 0]), 1, "depth with no buffer");
        assert_eq!(w(&b, 0x200), 0, "no frames written");
        assert_eq!(
            run(&mut b, [0, 0, 0, 2]),
            0,
            "DONT_EXCEED, no count pointer"
        );
        // The frame-count pointer is optional with a real buffer too.
        assert_eq!(run(&mut b, [0x100, 8, 0, 0]), 1);
        assert_eq!((w(&b, 0x100), w(&b, 0x104)), (0x3F0, 0x8100_1235));
        // A non-null buffer too small for one frame is refused and
        // writes nothing, count pointer included.
        put(&mut b, 0x100, 0xDEAD_BEEF);
        put(&mut b, 0x200, 0xDEAD_BEEF);
        for size in [0, 4, 7] {
            assert_eq!(
                run(&mut b, [0x100, size, 0x200, 0]),
                SCE_KERNEL_ERROR_INVALID_ARGUMENT,
                "buffer size {size}"
            );
            assert_eq!(w(&b, 0x100), 0xDEAD_BEEF, "buffer untouched");
            assert_eq!(w(&b, 0x200), 0xDEAD_BEEF, "count untouched");
        }
        // A null buffer with a nonzero size stays refused.
        assert_eq!(
            run(&mut b, [0, 8, 0x200, 0]),
            SCE_KERNEL_ERROR_INVALID_ARGUMENT
        );
        assert_eq!(w(&b, 0x200), 0xDEAD_BEEF, "count untouched");
    }

    /// The backtrace scans the caller's stack for return addresses in the loaded
    /// image, writes `{ sp, pc }` frames, counts the full depth even when the
    /// buffer is too small, and returns SCE_OK under DONT_EXCEED.
    #[test]
    fn backtrace_scans_the_callers_stack() {
        // The code range is the guest region, so the state stands at IMAGE_BASE.
        // The region is 2 MiB so the planted 0x8112xxxx return address falls
        // inside it - with a 0x4000 region it would be out of range and uncounted.
        let mut st = VitaState::new(0x8100_0000, 0x200_000, Box::new(DeterministicWorld::default()));
        let mut b = vec![0u8; 0x400];
        // Fake return addresses on the stack, with data words between them. The
        // output buffer (0x100) and the frame-count slot (0x120) sit BELOW sp
        // (0x180): the scan reads upward from sp, so the frames it writes can
        // never be re-read as stack words by a later run.
        let put = |b: &mut [u8], a: usize, v: u32| {
            b[a..a + 4].copy_from_slice(&v.to_le_bytes());
        };
        put(&mut b, 0x190, 0x8100_1235);
        put(&mut b, 0x194, 0x0000_0042);
        put(&mut b, 0x198, 0x8112_c845);
        put(&mut b, 0x19c, 0x8105_a366);
        let mut run = |b: &mut [u8], args: [u32; 5]| {
            // The 5th argument is passed on the stack, per the ARM ABI (see
            // `GuestCtx::arg`): it sits at [sp], not in r4, so it is written
            // there before the call. Its value (0 or 2) is not a code address,
            // so the scan starting at sp does not count it as a frame.
            b[0x180..0x184].copy_from_slice(&args[4].to_le_bytes());
            let mut regs = [0u32; REG_COUNT];
            regs[..4].copy_from_slice(&args[..4]);
            regs[13] = 0x180;
            regs[14] = 0x8100_1235;
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(b);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            backtrace(&mut ctx, &mut st);
            ctx.regs[0]
        };
        let w = |b: &[u8], a: usize| u32::from_le_bytes(b[a..a + 4].try_into().unwrap());
        // Three frames fit: depth 3, three frames written, count 3.
        assert_eq!(run(&mut b, [0, 0x100, 24, 0x120, 0]), 3);
        assert_eq!(
            (w(&b, 0x100), w(&b, 0x104), w(&b, 0x108), w(&b, 0x10c)),
            (0x190, 0x8100_1235, 0x198, 0x8112_c845)
        );
        assert_eq!((w(&b, 0x110), w(&b, 0x114)), (0x19c, 0x8105_a366));
        assert_eq!(w(&b, 0x120), 3);
        // One frame of room: depth is still 3, one frame written.
        assert_eq!(run(&mut b, [0, 0x100, 8, 0x120, 0]), 3);
        assert_eq!(w(&b, 0x120), 1);
        assert_eq!((w(&b, 0x100), w(&b, 0x104)), (0x190, 0x8100_1235));
        // DONT_EXCEED returns SCE_OK with the same count.
        assert_eq!(run(&mut b, [0, 0x100, 24, 0x120, 2]), 0);
        assert_eq!(w(&b, 0x120), 3);
        // No buffer and no size: depth only, nothing written.
        assert_eq!(run(&mut b, [0, 0, 0, 0x120, 0]), 3);
        assert_eq!(w(&b, 0x120), 0);
        // A NULL buffer with a size, and a too-small buffer, are invalid.
        assert_eq!(
            run(&mut b, [0, 0, 8, 0x120, 0]),
            SCE_KERNEL_ERROR_INVALID_ARGUMENT
        );
        assert_eq!(
            run(&mut b, [0, 0x100, 4, 0x120, 0]),
            SCE_KERNEL_ERROR_INVALID_ARGUMENT
        );
        // An unknown thread id reports so.
        assert_eq!(
            run(&mut b, [0x777, 0x100, 24, 0x120, 0]),
            SCE_KERNEL_ERROR_UNKNOWN_THREAD_ID
        );
    }

    #[test]
    fn underscore_backtrace_unpacks_args() {
        // `_sceKernelBacktrace(thread_id, buffer, size, args)` requires the
        // args block, whose num_frames/mode are the sce form's last two
        // arguments and whose reserved words are unused; a null args block
        // is refused and num_frames may be null.
        let mut st = VitaState::new(0x8100_0000, 0x200_000, Box::new(DeterministicWorld::default()));
        let mut b = vec![0u8; 0x400];
        let put = |b: &mut [u8], a: usize, v: u32| {
            b[a..a + 4].copy_from_slice(&v.to_le_bytes());
        };
        put(&mut b, 0x190, 0x8100_1235);
        put(&mut b, 0x194, 0x0000_0042);
        put(&mut b, 0x198, 0x8112_c845);
        put(&mut b, 0x19c, 0x8105_a366);
        // Args block below sp: { num_frames = 0x120, mode, reserved, reserved }.
        put(&mut b, 0x140, 0x120);
        put(&mut b, 0x148, 0xDEAD_BEEF);
        put(&mut b, 0x14c, 0xDEAD_BEEF);
        let mut run = |b: &mut [u8], args_ptr: u32| {
            let mut regs = [0u32; REG_COUNT];
            regs[..4].copy_from_slice(&[0, 0x100, 24, args_ptr]);
            regs[13] = 0x180;
            regs[14] = 0x8100_1235;
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(b);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let out = super::super::super::dispatch(0, 0xBF37_1A98, &mut ctx, &mut st);
            assert!(
                matches!(out, SvcOutcome::Continue),
                "0xbf371a98 must dispatch, not stop the run"
            );
            regs[0]
        };
        let w = |b: &[u8], a: usize| u32::from_le_bytes(b[a..a + 4].try_into().unwrap());
        assert_eq!(run(&mut b, 0), SCE_KERNEL_ERROR_INVALID_ARGUMENT);
        assert_eq!(w(&b, 0x120), 0, "nothing written on refusal");
        assert_eq!(run(&mut b, 0x140), 3);
        assert_eq!(
            (w(&b, 0x100), w(&b, 0x104), w(&b, 0x108), w(&b, 0x10c)),
            (0x190, 0x8100_1235, 0x198, 0x8112_c845)
        );
        assert_eq!(w(&b, 0x120), 3);
        // The args block is read, never written.
        assert_eq!((w(&b, 0x148), w(&b, 0x14c)), (0xDEAD_BEEF, 0xDEAD_BEEF));
        // DONT_EXCEED through the block's mode returns SCE_OK.
        put(&mut b, 0x144, 2);
        assert_eq!(run(&mut b, 0x140), 0);
        assert_eq!(w(&b, 0x120), 3);
        // A null num_frames is allowed, as the declaration promises.
        put(&mut b, 0x140, 0);
        put(&mut b, 0x144, 0);
        assert_eq!(run(&mut b, 0x140), 3);
    }

    #[test]
    fn underscore_get_thread_info_requires_full_info_size() {
        // `_sceKernelGetThreadInfo(id, info, opt)` requires the opt block,
        // whose info_size is the number of bytes to copy to and from info
        // and whose unused word is ignored; only the full 0x80-byte info
        // is answered, exactly as the sce form.
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        st.set_preemptive(true);
        let mut b = vec![0xA5u8; 0x1000];
        b[0x100..0x107].copy_from_slice(b"worker\0");
        let put = |b: &mut [u8], a: usize, v: u32| {
            b[a..a + 4].copy_from_slice(&v.to_le_bytes());
        };
        let w = |b: &[u8], a: usize| u32::from_le_bytes(b[a..a + 4].try_into().unwrap());
        // Stack args for create: attr, cpu affinity mask, option.
        put(&mut b, 0x600, 1);
        put(&mut b, 0x604, 0x0001_0000);
        put(&mut b, 0x608, 0);
        let run = |st: &mut VitaState, b: &mut [u8], nid: u32, args: [u32; 4]| {
            let mut regs = [0u32; REG_COUNT];
            regs[..4].copy_from_slice(&args);
            regs[13] = 0x600;
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(b);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let out = super::super::super::dispatch(0, nid, &mut ctx, st);
            assert!(
                matches!(out, SvcOutcome::Continue),
                "{nid:#010x} must dispatch, not stop the run"
            );
            regs[0]
        };
        // sceKernelCreateThread: name, entry, priority, stack size.
        let id = run(&mut st, &mut b, 0xC5C1_1EE7, [0x100, 0x2000, 0x40, 0x4000]) as i32;
        assert!(id > 0, "create thread {id:#x}");
        // Opt block at 0x500: { info_size, unused sentinel }.
        put(&mut b, 0x504, 0xDEAD_BEEF);
        // A null opt block is refused, writing nothing.
        assert_eq!(
            run(&mut st, &mut b, 0xB373_D8A1, [id as u32, 0x300, 0, 0]),
            SCE_KERNEL_ERROR_INVALID_ARGUMENT
        );
        assert_eq!(&b[0x300..0x380], &[0xA5u8; 0x80]);
        // A partial or oversized info_size is refused, writing nothing.
        for size in [0x7Cu32, 0x84] {
            put(&mut b, 0x500, size);
            assert_eq!(
                run(&mut st, &mut b, 0xB373_D8A1, [id as u32, 0x300, 0x500, 0]),
                SCE_KERNEL_ERROR_INVALID_ARGUMENT
            );
            assert_eq!(&b[0x300..0x380], &[0xA5u8; 0x80]);
        }
        // The full size answers exactly as the sce form.
        put(&mut b, 0x500, 0x80);
        assert_eq!(
            run(&mut st, &mut b, 0xB373_D8A1, [id as u32, 0x300, 0x500, 0]),
            0
        );
        assert_eq!((w(&b, 0x300), w(&b, 0x304)), (0x80, 0x1000));
        assert_eq!(&b[0x308..0x30F], b"worker\0");
        assert_eq!(
            (
                w(&b, 0x328),
                w(&b, 0x330),
                w(&b, 0x338),
                w(&b, 0x33C),
                w(&b, 0x340),
                w(&b, 0x344),
                w(&b, 0x348)
            ),
            (1, 0x2000, 0x4000, 0x40, 0x40, 0x0001_0000, 0x0001_0000),
            "attr, entry, stack size, priorities, affinity masks"
        );
        assert_eq!(b[0x380], 0xA5, "past the info is untouched");
        assert_eq!(w(&b, 0x504), 0xDEAD_BEEF, "unused word untouched");
        assert_eq!(
            run(&mut st, &mut b, 0x8D9C_5461, [id as u32, 0x400, 0, 0]),
            0
        );
        assert_eq!(&b[0x300..0x380], &b[0x400..0x480], "same bytes as sce");
        // An unknown id and a null info keep the sce form's answer.
        put(&mut b, 0x300, 0xA5A5_A5A5);
        assert_eq!(
            run(&mut st, &mut b, 0xB373_D8A1, [0x7777, 0x300, 0x500, 0]),
            SCE_KERNEL_ERROR_UNKNOWN_THREAD_ID
        );
        assert_eq!(w(&b, 0x300), 0xA5A5_A5A5);
        assert_eq!(
            run(&mut st, &mut b, 0xB373_D8A1, [id as u32, 0, 0x500, 0]),
            SCE_KERNEL_ERROR_UNKNOWN_THREAD_ID
        );
    }

    /// The callback spellings of send/receive move the same bytes through
    /// the same pipe; unknown ids refuse with the msg-pipe family error.
    #[test]
    fn msg_pipe_callback_spellings_move_the_same_bytes() {
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        st.set_preemptive(true);
        let mut b = vec![0u8; 0x400];
        let uid = call(&mut st, &mut b, msg_pipe_create, &[0, 0, 0, 0x100]) as i32;
        b[0x200..0x203].copy_from_slice(&[9u8, 8, 7]);
        // Stack args: result pointer at [sp], timeout pointer at [sp + 4].
        let dispatch6 = |st: &mut VitaState, b: &mut [u8], nid: u32, args: [u32; 4]| {
            b[0x300..0x304].copy_from_slice(&0x210u32.to_le_bytes());
            b[0x304..0x308].copy_from_slice(&0u32.to_le_bytes());
            let mut regs = [0u32; REG_COUNT];
            regs[..4].copy_from_slice(&args);
            regs[13] = 0x300;
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(b);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let outcome = super::super::super::dispatch(0, nid, &mut ctx, st);
            (outcome, ctx.regs[0])
        };
        // First call through dispatch with the raw NID: unhandled before this batch.
        let (outcome, ret) = dispatch6(&mut st, &mut b, 0xA5CA_74AC, [uid as u32, 0x200, 3, 0]);
        assert!(matches!(outcome, SvcOutcome::Continue));
        assert_eq!(ret, 0);
        assert_eq!(u32::from_le_bytes(b[0x210..0x214].try_into().unwrap()), 3);
        let (outcome, ret) = dispatch6(&mut st, &mut b, 0x33AF_829B, [uid as u32, 0x220, 3, 0]);
        assert!(matches!(outcome, SvcOutcome::Continue));
        assert_eq!(ret, 0);
        assert_eq!(&b[0x220..0x223], &[9u8, 8, 7]);
        assert_eq!(u32::from_le_bytes(b[0x210..0x214].try_into().unwrap()), 3);
        for nid in [0xA5CA_74ACu32, 0x33AF_829B] {
            let (outcome, ret) = dispatch6(&mut st, &mut b, nid, [0x7777, 0x200, 3, 0]);
            assert!(matches!(outcome, SvcOutcome::Continue));
            assert_eq!(ret, SCE_KERNEL_ERROR_UNKNOWN_MSG_PIPE_ID);
        }
    }

    /// The vector forms gather on send and scatter on receive, in segment order, with
    /// the total in `result`; the callback and TRY spellings share them, a TRY receive
    /// on an empty pipe times out, and unknown ids refuse. A blocking vector receive
    /// parks and a later plain send scatters into its segments.
    #[test]
    fn msg_pipe_vector_forms_gather_and_scatter() {
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        st.set_preemptive(true);
        let mut b = vec![0u8; 0x400];
        let uid = call(&mut st, &mut b, msg_pipe_create, &[0, 0, 0, 0x100]) as i32;
        let put = |b: &mut [u8], a: usize, v: u32| {
            b[a..a + 4].copy_from_slice(&v.to_le_bytes());
        };
        let word = |b: &[u8], a: usize| u32::from_le_bytes(b[a..a + 4].try_into().unwrap());
        // Send table at 0x280: {0x200, 2}, {0x210, 3}. Receive table at 0x290:
        // {0x220, 4}, {0x230, 4}. Result at 0x2A0, stack args at 0x300.
        b[0x200..0x202].copy_from_slice(&[1u8, 2]);
        b[0x210..0x213].copy_from_slice(&[3u8, 4, 5]);
        for (a, v) in [(0x280, 0x200), (0x284, 2), (0x288, 0x210), (0x28c, 3)] {
            put(&mut b, a, v);
        }
        for (a, v) in [(0x290, 0x220), (0x294, 4), (0x298, 0x230), (0x29c, 4)] {
            put(&mut b, a, v);
        }
        let dispatch6 = |st: &mut VitaState, b: &mut [u8], nid: u32, args: [u32; 4]| {
            b[0x300..0x304].copy_from_slice(&0x2A0u32.to_le_bytes());
            b[0x304..0x308].copy_from_slice(&0u32.to_le_bytes());
            let mut regs = [0u32; REG_COUNT];
            regs[..4].copy_from_slice(&args);
            regs[13] = 0x300;
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(b);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let outcome = super::super::super::dispatch(0, nid, &mut ctx, st);
            (outcome, ctx.regs[0])
        };
        // First call through dispatch with the raw NID: unhandled before this batch.
        let (outcome, ret) = dispatch6(&mut st, &mut b, 0x94D5_06F7, [uid as u32, 0x280, 2, 0]);
        assert!(matches!(outcome, SvcOutcome::Continue));
        assert_eq!(ret, 0);
        assert_eq!(word(&b, 0x2A0), 5);
        // ASAP scatter: 5 bytes fill the first segment and one byte of the second.
        let (outcome, ret) = dispatch6(&mut st, &mut b, 0x9F89_9087, [uid as u32, 0x290, 2, 0]);
        assert!(matches!(outcome, SvcOutcome::Continue));
        assert_eq!(ret, 0);
        assert_eq!(word(&b, 0x2A0), 5);
        assert_eq!(&b[0x220..0x224], &[1u8, 2, 3, 4]);
        assert_eq!(b[0x230], 5);
        // Callback send, TRY receive; then TRY send, callback receive.
        let (_, ret) = dispatch6(&mut st, &mut b, 0x9C6F_7F79, [uid as u32, 0x280, 2, 0]);
        assert_eq!(ret, 0);
        let (_, ret) = dispatch6(&mut st, &mut b, 0x86EC_C0FF, [uid as u32, 0x290, 2, 0]);
        assert_eq!(ret, 0);
        assert_eq!(word(&b, 0x2A0), 5);
        let (_, ret) = dispatch6(&mut st, &mut b, 0x60DB_346F, [uid as u32, 0x280, 2, 0]);
        assert_eq!(ret, 0);
        let (_, ret) = dispatch6(&mut st, &mut b, 0xBE5B_3E27, [uid as u32, 0x290, 2, 0]);
        assert_eq!(ret, 0);
        assert_eq!(word(&b, 0x2A0), 5);
        // TRY receive on the now-empty pipe times out with nothing received.
        put(&mut b, 0x2A0, 0xFFFF);
        let (outcome, ret) = dispatch6(&mut st, &mut b, 0x86EC_C0FF, [uid as u32, 0x290, 2, 0]);
        assert!(matches!(outcome, SvcOutcome::Continue));
        assert_eq!(ret, 0x8002_8005);
        assert_eq!(word(&b, 0x2A0), 0);
        // Unknown ids refuse on both vector forms.
        for nid in [0x94D5_06F7u32, 0x9F89_9087] {
            let (outcome, ret) = dispatch6(&mut st, &mut b, nid, [0x7777, 0x280, 2, 0]);
            assert!(matches!(outcome, SvcOutcome::Continue));
            assert_eq!(ret, SCE_KERNEL_ERROR_UNKNOWN_MSG_PIPE_ID);
        }
        // A FULL vector receive for 8 bytes parks on the empty pipe; a plain send of
        // 8 bytes then scatters across both segments and reports the total.
        b[0x220..0x238].fill(0);
        let (outcome, _) = dispatch6(&mut st, &mut b, 0x9F89_9087, [uid as u32, 0x290, 2, 1]);
        assert!(matches!(outcome, SvcOutcome::Block));
        b[0x200..0x208].copy_from_slice(&[10u8, 11, 12, 13, 14, 15, 16, 17]);
        assert_eq!(
            call(&mut st, &mut b, msg_pipe_send, &[uid as u32, 0x200, 8, 0]),
            0
        );
        assert_eq!(&b[0x220..0x224], &[10u8, 11, 12, 13]);
        assert_eq!(&b[0x230..0x234], &[14u8, 15, 16, 17]);
        assert_eq!(word(&b, 0x2A0), 8);
    }

    /// A cancel wakes each parked receiver with WAIT_CANCEL, counts them (and the senders,
    /// which never park), and empties the pipe; a delete wakes the rest with WAIT_DELETE.
    #[test]
    fn cancel_releases_receivers_and_empties_the_pipe() {
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        st.set_preemptive(true);
        let mut b = vec![0xAAu8; 0x400];
        let uid = call(&mut st, &mut b, msg_pipe_create, &[0, 0, 0, 0x100]) as i32;
        st.msg_pipe_mut(uid).unwrap().extend([1u8, 2]);
        st.set_current(7);
        st.msgpipe_block(uid, 0x200, 4, true, 0, None);
        st.set_current(8);
        st.msgpipe_block(uid, 0x200, 4, true, 0, None);
        st.take_wakes();

        assert_eq!(
            call(&mut st, &mut b, msg_pipe_cancel, &[uid as u32, COUNTS, COUNTS + 4]),
            0
        );
        assert_eq!(u32::from_le_bytes(b[0x100..0x104].try_into().unwrap()), 0);
        assert_eq!(u32::from_le_bytes(b[0x104..0x108].try_into().unwrap()), 2);
        assert_eq!(st.take_wakes(), vec![7, 8]);
        assert_eq!(st.take_resume_code(7), Some(SCE_KERNEL_ERROR_WAIT_CANCEL));
        assert_eq!(st.take_resume_code(8), Some(SCE_KERNEL_ERROR_WAIT_CANCEL));
        assert!(st.msg_pipe(uid).unwrap().is_empty());
        assert_eq!(b[0x200], 0xAA, "a cancelled receive writes nothing");

        // NULL count pointers are allowed; nothing is waiting now.
        assert_eq!(call(&mut st, &mut b, msg_pipe_cancel, &[uid as u32, 0, 0]), 0);
        assert!(st.take_wakes().is_empty());

        st.set_current(9);
        st.msgpipe_block(uid, 0x200, 4, true, 0, None);
        assert_eq!(call(&mut st, &mut b, msg_pipe_delete, &[uid as u32]), 0);
        assert_eq!(
            st.take_resume_code(9),
            Some(crate::host_calls::SCE_KERNEL_ERROR_WAIT_DELETE)
        );
        assert_eq!(
            call(&mut st, &mut b, msg_pipe_cancel, &[uid as u32, 0, 0]),
            SCE_KERNEL_ERROR_UNKNOWN_MSG_PIPE_ID
        );
    }

    /// Every call on a pipe that does not exist - never created or already
    /// deleted - answers UNKNOWN_MSG_PIPE_ID, not a generic argument error;
    /// a live pipe still sends, receives, and deletes cleanly.
    #[test]
    fn unknown_message_pipe_is_refused_by_every_call() {
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        let mut b = vec![0u8; 0x400];
        let unknown = 0x7777u32;
        let receive = |st: &mut VitaState, b: &mut [u8], uid: u32, try_form: bool| {
            let mut regs = [0u32; REG_COUNT];
            regs[..4].copy_from_slice(&[uid, 0x200, 4, 0]);
            regs[13] = 0x300;
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(b);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let outcome = msg_pipe_receive(&mut ctx, st, try_form);
            assert!(matches!(outcome, SvcOutcome::Continue));
            ctx.regs[0]
        };

        assert_eq!(
            call(&mut st, &mut b, msg_pipe_delete, &[unknown]),
            SCE_KERNEL_ERROR_UNKNOWN_MSG_PIPE_ID
        );
        assert_eq!(
            call(&mut st, &mut b, msg_pipe_cancel, &[unknown, 0, 0]),
            SCE_KERNEL_ERROR_UNKNOWN_MSG_PIPE_ID
        );
        assert_eq!(
            call(&mut st, &mut b, msg_pipe_send, &[unknown, 0x200, 4, 0]),
            SCE_KERNEL_ERROR_UNKNOWN_MSG_PIPE_ID
        );
        assert_eq!(
            receive(&mut st, &mut b, unknown, false),
            SCE_KERNEL_ERROR_UNKNOWN_MSG_PIPE_ID
        );
        assert_eq!(
            receive(&mut st, &mut b, unknown, true),
            SCE_KERNEL_ERROR_UNKNOWN_MSG_PIPE_ID
        );

        let uid = call(&mut st, &mut b, msg_pipe_create, &[0, 0, 0, 0x100]);
        b[0x200..0x204].copy_from_slice(&[1, 2, 3, 4]);
        assert_eq!(call(&mut st, &mut b, msg_pipe_send, &[uid, 0x200, 4, 0]), 0);
        assert_eq!(receive(&mut st, &mut b, uid, true), 0);
        assert_eq!(&b[0x200..0x204], &[1, 2, 3, 4]);
        assert_eq!(call(&mut st, &mut b, msg_pipe_delete, &[uid]), 0);
        assert_eq!(
            call(&mut st, &mut b, msg_pipe_delete, &[uid]),
            SCE_KERNEL_ERROR_UNKNOWN_MSG_PIPE_ID
        );
        assert_eq!(
            call(&mut st, &mut b, msg_pipe_send, &[uid, 0x200, 4, 0]),
            SCE_KERNEL_ERROR_UNKNOWN_MSG_PIPE_ID
        );
    }

    /// Closing a live pipe's only UID destroys it; closing an id that
    /// names no pipe - never created, deleted, or another family's object -
    /// answers UNKNOWN_MSG_PIPE_ID.
    #[test]
    fn close_message_pipe_last_reference_destroys_and_refuses_unknown() {
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        let mut b = vec![0u8; 0x400];
        assert_eq!(
            call(&mut st, &mut b, msg_pipe_close, &[0x7777]),
            SCE_KERNEL_ERROR_UNKNOWN_MSG_PIPE_ID
        );
        let sema = st.create_sema("s", 0, 0, 1);
        assert_eq!(
            call(&mut st, &mut b, msg_pipe_close, &[sema as u32]),
            SCE_KERNEL_ERROR_UNKNOWN_MSG_PIPE_ID
        );

        let uid = call(&mut st, &mut b, msg_pipe_create, &[0, 0, 0, 0x100]);
        assert_eq!(
            call(&mut st, &mut b, msg_pipe_close, &[uid]),
            SCE_KERNEL_ERROR_UNKNOWN_MSG_PIPE_ID,
            "close refuses the creating UID"
        );
        assert_eq!(call(&mut st, &mut b, msg_pipe_delete, &[uid]), 0);
        b[0x200..0x204].copy_from_slice(&[5, 6, 7, 8]);
        assert_eq!(
            call(&mut st, &mut b, msg_pipe_send, &[uid, 0x200, 4, 0]),
            SCE_KERNEL_ERROR_UNKNOWN_MSG_PIPE_ID,
            "the only UID deleted, the pipe is gone"
        );
        assert!(st.msg_pipe(uid as i32).is_none());
        assert_eq!(
            call(&mut st, &mut b, msg_pipe_close, &[uid]),
            SCE_KERNEL_ERROR_UNKNOWN_MSG_PIPE_ID
        );
    }

    /// Opening resolves only a live pipe created openable under that name: an
    /// unknown or null name, a non-openable pipe, another family's object with
    /// the same name, and a deleted pipe all answer UNKNOWN_MSG_PIPE_ID.
    #[test]
    fn open_message_pipe_resolves_only_openable_live_pipe() {
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        let mut b = vec![0u8; 0x400];
        b[0x300..0x305].copy_from_slice(b"pipe\0");
        b[0x320..0x325].copy_from_slice(b"nope\0");
        b[0x340..0x345].copy_from_slice(b"shut\0");
        assert_eq!(
            call(&mut st, &mut b, msg_pipe_open, &[0x320]),
            SCE_KERNEL_ERROR_UNKNOWN_MSG_PIPE_ID
        );
        assert_eq!(
            call(&mut st, &mut b, msg_pipe_open, &[0]),
            SCE_KERNEL_ERROR_UNKNOWN_MSG_PIPE_ID
        );

        let sema = st.create_sema("pipe", 0x80, 0, 1);
        let shut = call(&mut st, &mut b, msg_pipe_create, &[0x340, 0, 0, 0x100]);
        assert_ne!(shut, sema as u32);
        assert_eq!(
            call(&mut st, &mut b, msg_pipe_open, &[0x340]),
            SCE_KERNEL_ERROR_UNKNOWN_MSG_PIPE_ID
        );

        let uid = call(&mut st, &mut b, msg_pipe_create, &[0x300, 0, 0x80, 0x100]);
        let alias = call(&mut st, &mut b, msg_pipe_open, &[0x300]);
        assert_ne!(alias, uid, "open mints its own UID for the same pipe");
        b[0x200..0x204].copy_from_slice(&[5, 6, 7, 8]);
        assert_eq!(
            call(&mut st, &mut b, msg_pipe_send, &[alias, 0x200, 4, 0]),
            0
        );
        assert_eq!(st.msg_pipe(uid as i32).unwrap().len(), 4);

        assert_eq!(call(&mut st, &mut b, msg_pipe_delete, &[uid]), 0);
        assert_eq!(
            call(&mut st, &mut b, msg_pipe_delete, &[alias]),
            SCE_KERNEL_ERROR_UNKNOWN_MSG_PIPE_ID,
            "delete refuses an opened UID"
        );
        let alias2 = call(&mut st, &mut b, msg_pipe_open, &[0x300]);
        assert_ne!(alias2, alias, "the live pipe still opens by name");
        assert_eq!(call(&mut st, &mut b, msg_pipe_close, &[alias]), 0);
        assert_eq!(call(&mut st, &mut b, msg_pipe_close, &[alias2]), 0);
        assert_eq!(
            call(&mut st, &mut b, msg_pipe_open, &[0x300]),
            SCE_KERNEL_ERROR_UNKNOWN_MSG_PIPE_ID
        );
    }

    /// Info reports the creation name, attr and bufSize with live free space
    /// and receive waiters; freeSize floors at 0 past bufSize, and an unknown
    /// id, another family's object, a NULL info and a deleted pipe all answer
    /// UNKNOWN_MSG_PIPE_ID.
    #[test]
    fn message_pipe_info_reports_creation_and_live_state() {
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        st.set_preemptive(true);
        let mut b = vec![0xAAu8; 0x400];
        b[0x300..0x305].copy_from_slice(b"pipe\0");
        let w = |b: &[u8], a: usize| u32::from_le_bytes(b[a..a + 4].try_into().unwrap());

        let sema = st.create_sema("pipe", 0x80, 0, 1);
        assert_eq!(
            call(&mut st, &mut b, msg_pipe_info, &[0x7777, 0x100]),
            SCE_KERNEL_ERROR_UNKNOWN_MSG_PIPE_ID
        );
        assert_eq!(
            call(&mut st, &mut b, msg_pipe_info, &[sema as u32, 0x100]),
            SCE_KERNEL_ERROR_UNKNOWN_MSG_PIPE_ID
        );

        let uid = call(&mut st, &mut b, msg_pipe_create, &[0x300, 0, 0x80, 0x10]);
        assert_eq!(
            call(&mut st, &mut b, msg_pipe_info, &[uid, 0]),
            SCE_KERNEL_ERROR_UNKNOWN_MSG_PIPE_ID
        );
        b[0x200..0x204].copy_from_slice(&[5, 6, 7, 8]);
        assert_eq!(call(&mut st, &mut b, msg_pipe_send, &[uid, 0x200, 4, 0]), 0);
        st.set_current(7);
        st.msgpipe_block(uid as i32, 0x220, 4, true, 0, None);

        assert_eq!(call(&mut st, &mut b, msg_pipe_info, &[uid, 0x100]), 0);
        assert_eq!((w(&b, 0x100), w(&b, 0x104)), (0x3C, uid));
        assert_eq!(&b[0x108..0x10D], b"pipe\0");
        assert!(b[0x10D..0x128].iter().all(|&x| x == 0));
        // attr, bufSize, freeSize (0x10 - 4 buffered), send waiters, receive waiters.
        assert_eq!(
            (
                w(&b, 0x128),
                w(&b, 0x12C),
                w(&b, 0x130),
                w(&b, 0x134),
                w(&b, 0x138)
            ),
            (0x80, 0x10, 0xC, 0, 1)
        );

        // Buffered past bufSize: freeSize floors at 0, never wraps.
        assert_eq!(call(&mut st, &mut b, msg_pipe_cancel, &[uid, 0, 0]), 0);
        for _ in 0..5 {
            assert_eq!(call(&mut st, &mut b, msg_pipe_send, &[uid, 0x200, 4, 0]), 0);
        }
        assert_eq!(call(&mut st, &mut b, msg_pipe_info, &[uid, 0x100]), 0);
        assert_eq!(w(&b, 0x130), 0);

        assert_eq!(call(&mut st, &mut b, msg_pipe_delete, &[uid]), 0);
        assert_eq!(
            call(&mut st, &mut b, msg_pipe_info, &[uid, 0x100]),
            SCE_KERNEL_ERROR_UNKNOWN_MSG_PIPE_ID
        );
    }
}

#[cfg(test)]
mod module_tests {
    use super::*;
    use crate::world::DeterministicWorld;
    use crate::{SliceMemory, VFP_ARG_COUNT};
    use crate::REG_COUNT;

    /// No module loader exists, so every path answers NOENT and `*status` is
    /// left alone; a null path is the caller's error.
    #[test]
    fn load_start_module_always_reports_no_such_module() {
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        let mut b = vec![0u8; 0x400];
        b[0x100..0x10F].copy_from_slice(b"app0:mod.suprx\0");
        b[0x200..0x204].copy_from_slice(&0xDEAD_BEEFu32.to_le_bytes());
        let mut run = |b: &mut [u8], args: [u32; 6]| {
            let mut regs = [0u32; REG_COUNT];
            regs[..4].copy_from_slice(&args[..4]);
            regs[13] = 0x300;
            b[0x300..0x304].copy_from_slice(&args[4].to_le_bytes());
            b[0x304..0x308].copy_from_slice(&args[5].to_le_bytes());
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(b);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            load_start_module(&mut ctx, &mut st);
            ctx.regs[0] as i32
        };
        assert_eq!(
            run(&mut b, [0x100, 0, 0, 0, 0, 0x200]),
            SCE_KERNEL_ERROR_LOAD_MODULE_NOENT as i32
        );
        assert_eq!(
            u32::from_le_bytes(b[0x200..0x204].try_into().unwrap()),
            0xDEAD_BEEF
        );
        assert_eq!(
            run(&mut b, [0, 0, 0, 0, 0, 0x200]),
            SCE_KERNEL_ERROR_INVALID_ARGUMENT as i32
        );
    }

    #[test]
    fn underscore_load_start_module_dispatches_like_sce_form() {
        // `_sceKernelLoadStartModule(path, args, argp, flags)` is the sce
        // form without its trailing option/status arguments, so it answers
        // the same NOENT (or invalid argument for a null path) and writes
        // nothing through the stack slots it does not provide.
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        let mut b = vec![0u8; 0x400];
        b[0x100..0x10F].copy_from_slice(b"app0:mod.suprx\0");
        b[0x200..0x204].copy_from_slice(&0xDEAD_BEEFu32.to_le_bytes());
        b[0x304..0x308].copy_from_slice(&0x200u32.to_le_bytes());
        let run = |st: &mut VitaState, b: &mut [u8], nid: u32, args: [u32; 4]| {
            let mut regs = [0u32; REG_COUNT];
            regs[..4].copy_from_slice(&args);
            regs[13] = 0x300;
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(b);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let outcome = super::super::super::dispatch(0, nid, &mut ctx, st);
            assert!(
                matches!(outcome, SvcOutcome::Continue),
                "{nid:#010x} must dispatch, not stop the run"
            );
            ctx.regs[0] as i32
        };
        assert_eq!(
            run(&mut st, &mut b, 0x6064_7592, [0x100, 0, 0, 0]),
            SCE_KERNEL_ERROR_LOAD_MODULE_NOENT as i32
        );
        assert_eq!(
            run(&mut st, &mut b, 0x2DCC_4AFA, [0x100, 0, 0, 0]),
            SCE_KERNEL_ERROR_LOAD_MODULE_NOENT as i32
        );
        assert_eq!(
            run(&mut st, &mut b, 0x6064_7592, [0, 0, 0, 0]),
            SCE_KERNEL_ERROR_INVALID_ARGUMENT as i32
        );
        assert_eq!(
            u32::from_le_bytes(b[0x200..0x204].try_into().unwrap()),
            0xDEAD_BEEF,
            "no status write"
        );
        assert_eq!(
            u32::from_le_bytes(b[0x304..0x308].try_into().unwrap()),
            0x200,
            "stack slots untouched"
        );
    }
}

#[cfg(test)]
mod random_tests {
    use super::*;
    use crate::world::DeterministicWorld;
    use crate::{SliceMemory, VFP_ARG_COUNT};
    use crate::REG_COUNT;

    #[test]
    fn underscore_get_random_number_honours_dst_size() {
        // `_sceKernelGetRandomNumber(dst, length, param)` generates `length`
        // bytes (at most 0x40) and copies `param.dst_size` of them (also at
        // most 0x40), zero-filling past `length`; the reserved word is
        // ignored. The sce form sets both sizes equal.
        let run = |st: &mut VitaState, b: &mut [u8], nid: u32, args: [u32; 4]| {
            let mut regs = [0u32; REG_COUNT];
            regs[..4].copy_from_slice(&args);
            regs[13] = 0x300;
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(b);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let outcome = super::super::super::dispatch(0, nid, &mut ctx, st);
            assert!(
                matches!(outcome, SvcOutcome::Continue),
                "{nid:#010x} must dispatch, not stop the run"
            );
            ctx.regs[0]
        };
        let fresh = || VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));

        // length 8, dst_size 4: four bytes land, all eight are consumed.
        let mut a = fresh();
        let mut ba = vec![0xA5u8; 0x400];
        ba[0x200..0x204].copy_from_slice(&4u32.to_le_bytes());
        ba[0x204..0x208].copy_from_slice(&0xDEAD_BEEFu32.to_le_bytes());
        assert_eq!(run(&mut a, &mut ba, 0xC37E_818C, [0x100, 8, 0x200, 0]), 0);
        assert_eq!(run(&mut a, &mut ba, 0xB270_0165, [0x110, 8, 0, 0]), 0);
        let mut b = fresh();
        let mut bb = vec![0u8; 0x400];
        assert_eq!(run(&mut b, &mut bb, 0xB270_0165, [0x100, 8, 0, 0]), 0);
        assert_eq!(run(&mut b, &mut bb, 0xB270_0165, [0x110, 8, 0, 0]), 0);
        assert_eq!(&ba[0x100..0x104], &bb[0x100..0x104]);
        assert!(ba[0x104..0x110].iter().all(|&x| x == 0xA5), "past dst_size");
        assert_eq!(&ba[0x110..0x118], &bb[0x110..0x118], "length consumed");
        assert_eq!(&ba[0x204..0x208], &0xDEAD_BEEFu32.to_le_bytes());

        // length 4, dst_size 8: four random bytes, then zeros.
        let mut c = fresh();
        let mut bc = vec![0xA5u8; 0x400];
        bc[0x200..0x204].copy_from_slice(&8u32.to_le_bytes());
        assert_eq!(run(&mut c, &mut bc, 0xC37E_818C, [0x100, 4, 0x200, 0]), 0);
        assert_eq!(&bc[0x100..0x104], &bb[0x100..0x104]);
        assert!(bc[0x104..0x108].iter().all(|&x| x == 0), "zero fill");
        assert_eq!(bc[0x108], 0xA5, "past dst_size");

        // Over the 0x40 caps, a null param and a null dst are refused
        // without touching the buffer or consuming random bytes.
        let mut d = fresh();
        let mut bd = vec![0xA5u8; 0x400];
        bd[0x200..0x204].copy_from_slice(&65u32.to_le_bytes());
        assert_eq!(
            run(&mut d, &mut bd, 0xC37E_818C, [0x100, 8, 0x200, 0]),
            SCE_KERNEL_ERROR_INVALID_ARGUMENT
        );
        bd[0x200..0x204].copy_from_slice(&4u32.to_le_bytes());
        assert_eq!(
            run(&mut d, &mut bd, 0xC37E_818C, [0x100, 65, 0x200, 0]),
            SCE_KERNEL_ERROR_INVALID_ARGUMENT
        );
        assert_eq!(
            run(&mut d, &mut bd, 0xC37E_818C, [0x100, 4, 0, 0]),
            SCE_KERNEL_ERROR_INVALID_ARGUMENT
        );
        assert_eq!(
            run(&mut d, &mut bd, 0xC37E_818C, [0, 4, 0x200, 0]),
            SCE_KERNEL_ERROR_INVALID_ARGUMENT
        );
        assert!(bd[0x100..0x110].iter().all(|&x| x == 0xA5), "refused writes");
        assert_eq!(run(&mut d, &mut bd, 0xB270_0165, [0x100, 4, 0, 0]), 0);
        assert_eq!(&bd[0x100..0x104], &bb[0x100..0x104], "no consumption");
    }
}

#[cfg(test)]
mod module_info_tests {
    use super::*;
    use crate::link::LoadedModule;
    use crate::world::DeterministicWorld;
    use crate::{SliceMemory, VFP_ARG_COUNT};
    use crate::REG_COUNT;

    /// Every field lands at its published offset: TLS at 72/76/80, the path at
    /// 84, the segment array at 340 and the state in the last word.
    #[test]
    fn module_info_fields_at_exact_offsets() {
        const INFO: u32 = 0x1000;
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        st.set_modules(vec![LoadedModule {
            name: "eboot.bin".to_string(),
            module_nid: 0x1234,
            entry: 0x8100_0011,
            stop_entry: 0x8100_0021,
            exidx_top: 0x8100_0080,
            exidx_bottom: 0x8100_0090,
            extab_top: 0x8100_00a0,
            extab_bottom: 0x8100_00b0,
            tls_vaddr: 0x8100_0300,
            tls_filesz: 8,
            tls_memsz: 16,
            segments: vec![(0x8100_0000, 0x1000, 0x800, true, false)],
        }]);
        let mut regs = [0u32; REG_COUNT];
        let mut vfp = [0u32; VFP_ARG_COUNT];
        let mut bytes = vec![0u8; 0x4000];
        bytes[(INFO + MODULE_INFO_SIZE) as usize..(INFO + MODULE_INFO_SIZE) as usize + 4]
            .copy_from_slice(&0xdead_beefu32.to_le_bytes());
        let mut mem = SliceMemory(&mut bytes);
        let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
        ctx.regs[0] = 0x8100_0100;
        ctx.regs[1] = INFO;
        get_module_info_by_addr(&mut ctx, &mut st);
        assert_eq!(ctx.regs[0], 0);
        let word = |ctx: &GuestCtx, off: u32| ctx.read_u32(INFO + off);
        assert_eq!(word(&ctx, 0), MODULE_INFO_SIZE);
        assert_eq!(word(&ctx, 44), 0x8100_0011, "start entry");
        assert_eq!(word(&ctx, 48), 0x8100_0021, "stop entry");
        assert_eq!(word(&ctx, 52), 0, "exit entry");
        assert_eq!(word(&ctx, 56), 0x8100_0080, "exidx top");
        assert_eq!(word(&ctx, 60), 0x8100_0090, "exidx bottom");
        assert_eq!(word(&ctx, 64), 0x8100_00a0, "extab top");
        assert_eq!(word(&ctx, 68), 0x8100_00b0, "extab bottom");
        assert_eq!(word(&ctx, 72), 0x8100_0300, "tls init");
        assert_eq!(word(&ctx, 76), 8, "tls init size");
        assert_eq!(word(&ctx, 80), 16, "tls area size");
        assert_eq!(ctx.read_bytes(INFO + 84, 10).as_slice(), b"eboot.bin\0", "path at 84");
        assert_eq!(word(&ctx, 340), SEGMENT_INFO_SIZE, "segments at 340");
        assert_eq!(word(&ctx, 340 + 8), 0x8100_0000, "segment vaddr");
        assert_eq!(word(&ctx, 340 + 12), 0x1000, "segment mem size");
        assert_eq!(word(&ctx, 340 + 16), 0x800, "segment file size");
        assert_eq!(word(&ctx, MODULE_INFO_SIZE - 4), MODULE_STATE_STARTED);
        assert_eq!(word(&ctx, MODULE_INFO_SIZE), 0xdead_beef, "nothing past the struct");
    }

    /// sceKernelGetModuleIdByAddr names the module an address belongs to with
    /// the same SceUID the info query reports in its modid field, and an
    /// address in no module is the family's NOENT.
    #[test]
    fn module_id_by_addr_matches_the_info_query_modid() {
        let module = |name: &str, base: u32| LoadedModule {
            name: name.to_string(),
            module_nid: 0,
            entry: base | 1,
            stop_entry: 0,
            exidx_top: 0,
            exidx_bottom: 0,
            extab_top: 0,
            extab_bottom: 0,
            tls_vaddr: 0,
            tls_filesz: 0,
            tls_memsz: 0,
            segments: vec![(base, 0x1000, 0x800, true, false)],
        };
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        st.set_modules(vec![
            module("eboot.bin", 0x8100_0000),
            module("SceLibc", 0x8200_0000),
        ]);
        let mut b = vec![0u8; 0x4000];
        let mut run = |b: &mut [u8], nid: u32, args: [u32; 2]| {
            let mut regs = [0u32; REG_COUNT];
            regs[..2].copy_from_slice(&args);
            regs[13] = 0x3F0;
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(b);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let outcome = super::super::super::dispatch(0, nid, &mut ctx, &mut st);
            assert!(
                matches!(outcome, SvcOutcome::Continue),
                "{nid:#010x} must dispatch, not stop the run"
            );
            ctx.regs[0]
        };
        // Segment starts and last bytes belong to their module; the two
        // modules get distinct ids.
        let first = run(&mut b, 0xF579_8C7C, [0x8100_0000, 0]);
        let second = run(&mut b, 0xF579_8C7C, [0x8200_0FFF, 0]);
        assert_ne!(first, second);
        assert_eq!(run(&mut b, 0xF579_8C7C, [0x8100_0FFF, 0]), first);
        // The id is the modid sceKernelGetModuleInfoByAddr reports.
        assert_eq!(run(&mut b, 0xD11A_5103, [0x8200_0100, 0x1000]), 0);
        assert_eq!(
            u32::from_le_bytes(b[0x1004..0x1008].try_into().unwrap()),
            second,
            "modid field"
        );
        // Past a segment, between modules and null are in no module: NOENT.
        let noent = SCE_KERNEL_ERROR_MODULEMGR_NOENT;
        assert_eq!(run(&mut b, 0xF579_8C7C, [0x8100_1000, 0]), noent);
        assert_eq!(run(&mut b, 0xF579_8C7C, [0x8150_0000, 0]), noent);
        assert_eq!(run(&mut b, 0xF579_8C7C, [0, 0]), noent);
    }

    /// sceKernelGetModuleInfo describes the module its SceUID names with
    /// the same SceKernelModuleInfo the by-address query writes, so an id
    /// from sceKernelGetModuleIdByAddr round-trips back to its module; an
    /// id naming no loaded module is the family's NOENT and a null info
    /// pointer the by-address query's invalid argument.
    #[test]
    fn module_info_by_uid_matches_the_by_addr_query() {
        let module = |name: &str, base: u32| LoadedModule {
            name: name.to_string(),
            module_nid: 0,
            entry: base | 1,
            stop_entry: 0,
            exidx_top: 0,
            exidx_bottom: 0,
            extab_top: 0,
            extab_bottom: 0,
            tls_vaddr: 0,
            tls_filesz: 0,
            tls_memsz: 0,
            segments: vec![(base, 0x1000, 0x800, true, false)],
        };
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        st.set_modules(vec![
            module("eboot.bin", 0x8100_0000),
            module("SceLibc", 0x8200_0000),
        ]);
        let mut b = vec![0xEEu8; 0x4000];
        let mut run = |b: &mut [u8], nid: u32, args: [u32; 2]| {
            let mut regs = [0u32; REG_COUNT];
            regs[..2].copy_from_slice(&args);
            regs[13] = 0x3F0;
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(b);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let outcome = super::super::super::dispatch(0, nid, &mut ctx, &mut st);
            assert!(
                matches!(outcome, SvcOutcome::Continue),
                "{nid:#010x} must dispatch, not stop the run"
            );
            ctx.regs[0]
        };
        let size = MODULE_INFO_SIZE as usize;
        let uid = run(&mut b, 0xF579_8C7C, [0x8200_0100, 0]);
        assert_eq!(run(&mut b, 0xD11A_5103, [0x8200_0100, 0x1000]), 0);
        assert_eq!(run(&mut b, 0x3658_5DAF, [uid, 0x2000]), 0);
        assert_eq!(
            &b[0x2000..0x2000 + size],
            &b[0x1000..0x1000 + size],
            "by-uid info is the by-address info"
        );
        assert_eq!(
            u32::from_le_bytes(b[0x2004..0x2008].try_into().unwrap()),
            uid,
            "modid field"
        );
        // An id naming no loaded module is NOENT, writing nothing.
        let noent = SCE_KERNEL_ERROR_MODULEMGR_NOENT;
        for bad in [0, uid + 99, u32::MAX] {
            assert_eq!(run(&mut b, 0x3658_5DAF, [bad, 0x3000]), noent);
        }
        assert!(b[0x3000..0x3000 + size].iter().all(|&x| x == 0xEE));
        // A null info pointer is the by-address query's invalid argument,
        // and the valid query still answers afterwards.
        assert_eq!(
            run(&mut b, 0x3658_5DAF, [uid, 0]),
            SCE_KERNEL_ERROR_INVALID_ARGUMENT
        );
        assert_eq!(run(&mut b, 0x3658_5DAF, [uid, 0x2000]), 0);
    }
}

#[cfg(test)]
mod dmac_tests {
    use super::*;
    use crate::world::DeterministicWorld;
    use crate::{SliceMemory, VFP_ARG_COUNT};
    use crate::REG_COUNT;

    #[test]
    fn dmac_memcpy_and_memset_move_bytes() {
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        let mut b = vec![0xEEu8; 0x400];
        for i in 0..0x40u8 {
            b[0x100 + i as usize] = i;
        }
        let mut run = |b: &mut [u8], nid: u32, args: [u32; 3]| {
            let mut regs = [0u32; REG_COUNT];
            regs[..3].copy_from_slice(&args);
            regs[13] = 0x3F0;
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(b);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let outcome = super::super::super::dispatch(0, nid, &mut ctx, &mut st);
            assert!(
                matches!(outcome, SvcOutcome::Continue),
                "{nid:#010x} must dispatch, not stop the run"
            );
            ctx.regs[0]
        };
        // sceDmacMemcpy copies exactly size bytes and returns success.
        assert_eq!(run(&mut b, 0x9B2F_F739, [0x200, 0x100, 0x40]), 0);
        assert_eq!(&b[0x200..0x240], &b[0x100..0x140]);
        assert!(b[0x240..0x280].iter().all(|&x| x == 0xEE));
        // An overlapping copy reads the source as it was before the call.
        assert_eq!(run(&mut b, 0x9B2F_F739, [0x100, 0x102, 8]), 0);
        assert_eq!(&b[0x100..0x108], &[2, 3, 4, 5, 6, 7, 8, 9]);
        // sceDmacMemset fills with the low byte of ch, exactly size bytes.
        assert_eq!(run(&mut b, 0xA4C3_3F11, [0x280, 0x1AB, 0x20]), 0);
        assert!(b[0x280..0x2A0].iter().all(|&x| x == 0xAB));
        assert!(b[0x2A0..0x2C0].iter().all(|&x| x == 0xEE));
        // A zero size is a successful no-op, null pointers included.
        assert_eq!(run(&mut b, 0x9B2F_F739, [0, 0, 0]), 0);
        assert_eq!(run(&mut b, 0xA4C3_3F11, [0, 0xAB, 0]), 0);
        // Null or out-of-range ranges are refused, writing nothing.
        let invalid = SCE_KERNEL_ERROR_INVALID_ARGUMENT;
        assert_eq!(run(&mut b, 0x9B2F_F739, [0, 0x100, 0x10]), invalid);
        assert_eq!(run(&mut b, 0x9B2F_F739, [0x2C0, 0, 0x10]), invalid);
        assert_eq!(run(&mut b, 0x9B2F_F739, [0x3F0, 0x100, 0x20]), invalid);
        assert_eq!(run(&mut b, 0x9B2F_F739, [0x2C0, 0x3F0, 0x20]), invalid);
        assert_eq!(run(&mut b, 0x9B2F_F739, [0x2C0, 0x100, u32::MAX]), invalid);
        assert_eq!(run(&mut b, 0xA4C3_3F11, [0, 0xAB, 0x10]), invalid);
        assert_eq!(run(&mut b, 0xA4C3_3F11, [0x3F0, 0xAB, 0x20]), invalid);
        assert_eq!(run(&mut b, 0xA4C3_3F11, [0x2C0, 0xAB, u32::MAX]), invalid);
        assert!(b[0x2C0..0x400].iter().all(|&x| x == 0xEE));
    }
}

#[cfg(test)]
mod processtimecore_tests {
    use super::*;
    use crate::world::DeterministicWorld;
    use crate::{SliceMemory, VFP_ARG_COUNT};
    use crate::REG_COUNT;

    #[test]
    fn process_time_core_spellings_read_the_process_clock() {
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        // Past the 32-bit boundary, so low/high halves cannot be confused.
        let t: u64 = 0x1_2345_6789;
        st.advance_time_to(t);
        assert_eq!(st.now_us(), t);
        let mut b = vec![0xEEu8; 0x400];
        let run = |st: &mut VitaState, b: &mut [u8], nid: u32, arg: u32| {
            let mut regs = [0u32; REG_COUNT];
            regs[0] = arg;
            regs[13] = 0x3F0;
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(b);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let outcome = super::super::super::dispatch(0, nid, &mut ctx, st);
            assert!(
                matches!(outcome, SvcOutcome::Continue),
                "{nid:#010x} must dispatch, not stop the run"
            );
            (regs[0], regs[1])
        };
        // sceKernelGetProcessTimeCore writes the 64-bit elapsed microseconds
        // through its pointer and returns success, writing nothing past it.
        assert_eq!(run(&mut st, &mut b, 0xD37A_8437, 0x100), (0, 0));
        assert_eq!(u64::from_le_bytes(b[0x100..0x108].try_into().unwrap()), t);
        assert!(b[0x108..0x110].iter().all(|&x| x == 0xEE));
        // sceKernelGetProcessTimeWideCore returns it in r0 (low) / r1 (high).
        assert_eq!(
            run(&mut st, &mut b, 0x89DA_0967, 0),
            (t as u32, (t >> 32) as u32)
        );
        // sceKernelGetProcessTimeLowCore returns the wrapping low 32 bits.
        assert_eq!(run(&mut st, &mut b, 0xF5D0_D4C6, 0).0, t as u32);
        // The Core spellings agree with the plain spellings on the same clock.
        assert_eq!(run(&mut st, &mut b, 0x4C46_72BF, 0x180).0, 0);
        assert_eq!(u64::from_le_bytes(b[0x180..0x188].try_into().unwrap()), t);
        assert_eq!(
            run(&mut st, &mut b, 0xB110_C123, 0),
            (t as u32, (t >> 32) as u32)
        );
        assert_eq!(run(&mut st, &mut b, 0xE9F9_73B1, 0).0, t as u32);
        // And they move with the clock, not a latched snapshot.
        st.advance_time_to(t + 1_000_000);
        assert_eq!(
            run(&mut st, &mut b, 0x89DA_0967, 0),
            ((t + 1_000_000) as u32, ((t + 1_000_000) >> 32) as u32)
        );
        assert_eq!(
            run(&mut st, &mut b, 0xF5D0_D4C6, 0).0,
            (t + 1_000_000) as u32
        );
    }
}

#[cfg(test)]
mod sblacmgrgameprogram_tests {
    use super::*;
    use crate::world::DeterministicWorld;
    use crate::{SliceMemory, VFP_ARG_COUNT};
    use crate::REG_COUNT;

    #[test]
    fn sbl_acmgr_is_game_program_spellings_report_a_game() {
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        let mut b = vec![0xEEu8; 0x400];
        let run = |st: &mut VitaState, b: &mut [u8], nid: u32, arg: u32| {
            let mut regs = [0u32; REG_COUNT];
            regs[0] = arg;
            regs[13] = 0x3F0;
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(b);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let outcome = super::super::super::dispatch(0, nid, &mut ctx, st);
            assert!(
                matches!(outcome, SvcOutcome::Continue),
                "{nid:#010x} must dispatch, not stop the run"
            );
            regs[0]
        };
        // Both spellings write the four-byte result 1 (a game program, the
        // same answer sceAppMgrIsGameProgram gives) and return success,
        // writing nothing past the result.
        for (nid, at) in [(0x963F_4A99u32, 0x100usize), (0x3C17_A7F7, 0x180)] {
            assert_eq!(run(&mut st, &mut b, nid, at as u32), 0);
            assert_eq!(u32::from_le_bytes(b[at..at + 4].try_into().unwrap()), 1);
            assert!(b[at + 4..at + 8].iter().all(|&x| x == 0xEE));
        }
        // Agreement with the modelled AppMgr spelling on the same fact.
        assert_eq!(run(&mut st, &mut b, 0xFFF8_F7F0, 0), 1);
        // A null result pointer is the published refusal for both spellings.
        for nid in [0x963F_4A99u32, 0x3C17_A7F7] {
            assert_eq!(run(&mut st, &mut b, nid, 0), 0x800F_0916);
        }
    }
}

#[cfg(test)]
mod libssp_tests {
    use super::*;
    use crate::world::DeterministicWorld;
    use crate::{SliceMemory, VFP_ARG_COUNT};
    use crate::REG_COUNT;

    #[test]
    fn libssp_stack_chk_fail_is_the_stack_chk_fail_alias() {
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        let mut b = vec![0u8; 0x400];
        let run = |st: &mut VitaState, b: &mut [u8], nid: u32| {
            let mut regs = [0u32; REG_COUNT];
            regs[13] = 0x3F0;
            regs[14] = 0x8100_1235;
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(b);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            match super::super::super::dispatch(0, nid, &mut ctx, st) {
                SvcOutcome::Fatal(msg) => msg,
                _ => panic!("{nid:#010x} must stop the run, not return"),
            }
        };
        // The SceLibSsp spelling is the same entry point as __stack_chk_fail:
        // both stop the run with the identical canary report naming lr.
        let alias = run(&mut st, &mut b, 0x39AD_080B);
        let plain = run(&mut st, &mut b, 0x3769_1BF8);
        assert_eq!(alias, plain);
        assert!(alias.contains("__stack_chk_fail"), "{alias}");
        assert!(alias.contains("0x81001235"), "{alias}");
        // Discovery stops after either spelling, as after a noreturn call.
        assert!(super::super::super::never_returns(0x39AD_080B));
        assert!(super::super::super::never_returns(0x3769_1BF8));
    }
}

#[cfg(test)]
mod getcpuid_tests {
    use super::*;
    use crate::world::DeterministicWorld;
    use crate::{SliceMemory, VFP_ARG_COUNT};
    use crate::REG_COUNT;

    /// `sceKernelGetCpuId`, dispatched by its raw NID: on the
    /// baton it names core 0 (`SCE_KERNEL_CPU_ID_USER_0`, the
    /// bit its affinity mask names it by), the same id thread
    /// info reports as both current and last-executed.
    #[test]
    fn get_cpu_id_names_the_one_modelled_cpu() {
        const GET_CPU_ID: u32 = 0x2704_CFEE;
        const CREATE_THREAD: u32 = 0xC5C1_1EE7;
        const GET_THREAD_INFO: u32 = 0x8D9C_5461;
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        st.set_preemptive(true);
        let mut b = vec![0xFFu8; 0x1000];
        b[0x100..0x107].copy_from_slice(b"worker\0");
        // Stack args for create: attr, cpu affinity mask, option.
        for (at, v) in [(0x600usize, 1u32), (0x604, 0x0001_0000), (0x608, 0)] {
            b[at..at + 4].copy_from_slice(&v.to_le_bytes());
        }
        let run = |st: &mut VitaState, b: &mut [u8], nid: u32, args: &[u32]| {
            let mut regs = [0u32; REG_COUNT];
            regs[..args.len()].copy_from_slice(args);
            regs[13] = 0x600;
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(b);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let out = super::super::super::dispatch(0, nid, &mut ctx, st);
            assert!(
                matches!(out, SvcOutcome::Continue),
                "{nid:#010x} must dispatch, not stop the run"
            );
            regs[0] as i32
        };
        assert_eq!(run(&mut st, &mut b, GET_CPU_ID, &[]), 0x0001_0000);
        assert_eq!(run(&mut st, &mut b, GET_CPU_ID, &[]), 0x0001_0000);
        // A created thread's info agrees, over the poisoned buffer:
        // currentCpuId and lastExecutedCpuId sit past the 32-byte name and
        // the nine words before them.
        let id = run(&mut st, &mut b, CREATE_THREAD, &[0x100, 0x2000, 0x40, 0x4000]);
        assert!(id > 0, "create thread {id:#x}");
        assert_eq!(run(&mut st, &mut b, GET_THREAD_INFO, &[id as u32, 0x300]), 0);
        let word = |b: &[u8], at: usize| u32::from_le_bytes(b[at..at + 4].try_into().unwrap());
        assert_eq!(word(&b, 0x300 + 76), 0x0001_0000);
        assert_eq!(word(&b, 0x300 + 80), 0x0001_0000);
    }
}

#[cfg(test)]
mod ulobj_revision_tests {
    use super::*;
    use crate::world::DeterministicWorld;
    use crate::{SliceMemory, VFP_ARG_COUNT};
    use crate::REG_COUNT;

    /// `_sceUlobjMgrRegisterLibultProtocolRevision`, dispatched by its raw
    /// NID: FW 3.60 only validates the revision and keeps no state, so a
    /// revision at or above 0x01800000 with a nonzero low half succeeds
    /// (repeatedly, since nothing is registered), and every other value
    /// is refused with `SCE_KERNEL_ERROR_INVALID_ARGUMENT`.
    #[test]
    fn libult_protocol_revision_is_validated_not_stored() {
        const REGISTER_REVISION: u32 = 0x50F2_F2AA;
        const INVALID_ARGUMENT: i32 = 0x8002_0005u32 as i32;
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        let mut b = vec![0u8; 0x400];
        let run = |st: &mut VitaState, b: &mut [u8], revision: u32| {
            let mut regs = [0u32; REG_COUNT];
            regs[0] = revision;
            regs[13] = 0x3F0;
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(b);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let out = super::super::super::dispatch(0, REGISTER_REVISION, &mut ctx, st);
            assert!(
                matches!(out, SvcOutcome::Continue),
                "{REGISTER_REVISION:#010x} must dispatch, not stop the run"
            );
            regs[0] as i32
        };
        // The smallest accepted revision, and one above it, twice: no
        // state is kept, so the second registration cannot conflict.
        assert_eq!(run(&mut st, &mut b, 0x0180_0001), 0);
        assert_eq!(run(&mut st, &mut b, 0x0180_0001), 0);
        assert_eq!(run(&mut st, &mut b, 0x0360_1234), 0);
        // Below the floor, a zero low half at and above the floor, and
        // zero itself are all the published refusal.
        assert_eq!(run(&mut st, &mut b, 0x017F_FFFF), INVALID_ARGUMENT);
        assert_eq!(run(&mut st, &mut b, 0x0180_0000), INVALID_ARGUMENT);
        assert_eq!(run(&mut st, &mut b, 0xFFFF_0000), INVALID_ARGUMENT);
        assert_eq!(run(&mut st, &mut b, 0), INVALID_ARGUMENT);
        // A refusal stores nothing either: a valid revision still passes.
        assert_eq!(run(&mut st, &mut b, 0x0180_0001), 0);
    }
}

#[cfg(test)]
mod ulobj_stop_tests {
    use super::*;
    use crate::world::DeterministicWorld;
    use crate::{SliceMemory, VFP_ARG_COUNT};
    use crate::REG_COUNT;

    /// `_sceUlobjMgrStopSupportingUserlevelObject`, dispatched by its
    /// raw NID: no user-level object registry exists in this runtime
    /// (starting one is unhandled), so FW 3.60's published answer for
    /// a process with no registry, `SCE_KERNEL_ERROR_INVALID_PID`,
    /// is the whole behaviour, repeatedly, writing nothing.
    #[test]
    fn ulobj_stop_without_a_registry_answers_invalid_pid() {
        const STOP: u32 = 0xEF09_284B;
        const INVALID_PID: i32 = 0x8002_9001u32 as i32;
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        let mut b = vec![0xEEu8; 0x400];
        let mut run = |b: &mut [u8]| {
            let mut regs = [0u32; REG_COUNT];
            regs[13] = 0x3F0;
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(b);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let out = super::super::super::dispatch(0, STOP, &mut ctx, &mut st);
            assert!(
                matches!(out, SvcOutcome::Continue),
                "{STOP:#010x} must dispatch, not stop the run"
            );
            regs[0] as i32
        };
        assert_eq!(run(&mut b), INVALID_PID);
        assert_eq!(run(&mut b), INVALID_PID);
        assert!(b.iter().all(|&x| x == 0xEE), "nothing is written");
    }
}

#[cfg(test)]
mod qaf_delete_token_tests {
    use super::*;
    use crate::world::DeterministicWorld;
    use crate::{SliceMemory, VFP_ARG_COUNT};
    use crate::REG_COUNT;

    /// `sceSblQafManagerDeleteQafTokenForUser`, dispatched by its raw
    /// NID: FW 3.60 does nothing in this export - it does not delete a
    /// legacy QAF token - and always answers 0x80010058, so repeated
    /// calls answer the same and guest memory is untouched.
    #[test]
    fn qaf_token_delete_always_answers_the_published_code() {
        const DELETE_QAF_TOKEN: u32 = 0xD542_583F;
        const ALWAYS: i32 = 0x8001_0058u32 as i32;
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        let mut b = vec![0xEEu8; 0x400];
        let mut run = |b: &mut [u8]| {
            let mut regs = [0u32; REG_COUNT];
            regs[13] = 0x3F0;
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(b);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let out = super::super::super::dispatch(0, DELETE_QAF_TOKEN, &mut ctx, &mut st);
            assert!(
                matches!(out, SvcOutcome::Continue),
                "{DELETE_QAF_TOKEN:#010x} must dispatch, not stop the run"
            );
            regs[0] as i32
        };
        assert_eq!(run(&mut b), ALWAYS);
        assert_eq!(run(&mut b), ALWAYS);
        assert!(b.iter().all(|&x| x == 0xEE), "nothing is written");
    }
}

#[cfg(test)]
mod error_history_get_tests {
    use super::*;
    use crate::world::DeterministicWorld;
    use crate::{SliceMemory, VFP_ARG_COUNT};
    use crate::REG_COUNT;

    /// `_sceErrorHistoryGetError`, dispatched by its raw NID: no error
    /// history exists in this runtime (posting one is unhandled), so
    /// every slot is the published empty one - a zero-filled 0x1B0-byte
    /// record. A NULL output and an index above 9 answer 0x80010016,
    /// and the invalid index still zero-fills a non-NULL output first.
    #[test]
    fn error_history_get_answers_the_empty_record() {
        const GET_ERROR: u32 = 0xF16D_F981;
        const INVALID: i32 = 0x8001_0016u32 as i32;
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        let mut b = vec![0xEEu8; 0x800];
        let mut run = |b: &mut [u8], idx: u32, info: u32| {
            let mut regs = [0u32; REG_COUNT];
            regs[0] = idx;
            regs[1] = info;
            regs[13] = 0x7F0;
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(b);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let out = super::super::super::dispatch(0, GET_ERROR, &mut ctx, &mut st);
            assert!(
                matches!(out, SvcOutcome::Continue),
                "{GET_ERROR:#010x} must be handled"
            );
            regs[0] as i32
        };
        assert_eq!(run(&mut b, 0, 0x100), 0);
        assert!(
            b[0x100..0x100 + 0x1B0].iter().all(|&x| x == 0),
            "empty record"
        );
        assert_eq!(b[0x100 + 0x1B0], 0xEE, "nothing past the record");
        b.iter_mut().for_each(|x| *x = 0xEE);
        assert_eq!(run(&mut b, 9, 0x100), 0);
        assert!(
            b[0x100..0x100 + 0x1B0].iter().all(|&x| x == 0),
            "oldest slot"
        );
        b.iter_mut().for_each(|x| *x = 0xEE);
        assert_eq!(run(&mut b, 10, 0x100), INVALID);
        assert!(
            b[0x100..0x100 + 0x1B0].iter().all(|&x| x == 0),
            "invalid index still zero-fills"
        );
        b.iter_mut().for_each(|x| *x = 0xEE);
        assert_eq!(run(&mut b, 0, 0), INVALID);
        assert!(b.iter().all(|&x| x == 0xEE), "NULL writes nothing");
    }
}

#[cfg(test)]
mod error_history_update_tests {
    use super::*;
    use crate::world::DeterministicWorld;
    use crate::{SliceMemory, VFP_ARG_COUNT};
    use crate::REG_COUNT;

    /// `_sceErrorHistoryUpdateSequenceInfo`, dispatched by its raw NID:
    /// no error history exists in this runtime (posting one is
    /// unhandled), so no entry can match the sequence record and every
    /// call answers the published 0x80010016 - a readable record with
    /// the reserved argument 0 (no matching entry), a nonzero reserved
    /// argument, and a NULL record alike - writing nothing.
    #[test]
    fn error_history_update_never_finds_an_entry() {
        const UPDATE_SEQUENCE: u32 = 0x6FBE_4BDC;
        const INVALID: i32 = 0x8001_0016u32 as i32;
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        let mut b = vec![0xEEu8; 0x400];
        // A readable 0x20-byte SceErrorSequenceInfo: sequence_id 7,
        // flags 1, time at offset 8.
        b[0x100] = 7;
        b[0x101] = 1;
        b[0x108..0x110].copy_from_slice(&0x0123_4567_89AB_CDEFu64.to_le_bytes());
        let before = b.clone();
        let mut run = |b: &mut [u8], info: u32, zero: u32| {
            let mut regs = [0u32; REG_COUNT];
            regs[0] = info;
            regs[1] = zero;
            regs[13] = 0x3F0;
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(b);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let out = super::super::super::dispatch(0, UPDATE_SEQUENCE, &mut ctx, &mut st);
            assert!(
                matches!(out, SvcOutcome::Continue),
                "{UPDATE_SEQUENCE:#010x} must be handled"
            );
            regs[0] as i32
        };
        assert_eq!(run(&mut b, 0x100, 0), INVALID, "no matching entry");
        assert_eq!(run(&mut b, 0x100, 1), INVALID, "reserved must be 0");
        assert_eq!(run(&mut b, 0x100, u32::MAX), INVALID);
        assert_eq!(run(&mut b, 0, 0), INVALID, "NULL record");
        assert_eq!(run(&mut b, 0, 1), INVALID);
        // A different sequence_id and time match nothing either.
        b[0x100] = 0;
        b[0x108..0x110].copy_from_slice(&0u64.to_le_bytes());
        assert_eq!(run(&mut b, 0x100, 0), INVALID);
        b[0x100] = 7;
        b[0x108..0x110].copy_from_slice(&0x0123_4567_89AB_CDEFu64.to_le_bytes());
        assert_eq!(b, before, "nothing is written");
    }
}

#[cfg(test)]
mod error_history_clear_tests {
    use super::*;
    use crate::world::DeterministicWorld;
    use crate::{SliceMemory, VFP_ARG_COUNT};
    use crate::REG_COUNT;

    /// `_sceErrorHistoryClearError`, dispatched by its raw NID: no
    /// error history exists in this runtime (posting an entry is
    /// unhandled, and no `vd0:` history file is modelled), so the
    /// published clear of an already-empty history succeeds with the
    /// reserved argument 0 - repeatedly - and a nonzero reserved
    /// argument answers the published 0x80010016, writing nothing.
    #[test]
    fn error_history_clear_succeeds_on_the_empty_history() {
        const CLEAR_ERROR: u32 = 0xC88F_479E;
        const INVALID: i32 = 0x8001_0016u32 as i32;
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        let mut b = vec![0xEEu8; 0x400];
        let mut run = |b: &mut [u8], zero: u32| {
            let mut regs = [0u32; REG_COUNT];
            regs[0] = zero;
            regs[13] = 0x3F0;
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(b);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let out = super::super::super::dispatch(0, CLEAR_ERROR, &mut ctx, &mut st);
            assert!(
                matches!(out, SvcOutcome::Continue),
                "{CLEAR_ERROR:#010x} must be handled"
            );
            regs[0] as i32
        };
        assert_eq!(run(&mut b, 0), 0, "clearing the empty history");
        assert_eq!(run(&mut b, 0), 0, "and again");
        assert_eq!(run(&mut b, 1), INVALID, "reserved must be 0");
        assert_eq!(run(&mut b, u32::MAX), INVALID);
        assert_eq!(run(&mut b, 0), 0, "a refused clear changes nothing");
        assert!(b.iter().all(|&x| x == 0xEE), "nothing is written");
    }
}

#[cfg(test)]
mod lsdb_close_tests {
    use super::*;
    use crate::REG_COUNT;
    use crate::world::DeterministicWorld;
    use crate::{SliceMemory, VFP_ARG_COUNT};

    /// `sceLsdbClose`, dispatched by its raw NID: the published wrapper
    /// returns 0, including when the shared AppDB connection is already
    /// closed, and no connection can be open here (opening one is
    /// unhandled), so repeated calls answer 0 and guest memory is
    /// untouched.
    #[test]
    fn lsdb_close_answers_zero_when_already_closed() {
        const CLOSE: u32 = 0x8A28_8259;
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        let mut b = vec![0xEEu8; 0x400];
        let mut run = |b: &mut [u8]| {
            let mut regs = [0u32; REG_COUNT];
            regs[0] = 0x5A5A_5A5A;
            regs[13] = 0x3F0;
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(b);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let out = super::super::super::dispatch(0, CLOSE, &mut ctx, &mut st);
            assert!(
                matches!(out, SvcOutcome::Continue),
                "{CLOSE:#010x} must dispatch, not stop the run"
            );
            regs[0] as i32
        };
        assert_eq!(run(&mut b), 0);
        assert_eq!(run(&mut b), 0, "already closed still answers 0");
        assert!(b.iter().all(|&x| x == 0xEE), "nothing is written");
    }
}

#[cfg(test)]
mod shacccg_release_compiler_tests {
    use super::*;
    use crate::world::DeterministicWorld;
    use crate::{SliceMemory, VFP_ARG_COUNT};
    use crate::REG_COUNT;

    /// `sceShaccCgReleaseCompiler`, dispatched by its raw NID: the
    /// published declaration is void with no arguments, and no compiler
    /// can exist here because compiling a program is unhandled, so
    /// repeated calls continue, leave the registers alone and write no
    /// guest memory.
    #[test]
    fn release_compiler_does_nothing_without_a_compiler() {
        const RELEASE: u32 = 0x95F5_7A23;
        assert_eq!(crate::nid::name(RELEASE), "sceShaccCgReleaseCompiler");
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        let mut b = vec![0xEEu8; 0x400];
        for _ in 0..2 {
            let mut regs = [0u32; REG_COUNT];
            regs[0] = 0x5A5A_5A5A;
            regs[1] = 0xA5A5_A5A5;
            regs[13] = 0x3F0;
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(&mut b);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let out = super::super::super::dispatch(0, RELEASE, &mut ctx, &mut st);
            assert!(
                matches!(out, SvcOutcome::Continue),
                "{RELEASE:#010x} must dispatch, not stop the run"
            );
            assert_eq!(regs[0], 0x5A5A_5A5A, "void call leaves r0 alone");
            assert_eq!(regs[1], 0xA5A5_A5A5, "void call leaves r1 alone");
        }
        assert!(b.iter().all(|&x| x == 0xEE), "nothing is written");
    }
}

#[cfg(test)]
mod lsdb_icon_layout_close_tests {
    use super::*;
    use crate::world::DeterministicWorld;
    use crate::{SliceMemory, VFP_ARG_COUNT};
    use crate::REG_COUNT;

    /// `sceLsdbIconLayoutClose`, dispatched by its raw NID: the published
    /// header says calling it at icon-layout open count zero returns -1,
    /// and the count cannot rise here because opening the layout is
    /// unhandled, so repeated calls answer -1 and guest memory is
    /// untouched.
    #[test]
    fn icon_layout_close_answers_minus_one_at_open_count_zero() {
        const CLOSE: u32 = 0xE05F_71CB;
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        let mut b = vec![0xEEu8; 0x400];
        let mut run = |b: &mut [u8]| {
            let mut regs = [0u32; REG_COUNT];
            regs[0] = 0x5A5A_5A5A;
            regs[13] = 0x3F0;
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(b);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let out = super::super::super::dispatch(0, CLOSE, &mut ctx, &mut st);
            assert!(
                matches!(out, SvcOutcome::Continue),
                "{CLOSE:#010x} must dispatch, not stop the run"
            );
            regs[0] as i32
        };
        assert_eq!(run(&mut b), -1);
        assert_eq!(run(&mut b), -1, "open count is still zero");
        assert!(b.iter().all(|&x| x == 0xEE), "nothing is written");
    }
}

#[cfg(test)]
mod lsdb_parse_version_tests {
    use super::*;
    use crate::world::DeterministicWorld;
    use crate::{SliceMemory, VFP_ARG_COUNT};
    use crate::REG_COUNT;

    /// `sceLsdbParseVersion`, dispatched by its raw NID: the published
    /// header parses an exact `NN.NN` SceLsdbString into the four digits
    /// as one decimal integer (`01.04` is 104) and answers -1 for an
    /// invalid length, digit or separator, writing nothing.
    #[test]
    fn parse_version_reads_exact_nn_dot_nn_and_refuses_the_rest() {
        const PARSE: u32 = 0x19BA_5A0A;
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        let mut b = vec![0u8; 0x400];
        let mut run = |b: &mut [u8], version: u32| {
            let mut regs = [0u32; REG_COUNT];
            regs[0] = version;
            regs[13] = 0x3F0;
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(b);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let out = super::super::super::dispatch(0, PARSE, &mut ctx, &mut st);
            assert!(
                matches!(out, SvcOutcome::Continue),
                "{PARSE:#010x} must dispatch, not stop the run"
            );
            regs[0] as i32
        };
        let mut case = |b: &mut [u8], text: &[u8], length: u32| {
            b[0x100..0x104].copy_from_slice(&0x200u32.to_le_bytes());
            b[0x104..0x108].copy_from_slice(&length.to_le_bytes());
            b[0x108..0x10C].copy_from_slice(&0xDEAD_BEEFu32.to_le_bytes());
            b[0x200..0x200 + text.len()].copy_from_slice(text);
            let before = b.to_vec();
            let answer = run(b, 0x100);
            assert_eq!(b, before.as_slice(), "nothing is written");
            answer
        };
        assert_eq!(case(&mut b, b"01.04", 5), 104);
        assert_eq!(case(&mut b, b"00.00", 5), 0);
        assert_eq!(case(&mut b, b"99.99", 5), 9999);
        assert_eq!(case(&mut b, b"12.34", 5), 1234);
        assert_eq!(case(&mut b, b"01.04", 4), -1, "short length");
        assert_eq!(case(&mut b, b"01.040", 6), -1, "long length");
        assert_eq!(case(&mut b, b"", 0), -1, "empty");
        assert_eq!(case(&mut b, b"01-04", 5), -1, "separator");
        assert_eq!(case(&mut b, b"0a.04", 5), -1, "digit");
        assert_eq!(case(&mut b, b"01.0a", 5), -1, "digit");
        assert_eq!(run(&mut b, 0), -1, "no string object");
        b[0x100..0x104].copy_from_slice(&0u32.to_le_bytes());
        b[0x104..0x108].copy_from_slice(&5u32.to_le_bytes());
        assert_eq!(run(&mut b, 0x100), -1, "no string data");
    }
}

#[cfg(test)]
mod lsdb_parse_version2_tests {
    use super::*;
    use crate::world::DeterministicWorld;
    use crate::{SliceMemory, VFP_ARG_COUNT};
    use crate::REG_COUNT;

    /// `sceLsdbParseVersion2`, dispatched by its raw NID: the published
    /// header declares it beside `sceLsdbParseVersion` and states both
    /// exports have identical behavior, parsing an exact `NN.NN`
    /// SceLsdbString into the four digits as one decimal integer
    /// (`01.04` is 104) and answering -1 for an invalid length, digit
    /// or separator, writing nothing.
    #[test]
    fn parse_version2_matches_parse_version_exactly() {
        const PARSE: u32 = 0x19BA_5A0A;
        const PARSE2: u32 = 0x8717_2F61;
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        let mut b = vec![0u8; 0x400];
        let mut run = |b: &mut [u8], nid: u32, version: u32| {
            let mut regs = [0u32; REG_COUNT];
            regs[0] = version;
            regs[13] = 0x3F0;
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(b);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let out = super::super::super::dispatch(0, nid, &mut ctx, &mut st);
            assert!(
                matches!(out, SvcOutcome::Continue),
                "{nid:#010x} must dispatch, not stop the run"
            );
            regs[0] as i32
        };
        let mut case = |b: &mut [u8], text: &[u8], length: u32| {
            b[0x100..0x104].copy_from_slice(&0x200u32.to_le_bytes());
            b[0x104..0x108].copy_from_slice(&length.to_le_bytes());
            b[0x108..0x10C].copy_from_slice(&0xDEAD_BEEFu32.to_le_bytes());
            b[0x200..0x200 + text.len()].copy_from_slice(text);
            let before = b.to_vec();
            let first = run(b, PARSE, 0x100);
            assert_eq!(b, before.as_slice(), "nothing is written");
            let second = run(b, PARSE2, 0x100);
            assert_eq!(b, before.as_slice(), "nothing is written");
            assert_eq!(second, first, "identical behavior");
            second
        };
        assert_eq!(case(&mut b, b"01.04", 5), 104);
        assert_eq!(case(&mut b, b"00.00", 5), 0);
        assert_eq!(case(&mut b, b"99.99", 5), 9999);
        assert_eq!(case(&mut b, b"12.34", 5), 1234);
        assert_eq!(case(&mut b, b"01.04", 4), -1, "short length");
        assert_eq!(case(&mut b, b"01.040", 6), -1, "long length");
        assert_eq!(case(&mut b, b"", 0), -1, "empty");
        assert_eq!(case(&mut b, b"01-04", 5), -1, "separator");
        assert_eq!(case(&mut b, b"0a.04", 5), -1, "digit");
        assert_eq!(case(&mut b, b"01.0a", 5), -1, "digit");
        assert_eq!(run(&mut b, PARSE2, 0), -1, "no string object");
        b[0x100..0x104].copy_from_slice(&0u32.to_le_bytes());
        b[0x104..0x108].copy_from_slice(&5u32.to_le_bytes());
        assert_eq!(run(&mut b, PARSE2, 0x100), -1, "no string data");
    }
}

#[cfg(test)]
mod sbl_us_inform_update_ongoing_tests {
    use super::*;
    use crate::world::DeterministicWorld;
    use crate::{SliceMemory, VFP_ARG_COUNT};
    use crate::REG_COUNT;

    /// `sceSblUsInformUpdateOngoing`, dispatched by its raw NID: the
    /// published header forwards both arguments unchanged to the
    /// registered system-root callback and, with no callback
    /// registered, succeeds without otherwise using the values. No
    /// system-root callback can be registered in this runtime, so
    /// every task and percentage pair answers 0, including values
    /// outside any update range, and guest memory is untouched.
    #[test]
    fn inform_update_ongoing_answers_zero_without_a_callback() {
        const INFORM: u32 = 0xD0CB_50AC;
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        let mut b = vec![0xEEu8; 0x400];
        let mut run = |b: &mut [u8], task: u32, percentage: u32| {
            let mut regs = [0u32; REG_COUNT];
            regs[0] = task;
            regs[1] = percentage;
            regs[13] = 0x3F0;
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(b);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let out = super::super::super::dispatch(0, INFORM, &mut ctx, &mut st);
            assert!(
                matches!(out, SvcOutcome::Continue),
                "{INFORM:#010x} must dispatch, not stop the run"
            );
            regs[0] as i32
        };
        assert_eq!(run(&mut b, 0, 0), 0);
        assert_eq!(run(&mut b, 1, 100), 0);
        assert_eq!(run(&mut b, u32::MAX, 101), 0, "no range is validated");
        assert_eq!(run(&mut b, 7, u32::MAX), 0, "values are not used");
        assert!(b.iter().all(|&x| x == 0xEE), "nothing is written");
    }
}

#[cfg(test)]
mod lsdb_query_context_test_and_clear_flag_tests {
    use super::*;
    use crate::world::DeterministicWorld;
    use crate::{SliceMemory, VFP_ARG_COUNT};
    use crate::REG_COUNT;

    /// `sceLsdbQueryContextTestAndClearFlag`, dispatched by its raw
    /// NID: the published header tests the query-context AppInfo-change
    /// flag and optionally clears it, and a detached context returns
    /// 0. No context can be attached in this runtime - attaching one
    /// is unhandled, so no observer ever set a flag - so every call
    /// answers 0 whatever context word and clear value it carries,
    /// and guest memory is untouched.
    #[test]
    fn test_and_clear_flag_answers_zero_for_a_detached_context() {
        const TEST_CLEAR: u32 = 0x9249_13DF;
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        let mut b = vec![0xEEu8; 0x400];
        // A context word naming no attached state, and one carrying a
        // value no attach in this runtime could have stored.
        b[0x100..0x104].copy_from_slice(&0u32.to_le_bytes());
        b[0x108..0x10C].copy_from_slice(&0xDEAD_BEEFu32.to_le_bytes());
        let before = b.clone();
        let mut run = |b: &mut [u8], context: u32, clear: u32| {
            let mut regs = [0u32; REG_COUNT];
            regs[0] = context;
            regs[1] = clear;
            regs[13] = 0x3F0;
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(b);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let out = super::super::super::dispatch(0, TEST_CLEAR, &mut ctx, &mut st);
            assert!(
                matches!(out, SvcOutcome::Continue),
                "{TEST_CLEAR:#010x} must dispatch, not stop the run"
            );
            regs[0] as i32
        };
        assert_eq!(run(&mut b, 0, 0), 0, "no context is detached");
        assert_eq!(run(&mut b, 0x100, 0), 0, "a zero state word is detached");
        assert_eq!(run(&mut b, 0x100, 1), 0, "clearing a detached flag");
        assert_eq!(run(&mut b, 0x108, 1), 0, "no attach stored this word");
        assert_eq!(run(&mut b, 0x108, u32::MAX), 0, "any nonzero clear");
        assert_eq!(b, before, "nothing is written");
    }
}

#[cfg(test)]
mod lsdb_query_get_config_int64_tests {
    use super::*;
    use crate::world::DeterministicWorld;
    use crate::{SliceMemory, VFP_ARG_COUNT};
    use crate::REG_COUNT;

    /// `sceLsdbQueryGetConfigInt64`, dispatched by its raw NID: the
    /// published header returns a 64-bit config value, or the
    /// caller's default value when the key is absent or the query
    /// context is detached. No context can be attached in this
    /// runtime - attaching one is unhandled - so every call is the
    /// detached case and answers the default value unchanged in
    /// r0:r1, whatever context and key it carries, and guest
    /// memory is untouched.
    #[test]
    fn query_get_config_int64_answers_default_for_a_detached_context() {
        const GET_CONFIG: u32 = 0x61F1_7FDA;
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        let mut b = vec![0xEEu8; 0x400];
        b[0x100..0x104].copy_from_slice(&0u32.to_le_bytes());
        let before = b.clone();
        let mut run = |b: &mut [u8], context: u32, key: u32, default: i64| {
            let mut regs = [0u32; REG_COUNT];
            regs[0] = context;
            regs[1] = key;
            regs[2] = default as u32;
            regs[3] = (default >> 32) as u32;
            regs[13] = 0x3F0;
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(b);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let out = super::super::super::dispatch(0, GET_CONFIG, &mut ctx, &mut st);
            assert!(
                matches!(out, SvcOutcome::Continue),
                "{GET_CONFIG:#010x} must dispatch, not stop the run"
            );
            (regs[0] as u64 | (regs[1] as u64) << 32) as i64
        };
        assert_eq!(run(&mut b, 0, 0, 0), 0, "no context is detached");
        assert_eq!(
            run(&mut b, 0x100, 1, -1),
            -1,
            "a zero state word is detached"
        );
        assert_eq!(
            run(&mut b, 0x100, u32::MAX, 0x1234_5678_9ABC_DEF0u64 as i64),
            0x1234_5678_9ABC_DEF0u64 as i64,
            "both default halves pass through"
        );
        assert_eq!(
            run(&mut b, 0xDEAD_BEEF, 7, i64::MIN),
            i64::MIN,
            "no attach stored this context"
        );
        assert_eq!(b, before, "nothing is written");
    }
}

#[cfg(test)]
mod lsdb_get_config_int64_from_database_tests {
    use super::*;
    use crate::world::DeterministicWorld;
    use crate::{SliceMemory, VFP_ARG_COUNT};
    use crate::REG_COUNT;

    /// `sceLsdbGetConfigInt64FromDatabase`, dispatched by its raw
    /// NID: the published header returns a 64-bit config value, or
    /// the caller's default value when the key or the process's
    /// shared database is unavailable, and the wrapper does not
    /// select a separate connection. The shared AppDB connection
    /// is already closed in this runtime and opening it is
    /// unhandled, so every call is the unavailable case and
    /// answers the default value unchanged in r0:r1, whatever
    /// wrapper and key it carries, and guest memory is untouched.
    #[test]
    fn get_config_int64_from_database_answers_default_when_unavailable() {
        const GET_CONFIG: u32 = 0x3358_7611;
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        let mut b = vec![0xEEu8; 0x400];
        b[0x100..0x104].copy_from_slice(&0u32.to_le_bytes());
        let before = b.clone();
        let mut run = |b: &mut [u8], database: u32, key: u32, default: i64| {
            let mut regs = [0u32; REG_COUNT];
            regs[0] = database;
            regs[1] = key;
            regs[2] = default as u32;
            regs[3] = (default >> 32) as u32;
            regs[13] = 0x3F0;
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(b);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let out = super::super::super::dispatch(0, GET_CONFIG, &mut ctx, &mut st);
            assert!(
                matches!(out, SvcOutcome::Continue),
                "{GET_CONFIG:#010x} must dispatch, not stop the run"
            );
            (regs[0] as u64 | (regs[1] as u64) << 32) as i64
        };
        assert_eq!(run(&mut b, 0, 0, 0), 0, "no wrapper");
        assert_eq!(
            run(&mut b, 0x100, 1, -1),
            -1,
            "a zero state word selects no connection"
        );
        assert_eq!(
            run(&mut b, 0x100, u32::MAX, 0x1234_5678_9ABC_DEF0u64 as i64),
            0x1234_5678_9ABC_DEF0u64 as i64,
            "both default halves pass through"
        );
        assert_eq!(
            run(&mut b, 0xDEAD_BEEF, 7, i64::MIN),
            i64::MIN,
            "no open stored this wrapper"
        );
        assert_eq!(b, before, "nothing is written");
    }
}

#[cfg(test)]
mod compat_is_pocket_station_title_tests {
    use super::*;
    use crate::world::DeterministicWorld;
    use crate::{SliceMemory, VFP_ARG_COUNT};
    use crate::REG_COUNT;

    /// `sceCompatIsPocketStationTitle`, dispatched by its raw NID:
    /// the published header answers 1 when the current title is a
    /// PocketStation game and 0 when it is not. The title running
    /// in this runtime is a Vita title and no PSP compatibility
    /// session is ever started here, so every call answers 0,
    /// whatever the argument registers carry, and guest memory is
    /// untouched.
    #[test]
    fn is_pocket_station_title_answers_zero_for_a_vita_title() {
        const IS_POCKET_STATION: u32 = 0x7DCF_BCCE;
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        let mut b = vec![0xEEu8; 0x400];
        let before = b.clone();
        let mut run = |b: &mut [u8], args: [u32; 4]| {
            let mut regs = [0u32; REG_COUNT];
            regs[..4].copy_from_slice(&args);
            regs[13] = 0x3F0;
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(b);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let out = super::super::super::dispatch(0, IS_POCKET_STATION, &mut ctx, &mut st);
            assert!(
                matches!(out, SvcOutcome::Continue),
                "{IS_POCKET_STATION:#010x} must dispatch, not stop the run"
            );
            regs[0] as i32
        };
        assert_eq!(
            run(&mut b, [0, 0, 0, 0]),
            0,
            "a Vita title is not PocketStation"
        );
        assert_eq!(
            run(&mut b, [1, u32::MAX, 0xDEAD_BEEF, 0x100]),
            0,
            "args are unused"
        );
        assert_eq!(run(&mut b, [0, 0, 0, 0]), 0, "the answer is stable");
        assert_eq!(b, before, "nothing is written");
    }
}

#[cfg(test)]
mod paf_memchr_tests {
    use super::*;
    use crate::world::DeterministicWorld;
    use crate::{SliceMemory, VFP_ARG_COUNT};
    use crate::REG_COUNT;

    /// `sce_paf_memchr`, dispatched by its raw NID: the published
    /// declaration is the standard `memchr` shape, so it answers
    /// the first occurrence of the byte within the given length,
    /// with `ch` converted to an unsigned char, or NULL when the
    /// byte does not occur in that range. Guest memory is only
    /// read, never written.
    #[test]
    fn paf_memchr_finds_the_first_byte_within_the_length() {
        const MEMCHR: u32 = 0x1D28_6681;
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        let mut b = vec![0xEEu8; 0x400];
        b[0x100..0x108].copy_from_slice(b"abca\x00bca");
        let before = b.clone();
        let mut run = |b: &mut [u8], src: u32, ch: u32, len: u32| {
            let mut regs = [0u32; REG_COUNT];
            regs[0] = src;
            regs[1] = ch;
            regs[2] = len;
            regs[13] = 0x3F0;
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(b);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let out = super::super::super::dispatch(0, MEMCHR, &mut ctx, &mut st);
            assert!(
                matches!(out, SvcOutcome::Continue),
                "{MEMCHR:#010x} must dispatch, not stop the run"
            );
            regs[0]
        };
        assert_eq!(run(&mut b, 0x100, u32::from(b'a'), 8), 0x100, "first byte");
        assert_eq!(
            run(&mut b, 0x100, 0x100 + u32::from(b'b'), 8),
            0x101,
            "ch converts to an unsigned char"
        );
        assert_eq!(run(&mut b, 0x100, 0, 8), 0x104, "a zero byte is found");
        assert_eq!(run(&mut b, 0x100, u32::from(b'z'), 8), 0, "absent byte");
        assert_eq!(
            run(&mut b, 0x100, u32::from(b'b'), 1),
            0,
            "the length bounds the search"
        );
        assert_eq!(run(&mut b, 0x100, u32::from(b'a'), 0), 0, "zero length");
        assert_eq!(b, before, "nothing is written");
    }
}

#[cfg(test)]
mod paf_strchr_tests {
    use super::*;
    use crate::world::DeterministicWorld;
    use crate::{SliceMemory, VFP_ARG_COUNT};
    use crate::REG_COUNT;

    /// `sce_paf_strchr`, dispatched by its raw NID: the published
    /// declaration is the standard `strchr` shape, so it answers
    /// the first occurrence of `ch` in the string, with `ch`
    /// converted to a char, or NULL when it does not occur. The
    /// terminating null is part of the string, so searching for
    /// it finds the terminator. Guest memory is only read.
    #[test]
    fn paf_strchr_finds_the_first_occurrence_in_the_string() {
        const STRCHR: u32 = 0x1A22_784C;
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        let mut b = vec![0xEEu8; 0x400];
        b[0x100..0x106].copy_from_slice(b"abca\x00z");
        b[0x200] = 0;
        let before = b.clone();
        let mut run = |b: &mut [u8], s: u32, ch: u32| {
            let mut regs = [0u32; REG_COUNT];
            regs[0] = s;
            regs[1] = ch;
            regs[13] = 0x3F0;
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(b);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let out = super::super::super::dispatch(0, STRCHR, &mut ctx, &mut st);
            assert!(
                matches!(out, SvcOutcome::Continue),
                "{STRCHR:#010x} must dispatch, not stop the run"
            );
            regs[0]
        };
        assert_eq!(run(&mut b, 0x100, u32::from(b'a')), 0x100, "first byte");
        assert_eq!(
            run(&mut b, 0x100, 0x100 + u32::from(b'b')),
            0x101,
            "ch converts to a char"
        );
        assert_eq!(run(&mut b, 0x100, 0), 0x104, "the terminator is found");
        assert_eq!(
            run(&mut b, 0x100, u32::from(b'z')),
            0,
            "past the terminator is not searched"
        );
        assert_eq!(run(&mut b, 0x100, u32::from(b'q')), 0, "absent byte");
        assert_eq!(run(&mut b, 0x200, u32::from(b'a')), 0, "empty string");
        assert_eq!(run(&mut b, 0x200, 0), 0x200, "empty string terminator");
        assert_eq!(b, before, "nothing is written");
    }
}

#[cfg(test)]
mod paf_strrchr_tests {
    use super::*;
    use crate::world::DeterministicWorld;
    use crate::{SliceMemory, VFP_ARG_COUNT};
    use crate::REG_COUNT;

    /// `sce_paf_strrchr`, dispatched by its raw NID: the published
    /// declaration is the standard `strrchr` shape, so it answers
    /// the last occurrence of `ch` in the string, with `ch`
    /// converted to a char, or NULL when it does not occur. The
    /// terminating null is part of the string, so searching for
    /// it finds the terminator. Guest memory is only read.
    #[test]
    fn paf_strrchr_finds_the_last_occurrence_in_the_string() {
        const STRRCHR: u32 = 0xFA2C_892F;
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        let mut b = vec![0xEEu8; 0x400];
        b[0x100..0x106].copy_from_slice(b"abca\x00z");
        b[0x200] = 0;
        let before = b.clone();
        let mut run = |b: &mut [u8], s: u32, ch: u32| {
            let mut regs = [0u32; REG_COUNT];
            regs[0] = s;
            regs[1] = ch;
            regs[13] = 0x3F0;
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(b);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let out = super::super::super::dispatch(0, STRRCHR, &mut ctx, &mut st);
            assert!(
                matches!(out, SvcOutcome::Continue),
                "{STRRCHR:#010x} must dispatch, not stop the run"
            );
            regs[0]
        };
        assert_eq!(run(&mut b, 0x100, u32::from(b'a')), 0x103, "last byte");
        assert_eq!(
            run(&mut b, 0x100, 0x100 + u32::from(b'b')),
            0x101,
            "ch converts to a char"
        );
        assert_eq!(run(&mut b, 0x100, 0), 0x104, "the terminator is found");
        assert_eq!(
            run(&mut b, 0x100, u32::from(b'z')),
            0,
            "past the terminator is not searched"
        );
        assert_eq!(run(&mut b, 0x100, u32::from(b'q')), 0, "absent byte");
        assert_eq!(run(&mut b, 0x200, u32::from(b'a')), 0, "empty string");
        assert_eq!(run(&mut b, 0x200, 0), 0x200, "empty string terminator");
        assert_eq!(b, before, "nothing is written");
    }
}

#[cfg(test)]
mod paf_strcmp_tests {
    use super::*;
    use crate::world::DeterministicWorld;
    use crate::{SliceMemory, VFP_ARG_COUNT};
    use crate::REG_COUNT;

    /// `sce_paf_strcmp`, dispatched by its raw NID: the published
    /// declaration is the standard `strcmp` shape, so it answers
    /// zero for equal strings and the sign of the first differing
    /// byte, compared as unsigned char, otherwise. Bytes past a
    /// terminating null are not part of either string. Guest
    /// memory is only read.
    #[test]
    fn paf_strcmp_compares_strings_by_first_differing_byte() {
        const STRCMP: u32 = 0x5CD0_8A47;
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        let mut b = vec![0xEEu8; 0x400];
        b[0x100..0x104].copy_from_slice(b"abc\x00");
        b[0x110..0x114].copy_from_slice(b"abd\x00");
        b[0x120..0x123].copy_from_slice(b"ab\x00");
        b[0x130] = 0;
        b[0x140..0x142].copy_from_slice(b"a\x00");
        b[0x150..0x152].copy_from_slice(b"\xff\x00");
        b[0x160..0x164].copy_from_slice(b"a\x00z\x00");
        b[0x170..0x174].copy_from_slice(b"a\x00y\x00");
        let before = b.clone();
        let mut run = |b: &mut [u8], s1: u32, s2: u32| {
            let mut regs = [0u32; REG_COUNT];
            regs[0] = s1;
            regs[1] = s2;
            regs[13] = 0x3F0;
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(b);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let out = super::super::super::dispatch(0, STRCMP, &mut ctx, &mut st);
            assert!(
                matches!(out, SvcOutcome::Continue),
                "{STRCMP:#010x} must dispatch, not stop the run"
            );
            regs[0] as i32
        };
        assert_eq!(run(&mut b, 0x100, 0x100), 0, "equal strings");
        assert!(run(&mut b, 0x100, 0x110) < 0, "c sorts before d");
        assert!(run(&mut b, 0x110, 0x100) > 0, "d sorts after c");
        assert!(run(&mut b, 0x120, 0x100) < 0, "prefix sorts first");
        assert!(run(&mut b, 0x100, 0x120) > 0, "longer sorts after");
        assert_eq!(run(&mut b, 0x130, 0x130), 0, "empty strings");
        assert!(run(&mut b, 0x130, 0x140) < 0, "empty sorts first");
        assert!(
            run(&mut b, 0x150, 0x140) > 0,
            "bytes compare as unsigned char"
        );
        assert_eq!(
            run(&mut b, 0x160, 0x170),
            0,
            "past the terminator is not compared"
        );
        assert_eq!(b, before, "nothing is written");
    }
}

#[cfg(test)]
mod paf_strncmp_tests {
    use super::*;
    use crate::world::DeterministicWorld;
    use crate::{SliceMemory, VFP_ARG_COUNT};
    use crate::REG_COUNT;

    /// `sce_paf_strncmp`, dispatched by its raw NID: the published
    /// declaration is the standard `strncmp` shape, so it compares
    /// at most `len` bytes, answers zero when the compared bytes
    /// are equal, and otherwise the sign of the first differing
    /// byte, compared as unsigned char. Bytes past a terminating
    /// null are not part of either string. Guest memory is only
    /// read.
    #[test]
    fn paf_strncmp_compares_at_most_len_bytes() {
        const STRNCMP: u32 = 0x1E1E_A818;
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        let mut b = vec![0xEEu8; 0x400];
        b[0x100..0x104].copy_from_slice(b"abc\x00");
        b[0x110..0x114].copy_from_slice(b"abd\x00");
        b[0x120..0x124].copy_from_slice(b"ab\x00x");
        b[0x130] = 0;
        b[0x140..0x142].copy_from_slice(b"a\x00");
        b[0x150..0x152].copy_from_slice(b"\xff\x00");
        b[0x160..0x164].copy_from_slice(b"a\x00z\x00");
        b[0x170..0x174].copy_from_slice(b"a\x00y\x00");
        let before = b.clone();
        let mut run = |b: &mut [u8], s1: u32, s2: u32, len: u32| {
            let mut regs = [0u32; REG_COUNT];
            regs[0] = s1;
            regs[1] = s2;
            regs[2] = len;
            regs[13] = 0x3F0;
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(b);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let out = super::super::super::dispatch(0, STRNCMP, &mut ctx, &mut st);
            assert!(
                matches!(out, SvcOutcome::Continue),
                "{STRNCMP:#010x} must dispatch, not stop the run"
            );
            regs[0] as i32
        };
        assert_eq!(run(&mut b, 0x100, 0x100, 4), 0, "equal strings");
        assert_eq!(run(&mut b, 0x100, 0x110, 2), 0, "difference past len");
        assert!(run(&mut b, 0x100, 0x110, 3) < 0, "c sorts before d");
        assert!(run(&mut b, 0x110, 0x100, 3) > 0, "d sorts after c");
        assert_eq!(run(&mut b, 0x100, 0x110, 0), 0, "zero length");
        assert_eq!(run(&mut b, 0x120, 0x100, 2), 0, "shared prefix only");
        assert!(run(&mut b, 0x120, 0x100, 3) < 0, "prefix sorts first");
        assert!(run(&mut b, 0x100, 0x120, 3) > 0, "longer sorts after");
        assert_eq!(run(&mut b, 0x130, 0x130, 1), 0, "empty strings");
        assert!(run(&mut b, 0x130, 0x140, 1) < 0, "empty sorts first");
        assert!(
            run(&mut b, 0x150, 0x140, 1) > 0,
            "bytes compare as unsigned char"
        );
        assert_eq!(
            run(&mut b, 0x160, 0x170, 4),
            0,
            "past the terminator is not compared"
        );
        assert_eq!(b, before, "nothing is written");
    }
}

#[cfg(test)]
mod paf_strncpy_tests {
    use super::*;
    use crate::world::DeterministicWorld;
    use crate::{SliceMemory, VFP_ARG_COUNT};
    use crate::REG_COUNT;

    /// `sce_paf_strncpy`, dispatched by its raw NID: the published
    /// declaration is the standard `strncpy` shape, so it copies
    /// up to `len` bytes, zero-fills the rest of the `len` bytes
    /// when the source is shorter, adds no terminator when the
    /// copy reaches `len`, writes nothing outside `len`, and
    /// returns `dst`.
    #[test]
    fn paf_strncpy_copies_and_zero_fills_to_len() {
        const STRNCPY: u32 = 0xE29D_A0BF;
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        let mut b = vec![0xEEu8; 0x400];
        b[0x100..0x106].copy_from_slice(b"abc\x00zz");
        b[0x110..0x116].copy_from_slice(b"abcdef");
        b[0x120] = 0;
        let src_before = b[0x100..0x130].to_vec();
        let mut run = |b: &mut [u8], dst: u32, src: u32, len: u32| {
            let mut regs = [0u32; REG_COUNT];
            regs[0] = dst;
            regs[1] = src;
            regs[2] = len;
            regs[13] = 0x3F0;
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(b);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let out = super::super::super::dispatch(0, STRNCPY, &mut ctx, &mut st);
            assert!(
                matches!(out, SvcOutcome::Continue),
                "{STRNCPY:#010x} must dispatch, not stop the run"
            );
            regs[0]
        };
        assert_eq!(run(&mut b, 0x200, 0x100, 6), 0x200, "returns dst");
        assert_eq!(&b[0x200..0x206], b"abc\x00\x00\x00", "short src zero-fills");
        assert_eq!(b[0x1FF], 0xEE, "byte before dst untouched");
        assert_eq!(b[0x206], 0xEE, "byte after len untouched");
        assert_eq!(run(&mut b, 0x210, 0x110, 4), 0x210, "returns dst");
        assert_eq!(&b[0x210..0x214], b"abcd", "long src truncated to len");
        assert_eq!(b[0x214], 0xEE, "no terminator added past len");
        assert_eq!(run(&mut b, 0x220, 0x110, 6), 0x220, "returns dst");
        assert_eq!(&b[0x220..0x226], b"abcdef", "exact len copies all");
        assert_eq!(b[0x226], 0xEE, "exact len adds no terminator");
        assert_eq!(run(&mut b, 0x230, 0x120, 3), 0x230, "returns dst");
        assert_eq!(&b[0x230..0x233], b"\x00\x00\x00", "empty src zero-fills");
        assert_eq!(run(&mut b, 0x240, 0x100, 0), 0x240, "returns dst");
        assert_eq!(&b[0x240..0x244], &[0xEE; 4], "zero len writes nothing");
        assert_eq!(&b[0x100..0x130], &src_before[..], "src unchanged");
    }
}

#[cfg(test)]
mod paf_strncasecmp_tests {
    use super::*;
    use crate::world::DeterministicWorld;
    use crate::{SliceMemory, VFP_ARG_COUNT};
    use crate::REG_COUNT;

    /// `sce_paf_strncasecmp`, dispatched by its raw NID: the
    /// published declaration is the standard `strncasecmp`
    /// shape, so it compares at most `len` bytes with ASCII
    /// letters folded to lower case, answers zero when the
    /// compared bytes are equal, takes the sign of the first
    /// differing folded byte, never compares past the
    /// terminator, and writes nothing.
    #[test]
    fn paf_strncasecmp_folds_ascii_case_within_len() {
        const STRNCASECMP: u32 = 0xA601_4289;
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        let mut b = vec![0xEEu8; 0x400];
        b[0x100..0x104].copy_from_slice(b"AbC\x00");
        b[0x110..0x114].copy_from_slice(b"aBc\x00");
        b[0x120..0x124].copy_from_slice(b"abx\x00");
        b[0x130..0x134].copy_from_slice(b"ABY\x00");
        b[0x140..0x142].copy_from_slice(b"B\x00");
        b[0x150..0x152].copy_from_slice(b"a\x00");
        b[0x160..0x163].copy_from_slice(b"ab\x00");
        b[0x170..0x174].copy_from_slice(b"ABC\x00");
        b[0x180] = 0;
        b[0x190..0x194].copy_from_slice(b"A\x00z\x00");
        b[0x1A0..0x1A4].copy_from_slice(b"a\x00y\x00");
        b[0x1B0..0x1B2].copy_from_slice(b"[\x00");
        b[0x1C0..0x1C2].copy_from_slice(b"\xC0\x00");
        let before = b.clone();
        let mut run = |b: &mut [u8], a: u32, c: u32, len: u32| {
            let mut regs = [0u32; REG_COUNT];
            regs[0] = a;
            regs[1] = c;
            regs[2] = len;
            regs[13] = 0x3F0;
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(b);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let out = super::super::super::dispatch(0, STRNCASECMP, &mut ctx, &mut st);
            assert!(
                matches!(out, SvcOutcome::Continue),
                "{STRNCASECMP:#010x} must dispatch, not stop the run"
            );
            regs[0] as i32
        };
        assert_eq!(run(&mut b, 0x100, 0x110, 3), 0, "case-only difference");
        assert_eq!(run(&mut b, 0x120, 0x130, 2), 0, "difference past len");
        assert!(run(&mut b, 0x120, 0x130, 3) < 0, "x sorts before y");
        assert!(run(&mut b, 0x130, 0x120, 3) > 0, "y sorts after x");
        assert!(run(&mut b, 0x140, 0x150, 1) > 0, "folded b sorts after a");
        assert!(run(&mut b, 0x150, 0x140, 1) < 0, "a sorts before folded b");
        assert_eq!(run(&mut b, 0x120, 0x130, 0), 0, "zero length");
        assert_eq!(run(&mut b, 0x160, 0x170, 2), 0, "shared prefix only");
        assert!(run(&mut b, 0x160, 0x170, 3) < 0, "prefix sorts first");
        assert!(run(&mut b, 0x170, 0x160, 3) > 0, "longer sorts after");
        assert_eq!(run(&mut b, 0x180, 0x180, 1), 0, "empty strings");
        assert!(run(&mut b, 0x180, 0x150, 1) < 0, "empty sorts first");
        assert_eq!(
            run(&mut b, 0x190, 0x1A0, 3),
            0,
            "past the terminator is not compared"
        );
        assert!(
            run(&mut b, 0x1B0, 0x150, 1) < 0,
            "non-letters are not folded"
        );
        assert!(
            run(&mut b, 0x1C0, 0x150, 1) > 0,
            "bytes compare as unsigned char"
        );
        assert_eq!(b, before, "nothing is written");
    }
}

#[cfg(test)]
mod paf_strlen_tests {
    use super::*;
    use crate::world::DeterministicWorld;
    use crate::{SliceMemory, VFP_ARG_COUNT};
    use crate::REG_COUNT;

    /// `sce_paf_strlen`, dispatched by its raw NID: the
    /// published declaration is the standard `strlen`
    /// shape, so it answers the number of bytes before
    /// the terminator, the terminator itself is not
    /// counted, bytes past it are ignored, and nothing
    /// is written.
    #[test]
    fn paf_strlen_counts_bytes_before_terminator() {
        const STRLEN: u32 = 0xF5A2_AA0C;
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        let mut b = vec![0xEEu8; 0x400];
        b[0x100] = 0;
        b[0x110..0x112].copy_from_slice(b"a\x00");
        b[0x120..0x126].copy_from_slice(b"hello\x00");
        b[0x130..0x136].copy_from_slice(b"ab\x00xyz");
        b[0x140..0x143].copy_from_slice(b"\xC0\xFF\x00");
        b[0x150..0x158].copy_from_slice(b"a b\tc\nd\x00");
        for i in 0..300 {
            b[0x200 + i] = b'x';
        }
        b[0x200 + 300] = 0;
        let before = b.clone();
        let mut run = |b: &mut [u8], s: u32| {
            let mut regs = [0u32; REG_COUNT];
            regs[0] = s;
            regs[13] = 0x3F0;
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(b);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let out = super::super::super::dispatch(0, STRLEN, &mut ctx, &mut st);
            assert!(
                matches!(out, SvcOutcome::Continue),
                "{STRLEN:#010x} must dispatch, not stop the run"
            );
            regs[0]
        };
        assert_eq!(run(&mut b, 0x100), 0, "empty string");
        assert_eq!(run(&mut b, 0x110), 1, "one byte");
        assert_eq!(run(&mut b, 0x120), 5, "hello");
        assert_eq!(run(&mut b, 0x130), 2, "bytes past terminator ignored");
        assert_eq!(run(&mut b, 0x140), 2, "high bytes count as bytes");
        assert_eq!(run(&mut b, 0x150), 7, "spaces and controls count");
        assert_eq!(run(&mut b, 0x200), 300, "longer string");
        assert_eq!(b, before, "nothing is written");
    }
}

#[cfg(test)]
mod paf_strcasecmp_tests {
    use super::*;
    use crate::world::DeterministicWorld;
    use crate::{SliceMemory, VFP_ARG_COUNT};
    use crate::REG_COUNT;

    /// `sce_paf_strcasecmp`, dispatched by its raw NID: the
    /// published declaration is the standard `strcasecmp`
    /// shape, so ASCII case is folded before comparing, the
    /// answer is the difference of the first differing
    /// folded bytes, and nothing is written.
    #[test]
    fn paf_strcasecmp_folds_ascii_case() {
        const STRCASECMP: u32 = 0x70A4_59B2;
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        let mut b = vec![0xEEu8; 0x400];
        b[0x100] = 0;
        b[0x110..0x116].copy_from_slice(b"Hello\x00");
        b[0x120..0x126].copy_from_slice(b"hELLo\x00");
        b[0x130..0x132].copy_from_slice(b"a\x00");
        b[0x140..0x144].copy_from_slice(b"abc\x00");
        b[0x150..0x154].copy_from_slice(b"abd\x00");
        b[0x160..0x164].copy_from_slice(b"ABC\x00");
        b[0x170..0x173].copy_from_slice(b"ab\x00");
        b[0x180..0x183].copy_from_slice(b"AB\x00");
        b[0x190..0x192].copy_from_slice(b"\xC0\x00");
        b[0x1A0..0x1A2].copy_from_slice(b"\xE0\x00");
        b[0x1B0..0x1B4].copy_from_slice(b"a1!\x00");
        b[0x1C0..0x1C4].copy_from_slice(b"A1!\x00");
        b[0x1D0..0x1D3].copy_from_slice(b"a[\x00");
        b[0x1E0..0x1E3].copy_from_slice(b"A{\x00");
        b[0x1F0..0x1F4].copy_from_slice(b"ab\x00Z");
        b[0x200..0x204].copy_from_slice(b"AB\x00q");
        let before = b.clone();
        let mut run = |b: &mut [u8], s1: u32, s2: u32| {
            let mut regs = [0u32; REG_COUNT];
            regs[0] = s1;
            regs[1] = s2;
            regs[13] = 0x3F0;
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(b);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let out = super::super::super::dispatch(0, STRCASECMP, &mut ctx, &mut st);
            assert!(
                matches!(out, SvcOutcome::Continue),
                "{STRCASECMP:#010x} must dispatch, not stop the run"
            );
            regs[0] as i32
        };
        assert_eq!(run(&mut b, 0x110, 0x120), 0, "case-only difference");
        assert_eq!(run(&mut b, 0x100, 0x100), 0, "both empty");
        assert_eq!(run(&mut b, 0x100, 0x130), -97, "empty against a");
        assert_eq!(run(&mut b, 0x130, 0x100), 97, "a against empty");
        assert_eq!(run(&mut b, 0x140, 0x150), -1, "first differing byte");
        assert_eq!(run(&mut b, 0x160, 0x150), -1, "folded before differing");
        assert_eq!(run(&mut b, 0x170, 0x140), -99, "shorter prefix");
        assert_eq!(run(&mut b, 0x180, 0x140), -99, "folded shorter prefix");
        assert_eq!(run(&mut b, 0x190, 0x1A0), -32, "high bytes not folded");
        assert_eq!(run(&mut b, 0x1B0, 0x1C0), 0, "digits and punct match");
        assert_eq!(run(&mut b, 0x1D0, 0x1E0), -32, "no fold past Z");
        assert_eq!(run(&mut b, 0x1F0, 0x200), 0, "past terminator ignored");
        assert_eq!(b, before, "nothing is written");
    }
}

#[cfg(test)]
mod paf_snprintf_tests {
    use super::*;
    use crate::world::DeterministicWorld;
    use crate::{SliceMemory, VFP_ARG_COUNT};
    use crate::REG_COUNT;

    /// `sce_paf_snprintf`, dispatched by its raw NID: the
    /// published declaration is the standard `snprintf`
    /// shape, so at most `max - 1` bytes plus a terminator
    /// are written and the answer is the length that would
    /// have been written unbounded.
    #[test]
    fn paf_snprintf_formats_and_bounds_the_write() {
        const SNPRINTF: u32 = 0x4E0D_907E;
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        let mut b = vec![0xEEu8; 0x400];
        b[0x200..0x206].copy_from_slice(b"%s=%d\x00");
        b[0x220..0x223].copy_from_slice(b"hp\x00");
        b[0x230] = 0;
        b[0x240..0x249].copy_from_slice(b"%u %x %%\x00");
        b[0x250..0x255].copy_from_slice(b"%.1f\x00");
        b[0x260..0x263].copy_from_slice(b"%c\x00");
        let fmt_area = b[0x200..0x280].to_vec();
        let mut run = |b: &mut [u8], max: u32, fmt: u32, word3: u32, stack: [u32; 4]| {
            for byte in &mut b[0x100..0x140] {
                *byte = 0xEE;
            }
            for (i, word) in stack.iter().enumerate() {
                b[0x3C0 + i * 4..0x3C4 + i * 4].copy_from_slice(&word.to_le_bytes());
            }
            let mut regs = [0u32; REG_COUNT];
            regs[0] = 0x100;
            regs[1] = max;
            regs[2] = fmt;
            regs[3] = word3;
            regs[13] = 0x3C0;
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(b);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let out = super::super::super::dispatch(0, SNPRINTF, &mut ctx, &mut st);
            assert!(
                matches!(out, SvcOutcome::Continue),
                "{SNPRINTF:#010x} must dispatch, not stop the run"
            );
            regs[0] as i32
        };
        assert_eq!(
            run(&mut b, 32, 0x200, 0x220, [(-7i32) as u32, 0, 0, 0]),
            5,
            "full length"
        );
        assert_eq!(&b[0x100..0x106], b"hp=-7\x00", "formatted bytes");
        assert_eq!(b[0x106], 0xEE, "nothing past the terminator");
        assert_eq!(
            run(&mut b, 4, 0x200, 0x220, [(-7i32) as u32, 0, 0, 0]),
            5,
            "truncated length"
        );
        assert_eq!(&b[0x100..0x104], b"hp=\x00", "truncated write");
        assert_eq!(b[0x104], 0xEE, "nothing past the bound");
        assert_eq!(
            run(&mut b, 1, 0x200, 0x220, [(-7i32) as u32, 0, 0, 0]),
            5,
            "max one length"
        );
        assert_eq!(
            &b[0x100..0x102],
            b"\x00\xEE",
            "max one writes only the terminator"
        );
        assert_eq!(
            run(&mut b, 0, 0x200, 0x220, [(-7i32) as u32, 0, 0, 0]),
            5,
            "max zero length"
        );
        assert!(
            b[0x100..0x140].iter().all(|&x| x == 0xEE),
            "max zero writes nothing"
        );
        assert_eq!(run(&mut b, 8, 0x230, 0, [0, 0, 0, 0]), 0, "empty format");
        assert_eq!(
            &b[0x100..0x102],
            b"\x00\xEE",
            "empty format writes the terminator"
        );
        assert_eq!(
            run(&mut b, 32, 0x240, 42, [0xAB, 0, 0, 0]),
            7,
            "unsigned hex percent"
        );
        assert_eq!(
            &b[0x100..0x108],
            b"42 ab %\x00",
            "unsigned hex percent bytes"
        );
        let bits = 2.5f64.to_bits();
        assert_eq!(
            run(
                &mut b,
                32,
                0x250,
                0xDEAD_BEEF,
                [bits as u32, (bits >> 32) as u32, 0, 0]
            ),
            3,
            "double length"
        );
        assert_eq!(
            &b[0x100..0x104],
            b"2.5\x00",
            "double in the aligned stack slot"
        );
        assert_eq!(
            run(&mut b, 32, 0x260, u32::from(b'A'), [0, 0, 0, 0]),
            1,
            "char length"
        );
        assert_eq!(&b[0x100..0x102], b"A\x00", "char bytes");
        assert_eq!(&b[0x200..0x280], &fmt_area[..], "format area unchanged");
    }
}

#[cfg(test)]
mod paf_vsnprintf_tests {
    use super::*;
    use crate::world::DeterministicWorld;
    use crate::{SliceMemory, VFP_ARG_COUNT};
    use crate::REG_COUNT;

    /// `sce_paf_vsnprintf`, dispatched by its raw NID: the
    /// published declaration is the standard `vsnprintf`
    /// shape, so the arguments come from the caller's
    /// `va_list`, at most `max - 1` bytes plus a terminator
    /// are written and the answer is the length that would
    /// have been written unbounded.
    #[test]
    fn paf_vsnprintf_formats_from_the_va_list_and_bounds_the_write() {
        const VSNPRINTF: u32 = 0x51C6_6C6E;
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        let mut b = vec![0xEEu8; 0x400];
        b[0x200..0x206].copy_from_slice(b"%s=%d\x00");
        b[0x220..0x223].copy_from_slice(b"hp\x00");
        b[0x230] = 0;
        b[0x240..0x249].copy_from_slice(b"%u %x %%\x00");
        b[0x250..0x255].copy_from_slice(b"%.1f\x00");
        b[0x260..0x263].copy_from_slice(b"%c\x00");
        let words: [(usize, u32); 5] = [
            (0x300, 0x220),
            (0x304, (-7i32) as u32),
            (0x310, 42),
            (0x314, 0xAB),
            (0x340, u32::from(b'A')),
        ];
        for (at, word) in words {
            b[at..at + 4].copy_from_slice(&word.to_le_bytes());
        }
        let bits = 2.5f64.to_bits();
        // Odd-word va_list base: the double sits at the next
        // 8-byte aligned address, past one padding word.
        b[0x324..0x328].copy_from_slice(&0xDEAD_BEEFu32.to_le_bytes());
        b[0x328..0x330].copy_from_slice(&bits.to_le_bytes());
        // Even va_list base: the double starts at the base.
        b[0x330..0x338].copy_from_slice(&bits.to_le_bytes());
        let fmt_area = b[0x200..0x280].to_vec();
        let va_area = b[0x300..0x380].to_vec();
        let mut run = |b: &mut [u8], max: u32, fmt: u32, ap: u32| {
            for byte in &mut b[0x100..0x140] {
                *byte = 0xEE;
            }
            let mut regs = [0u32; REG_COUNT];
            regs[0] = 0x100;
            regs[1] = max;
            regs[2] = fmt;
            regs[3] = ap;
            regs[13] = 0x3C0;
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(b);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let out = super::super::super::dispatch(0, VSNPRINTF, &mut ctx, &mut st);
            assert!(
                matches!(out, SvcOutcome::Continue),
                "{VSNPRINTF:#010x} must dispatch, not stop the run"
            );
            regs[0] as i32
        };
        assert_eq!(run(&mut b, 32, 0x200, 0x300), 5, "full length");
        assert_eq!(&b[0x100..0x106], b"hp=-7\x00", "formatted bytes");
        assert_eq!(b[0x106], 0xEE, "nothing past the terminator");
        assert_eq!(run(&mut b, 4, 0x200, 0x300), 5, "truncated length");
        assert_eq!(&b[0x100..0x104], b"hp=\x00", "truncated write");
        assert_eq!(b[0x104], 0xEE, "nothing past the bound");
        assert_eq!(run(&mut b, 1, 0x200, 0x300), 5, "max one length");
        assert_eq!(
            &b[0x100..0x102],
            b"\x00\xEE",
            "max one writes only the terminator"
        );
        assert_eq!(run(&mut b, 0, 0x200, 0x300), 5, "max zero length");
        assert!(
            b[0x100..0x140].iter().all(|&x| x == 0xEE),
            "max zero writes nothing"
        );
        assert_eq!(run(&mut b, 8, 0x230, 0x300), 0, "empty format");
        assert_eq!(
            &b[0x100..0x102],
            b"\x00\xEE",
            "empty format writes the terminator"
        );
        assert_eq!(run(&mut b, 32, 0x240, 0x310), 7, "unsigned hex percent");
        assert_eq!(
            &b[0x100..0x108],
            b"42 ab %\x00",
            "unsigned hex percent bytes"
        );
        assert_eq!(
            run(&mut b, 32, 0x250, 0x324),
            3,
            "double past the padding word"
        );
        assert_eq!(
            &b[0x100..0x104],
            b"2.5\x00",
            "double at the aligned address"
        );
        assert_eq!(run(&mut b, 32, 0x250, 0x330), 3, "double at the base");
        assert_eq!(&b[0x100..0x104], b"2.5\x00", "double at the base bytes");
        assert_eq!(run(&mut b, 32, 0x260, 0x340), 1, "char length");
        assert_eq!(&b[0x100..0x102], b"A\x00", "char bytes");
        assert_eq!(&b[0x200..0x280], &fmt_area[..], "format area unchanged");
        assert_eq!(&b[0x300..0x380], &va_area[..], "va_list area unchanged");
    }
}

#[cfg(test)]
mod paf_sha1_tests {
    use super::*;
    use crate::world::DeterministicWorld;
    use crate::{SliceMemory, VFP_ARG_COUNT};
    use crate::REG_COUNT;

    /// The ScePaf SHA-1 trio, dispatched by raw NID: the published
    /// context is 0x68 bytes with the five state words first, and
    /// the digest is the standard SHA-1 of the bytes fed through
    /// Update, however they are split across calls.
    #[test]
    fn paf_sha1_hashes_bytes_fed_through_update() {
        const INIT: u32 = 0xB38C_53C0;
        const UPDATE: u32 = 0xE6BB_459E;
        const RESULT: u32 = 0xB3BF_59FC;
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        let mut b = vec![0xEEu8; 0x800];
        let ctx_addr = 0x100u32;
        let data = 0x200u32;
        let dst = 0x400u32;
        let mut run = |b: &mut [u8], nid: u32, args: [u32; 3]| {
            let mut regs = [0u32; REG_COUNT];
            regs[..3].copy_from_slice(&args);
            regs[13] = 0x7F0;
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(b);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let out = super::super::super::dispatch(0, nid, &mut ctx, &mut st);
            assert!(
                matches!(out, SvcOutcome::Continue),
                "{nid:#010x} must dispatch, not stop the run"
            );
            regs[0] as i32
        };
        let digest = |b: &[u8]| -> Vec<u8> { b[dst as usize..dst as usize + 20].to_vec() };
        // Empty input.
        assert_eq!(run(&mut b, INIT, [ctx_addr, 0, 0]), 0, "init");
        assert_eq!(run(&mut b, RESULT, [ctx_addr, dst, 0]), 0, "result");
        assert_eq!(
            digest(&b),
            vec![
                0xda, 0x39, 0xa3, 0xee, 0x5e, 0x6b, 0x4b, 0x0d, 0x32, 0x55, 0xbf, 0xef, 0x95, 0x60,
                0x18, 0x90, 0xaf, 0xd8, 0x07, 0x09
            ],
            "sha1 of empty"
        );
        // "abc" in one update, after reusing the same context.
        b[data as usize..data as usize + 3].copy_from_slice(b"abc");
        assert_eq!(run(&mut b, INIT, [ctx_addr, 0, 0]), 0, "re-init");
        assert_eq!(run(&mut b, UPDATE, [ctx_addr, data, 3]), 0, "update abc");
        assert_eq!(run(&mut b, RESULT, [ctx_addr, dst, 0]), 0, "result abc");
        assert_eq!(
            digest(&b),
            vec![
                0xa9, 0x99, 0x3e, 0x36, 0x47, 0x06, 0x81, 0x6a, 0xba, 0x3e, 0x25, 0x71, 0x78, 0x50,
                0xc2, 0x6c, 0x9c, 0xd0, 0xd8, 0x9d
            ],
            "sha1 of abc"
        );
        // The 56-byte FIPS vector, split across the block boundary.
        let msg = b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq";
        b[data as usize..data as usize + msg.len()].copy_from_slice(msg);
        assert_eq!(run(&mut b, INIT, [ctx_addr, 0, 0]), 0, "init 56");
        assert_eq!(run(&mut b, UPDATE, [ctx_addr, data, 55]), 0, "first 55");
        assert_eq!(
            run(&mut b, UPDATE, [ctx_addr, data + 55, 1]),
            0,
            "last byte"
        );
        assert_eq!(run(&mut b, UPDATE, [ctx_addr, data, 0]), 0, "zero length");
        assert_eq!(run(&mut b, RESULT, [ctx_addr, dst, 0]), 0, "result 56");
        assert_eq!(
            digest(&b),
            vec![
                0x84, 0x98, 0x3e, 0x44, 0x1c, 0x3b, 0xd2, 0x6e, 0xba, 0xae, 0x4a, 0xa1, 0xf9, 0x51,
                0x29, 0xe5, 0xe5, 0x46, 0x70, 0xf1
            ],
            "sha1 of the 56-byte vector"
        );
        // A longer run fed one byte at a time crosses many blocks.
        for i in 0..1000usize {
            b[data as usize + i] = b'a';
        }
        assert_eq!(run(&mut b, INIT, [ctx_addr, 0, 0]), 0, "init long");
        for i in 0..1000u32 {
            assert_eq!(run(&mut b, UPDATE, [ctx_addr, data + i, 1]), 0);
        }
        assert_eq!(run(&mut b, RESULT, [ctx_addr, dst, 0]), 0, "result long");
        assert_eq!(
            digest(&b),
            vec![
                0x29, 0x1e, 0x9a, 0x6c, 0x66, 0x99, 0x49, 0x49, 0xb5, 0x7b, 0xa5, 0xe6, 0x50, 0x36,
                0x1e, 0x98, 0xfc, 0x36, 0xb1, 0xba
            ],
            "sha1 of 1000 a bytes"
        );
        // Null context, data or destination answers 0, writes nothing.
        let before = b.clone();
        assert_eq!(run(&mut b, INIT, [0, 0, 0]), 0, "null context init");
        assert_eq!(run(&mut b, UPDATE, [0, data, 3]), 0, "null context update");
        assert_eq!(run(&mut b, UPDATE, [ctx_addr, 0, 3]), 0, "null data");
        assert_eq!(run(&mut b, RESULT, [0, dst, 0]), 0, "null context result");
        assert_eq!(run(&mut b, RESULT, [ctx_addr, 0, 0]), 0, "null destination");
        assert_eq!(b, before, "null calls write nothing");
    }
}

#[cfg(test)]
mod lsdb_query_context_end_tests {
    use super::*;
    use crate::world::DeterministicWorld;
    use crate::{SliceMemory, VFP_ARG_COUNT};
    use crate::REG_COUNT;

    /// `sceLsdbQueryContextEnd` and `sceLsdbQueryContextEnd2`,
    /// dispatched by their raw NIDs: the published header performs
    /// the query-context cleanup - unregister the internal observer,
    /// release its state object and set the context state word to
    /// NULL - and returns the context. No context can be attached in
    /// this runtime, so the cleanup is the detached case: the state
    /// word is cleared, the context pointer comes back unchanged,
    /// and a NULL context returns NULL and writes nothing.
    #[test]
    fn query_context_end_returns_context_and_clears_state() {
        const END: u32 = 0xE210_1B03;
        const END2: u32 = 0xD13C_E1CD;
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        let mut b = vec![0xEEu8; 0x400];
        let mut run = |b: &mut [u8], nid: u32, context: u32| {
            let mut regs = [0u32; REG_COUNT];
            regs[0] = context;
            regs[13] = 0x3F0;
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(b);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let out = super::super::super::dispatch(0, nid, &mut ctx, &mut st);
            assert!(
                matches!(out, SvcOutcome::Continue),
                "{nid:#010x} must dispatch, not stop the run"
            );
            regs[0]
        };
        let word =
            |b: &[u8], addr: usize| u32::from_le_bytes(b[addr..addr + 4].try_into().unwrap());
        // A context carrying a state word is detached and cleared.
        b[0x100..0x104].copy_from_slice(&0xDEAD_BEEFu32.to_le_bytes());
        assert_eq!(run(&mut b, END, 0x100), 0x100, "end returns the context");
        assert_eq!(word(&b, 0x100), 0, "end clears the state word");
        assert_eq!(b[0x104], 0xEE, "nothing past the state word is written");
        // Ending an already detached context is the same cleanup.
        assert_eq!(run(&mut b, END, 0x100), 0x100, "end again returns it");
        assert_eq!(word(&b, 0x100), 0, "state stays clear");
        // The second entry point performs the same cleanup.
        b[0x108..0x10C].copy_from_slice(&0x1234_5678u32.to_le_bytes());
        assert_eq!(run(&mut b, END2, 0x108), 0x108, "end2 returns the context");
        assert_eq!(word(&b, 0x108), 0, "end2 clears the state word");
        assert_eq!(run(&mut b, END2, 0x108), 0x108, "end2 again returns it");
        // A NULL context returns NULL and writes nothing.
        let before = b.clone();
        assert_eq!(run(&mut b, END, 0), 0, "null context end");
        assert_eq!(run(&mut b, END2, 0), 0, "null context end2");
        assert_eq!(b, before, "null calls write nothing");
    }
}

#[cfg(test)]
mod lsdb_app_database_end_tests {
    use super::*;
    use crate::world::DeterministicWorld;
    use crate::{SliceMemory, VFP_ARG_COUNT};
    use crate::REG_COUNT;

    /// `sceLsdbAppDatabaseEnd` and `sceLsdbAppDatabaseEnd2`,
    /// dispatched by their raw NIDs: the published header frees a
    /// non-NULL ownership token and returns the wrapper, without
    /// closing the shared AppDB or clearing the token word. No
    /// token can exist in this runtime - allocating one is
    /// unhandled - so the wrapper comes back unchanged with its
    /// token word intact, and a NULL wrapper returns NULL and
    /// writes nothing.
    #[test]
    fn app_database_end_returns_wrapper_and_keeps_token() {
        const END: u32 = 0x56D8_DCF0;
        const END2: u32 = 0x571A_CD2D;
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        let mut b = vec![0xEEu8; 0x400];
        let mut run = |b: &mut [u8], nid: u32, database: u32| {
            let mut regs = [0u32; REG_COUNT];
            regs[0] = database;
            regs[13] = 0x3F0;
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(b);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let out = super::super::super::dispatch(0, nid, &mut ctx, &mut st);
            assert!(
                matches!(out, SvcOutcome::Continue),
                "{nid:#010x} must dispatch, not stop the run"
            );
            regs[0]
        };
        let word =
            |b: &[u8], addr: usize| u32::from_le_bytes(b[addr..addr + 4].try_into().unwrap());
        // A wrapper carrying a token word returns itself, token intact:
        // the header does not clear the token word.
        b[0x100..0x104].copy_from_slice(&0xDEAD_BEEFu32.to_le_bytes());
        assert_eq!(run(&mut b, END, 0x100), 0x100, "end returns the wrapper");
        assert_eq!(word(&b, 0x100), 0xDEAD_BEEF, "token word is not cleared");
        assert_eq!(b[0x104], 0xEE, "nothing past the token word is written");
        // Ending again is the same answer.
        assert_eq!(run(&mut b, END, 0x100), 0x100, "end again returns it");
        assert_eq!(word(&b, 0x100), 0xDEAD_BEEF, "token word still intact");
        // The second entry point performs the same release.
        b[0x108..0x10C].copy_from_slice(&0x1234_5678u32.to_le_bytes());
        assert_eq!(run(&mut b, END2, 0x108), 0x108, "end2 returns the wrapper");
        assert_eq!(word(&b, 0x108), 0x1234_5678, "end2 keeps the token word");
        assert_eq!(run(&mut b, END2, 0x108), 0x108, "end2 again returns it");
        // A wrapper with no token at all ends the same way.
        b[0x110..0x114].copy_from_slice(&0u32.to_le_bytes());
        assert_eq!(run(&mut b, END, 0x110), 0x110, "tokenless wrapper");
        assert_eq!(word(&b, 0x110), 0, "tokenless word stays clear");
        // A NULL wrapper returns NULL and writes nothing.
        let before = b.clone();
        assert_eq!(run(&mut b, END, 0), 0, "null wrapper end");
        assert_eq!(run(&mut b, END2, 0), 0, "null wrapper end2");
        assert_eq!(b, before, "null calls write nothing");
    }
}

#[cfg(test)]
mod lsdb_set_content_rating_callback_tests {
    use super::*;
    use crate::world::DeterministicWorld;
    use crate::{SliceMemory, VFP_ARG_COUNT};
    use crate::REG_COUNT;

    /// `sceLsdbSetContentRatingCallback`, dispatched by its raw NID:
    /// the published header stores the supplied callback process-wide
    /// and returns it, never the previous callback, and writes
    /// nothing to guest memory.
    #[test]
    fn content_rating_callback_is_stored_and_returned() {
        const SET: u32 = 0xAADC_DCFC;
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        let mut b = vec![0xEEu8; 0x400];
        let run = |b: &mut [u8], st: &mut VitaState, callback: u32| {
            let mut regs = [0u32; REG_COUNT];
            regs[0] = callback;
            regs[13] = 0x3F0;
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(b);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let out = super::super::super::dispatch(0, SET, &mut ctx, st);
            assert!(
                matches!(out, SvcOutcome::Continue),
                "{SET:#010x} must dispatch, not stop the run"
            );
            regs[0]
        };
        assert_eq!(st.lsdb_content_rating_callback, 0, "none installed yet");
        assert_eq!(
            run(&mut b, &mut st, 0x1001),
            0x1001,
            "supplied callback returned"
        );
        assert_eq!(st.lsdb_content_rating_callback, 0x1001, "and stored");
        assert_eq!(
            run(&mut b, &mut st, 0x2001),
            0x2001,
            "previous callback is not returned"
        );
        assert_eq!(st.lsdb_content_rating_callback, 0x2001, "replaced");
        assert_eq!(run(&mut b, &mut st, 0), 0, "null callback returned");
        assert_eq!(st.lsdb_content_rating_callback, 0, "null is stored");
        assert!(b.iter().all(|&x| x == 0xEE), "nothing is written");
    }
}

#[cfg(test)]
mod avconfig_mute_on_tests {
    use super::*;
    use crate::world::DeterministicWorld;
    use crate::{SliceMemory, VFP_ARG_COUNT};
    use crate::REG_COUNT;

    /// `sceAVConfigMuteOn`, dispatched by its raw NID: the published
    /// header turns mute on and answers 0 on success, and writes
    /// nothing to guest memory.
    #[test]
    fn mute_on_answers_zero_and_records_the_flag() {
        const MUTE_ON: u32 = 0xA16F_1898;
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        let mut b = vec![0xEEu8; 0x400];
        let run = |b: &mut [u8], st: &mut VitaState| {
            let mut regs = [0u32; REG_COUNT];
            regs[13] = 0x3F0;
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(b);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let out = super::super::super::dispatch(0, MUTE_ON, &mut ctx, st);
            assert!(
                matches!(out, SvcOutcome::Continue),
                "{MUTE_ON:#010x} must dispatch, not stop the run"
            );
            regs[0] as i32
        };
        assert!(!st.avconfig_mute_on, "mute starts off");
        assert_eq!(run(&mut b, &mut st), 0, "turning mute on succeeds");
        assert!(st.avconfig_mute_on, "mute is recorded");
        assert_eq!(run(&mut b, &mut st), 0, "turning it on again succeeds");
        assert!(st.avconfig_mute_on, "mute stays on");
        assert!(b.iter().all(|&x| x == 0xEE), "nothing is written");
    }
}

#[cfg(test)]
mod sbl_qaf_is_allow_tests {
    use super::*;
    use crate::world::DeterministicWorld;
    use crate::{SliceMemory, VFP_ARG_COUNT};
    use crate::REG_COUNT;

    /// The ten `sceSblQafMgrIsAllow*` queries (and the
    /// `sceSblQafManagerIsAllowKernelDebugForUser` form), dispatched
    /// by their raw NIDs: each published header answers 1 only when
    /// its QA flag bit is set and 0 otherwise, and no QAF token can
    /// be installed in this runtime, so every query answers 0 and
    /// writes nothing to guest memory.
    #[test]
    fn qaf_is_allow_queries_answer_zero_without_a_token() {
        const QUERIES: [u32; 10] = [
            0x11D3_0766,
            0x6684_3305,
            0x63F2_9BA0,
            0xC456_212D,
            0xA156_BBD2,
            0xB562_1615,
            0x7216_8C6E,
            0xA9EB_CBAC,
            0xF45A_A706,
            0xD22A_8731,
        ];
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        let mut b = vec![0xEEu8; 0x400];
        for query in QUERIES {
            for _ in 0..2 {
                let mut regs = [0u32; REG_COUNT];
                regs[0] = 0xDEAD_BEEF;
                regs[13] = 0x3F0;
                let mut vfp = [0u32; VFP_ARG_COUNT];
                let mut mem = SliceMemory(&mut b);
                let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
                let out = super::super::super::dispatch(0, query, &mut ctx, &mut st);
                assert!(
                    matches!(out, SvcOutcome::Continue),
                    "{query:#010x} must dispatch, not stop the run"
                );
                assert_eq!(regs[0] as i32, 0, "{query:#010x} answers 0");
            }
        }
        assert!(b.iter().all(|&x| x == 0xEE), "nothing is written");
    }
}

#[cfg(test)]
mod lsdb_livearea_disabled_flag_tests {
    use super::*;
    use crate::world::DeterministicWorld;
    use crate::{SliceMemory, VFP_ARG_COUNT};
    use crate::REG_COUNT;

    /// The two `sceLsdbGetLiveArea*Disabled` getters, dispatched by
    /// their raw NIDs: each published header answers its ATTRIBUTE
    /// bit (15 for activity, 16 for preview) as 0 or 1, and 0 when
    /// ATTRIBUTE is absent or not an integer. No AppInfo object can
    /// be produced in this runtime - every producer is unhandled -
    /// so ATTRIBUTE is absent and both getters answer 0, whatever
    /// app_info pointer they carry, writing nothing.
    #[test]
    fn livearea_disabled_flag_getters_answer_zero_without_appinfo() {
        const GETTERS: [u32; 2] = [0x85B7_A172, 0xC80B_07C3];
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        let mut b = vec![0xEEu8; 0x400];
        for getter in GETTERS {
            for app_info in [0x100u32, 0, 0xDEAD_BEEF] {
                let mut regs = [0u32; REG_COUNT];
                regs[0] = app_info;
                regs[13] = 0x3F0;
                let mut vfp = [0u32; VFP_ARG_COUNT];
                let mut mem = SliceMemory(&mut b);
                let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
                let out = super::super::super::dispatch(0, getter, &mut ctx, &mut st);
                assert!(
                    matches!(out, SvcOutcome::Continue),
                    "{getter:#010x} must dispatch, not stop the run"
                );
                assert_eq!(regs[0], 0, "{getter:#010x} answers 0");
            }
        }
        assert!(b.iter().all(|&x| x == 0xEE), "nothing is written");
    }
}

#[cfg(test)]
mod lsdb_parental_bootable_tests {
    use super::*;
    use crate::world::DeterministicWorld;
    use crate::{SliceMemory, VFP_ARG_COUNT};
    use crate::REG_COUNT;

    /// The `sceLsdbGetParentalLevel` and `sceLsdbGetBootable`
    /// getters, dispatched by their raw NIDs: each published header
    /// answers its field, or -1 when the field is absent or not an
    /// integer. No AppInfo object can be produced in this runtime -
    /// every producer is unhandled - so both fields are absent and
    /// both getters answer the 64-bit -1 in r0:r1, whatever
    /// app_info pointer they carry, writing nothing.
    #[test]
    fn parental_level_and_bootable_answer_minus_one_without_appinfo() {
        const GETTERS: [u32; 2] = [0x226B_12F7, 0x46BF_2766];
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        let mut b = vec![0xEEu8; 0x400];
        for getter in GETTERS {
            for app_info in [0x100u32, 0, 0xDEAD_BEEF] {
                let mut regs = [0u32; REG_COUNT];
                regs[0] = app_info;
                regs[1] = 0x1234_5678;
                regs[13] = 0x3F0;
                let mut vfp = [0u32; VFP_ARG_COUNT];
                let mut mem = SliceMemory(&mut b);
                let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
                let out = super::super::super::dispatch(0, getter, &mut ctx, &mut st);
                assert!(
                    matches!(out, SvcOutcome::Continue),
                    "{getter:#010x} must dispatch, not stop the run"
                );
                assert_eq!(regs[0], 0xFFFF_FFFF, "{getter:#010x} low word is -1");
                assert_eq!(regs[1], 0xFFFF_FFFF, "{getter:#010x} high word is -1");
            }
        }
        assert!(b.iter().all(|&x| x == 0xEE), "nothing is written");
    }
}

#[cfg(test)]
mod lsdb_extended_memory_type_tests {
    use super::*;
    use crate::world::DeterministicWorld;
    use crate::{SliceMemory, VFP_ARG_COUNT};
    use crate::REG_COUNT;

    /// The `sceLsdbGetExtendedMemoryMode` and `sceLsdbGetType`
    /// getters, dispatched by their raw NIDs: the published header
    /// answers 0 for the extended-memory mode when ATTRIBUTE is
    /// absent, and 0 for the type when the game_plugin interface
    /// is missing or its call fails. No AppInfo object can be
    /// produced in this runtime and it has no game_plugin
    /// interface, so both getters answer 0, whatever app_info
    /// pointer they carry, writing nothing. The mode is a 64-bit
    /// answer, so r1 is preloaded with a sentinel and must come
    /// back cleared; the shared handler clears it for the 32-bit
    /// type answer too.
    #[test]
    fn extended_memory_mode_and_type_answer_zero_without_appinfo() {
        const GETTERS: [u32; 2] = [0x4315_3457, 0xDEC3_58E4];
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        let mut b = vec![0xEEu8; 0x400];
        for getter in GETTERS {
            for app_info in [0x100u32, 0, 0xDEAD_BEEF] {
                let mut regs = [0u32; REG_COUNT];
                regs[0] = app_info;
                regs[1] = 0x1234_5678;
                regs[13] = 0x3F0;
                let mut vfp = [0u32; VFP_ARG_COUNT];
                let mut mem = SliceMemory(&mut b);
                let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
                let out = super::super::super::dispatch(0, getter, &mut ctx, &mut st);
                assert!(
                    matches!(out, SvcOutcome::Continue),
                    "{getter:#010x} must dispatch, not stop the run"
                );
                assert_eq!(regs[0], 0, "{getter:#010x} answers 0");
                assert_eq!(regs[1], 0, "{getter:#010x} high word is 0");
            }
        }
        assert!(b.iter().all(|&x| x == 0xEE), "nothing is written");
    }
}

#[cfg(test)]
mod lsdb_livearea_activity_supported_tests {
    use super::*;
    use crate::world::DeterministicWorld;
    use crate::{SliceMemory, VFP_ARG_COUNT};
    use crate::REG_COUNT;

    /// `sceLsdbIsLiveAreaActivitySupported`, dispatched by its raw
    /// NID: the published header answers 1 only when
    /// `sceLsdbGetType` returns 1 and
    /// `sceLsdbGetLiveAreaActivityDisabled` returns 0, and 0
    /// otherwise. In this runtime the type getter answers 0 (no
    /// game_plugin interface) and the disabled flag answers 0
    /// (ATTRIBUTE absent, no AppInfo producible), so the type is
    /// never 1 and the check answers 0, whatever app_info pointer
    /// it carries, writing nothing. The two component getters are
    /// dispatched first so the composition inputs are pinned.
    #[test]
    fn livearea_activity_supported_answers_zero_without_appinfo() {
        const SUPPORTED: u32 = 0xF432_5AD0;
        const COMPONENTS: [u32; 2] = [0xDEC3_58E4, 0x85B7_A172];
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        let mut b = vec![0xEEu8; 0x400];
        for getter in COMPONENTS.into_iter().chain([SUPPORTED]) {
            for app_info in [0x100u32, 0, 0xDEAD_BEEF] {
                let mut regs = [0u32; REG_COUNT];
                regs[0] = app_info;
                regs[13] = 0x3F0;
                let mut vfp = [0u32; VFP_ARG_COUNT];
                let mut mem = SliceMemory(&mut b);
                let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
                let out = super::super::super::dispatch(0, getter, &mut ctx, &mut st);
                assert!(
                    matches!(out, SvcOutcome::Continue),
                    "{getter:#010x} must dispatch, not stop the run"
                );
                assert_eq!(regs[0], 0, "{getter:#010x} answers 0");
            }
        }
        assert!(b.iter().all(|&x| x == 0xEE), "nothing is written");
    }
}

#[cfg(test)]
mod lsdb_appinfo_exists_tests {
    use super::*;
    use crate::world::DeterministicWorld;
    use crate::{SliceMemory, VFP_ARG_COUNT};
    use crate::REG_COUNT;

    /// `sceLsdbAppInfoExists` and `sceLsdbQueryAppInfoExists`,
    /// dispatched by their raw NIDs: the published header answers
    /// nonzero when a title has AppInfo rows, and 0 rather than
    /// `SCE_LSDB_ERROR_INVALID_HANDLE` when the AppDB is closed or
    /// the query context is detached. No AppDB can be open and no
    /// context can be attached in this runtime, so both checks
    /// answer 0 whatever wrapper, context and title pointers they
    /// carry, writing nothing.
    #[test]
    fn appinfo_exists_answers_zero_when_database_closed() {
        const CHECKS: [u32; 2] = [0x76EC_65E3, 0x9B5A_BE3E];
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        let mut b = vec![0xEEu8; 0x400];
        for check in CHECKS {
            for wrapper in [0x100u32, 0, 0xDEAD_BEEF] {
                for title_id in [0x180u32, 0, 0xDEAD_BEEF] {
                    let mut regs = [0u32; REG_COUNT];
                    regs[0] = wrapper;
                    regs[1] = title_id;
                    regs[13] = 0x3F0;
                    let mut vfp = [0u32; VFP_ARG_COUNT];
                    let mut mem = SliceMemory(&mut b);
                    let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
                    let out = super::super::super::dispatch(0, check, &mut ctx, &mut st);
                    assert!(
                        matches!(out, SvcOutcome::Continue),
                        "{check:#010x} must dispatch, not stop the run"
                    );
                    assert_eq!(regs[0], 0, "{check:#010x} answers 0");
                }
            }
        }
        assert!(b.iter().all(|&x| x == 0xEE), "nothing is written");
    }
}

#[cfg(test)]
mod lsdb_transaction_tests {
    use super::*;
    use crate::world::DeterministicWorld;
    use crate::{SliceMemory, VFP_ARG_COUNT};
    use crate::REG_COUNT;

    /// `sceLsdbAppDatabaseBeginTransaction` and
    /// `sceLsdbAppDatabaseEndTransaction`, dispatched by their raw
    /// NIDs: the published header answers
    /// `SCE_LSDB_ERROR_INVALID_HANDLE` when the database is not
    /// open, and no AppDB can be open in this runtime, so both
    /// answer that error whatever wrapper pointer and version or
    /// rollback value they carry, writing nothing.
    #[test]
    fn transaction_pair_answers_invalid_handle_when_closed() {
        const CALLS: [u32; 2] = [0xC525_B99E, 0xF406_822E];
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        let mut b = vec![0xEEu8; 0x400];
        for call in CALLS {
            for wrapper in [0x100u32, 0, 0xDEAD_BEEF] {
                for version in [59u32, 0, u32::MAX] {
                    let mut regs = [0u32; REG_COUNT];
                    regs[0] = wrapper;
                    regs[1] = version;
                    regs[13] = 0x3F0;
                    let mut vfp = [0u32; VFP_ARG_COUNT];
                    let mut mem = SliceMemory(&mut b);
                    let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
                    let out = super::super::super::dispatch(0, call, &mut ctx, &mut st);
                    assert!(
                        matches!(out, SvcOutcome::Continue),
                        "{call:#010x} must dispatch, not stop the run"
                    );
                    assert_eq!(
                        regs[0], 0x8010_1003,
                        "{call:#010x} answers the invalid-handle error"
                    );
                }
            }
        }
        assert!(b.iter().all(|&x| x == 0xEE), "nothing is written");
    }
}

#[cfg(test)]
mod lsdb_attach_tests {
    use super::*;
    use crate::world::DeterministicWorld;
    use crate::{SliceMemory, VFP_ARG_COUNT};
    use crate::REG_COUNT;

    /// `sceLsdbQueryContextOpen` and
    /// `sceLsdbNewEventDatabaseOpen`, dispatched by their raw
    /// NIDs: the published header answers
    /// `SCE_LSDB_ERROR_INVALID_HANDLE` when the process's shared
    /// AppDB is not open, and no AppDB can be open in this
    /// runtime, so both answer that error whatever wrapper
    /// pointer they carry, writing nothing.
    #[test]
    fn attach_pair_answers_invalid_handle_when_closed() {
        const CALLS: [u32; 2] = [0xE90B_81CD, 0x4C13_7FCC];
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        let mut b = vec![0xEEu8; 0x400];
        for call in CALLS {
            for wrapper in [0x100u32, 0, 0xDEAD_BEEF] {
                let mut regs = [0u32; REG_COUNT];
                regs[0] = wrapper;
                regs[13] = 0x3F0;
                let mut vfp = [0u32; VFP_ARG_COUNT];
                let mut mem = SliceMemory(&mut b);
                let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
                let out = super::super::super::dispatch(0, call, &mut ctx, &mut st);
                assert!(
                    matches!(out, SvcOutcome::Continue),
                    "{call:#010x} must dispatch, not stop the run"
                );
                assert_eq!(
                    regs[0], 0x8010_1003,
                    "{call:#010x} answers the invalid-handle error"
                );
            }
        }
        assert!(b.iter().all(|&x| x == 0xEE), "nothing is written");
    }
}

#[cfg(test)]
mod lsdb_compat_mode_tests {
    use super::*;
    use crate::world::DeterministicWorld;
    use crate::{SliceMemory, VFP_ARG_COUNT};
    use crate::REG_COUNT;

    /// `sceLsdbGetLiveAreaCompatibilityMode`, dispatched by its
    /// raw NID: the published header makes the unspecified mode
    /// the default, departing from it only for a title accepted
    /// by the PSP compatibility layer, and no such title or
    /// layer exists in this runtime, so the call answers the
    /// unspecified mode whatever title pointer it carries,
    /// writing nothing.
    #[test]
    fn livearea_compatibility_mode_answers_unspecified() {
        const CALL: u32 = 0xBE72_A404;
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        let mut b = vec![0xEEu8; 0x400];
        for title_id in [0x100u32, 0, 0xDEAD_BEEF] {
            let mut regs = [0u32; REG_COUNT];
            regs[0] = title_id;
            regs[13] = 0x3F0;
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(&mut b);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let out = super::super::super::dispatch(0, CALL, &mut ctx, &mut st);
            assert!(
                matches!(out, SvcOutcome::Continue),
                "{CALL:#010x} must dispatch, not stop the run"
            );
            assert_eq!(regs[0], 1, "{CALL:#010x} answers the unspecified mode");
        }
        assert!(b.iter().all(|&x| x == 0xEE), "nothing is written");
    }
}

#[cfg(test)]
mod error_history_default_format_tests {
    use super::*;
    use crate::world::DeterministicWorld;
    use crate::{SliceMemory, VFP_ARG_COUNT};
    use crate::REG_COUNT;

    /// `_sceErrorHistorySetDefaultFormat`, dispatched by its raw
    /// NID: the published header answers 0x80010016 for a NULL
    /// record or an enable value other than 1, and 0 on success,
    /// recording the unvalidated network status as the default
    /// for entries posted later. Nothing is written.
    #[test]
    fn error_history_default_format_records_network_status() {
        const CALL: u32 = 0xB94D_AA2F;
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        let mut b = vec![0xEEu8; 0x400];
        let call = |st: &mut VitaState, b: &mut [u8], format: u32| {
            let mut regs = [0u32; REG_COUNT];
            regs[0] = format;
            regs[13] = 0x3F0;
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(b);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let out = super::super::super::dispatch(0, CALL, &mut ctx, st);
            assert!(
                matches!(out, SvcOutcome::Continue),
                "{CALL:#010x} must dispatch, not stop the run"
            );
            regs[0]
        };
        assert_eq!(st.error_history_default_network_status, None);
        assert_eq!(call(&mut st, &mut b, 0), 0x8001_0016, "NULL record");
        for enable in [0i32, 2, -1] {
            b[0x100..0x104].copy_from_slice(&5i32.to_le_bytes());
            b[0x104..0x108].copy_from_slice(&enable.to_le_bytes());
            assert_eq!(
                call(&mut st, &mut b, 0x100),
                0x8001_0016,
                "enable {enable} is refused"
            );
            assert_eq!(st.error_history_default_network_status, None);
        }
        b[0x100..0x104].copy_from_slice(&5i32.to_le_bytes());
        b[0x104..0x108].copy_from_slice(&1i32.to_le_bytes());
        assert_eq!(call(&mut st, &mut b, 0x100), 0, "enable 1 succeeds");
        assert_eq!(st.error_history_default_network_status, Some(5));
        b[0x100..0x104].copy_from_slice(&(-7i32).to_le_bytes());
        b[0x104..0x108].copy_from_slice(&0i32.to_le_bytes());
        assert_eq!(
            call(&mut st, &mut b, 0x100),
            0x8001_0016,
            "no call disables the default"
        );
        assert_eq!(st.error_history_default_network_status, Some(5));
        assert!(b[0x108..].iter().all(|&x| x == 0xEE), "nothing is written");
    }
}

#[cfg(test)]
mod lsdb_unregister_observer_tests {
    use super::*;
    use crate::world::DeterministicWorld;
    use crate::{SliceMemory, VFP_ARG_COUNT};
    use crate::REG_COUNT;

    /// `sceLsdbUnregisterAppInfoObserver`, dispatched by its raw
    /// NID: the published header clears the observer's two fields
    /// (callback, then user data, in the eight-byte record) and
    /// answers 0, including when the observer is already empty.
    /// Nothing past the record is written.
    #[test]
    fn lsdb_unregister_observer_clears_both_fields() {
        const CALL: u32 = 0x5FCA_F61C;
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        let mut b = vec![0xEEu8; 0x400];
        let call = |st: &mut VitaState, b: &mut [u8], observer: u32| {
            let mut regs = [0u32; REG_COUNT];
            regs[0] = observer;
            regs[13] = 0x3F0;
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(b);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let out = super::super::super::dispatch(0, CALL, &mut ctx, st);
            assert!(
                matches!(out, SvcOutcome::Continue),
                "{CALL:#010x} must dispatch, not stop the run"
            );
            regs[0]
        };
        b[0x100..0x104].copy_from_slice(&0x1234_5678u32.to_le_bytes());
        b[0x104..0x108].copy_from_slice(&0x9ABC_DEF0u32.to_le_bytes());
        assert_eq!(call(&mut st, &mut b, 0x100), 0, "unregister succeeds");
        assert_eq!(&b[0x100..0x108], &[0u8; 8], "both fields are cleared");
        assert_eq!(call(&mut st, &mut b, 0x100), 0, "already empty succeeds");
        assert_eq!(&b[0x100..0x108], &[0u8; 8], "still cleared");
        assert!(
            b[0x108..].iter().all(|&x| x == 0xEE),
            "nothing past the record is written"
        );
        assert!(
            b[..0x100].iter().all(|&x| x == 0xEE),
            "nothing before the record is written"
        );
    }
}

#[cfg(test)]
mod lsdb_frame_get_item_tests {
    use super::*;
    use crate::world::DeterministicWorld;
    use crate::{SliceMemory, VFP_ARG_COUNT};
    use crate::REG_COUNT;

    /// `sceLsdbLiveAreaFrameGetItem`, dispatched by its raw NID:
    /// the published header returns one indexed liveitem from a
    /// parsed frame, or NULL. The frame record carries its item
    /// vector and count at the published layout's tail, so an
    /// in-range index answers that item pointer and every other
    /// index answers NULL, writing nothing.
    #[test]
    fn lsdb_frame_get_item_returns_indexed_liveitem_or_null() {
        const CALL: u32 = 0x92D3_A2EA;
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        let mut b = vec![0xEEu8; 0x400];
        // Frame at 0x100: items vector at +56, item count at +60.
        b[0x138..0x13C].copy_from_slice(&0x180u32.to_le_bytes());
        b[0x13C..0x140].copy_from_slice(&2u32.to_le_bytes());
        b[0x180..0x184].copy_from_slice(&0x200u32.to_le_bytes());
        b[0x184..0x188].copy_from_slice(&0x240u32.to_le_bytes());
        let before = b.clone();
        let call = |st: &mut VitaState, b: &mut [u8], frame: u32, index: u32| {
            let mut regs = [0u32; REG_COUNT];
            regs[0] = frame;
            regs[1] = index;
            regs[13] = 0x3F0;
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(b);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let out = super::super::super::dispatch(0, CALL, &mut ctx, st);
            assert!(
                matches!(out, SvcOutcome::Continue),
                "{CALL:#010x} must dispatch, not stop the run"
            );
            regs[0]
        };
        assert_eq!(call(&mut st, &mut b, 0x100, 0), 0x200, "first liveitem");
        assert_eq!(call(&mut st, &mut b, 0x100, 1), 0x240, "second liveitem");
        assert_eq!(call(&mut st, &mut b, 0x100, 2), 0, "past the count is NULL");
        assert_eq!(
            call(&mut st, &mut b, 0x100, u32::MAX),
            0,
            "huge index is NULL"
        );
        assert_eq!(call(&mut st, &mut b, 0, 0), 0, "null frame is NULL");
        assert_eq!(b, before, "guest memory is byte-identical");
    }
}

#[cfg(test)]
mod exit_process_for_user_tests {
    use super::*;
    use crate::world::DeterministicWorld;
    use crate::{SliceMemory, VFP_ARG_COUNT};
    use crate::REG_COUNT;

    /// `_sceKernelExitProcessForUser`, dispatched by its raw
    /// NID: the published header terminates the calling
    /// process through the raw user export and does not
    /// return, so dispatch answers Halt with the exit status
    /// left as the guest set it and writes nothing.
    #[test]
    fn exit_process_for_user_halts_the_run() {
        const CALL: u32 = 0xC053_DC6B;
        assert_eq!(crate::nid::name(CALL), "_sceKernelExitProcessForUser");
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        let mut b = vec![0xEEu8; 0x400];
        let before = b.clone();
        for status in [0u32, 7, u32::MAX] {
            let mut regs = [0u32; REG_COUNT];
            regs[0] = status;
            regs[13] = 0x3F0;
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(&mut b);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let out = super::super::super::dispatch(0, CALL, &mut ctx, &mut st);
            assert!(
                matches!(out, SvcOutcome::Halt),
                "{CALL:#010x} must halt the run, not continue or fail"
            );
            assert_eq!(regs[0], status, "exit status left as the guest set it");
        }
        assert_eq!(b, before, "guest memory is byte-identical");
    }
}

#[cfg(test)]
mod libc_strncat_tests {
    use super::*;
    use crate::world::DeterministicWorld;
    use crate::{SliceMemory, VFP_ARG_COUNT};
    use crate::REG_COUNT;

    /// Plain `strncat`, dispatched by both raw NIDs (the SceLibc
    /// and SceSysmem exports): the published header appends at
    /// most `count` source characters to the destination string,
    /// always writes a NUL after the appended characters, and
    /// returns the destination.
    #[test]
    fn plain_strncat_appends_at_most_count_and_terminates() {
        const LIBC: u32 = 0xFBA6_9BC2;
        const SYSMEM: u32 = 0xA1D1_C32C;
        assert_eq!(crate::nid::name(LIBC), "strncat");
        assert_eq!(crate::nid::name(SYSMEM), "strncat");
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        let run = |st: &mut VitaState, b: &mut [u8], nid: u32, args: [u32; 3]| {
            let mut regs = [0u32; REG_COUNT];
            regs[..3].copy_from_slice(&args);
            regs[13] = 0x3F0;
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(b);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let out = super::super::super::dispatch(0, nid, &mut ctx, st);
            assert!(
                matches!(out, SvcOutcome::Continue),
                "{nid:#010x} must dispatch, not stop the run"
            );
            regs[0]
        };
        for nid in [LIBC, SYSMEM] {
            let mut b = vec![0xEEu8; 0x400];
            b[0x100..0x104].copy_from_slice(b"dst\0");
            b[0x180..0x187].copy_from_slice(b"append\0");
            // At most count characters, then the terminator.
            assert_eq!(run(&mut st, &mut b, nid, [0x100, 0x180, 3]), 0x100);
            assert_eq!(&b[0x100..0x109], b"dstapp\0\xEE\xEE");
            // Count past the source end appends the whole source.
            assert_eq!(run(&mut st, &mut b, nid, [0x100, 0x180, 99]), 0x100);
            assert_eq!(&b[0x100..0x10E], b"dstappappend\0\xEE");
            // A zero count appends nothing and keeps the terminator.
            let before = b.clone();
            assert_eq!(run(&mut st, &mut b, nid, [0x100, 0x180, 0]), 0x100);
            assert_eq!(b, before, "zero count writes only the terminator");
            // Empty destination and empty source.
            b[0x200] = 0;
            b[0x220] = 0;
            assert_eq!(run(&mut st, &mut b, nid, [0x200, 0x180, 2]), 0x200);
            assert_eq!(&b[0x200..0x204], b"ap\0\xEE");
            assert_eq!(run(&mut st, &mut b, nid, [0x200, 0x220, 5]), 0x200);
            assert_eq!(&b[0x200..0x204], b"ap\0\xEE");
            // A source NUL inside the count stops the append there.
            b[0x240..0x245].copy_from_slice(b"ab\0cd");
            assert_eq!(run(&mut st, &mut b, nid, [0x200, 0x240, 5]), 0x200);
            assert_eq!(&b[0x200..0x206], b"apab\0\xEE");
            // Nothing outside the destination strings was written.
            assert!(b[..0x100].iter().all(|&x| x == 0xEE));
            assert!(b[0x10E..0x180].iter().all(|&x| x == 0xEE));
            assert_eq!(&b[0x180..0x187], b"append\0");
        }
    }
}

#[cfg(test)]
mod sysmem_aeabi_div_tests {
    use super::*;
    use crate::world::DeterministicWorld;
    use crate::{SliceMemory, VFP_ARG_COUNT};
    use crate::REG_COUNT;

    /// The SceSysmem exports of the ARM EABI integer division
    /// helpers, dispatched by their raw NIDs: the same RTABI
    /// semantics as the SceLibKernel exports, truncating
    /// quotient, remainder with the dividend's sign, wrap on
    /// the most negative dividend over -1, and the div0 value
    /// for a zero divisor.
    #[test]
    fn sysmem_aeabi_division_helpers_follow_rtabi() {
        const IDIV: u32 = 0x2518_CD9E;
        const IDIVMOD: u32 = 0xAC86_B4BA;
        const UIDIV: u32 = 0xA9FF_1205;
        const UIDIVMOD: u32 = 0xA46C_B7DE;
        const LDIVMOD: u32 = 0x7554_AB04;
        const ULDIVMOD: u32 = 0x9D14_8CDE;
        assert_eq!(crate::nid::name(IDIV), "__aeabi_idiv");
        assert_eq!(crate::nid::name(IDIVMOD), "__aeabi_idivmod");
        assert_eq!(crate::nid::name(UIDIV), "__aeabi_uidiv");
        assert_eq!(crate::nid::name(UIDIVMOD), "__aeabi_uidivmod");
        assert_eq!(crate::nid::name(LDIVMOD), "__aeabi_ldivmod");
        assert_eq!(crate::nid::name(ULDIVMOD), "__aeabi_uldivmod");
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        let mut b = vec![0u8; 0x400];
        let mut run = |b: &mut [u8], nid: u32, args: [u32; 4]| {
            let mut regs = [0u32; REG_COUNT];
            regs[..4].copy_from_slice(&args);
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(b);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let outcome = super::super::super::dispatch(0, nid, &mut ctx, &mut st);
            assert!(
                matches!(outcome, SvcOutcome::Continue),
                "{nid:#010x} must dispatch, not stop the run"
            );
            [ctx.regs[0], ctx.regs[1], ctx.regs[2], ctx.regs[3]]
        };
        assert_eq!(
            run(&mut b, IDIV, [(-7i32) as u32, 2, 0, 0])[0],
            (-3i32) as u32
        );
        assert_eq!(
            run(&mut b, IDIVMOD, [(-7i32) as u32, 2, 0, 0])[..2],
            [(-3i32) as u32, (-1i32) as u32]
        );
        assert_eq!(
            run(&mut b, IDIVMOD, [0x8000_0000, 0xFFFF_FFFF, 0, 0])[..2],
            [0x8000_0000, 0]
        );
        assert_eq!(run(&mut b, UIDIV, [0xFFFF_FFFF, 3, 0, 0])[0], 0x5555_5555);
        assert_eq!(run(&mut b, UIDIVMOD, [10, 3, 0, 0])[..2], [3, 1]);
        assert_eq!(run(&mut b, IDIVMOD, [5, 0, 0, 0])[..2], [0x7FFF_FFFF, 5]);
        assert_eq!(
            run(&mut b, IDIVMOD, [(-5i32) as u32, 0, 0, 0])[..2],
            [0x8000_0000, (-5i32) as u32]
        );
        assert_eq!(run(&mut b, UIDIVMOD, [0, 0, 0, 0])[..2], [0, 0]);
        let lo = |v: i64| v as u32;
        let hi = |v: i64| (v >> 32) as u32;
        assert_eq!(
            run(&mut b, LDIVMOD, [lo(-7), hi(-7), 2, 0]),
            [lo(-3), hi(-3), lo(-1), hi(-1)]
        );
        assert_eq!(
            run(&mut b, LDIVMOD, [0, 0x8000_0000, 0xFFFF_FFFF, 0xFFFF_FFFF]),
            [0, 0x8000_0000, 0, 0]
        );
        assert_eq!(run(&mut b, ULDIVMOD, [10, 0, 3, 0]), [3, 0, 1, 0]);
        assert_eq!(
            run(&mut b, ULDIVMOD, [5, 0, 0, 0]),
            [0xFFFF_FFFF, 0xFFFF_FFFF, 5, 0]
        );
    }
}

#[cfg(test)]
mod sysmem_aeabi_long_tests {
    use super::*;
    use crate::world::DeterministicWorld;
    use crate::{SliceMemory, VFP_ARG_COUNT};
    use crate::REG_COUNT;

    /// The SceSysmem exports of the ARM EABI 64-bit multiply,
    /// shift and compare helpers, dispatched by their raw NIDs:
    /// the same RTABI semantics as the SceLibKernel exports,
    /// wrapping product, shifts that empty the value at a count
    /// of 64 or more with `lasr` keeping the sign, and compares
    /// answering -1, 0 or 1.
    #[test]
    fn sysmem_aeabi_long_helpers_follow_rtabi() {
        const LMUL: u32 = 0xFEE5_E751;
        const LLSL: u32 = 0x72D3_1F9D;
        const LLSR: u32 = 0xE46C_47E6;
        const LASR: u32 = 0x1D89_F6C0;
        const LCMP: u32 = 0x7090_77A1;
        const ULCMP: u32 = 0xFE90_0DE8;
        assert_eq!(crate::nid::name(LMUL), "__aeabi_lmul");
        assert_eq!(crate::nid::name(LLSL), "__aeabi_llsl");
        assert_eq!(crate::nid::name(LLSR), "__aeabi_llsr");
        assert_eq!(crate::nid::name(LASR), "__aeabi_lasr");
        assert_eq!(crate::nid::name(LCMP), "__aeabi_lcmp");
        assert_eq!(crate::nid::name(ULCMP), "__aeabi_ulcmp");
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        let mut b = vec![0u8; 0x400];
        let mut run = |b: &mut [u8], nid: u32, args: [u32; 4]| {
            let mut regs = [0u32; REG_COUNT];
            regs[..4].copy_from_slice(&args);
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(b);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let outcome = super::super::super::dispatch(0, nid, &mut ctx, &mut st);
            assert!(
                matches!(outcome, SvcOutcome::Continue),
                "{nid:#010x} must dispatch, not stop the run"
            );
            [ctx.regs[0], ctx.regs[1], ctx.regs[2], ctx.regs[3]]
        };
        let lo = |v: i64| v as u32;
        let hi = |v: i64| (v >> 32) as u32;
        assert_eq!(
            run(&mut b, LMUL, [lo(-2), hi(-2), 3, 0])[..2],
            [lo(-6), hi(-6)]
        );
        assert_eq!(
            run(&mut b, LMUL, [0xFFFF_FFFF, 0xFFFF_FFFF, 2, 0])[..2],
            [0xFFFF_FFFE, 0xFFFF_FFFF]
        );
        assert_eq!(run(&mut b, LLSL, [1, 0, 63, 0])[..2], [0, 0x8000_0000]);
        assert_eq!(
            run(&mut b, LLSL, [0xFFFF_FFFF, 0xFFFF_FFFF, 64, 0])[..2],
            [0, 0]
        );
        assert_eq!(run(&mut b, LLSR, [0, 0x8000_0000, 63, 0])[..2], [1, 0]);
        assert_eq!(
            run(&mut b, LLSR, [0xFFFF_FFFF, 0xFFFF_FFFF, 64, 0])[..2],
            [0, 0]
        );
        assert_eq!(
            run(&mut b, LASR, [lo(-16), hi(-16), 2, 0])[..2],
            [lo(-4), hi(-4)]
        );
        assert_eq!(
            run(&mut b, LASR, [0xFFFF_FFFF, 0xFFFF_FFFF, 64, 0])[..2],
            [0xFFFF_FFFF, 0xFFFF_FFFF]
        );
        assert_eq!(run(&mut b, LASR, [0, 0x4000_0000, 64, 0])[..2], [0, 0]);
        assert_eq!(run(&mut b, LCMP, [lo(-1), hi(-1), 1, 0])[0], 0xFFFF_FFFF);
        assert_eq!(run(&mut b, LCMP, [5, 0, 5, 0])[0], 0);
        assert_eq!(run(&mut b, LCMP, [2, 0, lo(-5), hi(-5)])[0], 1);
        assert_eq!(run(&mut b, ULCMP, [0xFFFF_FFFF, 0xFFFF_FFFF, 1, 0])[0], 1);
        assert_eq!(
            run(&mut b, ULCMP, [1, 0, 0xFFFF_FFFF, 0xFFFF_FFFF])[0],
            0xFFFF_FFFF
        );
        assert_eq!(run(&mut b, ULCMP, [7, 0, 7, 0])[0], 0);
    }
}

#[cfg(test)]
mod sysmem_strlen_tests {
    use super::*;
    use crate::world::DeterministicWorld;
    use crate::{SliceMemory, VFP_ARG_COUNT};
    use crate::REG_COUNT;

    /// The SceSysmem plain `strlen` and `strnlen` exports,
    /// dispatched by their raw NIDs: bytes before the
    /// terminator, with `strnlen` examining at most the
    /// given number of bytes, and nothing written.
    #[test]
    fn sysmem_strlen_and_strnlen_count_bytes() {
        const STRLEN: u32 = 0xCFC6_A9AC;
        const STRNLEN: u32 = 0xCD4B_D884;
        assert_eq!(crate::nid::name(STRLEN), "strlen");
        assert_eq!(crate::nid::name(STRNLEN), "strnlen");
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        let mut b = vec![0xEEu8; 0x400];
        b[0x100] = 0;
        b[0x110..0x116].copy_from_slice(b"hello\x00");
        b[0x120..0x124].copy_from_slice(b"\xC0\xFFa\x00");
        b[0x130..0x136].copy_from_slice(b"ab\x00xyz");
        for i in 0..300 {
            b[0x200 + i] = b'x';
        }
        b[0x200 + 300] = 0;
        let before = b.clone();
        let mut run = |b: &mut [u8], nid: u32, args: [u32; 2]| {
            let mut regs = [0u32; REG_COUNT];
            regs[..2].copy_from_slice(&args);
            regs[13] = 0x3F0;
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(b);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let out = super::super::super::dispatch(0, nid, &mut ctx, &mut st);
            assert!(
                matches!(out, SvcOutcome::Continue),
                "{nid:#010x} must dispatch, not stop the run"
            );
            regs[0]
        };
        assert_eq!(run(&mut b, STRLEN, [0x100, 0]), 0, "empty string");
        assert_eq!(run(&mut b, STRLEN, [0x110, 0]), 5, "hello");
        assert_eq!(run(&mut b, STRLEN, [0x120, 0]), 3, "high bytes count");
        assert_eq!(run(&mut b, STRLEN, [0x130, 0]), 2, "past terminator");
        assert_eq!(run(&mut b, STRLEN, [0x200, 0]), 300, "longer string");
        assert_eq!(run(&mut b, STRNLEN, [0x110, 0]), 0, "zero limit");
        assert_eq!(run(&mut b, STRNLEN, [0x110, 3]), 3, "limit inside string");
        assert_eq!(run(&mut b, STRNLEN, [0x110, 5]), 5, "limit at terminator");
        assert_eq!(run(&mut b, STRNLEN, [0x110, 99]), 5, "limit past end");
        assert_eq!(run(&mut b, STRNLEN, [0x100, 99]), 0, "empty string");
        assert_eq!(run(&mut b, STRNLEN, [0x130, 99]), 2, "end inside limit");
        assert_eq!(run(&mut b, STRNLEN, [0x200, 300]), 300, "no end in limit");
        assert_eq!(b, before, "nothing is written");
    }
}

#[cfg(test)]
mod sysmem_strcmp_tests {
    use super::*;
    use crate::world::DeterministicWorld;
    use crate::{SliceMemory, VFP_ARG_COUNT};
    use crate::REG_COUNT;

    /// The SceSysmem plain `strcmp` and `strncmp` exports,
    /// dispatched by their raw NIDs: zero for equal strings
    /// and the sign of the first differing byte, compared
    /// as unsigned char, otherwise; `strncmp` compares at
    /// most the given number of bytes. Bytes past a
    /// terminator are not compared, and nothing is written.
    #[test]
    fn sysmem_strcmp_and_strncmp_compare_bytes() {
        const STRCMP: u32 = 0x0B33_BC43;
        const STRNCMP: u32 = 0x12CE_E649;
        assert_eq!(crate::nid::name(STRCMP), "strcmp");
        assert_eq!(crate::nid::name(STRNCMP), "strncmp");
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        let mut b = vec![0xEEu8; 0x400];
        b[0x100..0x104].copy_from_slice(b"abc\x00");
        b[0x110..0x114].copy_from_slice(b"abd\x00");
        b[0x120..0x124].copy_from_slice(b"ab\x00x");
        b[0x130] = 0;
        b[0x140..0x142].copy_from_slice(b"a\x00");
        b[0x150..0x152].copy_from_slice(b"\xff\x00");
        b[0x160..0x164].copy_from_slice(b"a\x00z\x00");
        b[0x170..0x174].copy_from_slice(b"a\x00y\x00");
        let before = b.clone();
        let mut run = |b: &mut [u8], nid: u32, args: [u32; 3]| {
            let mut regs = [0u32; REG_COUNT];
            regs[..3].copy_from_slice(&args);
            regs[13] = 0x3F0;
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(b);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let out = super::super::super::dispatch(0, nid, &mut ctx, &mut st);
            assert!(
                matches!(out, SvcOutcome::Continue),
                "{nid:#010x} must dispatch, not stop the run"
            );
            regs[0] as i32
        };
        assert_eq!(run(&mut b, STRCMP, [0x100, 0x100, 0]), 0, "equal");
        assert!(run(&mut b, STRCMP, [0x100, 0x110, 0]) < 0, "c before d");
        assert!(run(&mut b, STRCMP, [0x110, 0x100, 0]) > 0, "d after c");
        assert!(run(&mut b, STRCMP, [0x120, 0x100, 0]) < 0, "prefix first");
        assert!(run(&mut b, STRCMP, [0x100, 0x120, 0]) > 0, "longer after");
        assert_eq!(run(&mut b, STRCMP, [0x130, 0x130, 0]), 0, "empty");
        assert!(run(&mut b, STRCMP, [0x130, 0x140, 0]) < 0, "empty first");
        assert!(run(&mut b, STRCMP, [0x150, 0x140, 0]) > 0, "unsigned");
        assert_eq!(run(&mut b, STRCMP, [0x160, 0x170, 0]), 0, "past end");
        assert_eq!(run(&mut b, STRNCMP, [0x100, 0x100, 4]), 0, "equal");
        assert_eq!(run(&mut b, STRNCMP, [0x100, 0x110, 2]), 0, "past len");
        assert!(run(&mut b, STRNCMP, [0x100, 0x110, 3]) < 0, "c before d");
        assert!(run(&mut b, STRNCMP, [0x110, 0x100, 3]) > 0, "d after c");
        assert_eq!(run(&mut b, STRNCMP, [0x100, 0x110, 0]), 0, "zero len");
        assert!(run(&mut b, STRNCMP, [0x120, 0x100, 3]) < 0, "prefix first");
        assert!(run(&mut b, STRNCMP, [0x100, 0x120, 3]) > 0, "longer after");
        assert_eq!(run(&mut b, STRNCMP, [0x130, 0x130, 1]), 0, "empty");
        assert!(run(&mut b, STRNCMP, [0x130, 0x140, 1]) < 0, "empty first");
        assert!(run(&mut b, STRNCMP, [0x150, 0x140, 1]) > 0, "unsigned");
        assert_eq!(run(&mut b, STRNCMP, [0x160, 0x170, 4]), 0, "past end");
        assert_eq!(b, before, "nothing is written");
    }
}

#[cfg(test)]
mod sysmem_strchr_tests {
    use super::*;
    use crate::world::DeterministicWorld;
    use crate::{SliceMemory, VFP_ARG_COUNT};
    use crate::REG_COUNT;

    /// The SceSysmem plain `strchr` and `memchr` exports,
    /// dispatched by their raw NIDs: the first occurrence
    /// of the byte, converted to a character, or NULL;
    /// `strchr` stops at the terminator, which is itself
    /// searchable, and `memchr` searches at most the given
    /// number of raw bytes, terminators included. Nothing
    /// is written.
    #[test]
    fn sysmem_strchr_and_memchr_find_first_byte() {
        const STRCHR: u32 = 0x3846_3759;
        const MEMCHR: u32 = 0x60DA_EA30;
        assert_eq!(crate::nid::name(STRCHR), "strchr");
        assert_eq!(crate::nid::name(MEMCHR), "memchr");
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        let mut b = vec![0xEEu8; 0x400];
        b[0x100..0x107].copy_from_slice(b"abca\x00zz");
        b[0x110] = 0;
        b[0x120..0x124].copy_from_slice(b"\x00a\x00b");
        b[0x130..0x134].copy_from_slice(b"\xffa\xff\x00");
        let before = b.clone();
        let mut r = |b: &mut [u8], nid: u32, args: [u32; 3]| {
            let mut regs = [0u32; REG_COUNT];
            regs[..3].copy_from_slice(&args);
            regs[13] = 0x3F0;
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(b);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let out = super::super::super::dispatch(0, nid, &mut ctx, &mut st);
            assert!(
                matches!(out, SvcOutcome::Continue),
                "{nid:#010x} must dispatch, not stop the run"
            );
            regs[0]
        };
        let (s, m) = (STRCHR, MEMCHR);
        assert_eq!(r(&mut b, s, [0x100, b'a' as u32, 0]), 0x100, "first");
        assert_eq!(r(&mut b, s, [0x100, b'c' as u32, 0]), 0x102, "later");
        assert_eq!(r(&mut b, s, [0x100, b'z' as u32, 0]), 0, "past end");
        assert_eq!(r(&mut b, s, [0x100, b'd' as u32, 0]), 0, "absent");
        assert_eq!(r(&mut b, s, [0x100, 0, 0]), 0x104, "terminator");
        assert_eq!(r(&mut b, s, [0x110, 0, 0]), 0x110, "empty term");
        assert_eq!(r(&mut b, s, [0x110, b'a' as u32, 0]), 0, "empty");
        assert_eq!(r(&mut b, s, [0x120, b'a' as u32, 0]), 0, "term first");
        assert_eq!(r(&mut b, s, [0x130, 0xFF, 0]), 0x130, "high byte");
        assert_eq!(r(&mut b, s, [0x100, 0x162, 0]), 0x101, "char conv");
        assert_eq!(r(&mut b, m, [0x100, b'a' as u32, 7]), 0x100, "first");
        assert_eq!(r(&mut b, m, [0x100, b'z' as u32, 7]), 0x105, "past term");
        assert_eq!(r(&mut b, m, [0x100, b'z' as u32, 5]), 0, "past len");
        assert_eq!(r(&mut b, m, [0x100, b'a' as u32, 0]), 0, "zero len");
        assert_eq!(r(&mut b, m, [0x120, 0, 4]), 0x120, "nul byte");
        assert_eq!(r(&mut b, m, [0x120, b'b' as u32, 4]), 0x123, "raw scan");
        assert_eq!(r(&mut b, m, [0x130, 0xFF, 4]), 0x130, "high byte");
        assert_eq!(r(&mut b, m, [0x100, 0x163, 7]), 0x102, "char conv");
        assert_eq!(b, before, "nothing is written");
    }
}

#[cfg(test)]
mod sysmem_strstr_tests {
    use super::*;
    use crate::world::DeterministicWorld;
    use crate::{SliceMemory, VFP_ARG_COUNT};
    use crate::REG_COUNT;

    /// The SceSysmem plain `strstr` and `strncpy` exports,
    /// dispatched by their raw NIDs: `strstr` answers the
    /// first occurrence of the needle string in the
    /// haystack, an empty needle matching at once, or
    /// NULL, writing nothing; `strncpy` copies at most
    /// the given number of bytes, zero-filling the rest
    /// when the source is shorter, adding no terminator
    /// when it is not, and answers the destination.
    #[test]
    fn sysmem_strstr_and_strncpy_find_and_copy() {
        const STRSTR: u32 = 0x1304_A69D;
        const STRNCPY: u32 = 0x6D28_6146;
        assert_eq!(crate::nid::name(STRSTR), "strstr");
        assert_eq!(crate::nid::name(STRNCPY), "strncpy");
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        let mut b = vec![0xEEu8; 0x400];
        b[0x100..0x108].copy_from_slice(b"abcabc\x00z");
        b[0x110..0x113].copy_from_slice(b"bc\x00");
        b[0x118..0x11C].copy_from_slice(b"abc\x00");
        b[0x120] = 0;
        b[0x128..0x12D].copy_from_slice(b"abcd\x00");
        b[0x130..0x134].copy_from_slice(b"\xffa\xff\x00");
        b[0x138..0x13B].copy_from_slice(b"a\xff\x00");
        b[0x180..0x188].copy_from_slice(b"hi\x00junk\x00");
        b[0x190..0x197].copy_from_slice(b"abcdef\x00");
        b[0x1A0] = 0;
        let before = b.clone();
        let mut run = |b: &mut [u8], nid: u32, args: [u32; 3]| {
            let mut regs = [0u32; REG_COUNT];
            regs[..3].copy_from_slice(&args);
            regs[13] = 0x3F0;
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(b);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let out = super::super::super::dispatch(0, nid, &mut ctx, &mut st);
            assert!(
                matches!(out, SvcOutcome::Continue),
                "{nid:#010x} must dispatch, not stop the run"
            );
            regs[0]
        };
        assert_eq!(run(&mut b, STRSTR, [0x100, 0x110, 0]), 0x101, "first bc");
        assert_eq!(run(&mut b, STRSTR, [0x100, 0x118, 0]), 0x100, "first abc");
        assert_eq!(run(&mut b, STRSTR, [0x100, 0x128, 0]), 0, "absent abcd");
        assert_eq!(run(&mut b, STRSTR, [0x100, 0x120, 0]), 0x100, "empty ndl");
        assert_eq!(run(&mut b, STRSTR, [0x120, 0x120, 0]), 0x120, "both empty");
        assert_eq!(run(&mut b, STRSTR, [0x120, 0x110, 0]), 0, "empty haystack");
        assert_eq!(run(&mut b, STRSTR, [0x118, 0x128, 0]), 0, "needle longer");
        assert_eq!(run(&mut b, STRSTR, [0x118, 0x118, 0]), 0x118, "whole");
        assert_eq!(run(&mut b, STRSTR, [0x130, 0x138, 0]), 0x131, "high byte");
        assert_eq!(b, before, "strstr writes nothing");
        assert_eq!(run(&mut b, STRNCPY, [0x140, 0x180, 5]), 0x140, "dst answer");
        assert_eq!(&b[0x140..0x146], b"hi\x00\x00\x00\xEE", "zero fill");
        assert_eq!(run(&mut b, STRNCPY, [0x150, 0x190, 3]), 0x150, "dst answer");
        assert_eq!(&b[0x150..0x154], b"abc\xEE", "no terminator added");
        assert_eq!(run(&mut b, STRNCPY, [0x160, 0x180, 0]), 0x160, "zero len");
        assert_eq!(&b[0x160..0x164], b"\xEE\xEE\xEE\xEE", "nothing written");
        assert_eq!(run(&mut b, STRNCPY, [0x168, 0x1A0, 4]), 0x168, "empty src");
        assert_eq!(&b[0x168..0x16D], b"\x00\x00\x00\x00\xEE", "all zero fill");
        assert_eq!(run(&mut b, STRNCPY, [0x170, 0x180, 3]), 0x170, "exact fit");
        assert_eq!(&b[0x170..0x174], b"hi\x00\xEE", "terminator in length");
        assert_eq!(&b[0x180..0x188], b"hi\x00junk\x00", "source unchanged");
    }
}

#[cfg(test)]
mod sysmem_memcpy_tests {
    use super::*;
    use crate::world::DeterministicWorld;
    use crate::{SliceMemory, VFP_ARG_COUNT};
    use crate::REG_COUNT;

    /// The SceSysmem plain `memcpy` and `memmove` exports,
    /// dispatched by their raw NIDs: each copies exactly
    /// the given number of bytes and answers the
    /// destination; `memmove` copies as if through a
    /// temporary, so overlapping ranges in either
    /// direction keep the source bytes as they were.
    #[test]
    fn sysmem_memcpy_and_memmove_copy_bytes() {
        const MEMCPY: u32 = 0x40C8_8316;
        const MEMMOVE: u32 = 0x6CC9_C1A1;
        assert_eq!(crate::nid::name(MEMCPY), "memcpy");
        assert_eq!(crate::nid::name(MEMMOVE), "memmove");
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        let mut b = vec![0xEEu8; 0x400];
        b[0x100..0x108].copy_from_slice(b"ab\x00\xffcd\x00z");
        b[0x180..0x188].copy_from_slice(b"abcdefgh");
        let mut run = |b: &mut [u8], nid: u32, args: [u32; 3]| {
            let mut regs = [0u32; REG_COUNT];
            regs[..3].copy_from_slice(&args);
            regs[13] = 0x3F0;
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(b);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let out = super::super::super::dispatch(0, nid, &mut ctx, &mut st);
            assert!(
                matches!(out, SvcOutcome::Continue),
                "{nid:#010x} must dispatch, not stop the run"
            );
            regs[0]
        };
        assert_eq!(run(&mut b, MEMCPY, [0x140, 0x100, 8]), 0x140, "dst answer");
        assert_eq!(&b[0x140..0x149], b"ab\x00\xffcd\x00z\xEE", "exact bytes");
        assert_eq!(&b[0x100..0x108], b"ab\x00\xffcd\x00z", "source unchanged");
        assert_eq!(run(&mut b, MEMCPY, [0x150, 0x100, 0]), 0x150, "zero len");
        assert_eq!(&b[0x150..0x154], b"\xEE\xEE\xEE\xEE", "nothing written");
        assert_eq!(run(&mut b, MEMCPY, [0x100, 0x100, 8]), 0x100, "self copy");
        assert_eq!(&b[0x100..0x108], b"ab\x00\xffcd\x00z", "self copy keeps bytes");
        assert_eq!(run(&mut b, MEMCPY, [0x160, 0x100, 1]), 0x160, "one byte");
        assert_eq!(&b[0x160..0x163], b"a\xEE\xEE", "one byte only");
        assert_eq!(run(&mut b, MEMMOVE, [0x1A0, 0x100, 8]), 0x1A0, "dst answer");
        assert_eq!(&b[0x1A0..0x1A9], b"ab\x00\xffcd\x00z\xEE", "exact bytes");
        assert_eq!(run(&mut b, MEMMOVE, [0x1B0, 0x100, 0]), 0x1B0, "zero len");
        assert_eq!(&b[0x1B0..0x1B4], b"\xEE\xEE\xEE\xEE", "nothing written");
        // Overlap with the destination above the source.
        assert_eq!(run(&mut b, MEMMOVE, [0x182, 0x180, 6]), 0x182, "shift right");
        assert_eq!(&b[0x180..0x189], b"ababcdef\xEE", "as if through a temporary");
        // Overlap with the destination below the source.
        assert_eq!(run(&mut b, MEMMOVE, [0x180, 0x182, 6]), 0x180, "shift left");
        assert_eq!(&b[0x180..0x189], b"abcdefef\xEE", "as if through a temporary");
        assert_eq!(run(&mut b, MEMMOVE, [0x180, 0x180, 8]), 0x180, "self move");
        assert_eq!(&b[0x180..0x188], b"abcdefef", "self move keeps bytes");
    }
}

#[cfg(test)]
mod sysmem_memset_tests {
    use super::*;
    use crate::world::DeterministicWorld;
    use crate::{SliceMemory, VFP_ARG_COUNT};
    use crate::REG_COUNT;

    /// The SceSysmem plain `memset` and `memcmp` exports,
    /// dispatched by their raw NIDs: `memset` fills exactly
    /// the given number of bytes with the low byte of its
    /// character argument and answers the destination;
    /// `memcmp` answers zero for equal ranges and the sign
    /// of the first differing byte, compared as unsigned
    /// char, otherwise, comparing at most the given number
    /// of bytes and writing nothing.
    #[test]
    fn sysmem_memset_and_memcmp_fill_and_compare() {
        const MEMSET: u32 = 0x0AB9_BF5C;
        const MEMCMP: u32 = 0xF939_E83D;
        assert_eq!(crate::nid::name(MEMSET), "memset");
        assert_eq!(crate::nid::name(MEMCMP), "memcmp");
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        let mut b = vec![0xEEu8; 0x400];
        b[0x100..0x108].copy_from_slice(b"ab\x00\xffcd\x00z");
        b[0x110..0x118].copy_from_slice(b"ab\x00\xffcd\x00z");
        b[0x120..0x128].copy_from_slice(b"ab\x00\x01cd\x00z");
        b[0x130..0x138].copy_from_slice(b"ab\x00\xffce\x00a");
        let mut run = |b: &mut [u8], nid: u32, args: [u32; 3]| {
            let mut regs = [0u32; REG_COUNT];
            regs[..3].copy_from_slice(&args);
            regs[13] = 0x3F0;
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(b);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let out = super::super::super::dispatch(0, nid, &mut ctx, &mut st);
            assert!(
                matches!(out, SvcOutcome::Continue),
                "{nid:#010x} must dispatch, not stop the run"
            );
            regs[0]
        };
        assert_eq!(run(&mut b, MEMSET, [0x140, 0x41, 8]), 0x140, "dst answer");
        assert_eq!(&b[0x140..0x149], b"AAAAAAAA\xEE", "exact fill");
        assert_eq!(run(&mut b, MEMSET, [0x150, 0x41, 0]), 0x150, "zero len");
        assert_eq!(&b[0x150..0x154], b"\xEE\xEE\xEE\xEE", "nothing written");
        assert_eq!(run(&mut b, MEMSET, [0x160, 0x1AB, 4]), 0x160, "dst answer");
        assert_eq!(&b[0x160..0x165], b"\xAB\xAB\xAB\xAB\xEE", "low byte only");
        assert_eq!(run(&mut b, MEMSET, [0x170, 0xFFFF_FFFF, 3]), 0x170, "dst");
        assert_eq!(&b[0x170..0x174], b"\xFF\xFF\xFF\xEE", "minus one fills ff");
        assert_eq!(run(&mut b, MEMSET, [0x180, 0x100, 3]), 0x180, "dst answer");
        assert_eq!(&b[0x180..0x184], b"\x00\x00\x00\xEE", "wraps to zero");
        assert_eq!(run(&mut b, MEMSET, [0x190, 0x42, 1]), 0x190, "one byte");
        assert_eq!(&b[0x190..0x193], b"B\xEE\xEE", "one byte only");
        let before = b.clone();
        let cmp =
            |b: &mut [u8], args: [u32; 3], run: &mut dyn FnMut(&mut [u8], u32, [u32; 3]) -> u32| {
                run(b, MEMCMP, args) as i32
            };
        assert_eq!(cmp(&mut b, [0x100, 0x110, 8], &mut run), 0, "equal");
        assert_eq!(cmp(&mut b, [0x100, 0x100, 8], &mut run), 0, "self equal");
        assert!(cmp(&mut b, [0x100, 0x120, 8], &mut run) > 0, "unsigned ff");
        assert!(cmp(&mut b, [0x120, 0x100, 8], &mut run) < 0, "unsigned 01");
        assert_eq!(cmp(&mut b, [0x100, 0x120, 3], &mut run), 0, "past len");
        assert_eq!(cmp(&mut b, [0x100, 0x120, 0], &mut run), 0, "zero len");
        assert!(cmp(&mut b, [0x100, 0x130, 8], &mut run) < 0, "first diff");
        assert!(
            cmp(&mut b, [0x130, 0x100, 8], &mut run) > 0,
            "first diff rev"
        );
        assert_eq!(cmp(&mut b, [0x100, 0x130, 5], &mut run), 0, "diff past len");
        assert_eq!(b, before, "nothing is written");
    }
}

#[cfg(test)]
mod paf_memory_tests {
    use super::*;
    use crate::world::DeterministicWorld;
    use crate::{SliceMemory, VFP_ARG_COUNT};
    use crate::REG_COUNT;

    /// The ScePaf plain memory forms, dispatched by their
    /// raw NIDs: `sce_paf_memcpy` and `sce_paf_memmove`
    /// copy exactly the given number of bytes and answer
    /// the destination, with `memmove` copying as if
    /// through a temporary; `sce_paf_memset` fills exactly
    /// the given number of bytes with the low byte of its
    /// character argument and answers the destination;
    /// `sce_paf_memcmp` answers zero for equal ranges and
    /// the sign of the first differing byte, compared as
    /// unsigned char, otherwise, writing nothing.
    #[test]
    fn paf_memory_forms_copy_fill_and_compare() {
        const MEMCPY: u32 = 0x2C5B_6F9C;
        const MEMMOVE: u32 = 0x0156_6828;
        const MEMSET: u32 = 0xE148_AF94;
        const MEMCMP: u32 = 0x79DF_A2A2;
        assert_eq!(crate::nid::name(MEMCPY), "sce_paf_memcpy");
        assert_eq!(crate::nid::name(MEMMOVE), "sce_paf_memmove");
        assert_eq!(crate::nid::name(MEMSET), "sce_paf_memset");
        assert_eq!(crate::nid::name(MEMCMP), "sce_paf_memcmp");
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        let mut b = vec![0xEEu8; 0x400];
        b[0x100..0x108].copy_from_slice(b"ab\x00\xffcd\x00z");
        b[0x110..0x118].copy_from_slice(b"ab\x00\xffcd\x00z");
        b[0x120..0x128].copy_from_slice(b"ab\x00\x01cd\x00z");
        b[0x180..0x188].copy_from_slice(b"abcdefgh");
        let mut run = |b: &mut [u8], nid: u32, args: [u32; 3]| {
            let mut regs = [0u32; REG_COUNT];
            regs[..3].copy_from_slice(&args);
            regs[13] = 0x3F0;
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(b);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let out = super::super::super::dispatch(0, nid, &mut ctx, &mut st);
            assert!(
                matches!(out, SvcOutcome::Continue),
                "{nid:#010x} must dispatch, not stop the run"
            );
            regs[0]
        };
        assert_eq!(run(&mut b, MEMCPY, [0x140, 0x100, 8]), 0x140, "dst answer");
        assert_eq!(&b[0x140..0x149], b"ab\x00\xffcd\x00z\xEE", "exact bytes");
        assert_eq!(&b[0x100..0x108], b"ab\x00\xffcd\x00z", "source unchanged");
        assert_eq!(run(&mut b, MEMCPY, [0x150, 0x100, 0]), 0x150, "zero len");
        assert_eq!(&b[0x150..0x154], b"\xEE\xEE\xEE\xEE", "nothing written");
        assert_eq!(run(&mut b, MEMMOVE, [0x1A0, 0x100, 8]), 0x1A0, "dst answer");
        assert_eq!(&b[0x1A0..0x1A9], b"ab\x00\xffcd\x00z\xEE", "exact bytes");
        assert_eq!(run(&mut b, MEMMOVE, [0x182, 0x180, 6]), 0x182, "shift right");
        assert_eq!(&b[0x180..0x189], b"ababcdef\xEE", "as if through a temporary");
        assert_eq!(run(&mut b, MEMMOVE, [0x180, 0x182, 6]), 0x180, "shift left");
        assert_eq!(&b[0x180..0x189], b"abcdefef\xEE", "as if through a temporary");
        assert_eq!(run(&mut b, MEMSET, [0x1C0, 0x41, 8]), 0x1C0, "dst answer");
        assert_eq!(&b[0x1C0..0x1C9], b"AAAAAAAA\xEE", "exact fill");
        assert_eq!(run(&mut b, MEMSET, [0x1D0, 0x41, 0]), 0x1D0, "zero len");
        assert_eq!(&b[0x1D0..0x1D4], b"\xEE\xEE\xEE\xEE", "nothing written");
        assert_eq!(run(&mut b, MEMSET, [0x1E0, 0x1AB, 4]), 0x1E0, "dst answer");
        assert_eq!(&b[0x1E0..0x1E5], b"\xAB\xAB\xAB\xAB\xEE", "low byte only");
        let before = b.clone();
        assert_eq!(run(&mut b, MEMCMP, [0x100, 0x110, 8]) as i32, 0, "equal");
        assert!((run(&mut b, MEMCMP, [0x100, 0x120, 8]) as i32) > 0, "unsigned ff");
        assert!((run(&mut b, MEMCMP, [0x120, 0x100, 8]) as i32) < 0, "unsigned 01");
        assert_eq!(run(&mut b, MEMCMP, [0x100, 0x120, 3]) as i32, 0, "past len");
        assert_eq!(run(&mut b, MEMCMP, [0x100, 0x120, 0]) as i32, 0, "zero len");
        assert_eq!(b, before, "nothing is written");
    }
}

#[cfg(test)]
mod paf_bsd_tests {
    use super::*;
    use crate::world::DeterministicWorld;
    use crate::{SliceMemory, VFP_ARG_COUNT};
    use crate::REG_COUNT;

    /// The ScePaf BSD memory trio, dispatched by their
    /// raw NIDs: `sce_paf_bcmp` answers zero for equal
    /// ranges and nonzero otherwise, writing nothing;
    /// `sce_paf_bcopy` copies exactly the given number
    /// of bytes to the destination as if through a
    /// temporary and answers it; `sce_paf_bzero` zeroes
    /// exactly the given number of bytes and answers
    /// the destination.
    #[test]
    fn paf_bsd_trio_compares_copies_and_zeroes() {
        const BCMP: u32 = 0x1076_722F;
        const BCOPY: u32 = 0x44C0_825D;
        const BZERO: u32 = 0xD214_42B4;
        assert_eq!(crate::nid::name(BCMP), "sce_paf_bcmp");
        assert_eq!(crate::nid::name(BCOPY), "sce_paf_bcopy");
        assert_eq!(crate::nid::name(BZERO), "sce_paf_bzero");
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        let mut b = vec![0xEEu8; 0x400];
        b[0x100..0x108].copy_from_slice(b"ab\x00\xffcd\x00z");
        b[0x110..0x118].copy_from_slice(b"ab\x00\xffcd\x00z");
        b[0x120..0x128].copy_from_slice(b"ab\x00\x01cd\x00z");
        b[0x180..0x188].copy_from_slice(b"abcdefgh");
        let mut run = |b: &mut [u8], nid: u32, args: [u32; 3]| {
            let mut regs = [0u32; REG_COUNT];
            regs[..3].copy_from_slice(&args);
            regs[13] = 0x3F0;
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(b);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let out = super::super::super::dispatch(0, nid, &mut ctx, &mut st);
            assert!(
                matches!(out, SvcOutcome::Continue),
                "{nid:#010x} must dispatch, not stop the run"
            );
            regs[0]
        };
        let before = b.clone();
        assert_eq!(run(&mut b, BCMP, [0x100, 0x110, 8]) as i32, 0, "equal");
        assert_ne!(run(&mut b, BCMP, [0x100, 0x120, 8]) as i32, 0, "differ");
        assert_ne!(run(&mut b, BCMP, [0x120, 0x100, 8]) as i32, 0, "differ rev");
        assert_eq!(run(&mut b, BCMP, [0x100, 0x120, 3]) as i32, 0, "past len");
        assert_eq!(run(&mut b, BCMP, [0x100, 0x120, 0]) as i32, 0, "zero len");
        assert_eq!(b, before, "nothing is written");
        assert_eq!(run(&mut b, BCOPY, [0x140, 0x100, 8]), 0x140, "dst answer");
        assert_eq!(&b[0x140..0x149], b"ab\x00\xffcd\x00z\xEE", "exact bytes");
        assert_eq!(&b[0x100..0x108], b"ab\x00\xffcd\x00z", "source unchanged");
        assert_eq!(run(&mut b, BCOPY, [0x150, 0x100, 0]), 0x150, "zero len");
        assert_eq!(&b[0x150..0x154], b"\xEE\xEE\xEE\xEE", "nothing written");
        assert_eq!(run(&mut b, BCOPY, [0x182, 0x180, 6]), 0x182, "shift right");
        assert_eq!(&b[0x180..0x189], b"ababcdef\xEE", "as if through a temporary");
        assert_eq!(run(&mut b, BCOPY, [0x180, 0x182, 6]), 0x180, "shift left");
        assert_eq!(&b[0x180..0x189], b"abcdefef\xEE", "as if through a temporary");
        assert_eq!(run(&mut b, BZERO, [0x1C0, 8, 0]), 0x1C0, "dst answer");
        assert_eq!(&b[0x1C0..0x1C9], b"\x00\x00\x00\x00\x00\x00\x00\x00\xEE", "exact zeroing");
        assert_eq!(run(&mut b, BZERO, [0x1D0, 0, 0]), 0x1D0, "zero len");
        assert_eq!(&b[0x1D0..0x1D4], b"\xEE\xEE\xEE\xEE", "nothing written");
        assert_eq!(run(&mut b, BZERO, [0x1E0, 1, 0]), 0x1E0, "one byte");
        assert_eq!(&b[0x1E0..0x1E3], b"\x00\xEE\xEE", "one byte only");
    }
}

#[cfg(test)]
mod sysmem_snprintf_tests {
    use super::*;
    use crate::world::DeterministicWorld;
    use crate::{SliceMemory, VFP_ARG_COUNT};
    use crate::REG_COUNT;

    /// The SceSysmem plain `snprintf` and `vsnprintf`
    /// exports, dispatched by their raw NIDs: at most
    /// `max - 1` bytes plus a terminator are written and
    /// the answer is the length that would have been
    /// written unbounded, with `vsnprintf` taking its
    /// arguments from the caller's `va_list`.
    #[test]
    fn sysmem_snprintf_and_vsnprintf_format_and_bound() {
        const SNPRINTF: u32 = 0xAE7A_8981;
        const VSNPRINTF: u32 = 0x3DDB_E2E1;
        assert_eq!(crate::nid::name(SNPRINTF), "snprintf");
        assert_eq!(crate::nid::name(VSNPRINTF), "vsnprintf");
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        let mut b = vec![0xEEu8; 0x400];
        b[0x200..0x206].copy_from_slice(b"%s=%d\x00");
        b[0x220..0x223].copy_from_slice(b"hp\x00");
        b[0x230] = 0;
        b[0x240..0x249].copy_from_slice(b"%u %x %%\x00");
        b[0x250..0x255].copy_from_slice(b"%.1f\x00");
        b[0x260..0x263].copy_from_slice(b"%c\x00");
        let words: [(usize, u32); 5] = [
            (0x300, 0x220),
            (0x304, (-7i32) as u32),
            (0x310, 42),
            (0x314, 0xAB),
            (0x340, u32::from(b'A')),
        ];
        for (at, word) in words {
            b[at..at + 4].copy_from_slice(&word.to_le_bytes());
        }
        let bits = 2.5f64.to_bits();
        b[0x324..0x328].copy_from_slice(&0xDEAD_BEEFu32.to_le_bytes());
        b[0x328..0x330].copy_from_slice(&bits.to_le_bytes());
        b[0x330..0x338].copy_from_slice(&bits.to_le_bytes());
        let fmt_area = b[0x200..0x280].to_vec();
        let va_area = b[0x300..0x380].to_vec();
        let mut run = |b: &mut [u8], nid: u32, max: u32, fmt: u32, word3: u32, stack: [u32; 4]| {
            for byte in &mut b[0x100..0x140] {
                *byte = 0xEE;
            }
            for (i, word) in stack.iter().enumerate() {
                b[0x3C0 + i * 4..0x3C4 + i * 4].copy_from_slice(&word.to_le_bytes());
            }
            let mut regs = [0u32; REG_COUNT];
            regs[0] = 0x100;
            regs[1] = max;
            regs[2] = fmt;
            regs[3] = word3;
            regs[13] = 0x3C0;
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(b);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let out = super::super::super::dispatch(0, nid, &mut ctx, &mut st);
            assert!(
                matches!(out, SvcOutcome::Continue),
                "{nid:#010x} must dispatch, not stop the run"
            );
            regs[0] as i32
        };
        let neg = [(-7i32) as u32, 0, 0, 0];
        // snprintf: variadic tail starts at word 3.
        assert_eq!(run(&mut b, SNPRINTF, 32, 0x200, 0x220, neg), 5, "full len");
        assert_eq!(&b[0x100..0x106], b"hp=-7\x00", "formatted bytes");
        assert_eq!(b[0x106], 0xEE, "nothing past the terminator");
        assert_eq!(run(&mut b, SNPRINTF, 6, 0x200, 0x220, neg), 5, "exact fit");
        assert_eq!(&b[0x100..0x107], b"hp=-7\x00\xEE", "exact fit bytes");
        assert_eq!(run(&mut b, SNPRINTF, 5, 0x200, 0x220, neg), 5, "one short");
        assert_eq!(&b[0x100..0x106], b"hp=-\x00\xEE", "one short bytes");
        assert_eq!(run(&mut b, SNPRINTF, 1, 0x200, 0x220, neg), 5, "max one");
        assert_eq!(&b[0x100..0x102], b"\x00\xEE", "only the terminator");
        assert_eq!(run(&mut b, SNPRINTF, 0, 0x200, 0x220, neg), 5, "max zero");
        assert!(
            b[0x100..0x140].iter().all(|&x| x == 0xEE),
            "nothing written"
        );
        assert_eq!(run(&mut b, SNPRINTF, 8, 0x230, 0, [0; 4]), 0, "empty fmt");
        assert_eq!(&b[0x100..0x102], b"\x00\xEE", "empty writes terminator");
        assert_eq!(
            run(&mut b, SNPRINTF, 32, 0x240, 42, [0xAB, 0, 0, 0]),
            7,
            "u x pct"
        );
        assert_eq!(&b[0x100..0x108], b"42 ab %\x00", "u x pct bytes");
        assert_eq!(
            run(
                &mut b,
                SNPRINTF,
                32,
                0x250,
                0xDEAD_BEEF,
                [bits as u32, (bits >> 32) as u32, 0, 0]
            ),
            3,
            "double length"
        );
        assert_eq!(&b[0x100..0x104], b"2.5\x00", "double stack slot");
        assert_eq!(
            run(&mut b, SNPRINTF, 32, 0x260, u32::from(b'A'), [0; 4]),
            1,
            "char"
        );
        assert_eq!(&b[0x100..0x102], b"A\x00", "char bytes");
        // vsnprintf: arguments come from the va_list.
        assert_eq!(
            run(&mut b, VSNPRINTF, 32, 0x200, 0x300, [0; 4]),
            5,
            "va full"
        );
        assert_eq!(&b[0x100..0x106], b"hp=-7\x00", "va formatted bytes");
        assert_eq!(b[0x106], 0xEE, "va nothing past terminator");
        assert_eq!(
            run(&mut b, VSNPRINTF, 4, 0x200, 0x300, [0; 4]),
            5,
            "va trunc"
        );
        assert_eq!(&b[0x100..0x105], b"hp=\x00\xEE", "va truncated write");
        assert_eq!(
            run(&mut b, VSNPRINTF, 1, 0x200, 0x300, [0; 4]),
            5,
            "va max one"
        );
        assert_eq!(&b[0x100..0x102], b"\x00\xEE", "va only terminator");
        assert_eq!(
            run(&mut b, VSNPRINTF, 0, 0x200, 0x300, [0; 4]),
            5,
            "va max zero"
        );
        assert!(
            b[0x100..0x140].iter().all(|&x| x == 0xEE),
            "va nothing written"
        );
        assert_eq!(
            run(&mut b, VSNPRINTF, 8, 0x230, 0x300, [0; 4]),
            0,
            "va empty"
        );
        assert_eq!(&b[0x100..0x102], b"\x00\xEE", "va empty terminator");
        assert_eq!(
            run(&mut b, VSNPRINTF, 32, 0x240, 0x310, [0; 4]),
            7,
            "va u x pct"
        );
        assert_eq!(&b[0x100..0x108], b"42 ab %\x00", "va u x pct bytes");
        assert_eq!(
            run(&mut b, VSNPRINTF, 32, 0x250, 0x324, [0; 4]),
            3,
            "va double pad"
        );
        assert_eq!(&b[0x100..0x104], b"2.5\x00", "va double aligned");
        assert_eq!(
            run(&mut b, VSNPRINTF, 32, 0x250, 0x330, [0; 4]),
            3,
            "va double base"
        );
        assert_eq!(&b[0x100..0x104], b"2.5\x00", "va double base bytes");
        assert_eq!(
            run(&mut b, VSNPRINTF, 32, 0x260, 0x340, [0; 4]),
            1,
            "va char"
        );
        assert_eq!(&b[0x100..0x102], b"A\x00", "va char bytes");
        assert_eq!(&b[0x200..0x280], &fmt_area[..], "format area unchanged");
        assert_eq!(&b[0x300..0x380], &va_area[..], "va_list area unchanged");
    }
}

#[cfg(test)]
mod sysmem_strto_tests {
    use super::*;
    use crate::world::DeterministicWorld;
    use crate::{SliceMemory, VFP_ARG_COUNT};
    use crate::REG_COUNT;

    /// The SceSysmem plain `strtol`, `strtoll` and
    /// `strtoul` exports, dispatched by their raw NIDs:
    /// standard parsing with bases, signs and prefixes,
    /// saturation at the 32-bit or 64-bit limits, the
    /// unsigned negative wrap, and `endptr` left at the
    /// first unconverted byte (the string itself when
    /// nothing converts).
    #[test]
    fn sysmem_strtol_strtoll_and_strtoul_parse_and_saturate() {
        const STRTOL: u32 = 0xAB77_C5AA;
        const STRTOLL: u32 = 0x87AA_AFA2;
        const STRTOUL: u32 = 0x4E50_42DA;
        assert_eq!(crate::nid::name(STRTOL), "strtol");
        assert_eq!(crate::nid::name(STRTOLL), "strtoll");
        assert_eq!(crate::nid::name(STRTOUL), "strtoul");
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        let mut b = vec![0xEEu8; 0x800];
        let put = |b: &mut [u8], at: usize, s: &[u8]| {
            b[at..at + s.len()].copy_from_slice(s);
            b[at + s.len()] = 0;
        };
        put(&mut b, 0x100, b"  -0x1Fz");
        put(&mut b, 0x140, b"2147483647");
        put(&mut b, 0x180, b"2147483648");
        put(&mut b, 0x1c0, b"-2147483648");
        put(&mut b, 0x200, b"-2147483649");
        put(&mut b, 0x240, b"99999999999999999999999");
        put(&mut b, 0x280, b"010");
        put(&mut b, 0x2c0, b"0x");
        put(&mut b, 0x300, b"xyz");
        put(&mut b, 0x340, b"\t\n+1012");
        put(&mut b, 0x380, b"z");
        put(&mut b, 0x3c0, b"4294967295");
        put(&mut b, 0x400, b"4294967296");
        put(&mut b, 0x440, b"-1");
        put(&mut b, 0x480, b"-2");
        put(&mut b, 0x4c0, b"-4294967296");
        put(&mut b, 0x500, b"-4294967295");
        put(&mut b, 0x540, b"0xffffffff");
        put(&mut b, 0x580, b"-9223372036854775808");
        put(&mut b, 0x5c0, b"9223372036854775808");
        put(&mut b, 0x600, b"  +0X10");
        let src_area = b[0x100..0x640].to_vec();
        let mut run = |b: &mut [u8], nid: u32, args: [u32; 3]| {
            let mut regs = [0u32; REG_COUNT];
            regs[..3].copy_from_slice(&args);
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(b);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let outcome = super::super::super::dispatch(0, nid, &mut ctx, &mut st);
            assert!(matches!(outcome, SvcOutcome::Continue), "{nid:#010x}");
            [ctx.regs[0], ctx.regs[1]]
        };
        let end = |b: &[u8]| u32::from_le_bytes(b[0x700..0x704].try_into().unwrap());
        // strtol: 32-bit long, saturation both ways.
        assert_eq!(run(&mut b, STRTOL, [0x100, 0x700, 0])[0], (-31i32) as u32);
        assert_eq!(end(&b), 0x107);
        assert_eq!(run(&mut b, STRTOL, [0x140, 0x700, 10])[0], i32::MAX as u32);
        assert_eq!(end(&b), 0x14a);
        assert_eq!(run(&mut b, STRTOL, [0x180, 0x700, 10])[0], i32::MAX as u32);
        assert_eq!(end(&b), 0x18a);
        assert_eq!(run(&mut b, STRTOL, [0x1c0, 0x700, 10])[0], i32::MIN as u32);
        assert_eq!(run(&mut b, STRTOL, [0x200, 0x700, 10])[0], i32::MIN as u32);
        assert_eq!(end(&b), 0x20b);
        assert_eq!(run(&mut b, STRTOL, [0x240, 0x700, 10])[0], i32::MAX as u32);
        assert_eq!(end(&b), 0x257);
        assert_eq!(run(&mut b, STRTOL, [0x280, 0, 0])[0], 8);
        assert_eq!(run(&mut b, STRTOL, [0x2c0, 0x700, 0])[0], 0);
        assert_eq!(end(&b), 0x2c1);
        assert_eq!(run(&mut b, STRTOL, [0x300, 0x700, 10])[0], 0);
        assert_eq!(end(&b), 0x300);
        assert_eq!(run(&mut b, STRTOL, [0x340, 0x700, 2])[0], 5);
        assert_eq!(end(&b), 0x346);
        assert_eq!(run(&mut b, STRTOL, [0x380, 0x700, 36])[0], 35);
        assert_eq!(run(&mut b, STRTOL, [0x280, 0x700, 1])[0], 0);
        assert_eq!(end(&b), 0x280);
        assert_eq!(run(&mut b, STRTOL, [0x280, 0x700, 37])[0], 0);
        assert_eq!(end(&b), 0x280);
        // strtoul: 32-bit unsigned long, negative wraps,
        // magnitude past the range saturates.
        assert_eq!(run(&mut b, STRTOUL, [0x3c0, 0x700, 10])[0], u32::MAX);
        assert_eq!(end(&b), 0x3ca);
        assert_eq!(run(&mut b, STRTOUL, [0x400, 0x700, 10])[0], u32::MAX);
        assert_eq!(run(&mut b, STRTOUL, [0x440, 0x700, 10])[0], u32::MAX);
        assert_eq!(end(&b), 0x442);
        assert_eq!(run(&mut b, STRTOUL, [0x480, 0x700, 10])[0], 0xFFFF_FFFE);
        assert_eq!(run(&mut b, STRTOUL, [0x4c0, 0x700, 10])[0], u32::MAX);
        assert_eq!(end(&b), 0x4cb);
        assert_eq!(run(&mut b, STRTOUL, [0x500, 0x700, 10])[0], 1);
        assert_eq!(run(&mut b, STRTOUL, [0x540, 0, 0])[0], u32::MAX);
        assert_eq!(run(&mut b, STRTOUL, [0x300, 0x700, 10])[0], 0);
        assert_eq!(end(&b), 0x300);
        assert_eq!(run(&mut b, STRTOUL, [0x280, 0x700, 1])[0], 0);
        assert_eq!(end(&b), 0x280);
        // strtoll: the 64-bit answer in r0:r1.
        assert_eq!(run(&mut b, STRTOLL, [0x580, 0x700, 10]), [0, 0x8000_0000]);
        assert_eq!(end(&b), 0x594);
        assert_eq!(
            run(&mut b, STRTOLL, [0x5c0, 0x700, 10]),
            [u32::MAX, 0x7FFF_FFFF]
        );
        assert_eq!(run(&mut b, STRTOLL, [0x600, 0x700, 16]), [16, 0]);
        assert_eq!(end(&b), 0x607);
        assert_eq!(&b[0x100..0x640], &src_area[..], "source area unchanged");
    }
}

#[cfg(test)]
mod sysmem_ctype_tests {
    use super::*;
    use crate::world::DeterministicWorld;
    use crate::{SliceMemory, VFP_ARG_COUNT};
    use crate::REG_COUNT;

    /// The SceSysmem plain `look_ctype_table`, `tolower`
    /// and `toupper` exports, dispatched by their raw
    /// NIDs: the class table answers the published
    /// SceCTypeFlag bits for ASCII and 0 outside it, and
    /// the case pair converts ASCII letters and answers
    /// every other int unchanged, EOF included.
    #[test]
    fn sysmem_ctype_and_case_exports_classify_and_convert() {
        const LOOK_CTYPE_TABLE: u32 = 0xCDF7_F155;
        const TOLOWER: u32 = 0x0021_DAF9;
        const TOUPPER: u32 = 0xA685_DCB1;
        assert_eq!(crate::nid::name(LOOK_CTYPE_TABLE), "look_ctype_table");
        assert_eq!(crate::nid::name(TOLOWER), "tolower");
        assert_eq!(crate::nid::name(TOUPPER), "toupper");
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        let mut b = vec![0xEEu8; 0x400];
        let before = b.clone();
        let mut run = |b: &mut [u8], nid: u32, arg: i32| {
            let mut regs = [0u32; REG_COUNT];
            regs[0] = arg as u32;
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(b);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let outcome = super::super::super::dispatch(0, nid, &mut ctx, &mut st);
            assert!(matches!(outcome, SvcOutcome::Continue), "{nid:#010x}");
            ctx.regs[0] as i32
        };
        for (ch, class) in [
            (0, 0x20),
            (9, 0x08),
            (32, 0x18),
            (33, 0x10),
            (48, 0x04),
            (57, 0x04),
            (65, 0x41),
            (70, 0x41),
            (71, 0x01),
            (90, 0x01),
            (97, 0x42),
            (102, 0x42),
            (103, 0x02),
            (122, 0x02),
            (127, 0x20),
            (128, 0),
            (255, 0),
            (-1, 0),
            (-128, 0),
        ] {
            assert_eq!(run(&mut b, LOOK_CTYPE_TABLE, ch), class, "class {ch}");
        }
        for (ch, lower, upper) in [
            (65, 97, 65),
            (90, 122, 90),
            (97, 97, 65),
            (122, 122, 90),
            (64, 64, 64),
            (91, 91, 91),
            (96, 96, 96),
            (123, 123, 123),
            (48, 48, 48),
            (0, 0, 0),
            (127, 127, 127),
            (128, 128, 128),
            (255, 255, 255),
            (-1, -1, -1),
            (321, 321, 321),
            (353, 353, 353),
        ] {
            assert_eq!(run(&mut b, TOLOWER, ch), lower, "tolower {ch}");
            assert_eq!(run(&mut b, TOUPPER, ch), upper, "toupper {ch}");
        }
        assert_eq!(&b[..], &before[..], "guest memory unchanged");
    }
}
