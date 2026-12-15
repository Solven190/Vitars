//! `SceAudioenc`: the guest's own audio encoder library.
//!
//! The published header (`psp2/audioenc.h`) names one codec type, CELP
//! (`SCE_AUDIOENC_TYPE_CELP`), and the library is brought up per codec
//! type before an encoder is created, exactly as its decoder sibling
//! `SceAudiodec` is. No encoder exists here yet, so the entry points
//! served are the library bring-up and teardown themselves: they
//! validate with the published errors and record whether the CELP
//! library is up, so a repeat bring-up or a teardown of a library
//! that is not up is refused the way hardware refuses it instead of
//! the first call stopping the run.

use crate::hostcall;

/// `SCE_AUDIOENC_TYPE_CELP`, the one codec type `psp2/audioenc.h`
/// publishes.
const TYPE_CELP: u32 = 0x2006;

/// `SCE_AUDIOENC_ERROR_INVALID_TYPE`, for a codec type other than the
/// published CELP type.
const ERROR_INVALID_TYPE: i32 = 0x8086_0001u32 as i32;
/// `SCE_AUDIOENC_ERROR_INVALID_INIT_PARAM`.
const ERROR_INVALID_INIT_PARAM: i32 = 0x8086_0002u32 as i32;
/// `SCE_AUDIOENC_ERROR_ALREADY_INITIALIZED`.
const ERROR_ALREADY_INITIALIZED: i32 = 0x8086_0003u32 as i32;
/// `SCE_AUDIOENC_ERROR_NOT_INITIALIZED`.
const ERROR_NOT_INITIALIZED: i32 = 0x8086_0005u32 as i32;
/// `SCE_AUDIOENC_ERROR_INVALID_PTR`.
const ERROR_INVALID_PTR: i32 = 0x8086_0008u32 as i32;

/// Per-run `SceAudioenc` state.
#[derive(Default)]
pub struct AudioencState {
    /// Codec types `sceAudioencInitLibrary` has brought up. The
    /// library is per-codec, as its decoder sibling's is: a second
    /// bring-up of the same type is the published
    /// already-initialized error, so it is tracked rather than
    /// assumed.
    pub initialised: Vec<u32>,
}

/// int sceAudioencInitLibrary(int codecType,
///     SceAudioencInitParam *pInitParam)
///
/// Brings a codec's encoder library up (`psp2/audioenc.h`). The
/// parameter is a union whose arm is `{ SceSize size; unsigned int
/// totalStreams; }` - the total streams the title will encode, a
/// budget the real library allocates against. Nothing here allocates
/// per stream, so the value is recorded in the log line and not
/// enforced: refusing a request this engine can serve would be
/// inventing a limit, and the error for exceeding the published
/// one-stream CELP maximum is unpublished.
///
/// A NULL parameter is the published invalid-pointer refusal and a
/// `size` of 0 the invalid-init-param refusal, because that field is
/// how the library tells the union's arms apart and a caller that
/// left it unset has not filled the struct in; a codec type other
/// than CELP is the invalid-type refusal, and bringing the CELP
/// library up twice is the already-initialized refusal. The
/// argument-versus-type precedence follows the decoder sibling's
/// bring-up. No encoder exists here yet, so a successful bring-up
/// records the library as up and nothing more.
#[hostcall]
pub(super) fn audioenc_init_library(
    ctx: &mut GuestCtx,
    st: &mut VitaState,
    codec_type: u32,
    p_init_param: Ptr,
) -> i32 {
    if p_init_param.addr() == 0 {
        ERROR_INVALID_PTR
    } else if ctx.read_u32(p_init_param.addr()) == 0 {
        ERROR_INVALID_INIT_PARAM
    } else if codec_type != TYPE_CELP {
        ERROR_INVALID_TYPE
    } else if st.audioenc.initialised.contains(&codec_type) {
        ERROR_ALREADY_INITIALIZED
    } else {
        let (size, total) = (
            ctx.read_u32(p_init_param.addr()),
            ctx.read_u32(p_init_param.addr() + 4),
        );
        st.audioenc.initialised.push(codec_type);
        tracing::info!(
            target: "vitaslop::audio",
            codec_type = format_args!("{codec_type:#x}"), size, total,
            "sceAudioencInitLibrary: the title brought up an encoder library"
        );
        0
    }
}

/// int sceAudioencTermLibrary(unsigned int codecType)
///
/// Tears a codec's encoder library down (`psp2/audioenc.h`), the
/// mirror of the decoder sibling's teardown. Tearing down a library
/// that was never brought up, or one already torn down, is the
/// published not-initialized error, not a no-op: a title that terms
/// twice has a bug and hardware tells it so. A codec type other
/// than CELP was never brought up either, so it answers the same
/// refusal, as the sibling's teardown does. No encoder exists here
/// yet, so a successful teardown only forgets the library, and a
/// later bring-up succeeds again.
#[hostcall]
pub(super) fn audioenc_term_library(
    _ctx: &mut GuestCtx,
    st: &mut VitaState,
    codec_type: u32,
) -> i32 {
    if st.audioenc.initialised.contains(&codec_type) {
        st.audioenc.initialised.retain(|&c| c != codec_type);
        0
    } else {
        ERROR_NOT_INITIALIZED
    }
}

#[cfg(test)]
mod tests {
    use crate::host_calls::VitaState;
    use crate::world::DeterministicWorld;

    /// `sceAudioencInitLibrary`, dispatched by its raw NID: a NULL
    /// init parameter is the published invalid-pointer refusal, a
    /// zero size field the invalid-init-param refusal, and a codec
    /// type other than the one published CELP type the invalid-type
    /// refusal; the CELP type with a filled parameter answers 0,
    /// is recorded, and a repeat answers already-initialized,
    /// writing nothing to guest memory.
    #[test]
    fn init_library_refuses_bad_arguments_and_records_celp() {
        use crate::host_calls::GuestCtx;
        use crate::{SliceMemory, SvcOutcome, VFP_ARG_COUNT};
        use crate::REG_COUNT;

        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        let mut b = vec![0xA5u8; 0x400];
        // SceAudioencInitParam at 0x100: size 8, totalStreams 1.
        b[0x100..0x104].copy_from_slice(&8u32.to_le_bytes());
        b[0x104..0x108].copy_from_slice(&1u32.to_le_bytes());
        // The same parameter with its size field left unset, at 0x110.
        b[0x110..0x114].copy_from_slice(&0u32.to_le_bytes());
        b[0x114..0x118].copy_from_slice(&1u32.to_le_bytes());
        let before = b.clone();
        let run = |st: &mut VitaState, b: &mut [u8], args: [u32; 2]| -> i32 {
            let mut regs = [0u32; REG_COUNT];
            regs[..2].copy_from_slice(&args);
            regs[13] = 0x3F0;
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(b);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let outcome = super::super::dispatch(0, 0x76EE_4DC6, &mut ctx, st);
            assert!(matches!(outcome, SvcOutcome::Continue));
            regs[0] as i32
        };
        assert_eq!(
            run(&mut st, &mut b, [0x2006, 0]),
            0x8086_0008u32 as i32,
            "null init parameter"
        );
        assert_eq!(
            run(&mut st, &mut b, [0x2006, 0x110]),
            0x8086_0002u32 as i32,
            "zero size field"
        );
        assert_eq!(
            run(&mut st, &mut b, [0x2003, 0x100]),
            0x8086_0001u32 as i32,
            "codec type other than CELP"
        );
        assert_eq!(run(&mut st, &mut b, [0x2006, 0x100]), 0, "CELP init");
        assert!(
            st.audioenc.initialised.contains(&0x2006),
            "the CELP library is recorded as up"
        );
        assert_eq!(
            run(&mut st, &mut b, [0x2006, 0x100]),
            0x8086_0003u32 as i32,
            "repeat init"
        );
        assert_eq!(b, before, "guest memory is byte-identical");
    }

    /// `sceAudioencTermLibrary`, dispatched by its raw NID: tearing
    /// down a library that was never brought up, or one already torn
    /// down, is the published not-initialized refusal; tearing down
    /// the brought-up CELP library answers 0, forgets it so a fresh
    /// bring-up succeeds, and writes nothing to guest memory.
    #[test]
    fn term_library_forgets_the_brought_up_celp_library() {
        use crate::host_calls::GuestCtx;
        use crate::{SliceMemory, SvcOutcome, VFP_ARG_COUNT};
        use crate::REG_COUNT;

        assert_eq!(crate::nid::name(0xAB32_D022), "sceAudioencTermLibrary");
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        let mut b = vec![0xA5u8; 0x400];
        b[0x100..0x104].copy_from_slice(&8u32.to_le_bytes());
        b[0x104..0x108].copy_from_slice(&1u32.to_le_bytes());
        let before = b.clone();
        let run = |st: &mut VitaState, b: &mut [u8], nid: u32, args: [u32; 2]| -> i32 {
            let mut regs = [0u32; REG_COUNT];
            regs[..2].copy_from_slice(&args);
            regs[13] = 0x3F0;
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(b);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let outcome = super::super::dispatch(0, nid, &mut ctx, st);
            assert!(matches!(outcome, SvcOutcome::Continue));
            regs[0] as i32
        };
        assert_eq!(
            run(&mut st, &mut b, 0xAB32_D022, [0x2006, 0]),
            0x8086_0005u32 as i32,
            "term before init"
        );
        assert_eq!(
            run(&mut st, &mut b, 0xAB32_D022, [0x2003, 0]),
            0x8086_0005u32 as i32,
            "term of a type never brought up"
        );
        assert_eq!(
            run(&mut st, &mut b, 0x76EE_4DC6, [0x2006, 0x100]),
            0,
            "CELP init"
        );
        assert_eq!(
            run(&mut st, &mut b, 0xAB32_D022, [0x2006, 0]),
            0,
            "CELP term"
        );
        assert!(
            !st.audioenc.initialised.contains(&0x2006),
            "the CELP library is forgotten"
        );
        assert_eq!(
            run(&mut st, &mut b, 0xAB32_D022, [0x2006, 0]),
            0x8086_0005u32 as i32,
            "repeat term"
        );
        assert_eq!(
            run(&mut st, &mut b, 0x76EE_4DC6, [0x2006, 0x100]),
            0,
            "init again after term"
        );
        assert_eq!(b, before, "guest memory is byte-identical");
    }
}
