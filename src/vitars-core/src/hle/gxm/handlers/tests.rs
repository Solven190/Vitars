use super::*;
use crate::capture::ColorSurface;

#[cfg(test)]
mod setter_tests {
    //! The two RUN setters against their handlers: `sceGxmSetViewport` (six VFP argument
    //! floats into six context words) and `sceGxmSetRegionClip` (five core-register/stack
    //! argument words into five context words). The obligation is the store-form one -
    //! the inline form must WRITE what the handler writes, bit for bit, and nothing else -
    //! held here by dispatching the real handler and checking the words against the very
    //! values the emitted form would store.

    use super::*;
    use crate::nid::gxm as g;
    use crate::{DeterministicWorld, SliceMemory, VFP_ARG_COUNT};
    use crate::{REG_COUNT, SP};

    const CTX: u32 = 0x100;
    const STACK: u32 = 0x800;

    /// Dispatch `func_nid` over a zeroed 4 KB guest image with the given registers, VFP
    /// bits and stack words, and hand the memory back.
    fn dispatch_over(
        func_nid: u32,
        regs: &mut [u32; REG_COUNT],
        vfp: &mut [u32; VFP_ARG_COUNT],
        stack: &[u32],
    ) -> Vec<u8> {
        let mut bytes = vec![0u8; 4096];
        regs[SP] = STACK;
        for (i, w) in stack.iter().enumerate() {
            let off = STACK as usize + i * 4;
            bytes[off..off + 4].copy_from_slice(&w.to_le_bytes());
        }
        let mut st = VitaState::new(0, 4096, Box::new(DeterministicWorld::default()));
        let mut mem = SliceMemory(&mut bytes);
        {
            let mut ctx = crate::host_calls::GuestCtx::new(regs, vfp, &mut mem, 0);
            crate::vita::dispatch(crate::nid::lib::SCE_GXM, func_nid, &mut ctx, &mut st);
        }
        bytes
    }

    fn word(bytes: &[u8], addr: u32) -> u32 {
        let a = addr as usize;
        u32::from_le_bytes(bytes[a..a + 4].try_into().expect("4 bytes"))
    }

    /// The viewport handler stores the six argument floats' RAW BITS - a signalling-NaN
    /// pattern included, so a form that round-tripped through a float op would show - and
    /// the inline form claims exactly that run.
    #[test]
    fn set_viewport_stores_the_six_vfp_argument_bit_patterns() {
        let bits: [u32; 6] = [
            0x3f80_0000, // 1.0
            0xbf00_0000, // -0.5
            0x7fa0_0001, // a signalling NaN pattern - bit-exactness or nothing
            0x0000_0001, // a denormal
            0x4479_c000, // 999.0
            0x8000_0000, // -0.0
        ];
        let mut regs = [0u32; REG_COUNT];
        regs[0] = CTX;
        let mut vfp = [0u32; VFP_ARG_COUNT];
        vfp[..6].copy_from_slice(&bits);
        let bytes = dispatch_over(g::SET_VIEWPORT, &mut regs, &mut vfp, &[]);
        for (i, &b) in bits.iter().enumerate() {
            assert_eq!(
                word(&bytes, CTX + gxmctx::off::VIEWPORT + i as u32 * 4),
                b,
                "viewport word {i} must be the raw bits of s{i}"
            );
        }
        assert_eq!(regs[0], 0, "the handler returns success");
    }

    /// The region-clip handler stores its five argument words AS PASSED - the last two off
    /// the guest stack - into the five consecutive words starting at the mode. The
    /// adjacency the run form rests on is asserted, not assumed.
    #[test]
    fn set_region_clip_stores_the_five_argument_words_from_registers_and_stack() {
        assert_eq!(
            gxmctx::off::REGION_CLIP,
            gxmctx::off::REGION_CLIP_MODE + 4,
            "the run form stores mode + bounds as ONE contiguous run"
        );
        // Values wider than any plausible clip bound, so a handler that masked one would
        // disagree with the run form and this test is what would say so.
        let args = [
            0xAAAA_0001u32,
            0xBBBB_0002,
            0xCCCC_0003,
            0xDDDD_0004,
            0xEEEE_0005,
        ];
        let mut regs = [0u32; REG_COUNT];
        regs[0] = CTX;
        regs[1] = args[0]; // mode
        regs[2] = args[1]; // xMin
        regs[3] = args[2]; // yMin
        let mut vfp = [0u32; VFP_ARG_COUNT];
        // xMax and yMax are AAPCS stack arguments.
        let bytes = dispatch_over(g::SET_REGION_CLIP, &mut regs, &mut vfp, &args[3..]);
        for (i, &v) in args.iter().enumerate() {
            assert_eq!(
                word(&bytes, CTX + gxmctx::off::REGION_CLIP_MODE + i as u32 * 4),
                v,
                "region-clip word {i} must be argument {} as passed",
                i + 1
            );
        }
        assert_eq!(regs[0], 0, "the handler returns success");
    }

    /// The depth-bias handler stores its two argument words AS PASSED into two consecutive
    /// context words. Both are SIGNED on the guest side and the handler casts them, so the
    /// values below are chosen NEGATIVE - a form that sign-extended, masked or clamped
    /// either one would disagree with the run form here and nowhere else.
    #[test]
    fn set_front_depth_bias_stores_its_two_argument_words_as_passed() {
        assert_eq!(
            gxmctx::off::FRONT_DEPTH_BIAS_UNITS,
            gxmctx::off::FRONT_DEPTH_BIAS_FACTOR + 4,
            "the run form stores factor + units as ONE contiguous run"
        );
        let args = [(-3i32) as u32, (-129i32) as u32];
        let mut regs = [0u32; REG_COUNT];
        regs[0] = CTX;
        regs[1] = args[0]; // factor
        regs[2] = args[1]; // units
        let mut vfp = [0u32; VFP_ARG_COUNT];
        let bytes = dispatch_over(g::SET_FRONT_DEPTH_BIAS, &mut regs, &mut vfp, &[]);
        for (i, &v) in args.iter().enumerate() {
            assert_eq!(
                word(
                    &bytes,
                    CTX + gxmctx::off::FRONT_DEPTH_BIAS_FACTOR + i as u32 * 4
                ),
                v,
                "depth-bias word {i} must be argument {} as passed",
                i + 1
            );
        }
        assert_eq!(regs[0], 0, "the handler returns success");
    }

    /// The two stencil-func handlers store their six argument words AS PASSED - the last
    /// three off the guest stack - into six consecutive context words. The mask words are
    /// deliberately WIDER than a byte here: the `& 0xff` narrowing lives at the read-back
    /// (`gxmctx::render_state`), so a handler that masked on the store path would disagree
    /// with the run form and this test is what would say so.
    #[test]
    fn the_stencil_funcs_store_their_six_argument_words_as_passed() {
        for (nid, base, name) in [
            (
                g::SET_FRONT_STENCIL_FUNC,
                gxmctx::off::FRONT_STENCIL_FUNC,
                "front",
            ),
            (
                g::SET_BACK_STENCIL_FUNC,
                gxmctx::off::BACK_STENCIL_FUNC,
                "back",
            ),
        ] {
            for k in 1..6 {
                assert_eq!(
                    base + k * 4,
                    [base, base + 4, base + 8, base + 12, base + 16, base + 20][k as usize],
                    "the six {name}-stencil words are ONE contiguous run"
                );
            }
            let args = [
                0xAAAA_0001u32,
                0xBBBB_0002,
                0xCCCC_0003,
                0xDDDD_0004,
                0xEEEE_01FE,
                0xFFFF_02FD,
            ];
            let mut regs = [0u32; REG_COUNT];
            regs[0] = CTX;
            regs[1] = args[0]; // func
            regs[2] = args[1]; // stencilFail
            regs[3] = args[2]; // depthFail
            let mut vfp = [0u32; VFP_ARG_COUNT];
            // depthPass, compareMask and writeMask are AAPCS stack arguments.
            let bytes = dispatch_over(nid, &mut regs, &mut vfp, &args[3..]);
            for (i, &v) in args.iter().enumerate() {
                assert_eq!(
                    word(&bytes, CTX + base + i as u32 * 4),
                    v,
                    "{name}-stencil word {i} must be argument {} as passed",
                    i + 1
                );
            }
            assert_eq!(regs[0], 0, "the handler returns success");
        }
    }

    /// The two depth-stencil force-mode setters against their handlers: an in-place masked
    /// field update of the surface's `zlsControl` word, preserving every other bit. The
    /// argument sweep includes a value with dirty bits outside the mask, so a form that
    /// stored it unmasked - or masked the wrong bit - would show.
    #[test]
    fn the_force_modes_update_their_zls_bit_in_place() {
        for (nid, mask, name) in [
            (
                g::DEPTH_STENCIL_SURFACE_SET_FORCE_LOAD_MODE,
                super::DS_FORCE_LOAD_MASK,
                "load",
            ),
            (
                g::DEPTH_STENCIL_SURFACE_SET_FORCE_STORE_MODE,
                super::DS_FORCE_STORE_MASK,
                "store",
            ),
        ] {
            for value in [0u32, mask, 0xFFFF_FFFF] {
                let before = 0xA5A5_A5A9u32;
                let mut regs = [0u32; REG_COUNT];
                regs[0] = CTX;
                regs[1] = value;
                let mut vfp = [0u32; VFP_ARG_COUNT];
                let mut bytes = vec![0u8; 4096];
                let zls_at = (CTX + super::DS_ZLS_CONTROL) as usize;
                bytes[zls_at..zls_at + 4].copy_from_slice(&before.to_le_bytes());
                let mut st = VitaState::new(0, 4096, Box::new(DeterministicWorld::default()));
                let mut mem = SliceMemory(&mut bytes);
                {
                    let mut ctx = crate::host_calls::GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
                    crate::vita::dispatch(crate::nid::lib::SCE_GXM, nid, &mut ctx, &mut st);
                }
                let after = u32::from_le_bytes(bytes[zls_at..zls_at + 4].try_into().unwrap());
                assert_eq!(
                    after,
                    (before & !mask) | (value & mask),
                    "force-{name} with argument {value:#x} must move ONLY its bit"
                );
                assert_eq!(regs[0], 0, "the handler returns success");
            }
        }
    }

    /// The two uniform-buffer binds, over every index in range and one past the end -
    /// the `SET_VERTEX_STREAM` obligations, held for the two setters that share its shape.
    /// The out-of-range index is the arm the inline form hands BACK to the handler, which
    /// declines to write and reports.
    #[test]
    fn the_uniform_buffer_binds_write_their_slot() {
        for (nid, base, name) in [
            (
                g::SET_VERTEX_UNIFORM_BUFFER,
                gxmctx::off::VERTEX_UNIFORM_BUFFERS,
                "vertex",
            ),
            (
                g::SET_FRAGMENT_UNIFORM_BUFFER,
                gxmctx::off::FRAGMENT_UNIFORM_BUFFERS,
                "fragment",
            ),
        ] {
            const ADDR: u32 = 0xA5A5_1234;
            for index in 0..gxmctx::MAX_UNIFORM_BUFFERS as u32 {
                let mut regs = [0u32; REG_COUNT];
                regs[0] = CTX;
                regs[1] = index;
                regs[2] = ADDR;
                let mut vfp = [0u32; VFP_ARG_COUNT];
                let bytes = dispatch_over(nid, &mut regs, &mut vfp, &[]);
                assert_eq!(
                    word(&bytes, CTX + base + index * 4),
                    ADDR,
                    "{name} uniform buffer {index}"
                );
            }
            let past = gxmctx::MAX_UNIFORM_BUFFERS as u32;
            let mut regs = [0u32; REG_COUNT];
            regs[0] = CTX;
            regs[1] = past;
            regs[2] = ADDR;
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let bytes = dispatch_over(nid, &mut regs, &mut vfp, &[]);
            assert_eq!(
                word(&bytes, CTX + base + past * 4),
                0,
                "an out-of-range {name} index must write NOTHING, not the word past the array"
            );
        }
    }
}

#[cfg(test)]
mod precomputed_state_binds {
    //! The GUEST-RESIDENT precomputed state (`vita::gxmstate`) against the binds that
    //! apply it - and the inline layout against both, so the emitted form, the host
    //! handler and the state writers cannot disagree about where a fact lives.

    use super::*;
    use crate::nid::gxm as g;
    use crate::vita::gxmstate;
    use crate::{DeterministicWorld, SliceMemory, VFP_ARG_COUNT};
    use crate::REG_COUNT;

    const CTX: u32 = 0x400;
    const VSTATE: u32 = 0x200;
    const FSTATE: u32 = 0x240;
    const COPY: u32 = 0x280;
    const UB: u32 = 0x3000;
    const TEXTURE: u32 = 0x3800;

    struct Rig {
        st: VitaState,
        bytes: Vec<u8>,
        regs: [u32; REG_COUNT],
        vfp: [u32; VFP_ARG_COUNT],
    }

    impl Rig {
        fn new() -> Rig {
            // Big enough that `galloc` (whose cursor starts at base + 1 MB) lands inside
            // the slice - the state's arrays block comes from the guest heap.
            let mut r = Rig {
                st: VitaState::new(0, 0x20_0000, Box::new(DeterministicWorld::default())),
                bytes: vec![0u8; 0x20_0000],
                regs: [0u32; REG_COUNT],
                vfp: [0u32; VFP_ARG_COUNT],
            };
            // A context block the binds can write. `gxm_context` is what the handlers use.
            {
                let mut mem = SliceMemory(&mut r.bytes);
                let mut ctx = crate::host_calls::GuestCtx::new(&mut r.regs, &mut r.vfp, &mut mem, 0);
                gxmctx::init(&mut ctx, CTX);
            }
            r.st.adopt_gxm_context(CTX);
            r
        }

        fn call(&mut self, nid: u32, args: &[u32]) {
            self.regs[..4].fill(0);
            for (i, a) in args.iter().enumerate() {
                self.regs[i] = *a;
            }
            let mut mem = SliceMemory(&mut self.bytes);
            let mut ctx = crate::host_calls::GuestCtx::new(&mut self.regs, &mut self.vfp, &mut mem, 0);
            crate::vita::dispatch(crate::nid::lib::SCE_GXM, nid, &mut ctx, &mut self.st);
        }

        fn word(&self, addr: u32) -> u32 {
            let a = addr as usize;
            u32::from_le_bytes(self.bytes[a..a + 4].try_into().expect("4 bytes"))
        }
    }

    /// `sceGxmBeginScene` resets the viewport to the VALID REGION, which is the eight-byte
    /// `{ xMax, yMax }` - not two words past it. With zeros after the region (what a racing
    /// title's campaign map had there) the old sixteen-byte read made a 1x1 viewport.
    #[test]
    fn begin_scene_takes_the_viewport_from_the_eight_byte_valid_region() {
        const REGION: u32 = 0x1000;
        let mut r = Rig::new();
        r.bytes[REGION as usize..REGION as usize + 4].copy_from_slice(&479u32.to_le_bytes());
        r.bytes[REGION as usize + 4..REGION as usize + 8].copy_from_slice(&271u32.to_le_bytes());
        // The words after the struct stay zero.
        r.call(g::BEGIN_SCENE, &[CTX, 0, 0, REGION]);
        let vp: Vec<f32> = (0..6)
            .map(|i| f32::from_bits(r.word(CTX + gxmctx::off::VIEWPORT + i * 4)))
            .collect();
        assert_eq!(vp, [240.0, 240.0, 136.0, -136.0, 0.5, 0.5]);
    }

    /// The swizzled upload's placement must be a PERMUTATION of the destination: every texel of
    /// a `w x w` square lands at a distinct offset and together they cover exactly `[0, w*w)`.
    ///
    /// # Why this is the property worth pinning
    /// A placement that is merely "plausible" collides two texels and leaves a third never
    /// written - which is a scrambled rectangle with holes, and the exact failure the refusal
    /// this replaces existed to avoid. Covering the range exactly is what says the transfer
    /// writes the whole image and writes each texel once. The sizes are the ones a football
    /// title's mip chain actually asks for.
    #[test]
    fn the_swizzled_upload_places_every_texel_exactly_once() {
        for w in [16u32, 32, 64, 128] {
            let (xs, ys) = crate::software_rasterizer::morton_tables(w, w, w, w);
            let mut seen = vec![false; (w * w) as usize];
            for y in 0..w {
                for x in 0..w {
                    let at = (xs[x as usize] + ys[y as usize]) as usize;
                    assert!(
                        at < seen.len(),
                        "{w}x{w}: texel {x},{y} lands outside the image at {at}"
                    );
                    assert!(!seen[at], "{w}x{w}: texel {x},{y} collides at {at}");
                    seen[at] = true;
                    // ...and the table form must be the scalar form, or the writer and the
                    // texture DECODER are addressing two different layouts.
                    assert_eq!(
                        at as u32,
                        crate::software_rasterizer::morton_index(x, y, w, w),
                        "{w}x{w}: the table and scalar swizzles disagree at {x},{y}"
                    );
                }
            }
            assert!(
                seen.iter().all(|&b| b),
                "{w}x{w}: some texel is never written"
            );
        }
    }

    /// The PACKED downscale average must agree with the BYTE one wherever both can express the
    /// same texel - which is what says the packed path is the same operation and not a
    /// near-miss. Eight-bit fields are exactly that overlap.
    #[test]
    fn packed_averaging_agrees_with_the_byte_path_on_eight_bit_fields() {
        let fields: &[(u32, u32)] = &[(0, 8), (8, 8), (16, 8), (24, 8)];
        // A spread of values including the rounding boundaries (sum+2)/4 cares about.
        let samples: [[u8; 4]; 6] = [
            [0, 0, 0, 0],
            [255, 255, 255, 255],
            [1, 2, 3, 4],
            [0, 1, 1, 1],
            [254, 255, 255, 255],
            [7, 200, 13, 91],
        ];
        for a in samples {
            for b in samples {
                // Four texels, each channel taken from a different corner of the two samples.
                let t = [
                    u32::from_le_bytes([a[0], b[1], a[2], b[3]]),
                    u32::from_le_bytes([b[0], a[1], b[2], a[3]]),
                    u32::from_le_bytes([a[3], b[2], a[1], b[0]]),
                    u32::from_le_bytes([b[3], a[2], b[1], a[0]]),
                ];
                let packed = super::average_packed(fields, t).to_le_bytes();
                for c in 0..4 {
                    let sum: u32 = t.iter().map(|v| (v >> (8 * c)) & 0xff).sum();
                    let byte_path = ((sum + 2) / 4) as u8;
                    assert_eq!(
                        packed[c], byte_path,
                        "channel {c} of {t:08x?}: packed {} vs byte {}",
                        packed[c], byte_path
                    );
                }
            }
        }
    }

    /// The SWAR `U4U4U4U4` average is the per-field one, exactly - every nibble value in every
    /// field position, against three fixed partners that exercise each rounding residue.
    #[test]
    fn the_u4x4_swar_average_is_the_per_field_average() {
        let fields = super::transfer_fields(0x0001_0000).expect("U4U4U4U4 has a field table");
        for v in 0..=0xffffu32 {
            let t = [
                v,
                v.rotate_left(4) & 0xffff,
                (v ^ 0x5a3c) & 0xffff,
                (!v) & 0xffff,
            ];
            assert_eq!(
                super::average_u4x4(t),
                super::average_packed(fields, t),
                "{t:04x?}"
            );
        }
    }

    /// The packed formats this engine will now downscale, and their field partitions: every
    /// field set must tile its texel exactly, with no overlap and no gap. A partition that
    /// missed a bit would average three channels and leave the fourth as whatever the first
    /// source texel happened to hold.
    #[test]
    fn every_packed_transfer_format_partitions_its_texel_exactly() {
        for (kind, bpp) in [
            (0x0001_0000u32, 2usize),
            (0x0002_0000, 2),
            (0x0003_0000, 2),
            (0x000d_0000, 4),
        ] {
            let fields = super::transfer_fields(kind).expect("a packed format has fields");
            assert_eq!(
                super::transfer_bpp(kind),
                Some(bpp),
                "{kind:#010x}: the field table and the size table must describe one format"
            );
            let mut covered = 0u32;
            for &(shift, bits) in fields {
                let mask = (((1u64 << bits) - 1) as u32) << shift;
                assert_eq!(covered & mask, 0, "{kind:#010x}: fields overlap at {shift}");
                covered |= mask;
            }
            let want = if bpp == 2 { 0x0000_ffffu32 } else { u32::MAX };
            assert_eq!(covered, want, "{kind:#010x}: fields leave a gap");
        }
    }

    /// The vertex bind: the state's uniform-buffer table lands over the context's SLOT BY
    /// SLOT, an empty slot is left alone, and the record carries the struct's memoised words -
    /// through the real dispatch, over a state built by the real setters.
    ///
    /// # This test used to pin the opposite, and the premise it rested on is refuted
    /// It asserted that a direct binding in a slot the state does not declare must NOT survive
    /// the bind, on the reading that a zero in this table is the guest saying "no buffer". The
    /// table lives in the same host-allocated, host-zeroed arrays block as the fragment
    /// stage's texture array, so a state that never received a `SetAllUniformBuffers` carries
    /// zeros no guest call put there - and copying them erased live bindings, which is the
    /// same defect the fragment side was fixed for. MEASURED on a football title: the draws
    /// whose guest-memory windows are withheld read an EMPTY context table, while a
    /// neighbouring draw reads two real addresses.
    #[test]
    fn vertex_bind_fills_the_slots_the_state_carries_and_leaves_the_rest() {
        let mut r = Rig::new();
        r.call(g::PRECOMPUTED_VERTEX_STATE_INIT, &[VSTATE, 0, 0]);
        assert_eq!(
            r.word(VSTATE + gxmstate::off::MAGIC),
            gxmstate::MAGIC_VERTEX
        );
        let block = r.word(VSTATE + gxmstate::off::BLOCK);
        assert_ne!(
            block, 0,
            "Init attaches an arrays block from the guest heap"
        );
        r.call(
            g::PRECOMPUTED_VERTEX_STATE_SET_DEFAULT_UNIFORM_BUFFER,
            &[VSTATE, UB],
        );
        r.call(
            g::PRECOMPUTED_VERTEX_STATE_SET_UNIFORM_BUFFER,
            &[VSTATE, 3, 0xAB00_0000],
        );
        // A direct binding in a slot the state does NOT declare SURVIVES the bind: the
        // state's zero there is this engine's fill, not a guest unbind.
        {
            let mut mem = SliceMemory(&mut r.bytes);
            let mut ctx = crate::host_calls::GuestCtx::new(&mut r.regs, &mut r.vfp, &mut mem, 0);
            gxmctx::set_vertex_uniform_buffer(&mut ctx, CTX, 5, 0xDEAD_0000);
        }
        r.call(g::SET_PRECOMPUTED_VERTEX_STATE, &[CTX, VSTATE]);
        for i in 0..gxmctx::MAX_UNIFORM_BUFFERS as u32 {
            let want = match i {
                3 => 0xAB00_0000, // the slot the state carries
                5 => 0xDEAD_0000, // the live direct binding, left alone
                _ => 0,
            };
            assert_eq!(
                r.word(CTX + gxmctx::off::VERTEX_UNIFORM_BUFFERS + i * 4),
                want,
                "table slot {i} after the bind"
            );
        }
        assert_eq!(
            r.word(CTX + gxmctx::off::VERTEX_UNIFORM),
            UB,
            "record: buffer"
        );
        assert_eq!(
            r.word(CTX + gxmctx::off::VERTEX_UNIFORM + 8),
            r.word(VSTATE + gxmstate::off::HEADER),
            "record: header comes from the struct"
        );
    }

    /// The vertex bind APPLIES the textures the state carries: a vertex program that samples
    /// a texture finds it on the context's vertex sampler block, copied by value and marked
    /// precomputed - and a direct `sceGxmSetVertexTexture` on a unit the state does not carry
    /// survives, for the same unwritten-zero reason the fragment bind's does. This bind used to
    /// record the state's textures and never apply them, and every draw whose vertex program
    /// samples was dropped for an empty unit.
    #[test]
    fn vertex_bind_applies_the_states_vertex_textures() {
        let mut r = Rig::new();
        for (k, w) in [0x1111_2222u32, 0x3333_4444, 0x5555_6666, 0x7777_0004]
            .iter()
            .enumerate()
        {
            let at = (TEXTURE as usize) + k * 4;
            r.bytes[at..at + 4].copy_from_slice(&w.to_le_bytes());
        }
        r.call(g::PRECOMPUTED_VERTEX_STATE_INIT, &[VSTATE, 0, 0]);
        r.call(
            g::PRECOMPUTED_VERTEX_STATE_SET_TEXTURE,
            &[VSTATE, 0, TEXTURE],
        );
        {
            let mut mem = SliceMemory(&mut r.bytes);
            let mut ctx = crate::host_calls::GuestCtx::new(&mut r.regs, &mut r.vfp, &mut mem, 0);
            gxmctx::set_vertex_texture_binding(
                &mut ctx,
                CTX,
                3,
                gxmctx::TexBinding {
                    addr: 0x1234,
                    words: [1, 2, 3, 4],
                    from_precomputed: false,
                },
            );
        }
        r.call(g::SET_PRECOMPUTED_VERTEX_STATE, &[CTX, VSTATE]);
        let slot = CTX + gxmctx::off::VERTEX_TEXTURES;
        assert_eq!(r.word(slot), TEXTURE, "unit 0: the state's texture address");
        assert_eq!(r.word(slot + 4), 0x1111_2222, "unit 0: control word 0, BY VALUE");
        assert_eq!(r.word(slot + 16), 0x7777_0004, "unit 0: control word 3, BY VALUE");
        assert_eq!(r.word(slot + 20), 1, "unit 0: marked from_precomputed");
        let direct = CTX + gxmctx::off::VERTEX_TEXTURES + 3 * gxmctx::TEXTURE_STRIDE;
        assert_eq!(
            r.word(direct),
            0x1234,
            "unit 3: the state carries nothing here, so the DIRECT bind must survive"
        );
        // And the FRAGMENT sampler block is not where it went.
        assert_eq!(r.word(CTX + gxmctx::off::TEXTURES), 0, "fragment unit 0 untouched");
        // A null state unbinds nothing: the handler copies no slot from a missing block.
        r.call(g::SET_PRECOMPUTED_VERTEX_STATE, &[CTX, 0]);
        assert_eq!(r.word(slot), TEXTURE, "a null bind leaves the vertex textures alone");
    }

    /// The fragment bind: the 16-slot texture array lands wholesale (a unit bound directly
    /// beforehand does not survive), the program handle is bound, and the record follows.
    #[test]
    fn fragment_bind_replaces_the_texture_array_program_and_record() {
        let mut r = Rig::new();
        // A texture struct with distinctive control words for the state to copy by value.
        for (k, w) in [0x1111_2222u32, 0x3333_4444, 0x5555_6666, 0x7777_0004]
            .iter()
            .enumerate()
        {
            let at = (TEXTURE as usize) + k * 4;
            r.bytes[at..at + 4].copy_from_slice(&w.to_le_bytes());
        }
        r.call(g::PRECOMPUTED_FRAGMENT_STATE_INIT, &[FSTATE, 0x77, 0]);
        r.call(
            g::PRECOMPUTED_FRAGMENT_STATE_SET_DEFAULT_UNIFORM_BUFFER,
            &[FSTATE, UB],
        );
        r.call(
            g::PRECOMPUTED_FRAGMENT_STATE_SET_TEXTURE,
            &[FSTATE, 2, TEXTURE],
        );
        // BIND UNIT 7 DIRECTLY, THEN APPLY THE STATE. THE DIRECT BIND MUST SURVIVE, AND
        // THIS TEST ASSERTED THE OPPOSITE UNTIL A SHIPPING TITLE PROVED IT WRONG.
        //
        // The old rule was "the state does not declare unit 7, so the bind must clear it" -
        // written from the plausible reading that binding a precomputed state REPLACES the
        // stage's whole texture array. But the array it replaces from is a block THIS ENGINE
        // allocates and zeroes, and only `PrecomputedFragmentStateSetTexture` ever fills a slot
        // in it, so an empty slot is an unwritten value rather than an unbind the guest asked
        // for [[vitars-poison-separates-a-guest-zero-from-an-unwritten-one]].
        //
        // MEASURED on a role-playing title: 19,603 direct `sceGxmSetFragmentTexture` binds, a texture put
        // INTO a precomputed state **0 times** (a complete count - that setter is never
        // inlined), ~1,286 state binds a frame. A store watchpoint on unit 0's slot caught the
        // sequence: the guest binds its sprite texture, twenty state binds follow, and the
        // immediate `sceGxmDraw` that samples it reaches the renderer with all sixteen slots
        // zero. Its title screen could not draw. With empty slots skipped the title runs the
        // whole scripted run with the recompiler STRICT and no fallback at all.
        {
            let mut mem = SliceMemory(&mut r.bytes);
            let mut ctx = crate::host_calls::GuestCtx::new(&mut r.regs, &mut r.vfp, &mut mem, 0);
            gxmctx::set_texture_binding(
                &mut ctx,
                CTX,
                7,
                gxmctx::TexBinding {
                    addr: 0x1234,
                    words: [1, 2, 3, 4],
                    from_precomputed: false,
                },
            );
        }
        r.call(g::SET_PRECOMPUTED_FRAGMENT_STATE, &[CTX, FSTATE]);
        let slot = CTX + gxmctx::off::TEXTURES + 2 * gxmctx::TEXTURE_STRIDE;
        assert_eq!(r.word(slot), TEXTURE, "unit 2: the bound texture's address");
        assert_eq!(
            r.word(slot + 4),
            0x1111_2222,
            "unit 2: control word 0, copied BY VALUE"
        );
        assert_eq!(r.word(slot + 20), 1, "unit 2: marked from_precomputed");
        let undeclared = CTX + gxmctx::off::TEXTURES + 7 * gxmctx::TEXTURE_STRIDE;
        assert_eq!(
            r.word(undeclared),
            0x1234,
            "unit 7: the state carries nothing for this unit, so the DIRECT bind must survive"
        );
        assert_eq!(
            r.word(CTX + gxmctx::off::FRAGMENT_PROGRAM),
            0x77,
            "the program handle"
        );
        assert_eq!(
            r.word(CTX + gxmctx::off::FRAGMENT_UNIFORM),
            UB,
            "record: buffer"
        );
    }

    /// The bulk fragment copy's equivalence: every carried slot's
    /// six words land byte for byte in unit order, empty slots
    /// leave direct binds standing, a null block copies no slot
    /// at all, and an aliased block copies the array as it stood
    /// when the bind began - the vertex bind's snapshot rule.
    #[test]
    fn fragment_bind_bulk_copy_carries_skips_and_snapshots() {
        let mut r = Rig::new();
        // Distinct texture structs per unit, so a slot landing in
        // the wrong unit or a word out of order cannot pass.
        let texture_at = |unit: u32| TEXTURE + unit * 16;
        for unit in [0u32, 2, 15] {
            for k in 0..4u32 {
                let at = (texture_at(unit) + k * 4) as usize;
                r.bytes[at..at + 4]
                    .copy_from_slice(&(0x1000_0000 + unit * 0x100 + k).to_le_bytes());
            }
        }
        r.call(g::PRECOMPUTED_FRAGMENT_STATE_INIT, &[FSTATE, 0x77, 0]);
        for unit in [0u32, 2, 15] {
            r.call(
                g::PRECOMPUTED_FRAGMENT_STATE_SET_TEXTURE,
                &[FSTATE, unit, texture_at(unit)],
            );
        }
        // Direct binds on an empty unit and on a carried one: the
        // empty unit's survives, the carried unit's is replaced.
        for unit in [2u32, 7] {
            let mut mem = SliceMemory(&mut r.bytes);
            let mut ctx = crate::host_calls::GuestCtx::new(&mut r.regs, &mut r.vfp, &mut mem, 0);
            gxmctx::set_texture_binding(
                &mut ctx,
                CTX,
                unit,
                gxmctx::TexBinding {
                    addr: 0x1234,
                    words: [1, 2, 3, 4],
                    from_precomputed: false,
                },
            );
        }
        r.call(g::SET_PRECOMPUTED_FRAGMENT_STATE, &[CTX, FSTATE]);
        for unit in [0u32, 2, 15] {
            let slot = CTX + gxmctx::off::TEXTURES + unit * gxmctx::TEXTURE_STRIDE;
            assert_eq!(r.word(slot), texture_at(unit), "unit {unit}: address");
            for k in 0..4u32 {
                assert_eq!(
                    r.word(slot + 4 + k * 4),
                    0x1000_0000 + unit * 0x100 + k,
                    "unit {unit}: control word {k} by value"
                );
            }
            assert_eq!(r.word(slot + 20), 1, "unit {unit}: from_precomputed");
        }
        let direct = CTX + gxmctx::off::TEXTURES + 7 * gxmctx::TEXTURE_STRIDE;
        assert_eq!(r.word(direct), 0x1234, "empty unit 7: direct bind survives");
        assert_eq!(r.word(direct + 20), 0, "empty unit 7: still not precomputed");

        // A null block: no slot copies, direct binds stand, and
        // the rest of the bind - table, program, record - still
        // lands exactly as it did word by word.
        let block_word = FSTATE + gxmstate::off::BLOCK;
        let block = r.word(block_word);
        assert_ne!(block, 0);
        r.bytes[block_word as usize..block_word as usize + 4]
            .copy_from_slice(&0u32.to_le_bytes());
        r.call(g::SET_PRECOMPUTED_FRAGMENT_STATE, &[CTX, FSTATE]);
        assert_eq!(r.word(direct), 0x1234, "null block: unit 7 untouched");
        assert_eq!(
            r.word(CTX + gxmctx::off::TEXTURES),
            texture_at(0),
            "null block: unit 0 keeps the earlier bind"
        );
        assert_eq!(
            r.word(CTX + gxmctx::off::FRAGMENT_PROGRAM),
            0x77,
            "null block: program still binds"
        );

        // Aliasing: the block shifted one slot below the context
        // array, so source slot 1 is destination slot 0. The
        // snapshot rule lands source slot 1's bytes in unit 1;
        // the old word-by-word copy overwrote source slot 1 with
        // unit 0's write before reading it and landed unit 0's
        // bytes twice. The vertex bind already snapshots, and a
        // bind applying the array as it stood is the one rule
        // both stages now share.
        let alias = CTX + gxmctx::off::TEXTURES - gxmctx::TEXTURE_STRIDE;
        r.bytes[block_word as usize..block_word as usize + 4]
            .copy_from_slice(&alias.to_le_bytes());
        // Source slots: 0 at the alias base, 1 over unit 0, 2
        // over unit 1 - all carried, all distinct.
        for (slot, addr) in [(0u32, 0xAAAA_0000u32), (1, 0xBBBB_0000), (2, 0xCCCC_0000)] {
            let at = alias + slot * gxmctx::TEXTURE_STRIDE;
            for k in 0..6u32 {
                let at = (at + k * 4) as usize;
                r.bytes[at..at + 4].copy_from_slice(&(addr + k).to_le_bytes());
            }
        }
        r.call(g::SET_PRECOMPUTED_FRAGMENT_STATE, &[CTX, FSTATE]);
        let unit0 = CTX + gxmctx::off::TEXTURES;
        let unit1 = unit0 + gxmctx::TEXTURE_STRIDE;
        for k in 0..6u32 {
            assert_eq!(r.word(unit0 + k * 4), 0xAAAA_0000 + k, "alias unit 0 word {k}");
            assert_eq!(
                r.word(unit1 + k * 4),
                0xBBBB_0000 + k,
                "alias unit 1 word {k}: the snapshot, not unit 0 again"
            );
        }
    }

    /// A state the guest `memcpy`s keeps working - the fidelity half of moving the state
    /// into guest memory (the copy aliases the same arrays block, as on hardware). The old
    /// address-keyed table failed exactly this.
    #[test]
    fn a_memcpyd_state_binds_like_the_original() {
        let mut r = Rig::new();
        r.call(g::PRECOMPUTED_FRAGMENT_STATE_INIT, &[FSTATE, 0x77, 0]);
        r.call(
            g::PRECOMPUTED_FRAGMENT_STATE_SET_DEFAULT_UNIFORM_BUFFER,
            &[FSTATE, UB],
        );
        let (from, to) = (FSTATE as usize, COPY as usize);
        let bytes: Vec<u8> = r.bytes[from..from + gxmstate::off::BYTES as usize].to_vec();
        r.bytes[to..to + bytes.len()].copy_from_slice(&bytes);
        r.call(g::SET_PRECOMPUTED_FRAGMENT_STATE, &[CTX, COPY]);
        assert_eq!(
            r.word(CTX + gxmctx::off::FRAGMENT_UNIFORM),
            UB,
            "the copy binds"
        );
        assert_eq!(r.word(CTX + gxmctx::off::FRAGMENT_PROGRAM), 0x77);
    }

}

#[cfg(test)]
mod texture_field_tests {
    //! The `SceGxmTexture` control-word getters and setters, each against its handler.
    //!
    //! These had no equivalence test at all before the setters were inlined, which was a gap
    //! rather than a decision: a getter's inline form and its handler are two readings of one
    //! bitfield, and the pair that matters most here is a getter and its SETTER, because they
    //! are given the same `(shift, mask)` constants and a wrong pair would read back exactly
    //! what it wrote while placing the field somewhere the hardware does not keep it.
    //!
    //! What makes a setter's failure invisible is that it writes a word it shares with seven
    //! other settings. A form that stored the word instead of the field would leave a texture
    //! whose address mode, mip count and LOD bias had all silently gone to zero - a picture
    //! that reads as a decode bug, on a call the host no longer sees.

    use super::program_reflection_tests::{PARAM, handler_result_over};
    use super::*;
    use crate::nid::gxm as g;
    use crate::{DeterministicWorld, SliceMemory, VFP_ARG_COUNT};
    use crate::REG_COUNT;

    /// A synthetic texture's four control words. Every field a form under test reads holds a
    /// DIFFERENT value, so a form that shifts by the wrong amount or masks the wrong width
    /// cannot agree by coincidence - word 1 in particular carries a width and a height that
    /// are neither equal nor zero.
    ///
    /// Content-free: these are field encodings, not game data.
    fn texture_record() -> [u32; 4] {
        [
            // word 0: gamma 1, lod bias 0x15, mip count 0xb, mag 0x2, min 0x1, mip filter 1,
            // uaddr 0x4, vaddr 0x3, and the low three bits set so a mask that is too wide shows.
            (1 << 27)
                | (0x15 << 21)
                | (0xb << 17)
                | (0x2 << 12)
                | (0x1 << 10)
                | (1 << 9)
                | (0x4 << 6)
                | (0x3 << 3)
                | 0x7,
            // word 1: type 0x5 at bit 29, base format 0x0c at bit 24, width-1 = 1023 at bit 12,
            // height-1 = 511 at bit 0. Width and height differ, so a form reading one shift for
            // the other fails.
            (0x5 << 29) | (0x0c << 24) | (1023 << 12) | 511,
            0xDEAD_0004,
            0xDEAD_0008,
        ]
    }

    /// Control words a `sceGxmTextureInit*` writes for a 64x32 RGBA8 texture with `arg5` as its
    /// sixth argument (`mipCount`, or the byte stride for `LINEAR_STRIDED`).
    fn init_words(init_nid: u32, arg5: u32) -> [u32; 4] {
        const SP: u32 = 0x800;
        let mut regs = [0u32; REG_COUNT];
        regs[..4].copy_from_slice(&[PARAM, 0x1000, 0x0C00_1000, 64]);
        regs[crate::SP] = SP;
        let mut vfp = [0u32; VFP_ARG_COUNT];
        let mut bytes = vec![0u8; 4096];
        bytes[SP as usize..SP as usize + 4].copy_from_slice(&32u32.to_le_bytes());
        bytes[SP as usize + 4..SP as usize + 8].copy_from_slice(&arg5.to_le_bytes());
        let mut st = VitaState::new(0, 4096, Box::new(DeterministicWorld::default()));
        let mut mem = SliceMemory(&mut bytes);
        {
            let mut ctx = crate::host_calls::GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            super::super::super::dispatch(crate::nid::lib::SCE_GXM, init_nid, &mut ctx, &mut st);
        }
        [0, 4, 8, 12].map(|o| {
            u32::from_le_bytes(
                bytes[PARAM as usize + o..PARAM as usize + o + 4]
                    .try_into()
                    .unwrap(),
            )
        })
    }

    /// A freshly initialised texture carries NO LOD bias: the field is excess-31, so init writes
    /// raw 31, which the renderer's `(raw - 31) / 8` reads as 0.0 levels. Raw 0 would be
    /// -3.875 levels on every texture whose title never calls `sceGxmTextureSetLodBias`.
    #[test]
    fn a_new_texture_has_no_lod_bias() {
        let (shift, mask) = texword0::LOD_BIAS;
        for nid in [
            g::TEXTURE_INIT_LINEAR,
            g::TEXTURE_INIT_SWIZZLED,
            g::TEXTURE_INIT_TILED,
        ] {
            let w = init_words(nid, 1);
            let raw = (w[0] >> shift) & mask;
            assert_eq!(raw, LOD_BIAS_NONE, "init {nid:#x} wrote lod_bias {raw}");
            assert_eq!(handler_result_over(g::TEXTURE_GET_LOD_BIAS, w), 31);
        }
        // A strided texture's bits there are its stride, so init leaves the bias field alone.
        let w = init_words(g::TEXTURE_INIT_LINEAR_STRIDED, 256);
        assert_eq!(
            (w[0] >> shift) & mask,
            0,
            "a strided init must not write a bias"
        );
    }

    /// `sceGxmTextureGetWidth`/`GetHeight` return SIZE. Most types store SIZE MINUS ONE in
    /// twelve bits; a SWIZZLED or CUBE texture stores the LOG2 in four (vitasdk `gxm.h`
    /// `swizzled_cube`), so a 256x64 swizzled texture's word 1 carries 8 and 6, not 255 and 63.
    #[test]
    fn the_dimension_getters_read_each_types_own_layout() {
        assert_eq!(
            handler_result_over(g::TEXTURE_GET_WIDTH, texture_record()),
            1024,
            "the fixture stores 1023"
        );
        assert_eq!(
            handler_result_over(g::TEXTURE_GET_HEIGHT, texture_record()),
            512,
            "the fixture stores 511"
        );
        // ...and a field of all ones still reads as the largest size, not as zero.
        assert_eq!(
            texture_dims((TYPE_LINEAR << 29) | 0x00ff_ffff),
            (4096, 4096)
        );
        for (nid, ty) in [
            (g::TEXTURE_INIT_SWIZZLED, TYPE_SWIZZLED),
            (g::TEXTURE_INIT_CUBE, TYPE_CUBE),
        ] {
            // `init_words` makes a 64x32 texture.
            let w = init_words(nid, 1);
            assert_eq!((w[1] >> 29) & 7, ty);
            assert_eq!(
                w[1] & 0x00ff_ffff,
                (5 << 0) | (6 << 16),
                "log2 sizes for {nid:#x}"
            );
            assert_eq!(texture_dims(w[1]), (64, 32));
        }
        // The arbitrary variants keep size-1, as the linear types do.
        let w = init_words(g::TEXTURE_INIT_SWIZZLED_ARBITRARY, 1);
        assert_eq!(w[1] & 0x00ff_ffff, 31 | (63 << 12));
    }

    /// The mip-count field holds `count - 1`, unsigned and clamped to four bits, so a count of
    /// 0 is stored as 15 and read back as 0; counts above 13 are refused, as a console refuses
    /// them; and a strided texture answers 0 from the checked getter.
    #[test]
    fn the_mip_count_field_holds_the_count_minus_one() {
        for n in [1u32, 2, 9, 13] {
            let w = init_words(g::TEXTURE_INIT_LINEAR, n);
            assert_eq!((w[0] >> 17) & 0xf, n - 1, "count {n}");
            assert_eq!(handler_result_over(g::TEXTURE_GET_MIPMAP_COUNT, w), n);
            assert_eq!(
                handler_result_over(g::TEXTURE_GET_MIPMAP_COUNT_UNSAFE, w),
                n
            );
        }
        let w = init_words(g::TEXTURE_INIT_LINEAR, 0);
        assert_eq!((w[0] >> 17) & 0xf, 15);
        assert_eq!(handler_result_over(g::TEXTURE_GET_MIPMAP_COUNT, w), 0);
        let w = init_words(g::TEXTURE_INIT_LINEAR_STRIDED, 4096);
        assert_eq!(handler_result_over(g::TEXTURE_GET_MIPMAP_COUNT, w), 0);
    }

    /// Every init leaves U and V CLAMP and `normalize_mode` set, strided included.
    #[test]
    fn init_writes_clamp_addressing_and_normalized_coordinates() {
        for (nid, arg5) in [
            (g::TEXTURE_INIT_LINEAR, 1),
            (g::TEXTURE_INIT_SWIZZLED, 1),
            (g::TEXTURE_INIT_TILED, 1),
            (g::TEXTURE_INIT_CUBE, 1),
            (g::TEXTURE_INIT_LINEAR_STRIDED, 256),
        ] {
            let w = init_words(nid, arg5);
            assert_eq!((w[0] >> 6) & 7, 2, "U of {nid:#x}");
            assert_eq!((w[0] >> 3) & 7, 2, "V of {nid:#x}");
            assert_eq!(w[3] >> 31, 1, "normalize of {nid:#x}");
            assert_eq!(
                handler_result_over(g::TEXTURE_GET_NORMALIZE_MODE, w),
                0x8000_0000
            );
        }
    }

    /// `sceGxmTextureGetStride` answers 0 for a texture that is not strided, and the stride
    /// itself for one that is - up to 131072 bytes, which needs the two `stride_ext` bits.
    #[test]
    fn get_stride_is_zero_unless_strided_and_reaches_131072() {
        assert_eq!(
            handler_result_over(g::TEXTURE_GET_STRIDE, init_words(g::TEXTURE_INIT_LINEAR, 1)),
            0
        );
        for s in [4u32, 512, 1028, 3968, 32768, 65536, 131072] {
            let w = init_words(g::TEXTURE_INIT_LINEAR_STRIDED, s);
            assert_eq!(
                handler_result_over(g::TEXTURE_GET_STRIDE, w),
                s,
                "stride {s}"
            );
        }
    }

    /// Run a texture setter through the real dispatch over [`texture_record`] and hand back
    /// the four control words afterwards.
    fn setter_words(func_nid: u32, value: u32) -> [u32; 4] {
        let mut regs = [0u32; REG_COUNT];
        regs[0] = PARAM;
        regs[1] = value;
        let mut vfp = [0u32; VFP_ARG_COUNT];
        let mut bytes = vec![0u8; 4096];
        for (i, w) in texture_record().iter().enumerate() {
            let off = PARAM as usize + i * 4;
            bytes[off..off + 4].copy_from_slice(&w.to_le_bytes());
        }
        let mut st = VitaState::new(0, 4096, Box::new(DeterministicWorld::default()));
        let mut mem = SliceMemory(&mut bytes);
        {
            let mut ctx = crate::host_calls::GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            super::super::super::dispatch(crate::nid::lib::SCE_GXM, func_nid, &mut ctx, &mut st);
        }
        let mut out = [0u32; 4];
        for (i, w) in out.iter_mut().enumerate() {
            let off = PARAM as usize + i * 4;
            *w = u32::from_le_bytes(bytes[off..off + 4].try_into().expect("4 bytes"));
        }
        out
    }

    /// A `LINEAR_STRIDED` texture spends its mip filter, min filter, mip count and LOD bias
    /// bits on its byte stride. The driver's getters HIDE them (LOD bias / LOD min 0, mip
    /// filter DISABLED, min filter = the mag filter) and its LOD setters refuse UNSUPPORTED
    /// without touching the stride; the inline forms hand exactly that type to the handler.
    #[test]
    fn a_strided_textures_stride_bits_are_hidden_and_kept() {
        let w = init_words(g::TEXTURE_INIT_LINEAR_STRIDED, 4096);
        assert_ne!(
            w[0] & 0x7fff_fe06,
            0,
            "a 4096-byte stride must set some sampler-shared bits"
        );
        for (nid, want) in [
            (g::TEXTURE_GET_LOD_BIAS, 0),
            (g::TEXTURE_GET_LOD_MIN, 0),
            (g::TEXTURE_GET_MIP_FILTER, 0),
            (
                g::TEXTURE_GET_MIN_FILTER,
                tex_field_of(w[0], texword0::MAG_FILTER),
            ),
        ] {
            assert_eq!(
                handler_result_over(nid, w),
                want,
                "{}",
                crate::nid::name(nid)
            );
        }
        for nid in [g::TEXTURE_SET_LOD_BIAS, g::TEXTURE_SET_LOD_MIN] {
            let (r0, got) = call_over(nid, w, 1);
            assert_eq!(
                r0,
                SCE_GXM_ERROR_UNSUPPORTED as u32,
                "{}",
                crate::nid::name(nid)
            );
            assert_eq!(
                got,
                w,
                "{} must leave a strided texture's words alone",
                crate::nid::name(nid)
            );
        }
        let (r0, got) = call_over(g::TEXTURE_SET_LOD_BIAS, texture_record(), 64);
        assert_eq!(r0, SCE_GXM_ERROR_INVALID_VALUE as u32);
        assert_eq!(got, texture_record());
        assert_eq!(
            call_over(g::TEXTURE_SET_LOD_BIAS, texture_record(), 63).0,
            0
        );
    }

    fn tex_field_of(word: u32, (shift, mask): (u32, u32)) -> u32 {
        (word >> shift) & mask
    }

    /// Run `func_nid(PARAM, value)` over `record`: r0 and the four words after.
    fn call_over(func_nid: u32, record: [u32; 4], value: u32) -> (u32, [u32; 4]) {
        let mut regs = [0u32; REG_COUNT];
        regs[0] = PARAM;
        regs[1] = value;
        let mut vfp = [0u32; VFP_ARG_COUNT];
        let mut bytes = vec![0u8; 4096];
        for (i, w) in record.iter().enumerate() {
            let off = PARAM as usize + i * 4;
            bytes[off..off + 4].copy_from_slice(&w.to_le_bytes());
        }
        let mut st = VitaState::new(0, 4096, Box::new(DeterministicWorld::default()));
        let mut mem = SliceMemory(&mut bytes);
        {
            let mut ctx = crate::host_calls::GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            super::super::super::dispatch(crate::nid::lib::SCE_GXM, func_nid, &mut ctx, &mut st);
        }
        let mut out = [0u32; 4];
        for (i, w) in out.iter_mut().enumerate() {
            let off = PARAM as usize + i * 4;
            *w = u32::from_le_bytes(bytes[off..off + 4].try_into().expect("4 bytes"));
        }
        (regs[0], out)
    }

    /// A setter and the getter of the SAME field must round-trip: what one writes, the other
    /// reads. This is what catches a `(shift, mask)` pair that is self-consistent between the
    /// two implementations of one call and still names the wrong bits.
    #[test]
    fn a_setter_and_its_getter_name_the_same_field() {
        for &(set_nid, get_nid, name) in &[
            (
                g::TEXTURE_SET_MAG_FILTER,
                g::TEXTURE_GET_MAG_FILTER,
                "magFilter",
            ),
            (
                g::TEXTURE_SET_MIN_FILTER,
                g::TEXTURE_GET_MIN_FILTER,
                "minFilter",
            ),
            (
                g::TEXTURE_SET_U_ADDR_MODE,
                g::TEXTURE_GET_U_ADDR_MODE_SAFE,
                "uAddrMode",
            ),
            (
                g::TEXTURE_SET_V_ADDR_MODE,
                g::TEXTURE_GET_V_ADDR_MODE_SAFE,
                "vAddrMode",
            ),
            (g::TEXTURE_SET_LOD_BIAS, g::TEXTURE_GET_LOD_BIAS, "lodBias"),
        ] {
            // A value that fits every field under test, and is not the fixture's own.
            let written = setter_words(set_nid, 2);
            assert_eq!(
                handler_result_over(get_nid, written),
                2,
                "{name} does not read back what it wrote"
            );
        }
    }

    /// `sceGxmTextureSetData`: the aligned pointer lands in control word 2 with the two
    /// low LOD bits PRESERVED, and nothing else moves.
    ///
    /// Its own fixture rather than [`texture_record`], because the shared record's word 2
    /// has zero low bits - a handler that failed to preserve the LOD bits would pass over
    /// it by coincidence, and preserving them is the whole point of the field store.
    #[test]
    fn texture_set_data_keeps_the_lod_bits_and_stores_the_aligned_pointer() {
        // Every bit but the two low LOD bits.
        let mask = 0xffff_fffcu32;
        // Word 2 carries LOD bits 0b11 and a data-address bit beside them; the argument
        // carries dirty low bits, so a handler that failed to mask either side would show.
        let before: [u32; 4] = [0x1111_1111, 0x2222_2222, 0xDEAD_0007, 0x4444_4444];
        let data = 0x1234_5676u32;
        let mut regs = [0u32; REG_COUNT];
        regs[0] = PARAM;
        regs[1] = data;
        let mut vfp = [0u32; VFP_ARG_COUNT];
        let mut bytes = vec![0u8; 4096];
        for (i, w) in before.iter().enumerate() {
            let off = PARAM as usize + i * 4;
            bytes[off..off + 4].copy_from_slice(&w.to_le_bytes());
        }
        let mut st = VitaState::new(0, 4096, Box::new(DeterministicWorld::default()));
        let mut mem = SliceMemory(&mut bytes);
        {
            let mut ctx = crate::host_calls::GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            super::super::super::dispatch(
                crate::nid::lib::SCE_GXM,
                g::TEXTURE_SET_DATA,
                &mut ctx,
                &mut st,
            );
        }
        let mut after = [0u32; 4];
        for (i, w) in after.iter_mut().enumerate() {
            let off = PARAM as usize + i * 4;
            *w = u32::from_le_bytes(bytes[off..off + 4].try_into().expect("4 bytes"));
        }
        let want = (before[2] & !mask) | (data & mask);
        assert_eq!(after[2], want, "the handler writes the masked field");
        assert_eq!(
            after[2], 0x1234_5677,
            "aligned pointer over preserved LOD bits 0b11"
        );
        for i in [0usize, 1, 3] {
            assert_eq!(after[i], before[i], "control word {i} must not move");
        }
        assert_eq!(regs[0], 0, "the handler returns success");
    }

    /// `sceGxmTextureSetFormat` rewrites the WHOLE format in the words: the 5-bit base in
    /// word 1, its extension bit in word 0 bit 31, the swizzle in word 3 - so a COPY of the
    /// struct (no recorded format; resolved from its words) reads what was set.
    ///
    /// The guest sequence is a fighting title's IBL cubes: initialised as U2F10F10F10 (0x9a,
    /// extension bit SET), then set to F11F11F10 (0x1a, the same 5-bit field). A setter that
    /// wrote only word 1 left bit 31 standing, and every copy sampled the cube as 0x9a.
    /// `sceGxmColorSurfaceSetScaleMode` lands in the surface's own words and the table, so the
    /// getter and a COPY of the struct both read the new mode back.
    #[test]
    fn set_scale_mode_is_read_back_from_the_surface_and_a_copy() {
        let mut bytes = vec![0u8; 4096];
        let mut st = VitaState::new(0, 4096, Box::new(DeterministicWorld::default()));
        let call = |bytes: &mut Vec<u8>, st: &mut VitaState, nid: u32, r0: u32, r1: u32| {
            let mut regs = [0u32; REG_COUNT];
            regs[0] = r0;
            regs[1] = r1;
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(bytes);
            let mut ctx = crate::host_calls::GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            super::super::super::dispatch(crate::nid::lib::SCE_GXM, nid, &mut ctx, st);
            regs[0]
        };
        let s = ColorSurface {
            format: 0,
            surface_type: 0,
            width: 960,
            height: 544,
            stride_pixels: 960,
            data_addr: 0x800,
            scale_mode: 0,
            gamma: 0,
        };
        {
            let mut regs = [0u32; REG_COUNT];
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(&mut bytes);
            let mut ctx = crate::host_calls::GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            write_color_surface(&mut ctx, PARAM, &s);
        }
        st.set_color_surface(PARAM, s);
        assert_eq!(call(&mut bytes, &mut st, g::COLOR_SURFACE_GET_SCALE_MODE, PARAM, 0), 0);
        call(&mut bytes, &mut st, g::COLOR_SURFACE_SET_SCALE_MODE, PARAM, 1);
        assert_eq!(call(&mut bytes, &mut st, g::COLOR_SURFACE_GET_SCALE_MODE, PARAM, 0), 1);
        // A byte copy of the struct, never seen by any setter, reads the mode out of its words.
        let copy = PARAM + 0x80;
        let words = bytes[PARAM as usize..PARAM as usize + 0x40].to_vec();
        bytes[copy as usize..copy as usize + 0x40].copy_from_slice(&words);
        assert_eq!(call(&mut bytes, &mut st, g::COLOR_SURFACE_GET_SCALE_MODE, copy, 0), 1);
    }

    #[test]
    fn set_format_rewrites_the_extension_bit_and_swizzle_a_copy_reads() {
        let copy = PARAM + 0x40;
        let mut bytes = vec![0u8; 4096];
        let put = |bytes: &mut [u8], addr: u32, w: u32| {
            bytes[addr as usize..addr as usize + 4].copy_from_slice(&w.to_le_bytes());
        };
        let get = |bytes: &[u8], addr: u32| {
            u32::from_le_bytes(
                bytes[addr as usize..addr as usize + 4]
                    .try_into()
                    .expect("4 bytes"),
            )
        };
        // A cube in the words `sceGxmTextureInitCube(.., 0x9A000000 | swizzle 3, 16, 16, 0)`
        // leaves for its format (16x16 as log2 4 and 4), with a sampler field in word 0 and a
        // palette/lod bit in word 3 that must both survive.
        let init = [
            (1 << 31) | (0x2 << 12),
            (TYPE_CUBE << 29) | (0x1a << 24) | (4 << 16) | 4,
            0x0000_1000,
            (3 << texword3::SWIZZLE_SHIFT) | (1 << 26),
        ];
        for (i, w) in init.iter().enumerate() {
            put(&mut bytes, PARAM + 4 * i as u32, *w);
        }
        let mut st = VitaState::new(0, 4096, Box::new(DeterministicWorld::default()));
        st.set_texture_format(PARAM, 0x9A00_3000);
        let call = |bytes: &mut Vec<u8>, st: &mut VitaState, nid: u32, r0: u32, r1: u32| {
            let mut regs = [0u32; REG_COUNT];
            regs[0] = r0;
            regs[1] = r1;
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(bytes);
            let mut ctx = crate::host_calls::GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            super::super::super::dispatch(crate::nid::lib::SCE_GXM, nid, &mut ctx, st);
            regs[0]
        };
        call(
            &mut bytes,
            &mut st,
            g::TEXTURE_SET_FORMAT,
            PARAM,
            0x1A00_1000,
        );
        let w: Vec<u32> = (0..4).map(|i| get(&bytes, PARAM + 4 * i)).collect();
        assert_eq!(w[0], 0x2 << 12, "extension bit cleared, sampler field kept");
        assert_eq!(w[1], init[1], "base 0x1a in word 1 (unchanged 5-bit field)");
        assert_eq!(w[2], init[2]);
        assert_eq!(
            w[3],
            (1 << texword3::SWIZZLE_SHIFT) | (1 << 26),
            "swizzle 1, lod bit kept"
        );
        // The COPY has no recorded format: GetFormat resolves it from its words alone.
        for (i, x) in w.iter().enumerate() {
            put(&mut bytes, copy + 4 * i as u32, *x);
        }
        assert_eq!(
            call(&mut bytes, &mut st, g::TEXTURE_GET_FORMAT, copy, 0),
            0x1A00_1000
        );
        // And back the other way: setting an extended format sets the bit.
        call(
            &mut bytes,
            &mut st,
            g::TEXTURE_SET_FORMAT,
            PARAM,
            0x9A00_0000,
        );
        assert_eq!(
            get(&bytes, PARAM) >> 31,
            1,
            "0x9a carries its extension bit"
        );
    }

}

#[cfg(test)]
mod semantic_tests {
    //! How `sceGxmProgramParameterGetSemantic` / `GetSemanticIndex` split the `semantic`
    //! u16 in a `SceGxmProgramParameter`.
    //!
    //! Content-free: the words below are the encoding, not game data. They are the values
    //! measured over a captured shader corpus (see the doc comment on
    //! [`super::param_get_semantic`]), reproduced here as the specification this code is
    //! held to. A title that builds its vertex-attribute array by matching semantics
    //! renders NOTHING when this split is wrong, and does so silently, so the encoding is
    //! pinned by a test rather than left to a comment.
    use super::program_reflection_tests::handler_result_over;
    use crate::nid::gxm as g;

    /// A parameter record carrying `semantic_word` in the upper half of the +4 word.
    /// The lower half is a plausible attribute descriptor (category 0 = ATTRIBUTE,
    /// float, 4 components) so nothing about the record is degenerate.
    fn record(semantic_word: u16) -> [u32; 4] {
        [0x1234_5678, ((semantic_word as u32) << 16) | 0x0400, 1, 0]
    }

    /// vitasdk `gxm.h` `SceGxmParameterSemantic` ordinals.
    const COLOR: u32 = 6;
    const NORMAL: u32 = 9;
    const POSITION: u32 = 11;
    const TEXCOORD: u32 = 14;

    #[test]
    fn semantic_is_the_low_byte_and_the_index_is_the_high_byte() {
        // (raw word, semantic, index) - each row an attribute name observed in the corpus:
        // position, normal, VertexColour1, Uv1, Uv2, rightVector, upVector, tangent.
        for (word, semantic, index) in [
            (0x000bu16, POSITION, 0),
            (0x0009, NORMAL, 0),
            (0x0006, COLOR, 0),
            (0x000e, TEXCOORD, 0),
            (0x010e, TEXCOORD, 1),
            (0x020e, TEXCOORD, 2),
            (0x030e, TEXCOORD, 3),
            (0x060e, TEXCOORD, 6),
            (0x0106, COLOR, 1),
        ] {
            assert_eq!(
                handler_result_over(g::PROGRAM_PARAMETER_GET_SEMANTIC, record(word)),
                semantic,
                "semantic of {word:#06x}"
            );
            assert_eq!(
                handler_result_over(g::PROGRAM_PARAMETER_GET_SEMANTIC_INDEX, record(word)),
                index,
                "semantic index of {word:#06x}"
            );
        }
    }

    /// The two fields must not overlap: reading the whole u16 as either one is the exact
    /// mistake this encoding invites, and it is invisible for index-0 attributes (the
    /// common case) while breaking every indexed one.
    #[test]
    fn the_two_fields_are_disjoint() {
        let word = 0x060e;
        let semantic = handler_result_over(g::PROGRAM_PARAMETER_GET_SEMANTIC, record(word));
        let index = handler_result_over(g::PROGRAM_PARAMETER_GET_SEMANTIC_INDEX, record(word));
        assert_eq!(
            semantic | (index << 8),
            word as u32,
            "the two fields reassemble the word"
        );
    }

    /// `FindParameterBySemantic(program, semantic, index)` over a program whose parameter
    /// table holds `words` (one record each), through `func_nid`.
    fn find_over(func_nid: u32, words: &[u16], semantic: u32, index: u32) -> u32 {
        use crate::host_calls::VitaState;
        use crate::world::DeterministicWorld;
        use crate::{SliceMemory, VFP_ARG_COUNT};
        use crate::REG_COUNT;
        const PROGRAM: u32 = 0x100;
        let table = PROGRAM + 0x40;
        let mut bytes = vec![0u8; 4096];
        let mut put =
            |at: u32, w: u32| bytes[at as usize..at as usize + 4].copy_from_slice(&w.to_le_bytes());
        put(PROGRAM + 0x24, words.len() as u32);
        put(PROGRAM + 0x28, table - (PROGRAM + 0x28)); // self-relative, like every program offset
        for (i, &w) in words.iter().enumerate() {
            for (j, v) in record(w).into_iter().enumerate() {
                put(table + i as u32 * 16 + j as u32 * 4, v);
            }
        }
        let mut regs = [0u32; REG_COUNT];
        (regs[0], regs[1], regs[2]) = (PROGRAM, semantic, index);
        let mut vfp = [0u32; VFP_ARG_COUNT];
        let mut st = VitaState::new(0, 4096, Box::new(DeterministicWorld::default()));
        let mut mem = SliceMemory(&mut bytes);
        let mut ctx = crate::host_calls::GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
        super::super::super::dispatch(crate::nid::lib::SCE_GXM, func_nid, &mut ctx, &mut st);
        regs[0]
    }

    /// Both exports find the record whose semantic AND index match, null when none does, and
    /// null for SEMANTIC_NONE even though a non-attribute record carries a zero word.
    #[test]
    fn find_by_semantic_matches_semantic_and_index_through_either_export() {
        let table = 0x140;
        let words = [0x000b, 0x000e, 0x010e, 0x0000];
        for nid in [
            g::PROGRAM_FIND_PARAMETER_BY_SEMANTIC,
            g::PROGRAM_FIND_PARAMETER_BY_SEMANTIC_PUBLIC,
        ] {
            assert_eq!(find_over(nid, &words, POSITION, 0), table);
            assert_eq!(find_over(nid, &words, TEXCOORD, 0), table + 16);
            assert_eq!(find_over(nid, &words, TEXCOORD, 1), table + 32);
            assert_eq!(find_over(nid, &words, TEXCOORD, 2), 0, "no such index");
            assert_eq!(find_over(nid, &words, NORMAL, 0), 0, "no such semantic");
            assert_eq!(
                find_over(nid, &words, 0, 0),
                0,
                "SEMANTIC_NONE names no parameter"
            );
        }
    }
}

#[cfg(test)]
mod texture_control_word_field_tests {
    use super::texword3;

    /// `swizzle_format` is control word 3 bits 28:30, and `normalize_mode` is bit 31.
    ///
    /// From vitasdk `gxm.h struct SceGxmTexture`: word 3 is `palette_addr:26`, `lod_min1:2`,
    /// `swizzle_format:3`, `normalize_mode:1`, so the swizzle's low bit is 26 + 2 = 28.
    ///
    /// This is a LAYOUT test, not a round-trip test, and that distinction is the whole point:
    /// the shift was 29 in both the writer and the control-word reader, so every round-trip
    /// agreed with itself while every GUEST-authored texture was read one bit off. A test that
    /// wrote a swizzle and read it back would have passed against the bug.
    #[test]
    fn control_word_3_places_the_swizzle_at_bit_28_with_normalize_mode_above_it() {
        assert_eq!(
            texword3::SWIZZLE_SHIFT,
            26 + 2,
            "palette_addr:26 then lod_min1:2"
        );
        assert_eq!(texword3::SWIZZLE_MASK, 0x7, "swizzle_format is 3 bits");
        // The field ends exactly below normalize_mode (bit 31); it does not overlap it.
        assert_eq!(texword3::SWIZZLE_SHIFT + 3, 31);

        let read = |w: u32| (w >> texword3::SWIZZLE_SHIFT) & texword3::SWIZZLE_MASK;
        // Every selector survives a word that also carries a palette address, both lod_min1
        // bits and normalize_mode - none of which may leak into the answer.
        let noise = 0x03ff_ffff | (0b11 << 26) | (1 << 31);
        for s in 0..8u32 {
            let w = (noise & !(0x7 << texword3::SWIZZLE_SHIFT)) | (s << texword3::SWIZZLE_SHIFT);
            assert_eq!(
                read(w),
                s,
                "selector {s} round-trips through a fully populated word"
            );
        }
        // ...and the old shift is genuinely different, so this test fails against the bug:
        // at shift 29 a word carrying swizzle 2 reads back as 1 (plus normalize_mode's bit).
        let w = 2 << texword3::SWIZZLE_SHIFT;
        assert_eq!(read(w), 2);
        assert_eq!((w >> 29) & 0x7, 1, "the old reader halved every selector");
    }
}

#[cfg(test)]
mod scene_ex_fill_native_tests {
    //! `sceGxmTransferFill`, `sceGxmProgramIsNativeColorUsed`, `sceGxmMidSceneFlush` and the
    //! depth folding of `sceGxmBeginSceneEx`, through their handlers over guest memory.
    use super::*;
    use crate::capture::DepthSurface;
    use crate::{DeterministicWorld, SliceMemory, VFP_ARG_COUNT};
    use crate::{REG_COUNT, SP};

    const STACK: u32 = 0x800;
    const DST: u32 = 0x100;
    const NOTE: u32 = 0x40; // a SceGxmNotification { address, value }
    const NOTE_WORD: u32 = 0x48;

    struct Rig {
        bytes: Vec<u8>,
        st: VitaState,
    }

    impl Rig {
        fn new() -> Self {
            Rig {
                bytes: vec![0u8; 4096],
                st: VitaState::new(0, 4096, Box::new(DeterministicWorld::default())),
            }
        }

        fn call(&mut self, f: impl FnOnce(&mut GuestCtx, &mut VitaState), args: &[u32]) -> u32 {
            let mut regs = [0u32; REG_COUNT];
            let mut vfp = [0u32; VFP_ARG_COUNT];
            for (i, a) in args.iter().enumerate() {
                if i < 4 {
                    regs[i] = *a;
                } else {
                    let at = STACK as usize + 4 * (i - 4);
                    self.bytes[at..at + 4].copy_from_slice(&a.to_le_bytes());
                }
            }
            regs[SP] = STACK;
            let mut mem = SliceMemory(&mut self.bytes);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            f(&mut ctx, &mut self.st);
            ctx.regs[0]
        }

        fn dispatch(&mut self, nid: u32, args: &[u32]) -> u32 {
            let mut regs = [0u32; REG_COUNT];
            regs[..args.len()].copy_from_slice(args);
            regs[SP] = STACK;
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(&mut self.bytes);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let out = super::super::super::dispatch(0, nid, &mut ctx, &mut self.st);
            assert!(
                matches!(out, crate::SvcOutcome::Continue),
                "{nid:#010x} must dispatch, not stop the run"
            );
            regs[0]
        }

        fn word(&self, a: u32) -> u32 {
            u32::from_le_bytes(self.bytes[a as usize..a as usize + 4].try_into().unwrap())
        }

        fn set_word(&mut self, a: u32, v: u32) {
            self.bytes[a as usize..a as usize + 4].copy_from_slice(&v.to_le_bytes());
        }
    }

    /// A fill writes the colour's low `bpp` bytes over exactly the rectangle, row by row at the
    /// stride, and signals the notification; a format wider than the word writes nothing.
    #[test]
    fn transfer_fill_writes_the_rectangle_at_the_format_width() {
        let mut r = Rig::new();
        r.set_word(NOTE, NOTE_WORD);
        r.set_word(NOTE + 4, 0x55);
        // U8U8U8U8_ABGR, 2x2 at (1, 1) of a surface with a 16-byte stride.
        let fmt32 = 0x0006_0000;
        let args = [0xAABB_CCDD, fmt32, DST, 1, 1, 2, 2, 16, 0, 0, NOTE];
        assert_eq!(r.call(|c, _| transfer_fill(c), &args), 0);
        assert_eq!(r.word(DST + 16 + 4), 0xAABB_CCDD);
        assert_eq!(r.word(DST + 16 + 8), 0xAABB_CCDD);
        assert_eq!(r.word(DST + 32 + 4), 0xAABB_CCDD);
        assert_eq!(r.word(DST + 16), 0, "left of the rectangle");
        assert_eq!(r.word(DST + 16 + 12), 0, "right of the rectangle");
        assert_eq!(r.word(DST + 48 + 4), 0, "below the rectangle");
        assert_eq!(r.word(NOTE_WORD), 0x55, "the notification fired");

        // U5U6U5: the low halfword, three texels from the origin.
        let mut r = Rig::new();
        let args = [0x1234_ABCD, 0x0003_0000, DST, 0, 0, 3, 1, 8, 0, 0, 0];
        r.call(|c, _| transfer_fill(c), &args);
        assert_eq!(r.word(DST), 0xABCD_ABCD);
        assert_eq!(r.word(DST + 4), 0x0000_ABCD);

        // RAW64 cannot be filled from one word: refused, nothing written.
        let mut r = Rig::new();
        let args = [0xFFFF_FFFF, 0x0012_0000, DST, 0, 0, 1, 1, 8, 0, 0, 0];
        r.call(|c, _| transfer_fill(c), &args);
        assert_eq!(r.word(DST), 0);
    }

    /// A colour-keyed copy writes only the texels the key admits: PASS copies the
    /// texels matching `(texel & mask) == (value & mask)`, REJECT copies the rest,
    /// and the destination texels it skips keep their old contents.
    #[test]
    fn transfer_copy_colour_key_passes_and_rejects_by_mask() {
        const SRC: u32 = 0x200;
        let fmt32 = 0x0006_0000; // U8U8U8U8_ABGR
        let texels = [0xFF11_22FF, 0xFF11_2200, 0x0011_22FF, 0xFF00_00FF];
        for (mode, want) in [
            (1u32, [texels[0], 0xDEAD_BEEF, 0xDEAD_BEEF, texels[3]]),
            (2, [0xDEAD_BEEF, texels[1], texels[2], 0xDEAD_BEEF]),
        ] {
            let mut r = Rig::new();
            for (i, t) in texels.iter().enumerate() {
                r.set_word(SRC + 4 * i as u32, *t);
                r.set_word(DST + 4 * i as u32, 0xDEAD_BEEF);
            }
            let args = [
                4, 1, 0xFF00_00FF, 0xFF00_00FF, mode, fmt32, 0, SRC, 0, 0, 16, fmt32, 0, DST, 0,
                0, 16, 0, 0, 0,
            ];
            assert_eq!(r.call(|c, _| transfer_copy(c), &args), 0);
            for (i, w) in want.iter().enumerate() {
                assert_eq!(r.word(DST + 4 * i as u32), *w, "mode {mode} texel {i}");
            }
        }

        // A 16-bit texel is compared as its stored halfword.
        let mut r = Rig::new();
        r.set_word(SRC, 0xF800_07E0);
        r.set_word(DST, 0x1111_2222);
        let fmt16 = 0x0003_0000; // U5U6U5
        let args = [
            2, 1, 0xF800, 0xF800, 2, fmt16, 0, SRC, 0, 0, 4, fmt16, 0, DST, 0, 0, 4, 0, 0, 0,
        ];
        r.call(|c, _| transfer_copy(c), &args);
        assert_eq!(r.word(DST), 0x1111_07E0, "only the non-matching texel copied");

        // A texel wider than the 32-bit key has no key reading: nothing is copied.
        let mut r = Rig::new();
        r.set_word(SRC, 0xFFFF_FFFF);
        let args = [
            1, 1, 0xFFFF_FFFF, 0xFFFF_FFFF, 1, 0x0012_0000, 0, SRC, 0, 0, 8, 0x0012_0000, 0,
            DST, 0, 0, 8, 0, 0, 0,
        ];
        r.call(|c, _| transfer_copy(c), &args);
        assert_eq!(r.word(DST), 0, "RAW64 keyed copy refused, destination untouched");

        // The swizzled-upload arm applies the same key per texel.
        let mut r = Rig::new();
        for (i, t) in [0xFF00_0001u32, 0x0000_0002, 0xFF00_0003, 0x0000_0004]
            .iter()
            .enumerate()
        {
            r.set_word(SRC + 4 * i as u32, *t);
            r.set_word(DST + 4 * i as u32, 0xDEAD_BEEF);
        }
        let args = [
            2, 2, 0xFF00_0000, 0xFF00_0000, 1, fmt32, 0, SRC, 0, 0, 8, fmt32, 0x0080_0000, DST,
            0, 0, 8, 0, 0, 0,
        ];
        r.call(|c, _| transfer_copy(c), &args);
        // Morton order for 2x2: (0,0) (0,1) (1,0) (1,1) -> slots 0, 1, 2, 3.
        assert_eq!(r.word(DST), 0xFF00_0001);
        assert_eq!(r.word(DST + 4), 0xFF00_0003);
        assert_eq!(r.word(DST + 8), 0xDEAD_BEEF);
        assert_eq!(r.word(DST + 12), 0xDEAD_BEEF);

        // The value is masked too, a zero mask matches every texel, and an
        // unknown mode refuses the copy whole.
        let mut r = Rig::new();
        r.set_word(SRC, 0xAABB_CCDD);
        let args = [
            1, 1, 0xFFFF_FFFF, 0, 1, fmt32, 0, SRC, 0, 0, 4, fmt32, 0, DST, 0, 0, 4, 0, 0, 0,
        ];
        r.call(|c, _| transfer_copy(c), &args);
        assert_eq!(r.word(DST), 0xAABB_CCDD, "zero mask: every texel matches");
        let args = [
            1, 1, 0, 0xFFFF_FFFF, 3, fmt32, 0, SRC, 0, 0, 4, fmt32, 0, DST, 0, 0, 4, 0, 0, 0,
        ];
        r.set_word(DST, 0xDEAD_BEEF);
        r.call(|c, _| transfer_copy(c), &args);
        assert_eq!(r.word(DST), 0xDEAD_BEEF, "unknown mode refused whole");
    }

    /// Bit 6 of the header's type byte decides, and only for a GXP blob.
    #[test]
    fn native_color_is_the_header_bit() {
        for (ty, want) in [(0x41u8, 1), (0xC5, 1), (0x05, 0), (0x01, 0)] {
            let mut r = Rig::new();
            r.bytes[0x200..0x204].copy_from_slice(b"GXP\0");
            r.set_word(0x208, 0x40);
            r.bytes[0x200 + GXP_TYPE_OFF] = ty;
            assert_eq!(
                r.call(program_is_native_color_used, &[0x200]),
                want,
                "type {ty:#x}"
            );
        }
        let mut r = Rig::new();
        r.bytes[0x200 + GXP_TYPE_OFF] = 0x41;
        assert_eq!(r.call(program_is_native_color_used, &[0x200]), 0, "not a GXP");
    }

    /// The load and store surfaces fold into one: a missing half clears its force bit, and with
    /// both the store surface carries the load surface's FORCE_LOAD.
    #[test]
    fn begin_scene_ex_folds_load_and_store_depth() {
        let surface = |addr: u32, zls: u32| DepthSurface {
            zls_control: zls,
            depth_addr: addr,
            ..Default::default()
        };
        let both = DS_FORCE_LOAD_MASK | DS_FORCE_STORE_MASK;
        assert_eq!(merge_load_store_depth(None, None), (None, false));
        let (d, named) = merge_load_store_depth(Some(surface(0x10, both)), None);
        assert_eq!(d.unwrap().zls_control, DS_FORCE_LOAD_MASK);
        assert!(!named);
        let (d, named) = merge_load_store_depth(None, Some(surface(0x20, both)));
        assert_eq!(d.unwrap().zls_control, DS_FORCE_STORE_MASK);
        assert!(named);
        let (d, _) = merge_load_store_depth(
            Some(surface(0x20, DS_FORCE_LOAD_MASK)),
            Some(surface(0x20, DS_FORCE_STORE_MASK)),
        );
        let d = d.unwrap();
        assert_eq!((d.depth_addr, d.zls_control), (0x20, both));
        let (d, _) = merge_load_store_depth(
            Some(surface(0x20, 0)),
            Some(surface(0x20, DS_FORCE_LOAD_MASK | DS_FORCE_STORE_MASK)),
        );
        assert_eq!(d.unwrap().zls_control, DS_FORCE_STORE_MASK, "the LOAD half decides");
    }

    /// Outside a scene the flush is refused; inside one it splits the scene so the half
    /// already drawn stores its depth and the continuation loads it, and only then signals.
    #[test]
    fn mid_scene_flush_splits_the_scene_and_signals() {
        let mut r = Rig::new();
        r.set_word(NOTE, NOTE_WORD);
        r.set_word(NOTE + 4, 7);
        assert_eq!(
            r.call(mid_scene_flush, &[0, 0, 0, NOTE]),
            SCE_GXM_ERROR_NOT_WITHIN_SCENE as u32
        );
        assert_eq!(r.word(NOTE_WORD), 0, "no scene, no signal");

        let depth = DepthSurface {
            depth_addr: 0x300,
            ..Default::default()
        };
        r.call(
            |c, s| s.begin_scene(c, None, Some(depth), 0, Some((64, 32))),
            &[],
        );
        assert_eq!(r.call(mid_scene_flush, &[0, 0, 0, NOTE]), 0);
        assert_eq!(r.word(NOTE_WORD), 7);
        assert!(r.st.scene_open(), "the scene carries on");
        r.st.end_scene();
        let scenes = &r.st.capture.scenes;
        assert_eq!(scenes.len(), 2);
        let (first, second) = (scenes[0].depth.unwrap(), scenes[1].depth.unwrap());
        assert_eq!(first.zls_control & DS_FORCE_STORE_MASK, DS_FORCE_STORE_MASK);
        assert_eq!(second.zls_control & DS_FORCE_LOAD_MASK, DS_FORCE_LOAD_MASK);
        assert_eq!(second.depth_addr, 0x300);
        assert_eq!(scenes[1].target_extent, Some((64, 32)));
    }

    #[test]
    fn underscore_flush_and_open_ps_id_dispatch_like_sce_forms() {
        // Underscore flush/open-ps-id exports: same signatures as the sce forms.
        let mut r = Rig::new();
        r.set_word(NOTE, NOTE_WORD);
        r.set_word(NOTE + 4, 7);
        assert_eq!(
            r.dispatch(0x51FE_0899, &[0, 0, 0, NOTE]),
            SCE_GXM_ERROR_NOT_WITHIN_SCENE as u32,
            "_sceGxmMidSceneFlush outside a scene"
        );
        assert_eq!(r.word(NOTE_WORD), 0, "no scene, no signal");
        r.call(|c, s| s.begin_scene(c, None, None, 0, Some((64, 32))), &[]);
        assert_eq!(r.dispatch(0x51FE_0899, &[0, 0, 0, NOTE]), 0);
        assert_eq!(r.word(NOTE_WORD), 7, "the notification fired");
        assert!(r.st.scene_open(), "the scene carries on");
        // _sceKernelGetOpenPsId writes the same 16 bytes as the sce form.
        r.bytes[0x200..0x230].fill(0xA5);
        assert_eq!(r.dispatch(0x6E28_3E2E, &[0x200]), 0);
        assert_eq!(r.dispatch(0x261E_2C34, &[0x210]), 0);
        assert_eq!(r.bytes[0x200..0x210], r.bytes[0x210..0x220]);
        assert_ne!(r.bytes[0x200..0x210], [0u8; 16], "not all zero");
        assert_eq!(r.bytes[0x220], 0xA5, "past the id is untouched");
        assert_eq!(r.dispatch(0x6E28_3E2E, &[0]), 0x8002_0005);
    }
}

#[cfg(test)]
mod gxmcolorsurfaceenabled_tests {
    use super::*;
    use crate::host_calls::{SliceMemory, VFP_ARG_COUNT};
    use crate::world::DeterministicWorld;
    use crate::{REG_COUNT, SP};

    #[test]
    fn color_surface_is_enabled_reports_the_disabled_marker() {
        const IS_ENABLED: u32 = 0x0E0E_BB57;
        const INIT: u32 = 0xED0F_6E25;
        const INIT_DISABLED: u32 = 0x6136_39FA;
        const SET_DATA: u32 = 0x537C_A400;
        const GET_DATA: u32 = 0x2DB6_026C;
        const DISABLED: u32 = 0x100;
        const ENABLED: u32 = 0x140;
        const COPY: u32 = 0x180;
        const UNINIT: u32 = 0x1C0;
        const STACK: u32 = 0x800;
        let mut st = VitaState::new(0, 0x1000, Box::new(DeterministicWorld::default()));
        let mut b = vec![0u8; 0x1000];
        let run = |st: &mut VitaState, b: &mut [u8], nid: u32, args: &[u32]| {
            let mut regs = [0u32; REG_COUNT];
            for (i, a) in args.iter().enumerate() {
                if i < 4 {
                    regs[i] = *a;
                } else {
                    let at = STACK as usize + 4 * (i - 4);
                    b[at..at + 4].copy_from_slice(&a.to_le_bytes());
                }
            }
            regs[SP] = STACK;
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(b);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let outcome = super::super::super::dispatch(0, nid, &mut ctx, st);
            assert!(
                matches!(outcome, crate::SvcOutcome::Continue),
                "{nid:#010x} must dispatch, not stop the run"
            );
            regs[0]
        };
        // No surface at all answers false, like the other getters' default.
        assert_eq!(run(&mut st, &mut b, IS_ENABLED, &[0]), 0);
        assert_eq!(run(&mut st, &mut b, IS_ENABLED, &[UNINIT]), 0);
        // The disabled surface a depth-only pass binds is not enabled.
        assert_eq!(run(&mut st, &mut b, INIT_DISABLED, &[DISABLED]), 0);
        assert_eq!(run(&mut st, &mut b, IS_ENABLED, &[DISABLED]), 0);
        // A surface initialised over data is enabled, and so is a copy of
        // its struct, which resolves from the guest bytes alone.
        assert_eq!(
            run(
                &mut st,
                &mut b,
                INIT,
                &[ENABLED, 0, 0, 0, 0, 64, 32, 64, 0x400]
            ),
            0
        );
        assert_eq!(run(&mut st, &mut b, IS_ENABLED, &[ENABLED]), 1);
        let (head, tail) = b.split_at_mut(COPY as usize);
        tail[..0x30].copy_from_slice(&head[ENABLED as usize..ENABLED as usize + 0x30]);
        assert_eq!(run(&mut st, &mut b, IS_ENABLED, &[COPY]), 1);
        // Rebinding the data moves the answer with it, both ways.
        assert_eq!(run(&mut st, &mut b, SET_DATA, &[ENABLED, 0]), 0);
        assert_eq!(run(&mut st, &mut b, IS_ENABLED, &[ENABLED]), 0);
        assert_eq!(run(&mut st, &mut b, SET_DATA, &[ENABLED, 0x500]), 0);
        assert_eq!(run(&mut st, &mut b, IS_ENABLED, &[ENABLED]), 1);
        assert_eq!(run(&mut st, &mut b, GET_DATA, &[ENABLED]), 0x500);
        // Disabling a live surface answers false again.
        assert_eq!(run(&mut st, &mut b, INIT_DISABLED, &[ENABLED]), 0);
        assert_eq!(run(&mut st, &mut b, IS_ENABLED, &[ENABLED]), 0);
    }
}

#[cfg(test)]
mod mask_update_program_tests {
    //! `sceGxmShaderPatcherCreateMaskUpdateFragmentProgram`: a real fragment program whose
    //! draws write no colour, shared and reference-counted like the patcher's other
    //! programs, answering the mask-update pass type.

    use super::*;
    use crate::nid::gxm as g;
    use crate::{DeterministicWorld, SliceMemory, VFP_ARG_COUNT};
    use crate::{REG_COUNT, SP};

    const MEM: u32 = 8 * 1024 * 1024;
    const OUT: u32 = 0x400;

    fn run(st: &mut VitaState, bytes: &mut [u8], func_nid: u32, args: &[u32]) -> u32 {
        let mut regs = [0u32; REG_COUNT];
        regs[..args.len()].copy_from_slice(args);
        regs[SP] = MEM - 0x1000;
        let mut vfp = [0u32; VFP_ARG_COUNT];
        let mut mem = SliceMemory(bytes);
        let mut ctx = crate::host_calls::GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
        crate::vita::dispatch(crate::nid::lib::SCE_GXM, func_nid, &mut ctx, st);
        regs[0]
    }

    fn word(bytes: &[u8], addr: u32) -> u32 {
        let a = addr as usize;
        u32::from_le_bytes(bytes[a..a + 4].try_into().expect("4 bytes"))
    }

    #[test]
    fn create_writes_a_shared_reference_counted_program_with_no_colour() {
        let mut bytes = vec![0u8; MEM as usize];
        let mut st = VitaState::new(0, MEM, Box::new(DeterministicWorld::default()));

        // A NULL output pointer is refused, and nothing is created for it.
        assert_eq!(
            run(
                &mut st,
                &mut bytes,
                g::SHADER_PATCHER_CREATE_MASK_UPDATE_FRAGMENT_PROGRAM,
                &[0x4000_0004, 0]
            ),
            SCE_GXM_ERROR_INVALID_POINTER as u32
        );

        assert_eq!(
            run(
                &mut st,
                &mut bytes,
                g::SHADER_PATCHER_CREATE_MASK_UPDATE_FRAGMENT_PROGRAM,
                &[0x4000_0004, OUT]
            ),
            0
        );
        let handle = word(&bytes, OUT);
        assert_ne!(handle, 0, "the create writes a program handle");
        assert_eq!(st.program_ref_count(handle), Some(1));
        assert!(st.fragment_program_is_mask_update(handle));
        assert_eq!(
            st.fragment_program_blend(handle).color_mask,
            0,
            "a mask-update draw writes no colour"
        );
        assert_ne!(
            st.fragment_program_header(handle),
            0,
            "the program has a real container behind it, so a draw can link it"
        );
        assert_eq!(
            run(&mut st, &mut bytes, g::FRAGMENT_PROGRAM_GET_PASS_TYPE, &[handle]),
            SCE_GXM_PASS_TYPE_MASK_UPDATE
        );
        assert_eq!(
            run(&mut st, &mut bytes, g::FRAGMENT_PROGRAM_GET_PASS_TYPE, &[0x1234]),
            0,
            "an unknown handle still reads opaque"
        );

        // An identical create hands back the same program with one more reference, and
        // releasing once leaves it live.
        assert_eq!(
            run(
                &mut st,
                &mut bytes,
                g::SHADER_PATCHER_CREATE_MASK_UPDATE_FRAGMENT_PROGRAM,
                &[0x4000_0004, OUT + 4]
            ),
            0
        );
        assert_eq!(word(&bytes, OUT + 4), handle);
        assert_eq!(st.program_ref_count(handle), Some(2));
        assert_eq!(
            run(
                &mut st,
                &mut bytes,
                g::SHADER_PATCHER_RELEASE_FRAGMENT_PROGRAM,
                &[0x4000_0004, handle]
            ),
            0
        );
        assert_eq!(st.program_ref_count(handle), Some(1));
        assert_eq!(
            run(
                &mut st,
                &mut bytes,
                g::SHADER_PATCHER_GET_FRAGMENT_PROGRAM_REF_COUNT,
                &[0x4000_0004, handle, OUT + 8]
            ),
            0
        );
        assert_eq!(word(&bytes, OUT + 8), 1, "the getter writes the count");
    }

    #[test]
    fn the_mask_update_container_parses_and_links_with_colour_masked_off() {
        use vitars_shader::gxpwrite::{self, ParamSpec, ProgramSpec};
        use vitars_shader::ir::Bank;
        use vitars_shader::link::{link_programs_with, LinkOptions};
        use vitars_shader::usse::asm::{self, Dest, Src};
        use vitars_shader::{Program, ProgramKind};

        let fragment = mask_update_program_bytes();
        let parsed = Program::parse(&fragment).expect("the container parses");
        assert_eq!(parsed.kind, ProgramKind::Fragment);
        assert!(parsed.parameters.is_empty(), "no parameters to reflect");
        assert_eq!(parsed.default_uniform_regs, 0, "no default uniforms");

        let vertex = gxpwrite::write(
            &ProgramSpec::vertex(vec![asm::mov(
                false,
                Dest::new(Bank::Output, 0),
                [true; 4],
                Src::reg(Bank::PrimaryAttr, 0),
            )
            .expect("mov assembles")])
            .with_parameters(vec![ParamSpec::attribute("aPos", 0, 4)])
            .with_registers(4, 0, 4),
        );
        let linked = link_programs_with(
            &vertex,
            &fragment,
            LinkOptions {
                colour_output_masked_off: true,
                ..Default::default()
            },
        )
        .expect("the mask-update fragment links against a vertex program");
        assert_eq!(linked.fragment_varyings, 0, "it reads no interpolant");
        assert!(
            linked.fragment_bindings.samplers.is_empty(),
            "it samples nothing"
        );
    }
}

#[cfg(test)]
mod gxmvalidationenable_tests {
    use super::*;
    use crate::host_calls::{SliceMemory, VFP_ARG_COUNT};
    use crate::world::DeterministicWorld;
    use crate::{REG_COUNT, SP};

    /// `sceGxmSetValidationEnable`, dispatched by its raw NID: the
    /// published header says it has effect only with the debug
    /// version, so here it dispatches and writes nothing.
    #[test]
    fn set_validation_enable_dispatches_and_writes_nothing() {
        const SET_VALIDATION_ENABLE: u32 = 0x8C6A_24C9;
        let mut st = VitaState::new(0, 0x1000, Box::new(DeterministicWorld::default()));
        let mut b = vec![0xEEu8; 0x1000];
        for enable in [0u32, 1, 2, u32::MAX] {
            let mut regs = [0u32; REG_COUNT];
            regs[0] = 0x100;
            regs[1] = enable;
            regs[SP] = 0x800;
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(&mut b);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let outcome = super::super::super::dispatch(0, SET_VALIDATION_ENABLE, &mut ctx, &mut st);
            assert!(
                matches!(outcome, crate::SvcOutcome::Continue),
                "must dispatch, not stop the run"
            );
        }
        assert!(b.iter().all(|&x| x == 0xEE), "guest memory untouched");
    }
}

#[cfg(test)]
mod gxmaddrefprogram_tests {
    use super::*;
    use crate::host_calls::{SliceMemory, VFP_ARG_COUNT};
    use crate::world::DeterministicWorld;
    use crate::{REG_COUNT, SP};

    /// `sceGxmShaderPatcherAddRef{Vertex,Fragment}Program`, dispatched
    /// by their raw NIDs: a live program gains one reference, which
    /// the ref-count state and a later release both see, and a
    /// program the patcher never created is refused with the same
    /// invalid-value error the ref-count getter answers.
    #[test]
    fn add_ref_program_increments_the_ref_count() {
        const ADD_REF_VERTEX: u32 = 0x0FD1_E589;
        const ADD_REF_FRAGMENT: u32 = 0x4CD2_D19F;
        const RELEASE_VERTEX: u32 = 0xAC1F_F2DA;
        let invalid = 0x805B_0003u32 as i32;
        let mut st = VitaState::new(0, 0x1000, Box::new(DeterministicWorld::default()));
        let mut b = vec![0xEEu8; 0x1000];
        // One reference each, as a create leaves them.
        st.note_program_created(0x1000);
        st.note_program_created(0x2000);
        let mut run = |st: &mut VitaState, nid: u32, program: u32| -> i32 {
            let mut regs = [0u32; REG_COUNT];
            regs[0] = 0x100;
            regs[1] = program;
            regs[SP] = 0x800;
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(&mut b);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let outcome = super::super::super::dispatch(0, nid, &mut ctx, st);
            assert!(
                matches!(outcome, crate::SvcOutcome::Continue),
                "must dispatch, not stop the run"
            );
            regs[0] as i32
        };
        assert_eq!(run(&mut st, ADD_REF_VERTEX, 0x1000), 0);
        assert_eq!(st.program_ref_count(0x1000), Some(2), "vertex add-ref");
        assert_eq!(run(&mut st, ADD_REF_FRAGMENT, 0x2000), 0);
        assert_eq!(run(&mut st, ADD_REF_FRAGMENT, 0x2000), 0);
        assert_eq!(st.program_ref_count(0x2000), Some(3), "fragment add-ref");
        // A program the patcher never created, and no program at all.
        for program in [0x9999, 0] {
            assert_eq!(run(&mut st, ADD_REF_VERTEX, program), invalid);
            assert_eq!(run(&mut st, ADD_REF_FRAGMENT, program), invalid);
        }
        assert_eq!(st.program_ref_count(0x1000), Some(2), "refused vertex");
        assert_eq!(st.program_ref_count(0x2000), Some(3), "refused fragment");
        // The added reference is real: one release leaves it live.
        assert_eq!(run(&mut st, RELEASE_VERTEX, 0x1000), 0);
        assert_eq!(st.program_ref_count(0x1000), Some(1), "release after add");
        assert!(b.iter().all(|&x| x == 0xEE), "guest memory untouched");
    }
}

/// A completion hook whose renderer is unavailable (the
/// direct Vulkan backend leaves Android's shared slot
/// empty) is never called and its scenes are never marked
/// completed early; the same holds where the hook itself
/// answers `None`. An available hook that renders marks
/// them, as before.
#[cfg(test)]
mod completion_availability_tests {
    use super::*;
    use crate::{DeterministicWorld, SliceMemory, VFP_ARG_COUNT};
    use std::sync::atomic::{AtomicUsize, Ordering};

    fn state_with_small_scene() -> VitaState {
        let mut st = VitaState::new(0, 0x10_0000, Box::new(DeterministicWorld::default()));
        st.capture.push_scene(crate::capture::Scene {
            color: Some(ColorSurface {
                format: 0,
                surface_type: 0,
                width: 32,
                height: 32,
                stride_pixels: 32,
                data_addr: 0x8000,
                scale_mode: 0,
                gamma: 0,
            }),
            ..Default::default()
        });
        st
    }

    fn complete(st: &mut VitaState) -> bool {
        let mut regs = [0u32; crate::REG_COUNT];
        let mut vfp = [0u32; VFP_ARG_COUNT];
        let mut bytes = vec![0u8; 0x10_0000];
        let mut mem = SliceMemory(&mut bytes);
        let mut ctx = crate::host_calls::GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
        complete_scenes_through(&mut ctx, st, 1)
    }

    #[test]
    fn an_unavailable_completion_hook_is_neither_called_nor_marked() {
        let calls = std::sync::Arc::new(AtomicUsize::new(0));
        let mut st = state_with_small_scene();
        {
            let calls = calls.clone();
            st.complete_scene_now = Some(Box::new(move |_| {
                calls.fetch_add(1, Ordering::Relaxed);
                Some(Vec::new())
            }));
        }
        st.complete_scene_available = Some(Box::new(|| false));
        assert!(!complete(&mut st), "nothing parks");
        assert_eq!(calls.load(Ordering::Relaxed), 0, "hook not called");
        assert!(
            !st.capture.scenes[0].completed_early,
            "not marked completed"
        );

        // Available again: the hook runs and the scene marks.
        st.complete_scene_available = Some(Box::new(|| true));
        assert!(!complete(&mut st));
        assert_eq!(calls.load(Ordering::Relaxed), 1, "hook called once");
        assert!(st.capture.scenes[0].completed_early, "marked completed");
    }

    #[test]
    fn a_hook_answering_none_marks_nothing() {
        let mut st = state_with_small_scene();
        st.complete_scene_now = Some(Box::new(|_| None));
        assert!(!complete(&mut st));
        assert!(
            !st.capture.scenes[0].completed_early,
            "not marked completed"
        );
    }
}
