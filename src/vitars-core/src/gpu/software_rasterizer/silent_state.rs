//! Guest state the renderer carries unapplied, counted,
//! and the two-sided back-face plan that applies what it
//! can.
//!
//! Under two-sided rendering the guest's back-face depth
//! function, depth write, depth bias and fragment program
//! enable may diverge from the front. Those are the same
//! enum words the front setters take, applied to back
//! faces only while two-sided rendering is enabled, so
//! the builder spells them exactly where facing is
//! meaningful: an MVP-space triangle draw with a shader
//! payload splits into a front pass and a back pass, each
//! culled to its own face and carrying its own depth,
//! fragment and stencil state, and a draw the guest cull
//! already restricts to back faces is rewritten to the
//! back state whole. Every other shape - a non-MVP draw
//! whose winding is submission-defined, a line or point
//! list with no faces, an unknown cull mode, a draw with
//! no shader payload - still renders its back faces as
//! front, and is counted below.
//!
//! The rest stays counted, not applied: the renderer
//! rasterises every polygon filled and spells the border
//! address modes as clamp-to-edge. A polygon mode may ask
//! for a non-fill raster and a border mode for a border
//! colour, but neither the non-fill mode values nor the
//! border colours are named anywhere in this tree, so
//! applying either would be guessing hardware semantics.
//! The counters name how often a title actually asks,
//! aggregated over a window of built scenes, so
//! implementing any of them is decided by a phone log
//! instead of a guess. They count draws CARRYING the
//! state, not fragments it reached: culling, coverage and
//! whether a bound sampler is sampled are not judged
//! here.

use super::{
    PRIM_TRIANGLE_FAN, PRIM_TRIANGLE_STRIP, PRIM_TRIANGLES, SCE_GXM_CULL_CCW, SCE_GXM_CULL_CW,
    SCE_GXM_CULL_NONE, SCE_GXM_DEPTH_WRITE_DISABLED, SCE_GXM_FRAGMENT_PROGRAM_DISABLED,
};
use crate::capture::RenderState;

/// Built scenes per aggregated log line, matching the
/// direct Vulkan chain timing window.
const WINDOW_SCENES: u64 = 30;

/// How one draw's back-face state is spelled. See the
/// module documentation for the shapes each arm covers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum BackFacePlan {
    /// One draw under the front state: two-sided off, no
    /// divergence, or the guest cull discards back faces.
    Front,
    /// One draw rewritten to the back state: the guest
    /// cull discards front faces.
    Back,
    /// Two draws, one per face, each culled to its face.
    Split,
    /// Divergence the builder cannot spell; counted.
    Unapplied,
}

/// Which back-face fields diverge from the front, read as
/// the renderer reads the front ones: the depth
/// function's three bits, the disabled words for write
/// and fragment, and the bias pair whole. Padding bits
/// outside those fields diverge from nothing the hardware
/// applies.
fn back_divergence(state: &RenderState) -> (bool, bool, bool, bool) {
    (
        (state.back_depth_func >> 22) & 0x7 != (state.front_depth_func >> 22) & 0x7,
        (state.back_depth_write == SCE_GXM_DEPTH_WRITE_DISABLED)
            != (state.front_depth_write == SCE_GXM_DEPTH_WRITE_DISABLED),
        (state.back_fragment_program_enable == SCE_GXM_FRAGMENT_PROGRAM_DISABLED)
            != (state.front_fragment_program_enable == SCE_GXM_FRAGMENT_PROGRAM_DISABLED),
        (state.back_depth_bias_factor, state.back_depth_bias_units)
            != (state.front_depth_bias_factor, state.front_depth_bias_units),
    )
}

/// The plan for one draw: its render state, whether its
/// space makes facing meaningful (MVP), its primitive
/// word, and whether it carries a shader payload.
pub(super) fn back_face_plan(
    state: &RenderState,
    mvp: bool,
    primitive: u32,
    has_gxp: bool,
) -> BackFacePlan {
    if state.two_sided == 0 || back_divergence(state) == (false, false, false, false) {
        return BackFacePlan::Front;
    }
    let triangles = matches!(
        primitive,
        PRIM_TRIANGLES | PRIM_TRIANGLE_STRIP | PRIM_TRIANGLE_FAN
    );
    if !mvp || !triangles || !has_gxp {
        return BackFacePlan::Unapplied;
    }
    // Guest CW culls back faces and CCW culls front faces,
    // as both GPU pipelines spell the cull mode.
    match state.cull_mode {
        SCE_GXM_CULL_NONE => BackFacePlan::Split,
        SCE_GXM_CULL_CW => BackFacePlan::Front,
        SCE_GXM_CULL_CCW => BackFacePlan::Back,
        _ => BackFacePlan::Unapplied,
    }
}

/// Whether a draw contributes to the opaque depth
/// range: a split or back-only pass writes depth under
/// the back word, so either face's write counts, as
/// `apply_face_state` spells each pass's opaque flag.
pub(super) fn depth_range_opaque(state: &RenderState, plan: BackFacePlan, mvp: bool) -> bool {
    mvp && (state.front_depth_write != SCE_GXM_DEPTH_WRITE_DISABLED
        || (matches!(plan, BackFacePlan::Split | BackFacePlan::Back)
            && state.back_depth_write != SCE_GXM_DEPTH_WRITE_DISABLED))
}

/// One window of silent-state counts. See the module
/// documentation for what each count names.
#[derive(Default)]
pub(super) struct SilentStateWindow {
    scenes: u64,
    draws: u64,
    back_depth_func: u64,
    back_depth_write: u64,
    back_fragment: u64,
    back_depth_bias: u64,
    /// Border address modes 5, 6 and 7, per bound
    /// texture axis, fragment and vertex bindings alike.
    /// Mode 4 is repeat-ignore-border, whose repeat
    /// spelling is exact, so it is not counted.
    border: [u64; 3],
    front_polygon_nonfill: u64,
    /// Back-face non-fill, counted only under two-sided
    /// rendering: with it disabled the hardware applies
    /// the front mode to both faces, so a back mode
    /// standing alone diverges from nothing.
    back_polygon_nonfill: u64,
}

impl SilentStateWindow {
    /// Count one built draw: its render state, whether
    /// its back-face divergence was applied by the plan,
    /// and the `(u, v)` address modes of every texture
    /// it binds.
    pub(super) fn count_draw(
        &mut self,
        state: &RenderState,
        back_applied: bool,
        addr_modes: impl Iterator<Item = (u32, u32)>,
    ) {
        self.draws += 1;
        if state.two_sided != 0 {
            if !back_applied {
                let (func, write, fragment, bias) = back_divergence(state);
                self.back_depth_func += u64::from(func);
                self.back_depth_write += u64::from(write);
                self.back_fragment += u64::from(fragment);
                self.back_depth_bias += u64::from(bias);
            }
            if state.back_polygon_mode != 0 {
                self.back_polygon_nonfill += 1;
            }
        }
        if state.front_polygon_mode != 0 {
            self.front_polygon_nonfill += 1;
        }
        for (u, v) in addr_modes {
            for mode in [u, v] {
                if (5..=7).contains(&mode) {
                    self.border[(mode - 5) as usize] += 1;
                }
            }
        }
    }

    /// Close one built scene. Every window of scenes
    /// resets, and a window carrying any silent state
    /// returns its aggregated line; a clean window logs
    /// nothing, so a title that never asks stays silent
    /// in the log as well as in the picture.
    pub(super) fn finish_scene(&mut self) -> Option<String> {
        self.scenes += 1;
        if self.scenes < WINDOW_SCENES {
            return None;
        }
        let window = std::mem::take(self);
        if window.back_depth_func == 0
            && window.back_depth_write == 0
            && window.back_fragment == 0
            && window.back_depth_bias == 0
            && window.border == [0; 3]
            && window.front_polygon_nonfill == 0
            && window.back_polygon_nonfill == 0
        {
            return None;
        }
        Some(format!(
            "gxm silent state over {} scenes: {} draws built, unapplied back-face \
             divergence under two-sided depth-func {} depth-write {} fragment {} \
             depth-bias {}, border address modes 5/6/7 axis bindings {}/{}/{}, \
             non-fill polygon front {} back (two-sided) {} draws; rendered as front \
             depth/fragment, fill and clamp-to-edge",
            window.scenes,
            window.draws,
            window.back_depth_func,
            window.back_depth_write,
            window.back_fragment,
            window.back_depth_bias,
            window.border[0],
            window.border[1],
            window.border[2],
            window.front_polygon_nonfill,
            window.back_polygon_nonfill,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn counted(state: &RenderState, modes: &[(u32, u32)]) -> SilentStateWindow {
        let mut window = SilentStateWindow::default();
        window.count_draw(state, false, modes.iter().copied());
        window
    }

    #[test]
    fn silent_state_counts_are_exact() {
        // The guest default carries nothing silent.
        let window = counted(&RenderState::default(), &[(2, 2)]);
        assert_eq!(window.draws, 1);
        assert_eq!(
            (
                window.back_depth_func,
                window.back_depth_write,
                window.back_fragment,
                window.back_depth_bias,
                window.border,
                window.front_polygon_nonfill,
                window.back_polygon_nonfill
            ),
            (0, 0, 0, 0, [0; 3], 0, 0)
        );
        // Divergent back state with two-sided DISABLED
        // diverges from nothing: the hardware applies the
        // front state to both faces. The front non-fill
        // mode and the border modes still count, mode 4
        // (repeat-ignore-border, spelled exactly) does not.
        let mut state = RenderState {
            back_depth_func: 0,
            back_depth_write: SCE_GXM_DEPTH_WRITE_DISABLED,
            back_fragment_program_enable: SCE_GXM_FRAGMENT_PROGRAM_DISABLED,
            back_depth_bias_factor: -2,
            front_polygon_mode: 1,
            back_polygon_mode: 2,
            ..RenderState::default()
        };
        let window = counted(&state, &[(5, 6), (7, 4), (2, 5)]);
        assert_eq!(
            (
                window.back_depth_func,
                window.back_depth_write,
                window.back_fragment,
                window.back_depth_bias,
                window.border,
                window.front_polygon_nonfill,
                window.back_polygon_nonfill
            ),
            (0, 0, 0, 0, [2, 1, 1], 1, 0)
        );
        // The same state under two-sided rendering counts
        // every divergence and both non-fill faces, unless
        // the plan applied the back state.
        state.two_sided = 1;
        let window = counted(&state, &[]);
        assert_eq!(
            (
                window.back_depth_func,
                window.back_depth_write,
                window.back_fragment,
                window.back_depth_bias,
                window.front_polygon_nonfill,
                window.back_polygon_nonfill
            ),
            (1, 1, 1, 1, 1, 1)
        );
        let mut window = SilentStateWindow::default();
        window.count_draw(&state, true, [].into_iter());
        assert_eq!(
            (
                window.back_depth_func,
                window.back_depth_write,
                window.back_fragment,
                window.back_depth_bias
            ),
            (0, 0, 0, 0),
            "applied back state is not silent"
        );
        // Equal effective fields count nothing, padding
        // bits outside the depth-function field included.
        let state = RenderState {
            two_sided: 1,
            back_depth_func: RenderState::default().front_depth_func | 0x1,
            back_depth_write: SCE_GXM_DEPTH_WRITE_DISABLED,
            front_depth_write: SCE_GXM_DEPTH_WRITE_DISABLED,
            back_fragment_program_enable: SCE_GXM_FRAGMENT_PROGRAM_DISABLED,
            front_fragment_program_enable: SCE_GXM_FRAGMENT_PROGRAM_DISABLED,
            back_depth_bias_units: 3,
            front_depth_bias_units: 3,
            ..RenderState::default()
        };
        let window = counted(&state, &[]);
        assert_eq!(
            (
                window.back_depth_func,
                window.back_depth_write,
                window.back_fragment,
                window.back_depth_bias
            ),
            (0, 0, 0, 0)
        );
    }

    #[test]
    fn back_face_plan_covers_each_shape() {
        let divergent = RenderState {
            two_sided: 1,
            back_depth_func: 0,
            ..RenderState::default()
        };
        // No cull splits, CW keeps front only, CCW keeps
        // back only, an unknown cull cannot be spelled.
        assert_eq!(
            back_face_plan(&divergent, true, PRIM_TRIANGLES, true),
            BackFacePlan::Split
        );
        for (cull, want) in [
            (SCE_GXM_CULL_CW, BackFacePlan::Front),
            (SCE_GXM_CULL_CCW, BackFacePlan::Back),
            (3, BackFacePlan::Unapplied),
        ] {
            let state = RenderState {
                cull_mode: cull,
                ..divergent
            };
            assert_eq!(
                back_face_plan(&state, true, PRIM_TRIANGLE_STRIP, true),
                want
            );
        }
        // Non-MVP, faceless and payload-less draws stay
        // unapplied; two-sided off and no divergence need
        // no plan at all.
        assert_eq!(
            back_face_plan(&divergent, false, PRIM_TRIANGLES, true),
            BackFacePlan::Unapplied
        );
        assert_eq!(
            back_face_plan(&divergent, true, 0x0400_0000, true),
            BackFacePlan::Unapplied,
            "a line list has no faces"
        );
        assert_eq!(
            back_face_plan(&divergent, true, PRIM_TRIANGLE_FAN, false),
            BackFacePlan::Unapplied
        );
        let off = RenderState {
            two_sided: 0,
            ..divergent
        };
        assert_eq!(
            back_face_plan(&off, true, PRIM_TRIANGLES, true),
            BackFacePlan::Front
        );
        let equal = RenderState {
            two_sided: 1,
            ..RenderState::default()
        };
        assert_eq!(
            back_face_plan(&equal, true, PRIM_TRIANGLES, true),
            BackFacePlan::Front
        );
        // Bias alone diverges and splits.
        let bias = RenderState {
            two_sided: 1,
            back_depth_bias_units: 4,
            ..RenderState::default()
        };
        assert_eq!(
            back_face_plan(&bias, true, PRIM_TRIANGLES, true),
            BackFacePlan::Split
        );
    }

    #[test]
    fn depth_range_opaque_reads_the_back_write() {
        let back_only = RenderState {
            two_sided: 1,
            front_depth_write: SCE_GXM_DEPTH_WRITE_DISABLED,
            back_depth_write: 0,
            ..RenderState::default()
        };
        for plan in [BackFacePlan::Split, BackFacePlan::Back] {
            assert!(depth_range_opaque(&back_only, plan, true), "{plan:?}");
        }
        for plan in [BackFacePlan::Front, BackFacePlan::Unapplied] {
            assert!(!depth_range_opaque(&back_only, plan, true), "{plan:?}");
        }
        assert!(!depth_range_opaque(&back_only, BackFacePlan::Split, false));
        let front_only = RenderState {
            back_depth_write: SCE_GXM_DEPTH_WRITE_DISABLED,
            ..RenderState::default()
        };
        assert!(depth_range_opaque(&front_only, BackFacePlan::Split, true));
        let neither = RenderState {
            front_depth_write: SCE_GXM_DEPTH_WRITE_DISABLED,
            ..front_only
        };
        assert!(!depth_range_opaque(&neither, BackFacePlan::Split, true));
    }

    #[test]
    fn silent_state_window_logs_aggregated_and_resets() {
        let mut window = SilentStateWindow::default();
        let state = RenderState {
            front_polygon_mode: 1,
            ..RenderState::default()
        };
        window.count_draw(&state, false, [(5, 2)].into_iter());
        for _ in 1..WINDOW_SCENES {
            assert_eq!(window.finish_scene(), None);
        }
        let line = window.finish_scene().expect("aggregated line");
        assert!(
            line.contains("over 30 scenes: 1 draws built")
                && line.contains("border address modes 5/6/7 axis bindings 1/0/0")
                && line.contains("non-fill polygon front 1 back (two-sided) 0"),
            "{line}"
        );
        // The next window starts clean: a full window
        // with no silent state logs nothing.
        window.count_draw(&RenderState::default(), false, [(2, 2)].into_iter());
        for _ in 0..WINDOW_SCENES {
            assert_eq!(window.finish_scene(), None);
        }
        assert_eq!(window.draws, 0);
    }
}
