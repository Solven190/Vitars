//! Aggregated counters for guest state the renderer
//! carries unapplied.
//!
//! The draw the builder hands the renderer names the
//! FRONT depth function, depth write and fragment
//! program enable, rasterises every polygon filled, and
//! spells the border address modes as clamp-to-edge.
//! Under two-sided rendering the guest's back-face depth
//! and fragment state may diverge from the front, a
//! polygon mode may ask for a non-fill raster, and a
//! border mode may ask for a border colour: each is
//! silently rendered as the front, fill or clamp
//! spelling today. These counters name how often a
//! title actually asks, aggregated over a window of
//! built scenes, so implementing any of them is decided
//! by a phone log instead of a guess. They count draws
//! CARRYING the state, not fragments it reached: culling,
//! coverage and whether a bound sampler is sampled are
//! not judged here.

use super::{SCE_GXM_DEPTH_WRITE_DISABLED, SCE_GXM_FRAGMENT_PROGRAM_DISABLED};
use crate::capture::RenderState;

/// Built scenes per aggregated log line, matching the
/// direct Vulkan chain timing window.
const WINDOW_SCENES: u64 = 30;

/// One window of silent-state counts. See the module
/// documentation for what each count names.
#[derive(Default)]
pub(super) struct SilentStateWindow {
    scenes: u64,
    draws: u64,
    back_depth_func: u64,
    back_depth_write: u64,
    back_fragment: u64,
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
    /// Count one built draw: its render state and the
    /// `(u, v)` address modes of every texture it binds.
    pub(super) fn count_draw(
        &mut self,
        state: &RenderState,
        addr_modes: impl Iterator<Item = (u32, u32)>,
    ) {
        self.draws += 1;
        if state.two_sided != 0 {
            // The fields as the renderer reads the front
            // ones: the depth function's three bits, and
            // the disabled words for write and fragment.
            // Padding bits outside those fields diverge
            // from nothing the hardware applies.
            if (state.back_depth_func >> 22) & 0x7 != (state.front_depth_func >> 22) & 0x7 {
                self.back_depth_func += 1;
            }
            if (state.back_depth_write == SCE_GXM_DEPTH_WRITE_DISABLED)
                != (state.front_depth_write == SCE_GXM_DEPTH_WRITE_DISABLED)
            {
                self.back_depth_write += 1;
            }
            if (state.back_fragment_program_enable == SCE_GXM_FRAGMENT_PROGRAM_DISABLED)
                != (state.front_fragment_program_enable
                    == SCE_GXM_FRAGMENT_PROGRAM_DISABLED)
            {
                self.back_fragment += 1;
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
            && window.border == [0; 3]
            && window.front_polygon_nonfill == 0
            && window.back_polygon_nonfill == 0
        {
            return None;
        }
        Some(format!(
            "gxm silent state over {} scenes: {} draws built, back-face divergence \
             under two-sided depth-func {} depth-write {} fragment {}, border address \
             modes 5/6/7 axis bindings {}/{}/{}, non-fill polygon front {} back \
             (two-sided) {} draws; rendered as front depth/fragment, fill and \
             clamp-to-edge",
            window.scenes,
            window.draws,
            window.back_depth_func,
            window.back_depth_write,
            window.back_fragment,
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
        window.count_draw(state, modes.iter().copied());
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
                window.border,
                window.front_polygon_nonfill,
                window.back_polygon_nonfill
            ),
            (0, 0, 0, [0; 3], 0, 0)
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
                window.border,
                window.front_polygon_nonfill,
                window.back_polygon_nonfill
            ),
            (0, 0, 0, [2, 1, 1], 1, 0)
        );
        // The same state under two-sided rendering counts
        // every divergence and both non-fill faces.
        state.two_sided = 1;
        let window = counted(&state, &[]);
        assert_eq!(
            (
                window.back_depth_func,
                window.back_depth_write,
                window.back_fragment,
                window.front_polygon_nonfill,
                window.back_polygon_nonfill
            ),
            (1, 1, 1, 1, 1)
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
            ..RenderState::default()
        };
        let window = counted(&state, &[]);
        assert_eq!(
            (
                window.back_depth_func,
                window.back_depth_write,
                window.back_fragment
            ),
            (0, 0, 0)
        );
    }

    #[test]
    fn silent_state_window_logs_aggregated_and_resets() {
        let mut window = SilentStateWindow::default();
        let state = RenderState {
            front_polygon_mode: 1,
            ..RenderState::default()
        };
        window.count_draw(&state, [(5, 2)].into_iter());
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
        window.count_draw(&RenderState::default(), [(2, 2)].into_iter());
        for _ in 0..WINDOW_SCENES {
            assert_eq!(window.finish_scene(), None);
        }
        assert_eq!(window.draws, 0);
    }
}
