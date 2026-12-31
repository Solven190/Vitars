//! Scene lifecycle and the command pair, written from zero
//! for the refounded renderer (`docs/vulkan-restructure.md`,
//! restart 2026-12-27).
//!
//! One eligible scene records into a pair of command buffers
//! in the current frame slot: prerender carries uploads,
//! surface transitions and casted views, render carries the
//! passes and draws. The pair submits in that order, always:
//! render reads what prerender prepared, so the order is a
//! property of the lifecycle, not a choice each caller
//! re-makes.
//!
//! This file owns the lifecycle as a state machine with no
//! Vulkan handles, so every illegal order refuses by name
//! instead of recording a corrupt buffer:
//!
//! - prerender records first and finishes before render
//!   begins; a draw cannot land in prerender and an upload
//!   cannot land in render;
//! - passes open and close inside render, one at a time, and
//!   a draw records only inside an open pass, numbered in
//!   submission order;
//! - a scene ends only with no pass open, submits only after
//!   it ends, and abandons from any recording phase: a
//!   refused or failed scene leaves nothing half-submitted,
//!   and its slot returns through the frame ring's abandon;
//! - eligibility is judged whole before this file sees the
//!   scene (`eligibility`): nothing here re-judges a refusal
//!   family, and no partial scene is ever recorded;
//! - the scene's transform context (orientation, guest
//!   extent, scale, judged in `transform`) is fixed at
//!   begin: a draw judged under another context refuses
//!   by name instead of recording turned or scaled
//!   against a target it was not judged for. Orientation
//!   itself never rotates guest recording; it rides the
//!   context so the present quad inverts it exactly once.
//!
//! The caller owns the actual command buffers and records
//! into them as this state machine admits each step. A test
//! below drives the machine alongside real ash recording on
//! lavapipe (clear, triangle, exact pixel readback) so the
//! lifecycle is proven against a device, not only on paper.

use super::transform::{DrawTransform, SceneTransform};

/// Which buffer of the pair a step belongs to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CommandBufferRole {
    Prerender,
    Render,
}

/// The pair's submit order, fixed: prerender prepares what
/// render reads.
pub const SUBMIT_ORDER: [CommandBufferRole; 2] =
    [CommandBufferRole::Prerender, CommandBufferRole::Render];

/// Where the current scene stands.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ScenePhase {
    #[default]
    Idle,
    /// Recording uploads and transitions.
    Prerender,
    /// Recording passes and draws.
    Render,
    /// Recording complete, waiting for submission.
    Ended,
    /// One chain pass recorded whole into its own pair,
    /// waiting for the chain's one submission; the next
    /// pass may record beside it.
    Recorded,
    /// Submitted; the slot fence now owns its lifetime.
    Submitted,
    /// Refused or failed before submission; nothing recorded
    /// will run.
    Abandoned,
}

/// Why a lifecycle step refused. Named so the log spells the
/// condition; a refused step changes no state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SceneRefusal {
    /// The scene is in the wrong phase for this step
    /// (beginning twice, drawing in prerender, submitting
    /// before the scene ends, abandoning after submission).
    WrongPhase,
    /// A pass is already open; passes do not nest.
    PassAlreadyOpen,
    /// No pass is open to draw into or to close.
    NoPassOpen,
    /// The scene cannot end while a pass is open.
    PassStillOpen,
    /// The draw was judged under another transform
    /// context (orientation, guest extent or scale) than
    /// the scene began with, or the scene began with no
    /// context to judge it against.
    TransformMismatch,
}

/// One scene's lifecycle: phase, open pass, and the counts a
/// frame log reads. Reused scene after scene; cumulative
/// counters survive, per-scene counts reset at begin.
#[derive(Debug, Default)]
pub struct SceneRecorder {
    phase: ScenePhase,
    context: Option<SceneTransform>,
    pass_open: bool,
    prerender_ops: u64,
    passes: u64,
    draws: u64,
    scenes_submitted: u64,
    scenes_abandoned: u64,
    total_draws: u64,
}

impl SceneRecorder {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn phase(&self) -> ScenePhase {
        self.phase
    }

    /// The transform context the live scene began with,
    /// where it began with one.
    pub fn context(&self) -> Option<SceneTransform> {
        self.context
    }

    pub fn prerender_ops(&self) -> u64 {
        self.prerender_ops
    }

    pub fn passes(&self) -> u64 {
        self.passes
    }

    pub fn draws(&self) -> u64 {
        self.draws
    }

    pub fn scenes_submitted(&self) -> u64 {
        self.scenes_submitted
    }

    pub fn scenes_abandoned(&self) -> u64 {
        self.scenes_abandoned
    }

    pub fn total_draws(&self) -> u64 {
        self.total_draws
    }

    /// Begin an eligible scene: prerender opens. Refused
    /// while a scene is recording or ended-but-unsubmitted,
    /// so a scene is never silently overwritten.
    pub fn begin(&mut self) -> Result<(), SceneRefusal> {
        self.begin_in(None)
    }

    /// Begin an eligible scene under its transform
    /// context: every transformed draw of the scene is
    /// judged against this context whole.
    pub fn begin_transformed(&mut self, context: SceneTransform) -> Result<(), SceneRefusal> {
        self.begin_in(Some(context))
    }

    fn begin_in(&mut self, context: Option<SceneTransform>) -> Result<(), SceneRefusal> {
        match self.phase {
            ScenePhase::Idle
            | ScenePhase::Submitted
            | ScenePhase::Abandoned
            | ScenePhase::Recorded => {
                self.phase = ScenePhase::Prerender;
                self.context = context;
                self.pass_open = false;
                self.prerender_ops = 0;
                self.passes = 0;
                self.draws = 0;
                Ok(())
            }
            _ => Err(SceneRefusal::WrongPhase),
        }
    }

    /// Count one prerender operation: an upload, a surface
    /// transition, a casted view.
    pub fn note_prerender_op(&mut self) -> Result<(), SceneRefusal> {
        if self.phase != ScenePhase::Prerender {
            return Err(SceneRefusal::WrongPhase);
        }
        self.prerender_ops += 1;
        Ok(())
    }

    /// Prerender is complete; render opens. From here the
    /// bound state of `draw` starts invalid, because render
    /// is a different command buffer.
    pub fn finish_prerender(&mut self) -> Result<(), SceneRefusal> {
        if self.phase != ScenePhase::Prerender {
            return Err(SceneRefusal::WrongPhase);
        }
        self.phase = ScenePhase::Render;
        Ok(())
    }

    pub fn begin_pass(&mut self) -> Result<(), SceneRefusal> {
        if self.phase != ScenePhase::Render {
            return Err(SceneRefusal::WrongPhase);
        }
        if self.pass_open {
            return Err(SceneRefusal::PassAlreadyOpen);
        }
        self.pass_open = true;
        self.passes += 1;
        Ok(())
    }

    /// Count one draw in the open pass and return its order
    /// in the scene, from zero. Draw order is submission
    /// order; nothing reorders draws after this.
    pub fn note_draw(&mut self) -> Result<u64, SceneRefusal> {
        if self.phase != ScenePhase::Render {
            return Err(SceneRefusal::WrongPhase);
        }
        if !self.pass_open {
            return Err(SceneRefusal::NoPassOpen);
        }
        let order = self.draws;
        self.draws += 1;
        self.total_draws += 1;
        Ok(order)
    }

    /// Count one draw judged under `transform`, refusing
    /// where its context is not the scene's: the viewport,
    /// scissor and clip factors were judged for another
    /// orientation, extent or scale, and recording them
    /// here would apply that judgement to the wrong
    /// target. A refused draw counts nothing.
    pub fn note_transformed_draw(
        &mut self,
        transform: &DrawTransform,
    ) -> Result<u64, SceneRefusal> {
        if self.context != Some(transform.context) {
            return Err(SceneRefusal::TransformMismatch);
        }
        self.note_draw()
    }

    pub fn end_pass(&mut self) -> Result<(), SceneRefusal> {
        if self.phase != ScenePhase::Render {
            return Err(SceneRefusal::WrongPhase);
        }
        if !self.pass_open {
            return Err(SceneRefusal::NoPassOpen);
        }
        self.pass_open = false;
        Ok(())
    }

    /// Recording is complete. The pair may now submit, in
    /// [`SUBMIT_ORDER`], and nothing may record further.
    pub fn end_scene(&mut self) -> Result<(), SceneRefusal> {
        if self.phase != ScenePhase::Render {
            return Err(SceneRefusal::WrongPhase);
        }
        if self.pass_open {
            return Err(SceneRefusal::PassStillOpen);
        }
        self.phase = ScenePhase::Ended;
        Ok(())
    }

    /// The order the caller submits the pair in, available
    /// only once the scene has ended.
    pub fn submit_order(&self) -> Result<[CommandBufferRole; 2], SceneRefusal> {
        if self.phase != ScenePhase::Ended {
            return Err(SceneRefusal::WrongPhase);
        }
        Ok(SUBMIT_ORDER)
    }

    pub fn mark_submitted(&mut self) -> Result<(), SceneRefusal> {
        if self.phase != ScenePhase::Ended {
            return Err(SceneRefusal::WrongPhase);
        }
        self.phase = ScenePhase::Submitted;
        self.scenes_submitted += 1;
        Ok(())
    }

    /// One chain pass stands recorded in its own pair:
    /// the next pass records beside it, and the chain's
    /// one submission submits every pair in guest order.
    pub fn mark_recorded(&mut self) -> Result<(), SceneRefusal> {
        if self.phase != ScenePhase::Ended {
            return Err(SceneRefusal::WrongPhase);
        }
        self.phase = ScenePhase::Recorded;
        Ok(())
    }

    /// The chain's one submission carried `passes`
    /// recorded pairs behind its one fence.
    pub fn mark_chain_submitted(&mut self, passes: u64) -> Result<(), SceneRefusal> {
        if self.phase != ScenePhase::Recorded || passes == 0 {
            return Err(SceneRefusal::WrongPhase);
        }
        self.phase = ScenePhase::Submitted;
        self.scenes_submitted += passes;
        Ok(())
    }

    /// A recorded chain refused or failed before its one
    /// submission: nothing recorded will run.
    pub fn abandon_recorded(&mut self, passes: u64) -> Result<(), SceneRefusal> {
        if self.phase != ScenePhase::Recorded || passes == 0 {
            return Err(SceneRefusal::WrongPhase);
        }
        self.phase = ScenePhase::Abandoned;
        self.pass_open = false;
        self.scenes_abandoned += passes;
        Ok(())
    }

    /// Abandon before submission: the scene was refused
    /// whole, recording failed, or the pool ran dry. After
    /// submission there is nothing to abandon; the fence
    /// owns the slot.
    pub fn abandon(&mut self) -> Result<(), SceneRefusal> {
        match self.phase {
            ScenePhase::Prerender | ScenePhase::Render | ScenePhase::Ended => {
                self.phase = ScenePhase::Abandoned;
                self.pass_open = false;
                self.scenes_abandoned += 1;
                Ok(())
            }
            _ => Err(SceneRefusal::WrongPhase),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_scene_walks_the_pair_in_order() {
        let mut scene = SceneRecorder::new();
        assert_eq!(scene.phase(), ScenePhase::Idle);
        assert_eq!(scene.note_draw(), Err(SceneRefusal::WrongPhase));
        assert_eq!(scene.submit_order(), Err(SceneRefusal::WrongPhase));

        scene.begin().expect("begin");
        assert_eq!(scene.begin(), Err(SceneRefusal::WrongPhase));
        scene.note_prerender_op().expect("upload");
        scene.note_prerender_op().expect("transition");
        assert_eq!(scene.begin_pass(), Err(SceneRefusal::WrongPhase));
        assert_eq!(scene.note_draw(), Err(SceneRefusal::WrongPhase));

        scene.finish_prerender().expect("render opens");
        assert_eq!(scene.note_prerender_op(), Err(SceneRefusal::WrongPhase));
        assert_eq!(scene.note_draw(), Err(SceneRefusal::NoPassOpen));
        scene.begin_pass().expect("pass");
        assert_eq!(scene.begin_pass(), Err(SceneRefusal::PassAlreadyOpen));
        assert_eq!(scene.note_draw(), Ok(0));
        assert_eq!(scene.note_draw(), Ok(1));
        assert_eq!(scene.end_scene(), Err(SceneRefusal::PassStillOpen));
        scene.end_pass().expect("close pass");
        assert_eq!(scene.end_pass(), Err(SceneRefusal::NoPassOpen));

        scene.begin_pass().expect("second pass");
        assert_eq!(scene.note_draw(), Ok(2), "order survives pass boundaries");
        scene.end_pass().expect("close second pass");
        scene.end_scene().expect("end");
        assert_eq!(scene.note_draw(), Err(SceneRefusal::WrongPhase));
        assert_eq!(
            scene.submit_order(),
            Ok([CommandBufferRole::Prerender, CommandBufferRole::Render])
        );
        scene.mark_submitted().expect("submit");
        assert_eq!(scene.abandon(), Err(SceneRefusal::WrongPhase));
        assert_eq!(scene.scenes_submitted(), 1);
        assert_eq!(scene.prerender_ops(), 2);
        assert_eq!(scene.passes(), 2);
        assert_eq!(scene.draws(), 3);
        assert_eq!(scene.total_draws(), 3);

        // The next scene resets per-scene counts, keeps totals.
        scene.begin().expect("next scene");
        assert_eq!(scene.draws(), 0);
        assert_eq!(scene.total_draws(), 3);
    }

    #[test]
    fn a_draw_judged_under_another_context_refuses_by_name() {
        use super::super::transform::{GuestGeometry, Orientation, judge};
        use vitars_platform::gpu::RegionClip;

        let context = SceneTransform {
            orientation: Orientation::Rotate90,
            guest_extent: (8, 4),
            scale: 1,
            viewport_limits: super::super::transform::ViewportLimits::FLOOR,
        };
        let guest = GuestGeometry {
            viewport_enable: 0,
            viewport: [4.0, 4.0, 2.0, -2.0, 0.5, 0.5],
            region_clip: RegionClip {
                mode: RegionClip::NONE,
                rect: [0; 4],
            },
        };
        let judged = judge(context, &guest).expect("judged");
        let mut turned = context;
        turned.orientation = Orientation::Identity;
        let foreign = judge(turned, &guest).expect("foreign");

        let mut scene = SceneRecorder::new();
        scene.begin_transformed(context).expect("begin");
        assert_eq!(scene.context(), Some(context));
        scene.finish_prerender().expect("render");
        scene.begin_pass().expect("pass");
        assert_eq!(scene.note_transformed_draw(&judged), Ok(0));
        assert_eq!(
            scene.note_transformed_draw(&foreign),
            Err(SceneRefusal::TransformMismatch)
        );
        assert_eq!(scene.draws(), 1, "refused draw counted nothing");
        scene.end_pass().expect("close");
        scene.end_scene().expect("end");
        scene.mark_submitted().expect("submit");

        // A scene begun with no context judges no
        // transformed draw: absence is not identity.
        scene.begin().expect("plain begin");
        assert_eq!(scene.context(), None);
        scene.finish_prerender().expect("render");
        scene.begin_pass().expect("pass");
        assert_eq!(
            scene.note_transformed_draw(&judged),
            Err(SceneRefusal::TransformMismatch)
        );
    }

    #[test]
    fn abandoning_leaves_nothing_half_submitted() {
        let mut scene = SceneRecorder::new();
        assert_eq!(scene.abandon(), Err(SceneRefusal::WrongPhase));
        scene.begin().expect("begin");
        scene.finish_prerender().expect("render");
        scene.begin_pass().expect("pass");
        scene.note_draw().expect("draw");
        scene.abandon().expect("abandon mid-pass");
        assert_eq!(scene.phase(), ScenePhase::Abandoned);
        assert_eq!(scene.scenes_abandoned(), 1);
        assert_eq!(scene.submit_order(), Err(SceneRefusal::WrongPhase));

        scene.begin().expect("scene after abandon");
        scene.finish_prerender().expect("render");
        scene.end_scene().expect("empty scene ends");
        scene.abandon().expect("abandon before submit");
        assert_eq!(scene.scenes_abandoned(), 2);
        assert_eq!(scene.scenes_submitted(), 0);
    }

    #[test]
    fn chain_passes_record_beside_each_other_then_submit_once() {
        let mut scene = SceneRecorder::new();
        for _ in 0..3 {
            scene.begin().expect("pass begins beside recorded passes");
            scene.finish_prerender().expect("render");
            scene.begin_pass().expect("pass");
            scene.note_draw().expect("draw");
            scene.end_pass().expect("close");
            scene.end_scene().expect("end");
            scene.mark_recorded().expect("recorded for the chain");
        }
        assert_eq!(scene.scenes_submitted(), 0);
        scene.mark_chain_submitted(3).expect("one submission");
        assert_eq!(scene.scenes_submitted(), 3);
        assert_eq!(scene.abandon_recorded(3), Err(SceneRefusal::WrongPhase));

        // An aborted recorded chain counts its passes
        // abandoned and submits none of them.
        scene.begin().expect("next chain");
        scene.finish_prerender().expect("render");
        scene.end_scene().expect("end");
        scene.mark_recorded().expect("recorded");
        scene.abandon_recorded(1).expect("abort before submit");
        assert_eq!(scene.scenes_abandoned(), 1);
        assert_eq!(scene.scenes_submitted(), 3);
    }
}

#[cfg(test)]
#[path = "scene_device_test.rs"]
mod device_test;

#[cfg(test)]
#[path = "scene_golden_test.rs"]
mod golden_tests;
