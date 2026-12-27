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
//!   family, and no partial scene is ever recorded.
//!
//! The caller owns the actual command buffers and records
//! into them as this state machine admits each step. A test
//! below drives the machine alongside real ash recording on
//! lavapipe (clear, triangle, exact pixel readback) so the
//! lifecycle is proven against a device, not only on paper.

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
}

/// One scene's lifecycle: phase, open pass, and the counts a
/// frame log reads. Reused scene after scene; cumulative
/// counters survive, per-scene counts reset at begin.
#[derive(Debug, Default)]
pub struct SceneRecorder {
    phase: ScenePhase,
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
        match self.phase {
            ScenePhase::Idle | ScenePhase::Submitted | ScenePhase::Abandoned => {
                self.phase = ScenePhase::Prerender;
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
}

#[cfg(test)]
#[path = "scene_device_test.rs"]
mod device_test;
