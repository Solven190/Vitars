//! The Vulkan backend in the Android frame loop, the
//! one GPU backend. A fresh guest frame draws whole
//! on the recorder or not at all: an eligible chain's
//! final image presents in place from its retained GPU
//! image, its small targets write back to guest memory,
//! and a refused chain and every CPU or software picture
//! present through the same swapchain quad. A deferrable
//! chain holds across the guest's next frame and the
//! next present head finishes it, its writebacks landing
//! one frame late under their fingerprint guard.

use std::collections::HashSet;
use std::ffi::c_void;

use vitars_core::capture::{DisplayFrame, Scene};
use vitars_core::software_rasterizer::RenderSceneBuilder;
use vitars_gpu::renderer::chain_finish::GuestPendingChain;
use vitars_gpu::renderer::guest::{
    GuestChainTarget, GuestError, GuestFinalImage, GuestRecorder,
};
use vitars_gpu::renderer::present::{
    PresentOutcome as RefoundedOutcome, Scaling as RefoundedScaling,
};
use vitars_gpu::renderer::recorder::RecorderError;
use vitars_core::rtt_writeback::apply_rtt_writebacks;
use vitars_platform::gpu::RenderScene;

use crate::gfx::{
    FramePath, HeldWritebacks, OwedDepthWriteback, OwedWriteback, Scaling,
    apply_depth_writebacks, clear_colour, drawn_picture, frame_path,
    land_owed_writebacks, plan_depth_writebacks, plan_writebacks,
    select_writebacks, stash_owed_writebacks,
    release_window, render_gxm_frame_presenting, retained_skip_allowed,
};

/// Admit one refusal line to the log: once per
/// distinct detail under its family, not once per
/// family, so a later site under the same family
/// still names itself. The set stands capped, so a
/// detail spelling an address per frame cannot fill
/// the log or the set without bound.
fn refusal_log_admit(logged: &mut HashSet<String>, shape: &str, what: &str) -> bool {
    const CAP: usize = 64;
    let key = format!("{shape}\u{1}{what}");
    if logged.contains(&key) || logged.len() >= CAP {
        return false;
    }
    logged.insert(key);
    true
}

/// GPU state bound to the Kotlin surface on the
/// refounded renderer. Declared pending first, then
/// recorder, so a drop strands no held flight and
/// destroys the swapchain and device before the
/// window reference releases.
pub(crate) struct RefoundedGfx {
    /// A drawn chain held across the guest's next
    /// frame: submitted whole, its picture already
    /// presenting from the predicted final image, its
    /// fence and writebacks owed at the next present.
    /// Declared before the recorder so a drop strands
    /// no flight over a dead device.
    pending: Option<GuestPendingChain>,
    /// The colour and depth writebacks the held chain
    /// owes guest memory, planned and fingerprinted
    /// from its frame's scenes while the guest stood
    /// stopped, landed at the finish head under that
    /// guard.
    pending_writebacks: HeldWritebacks,
    /// Writebacks harvested where no guest access was
    /// at hand - a resize or release finishing the held
    /// chain - owed to the next present that has it.
    owed_writebacks: Vec<OwedWriteback>,
    owed_depth_writebacks: Vec<OwedDepthWriteback>,
    owed_logged: bool,
    recorder: Option<GuestRecorder>,
    window: *mut c_void,
    width: u32,
    height: u32,
    pub(crate) scaling: Scaling,
    adapter_name: String,
    scene_builder: RenderSceneBuilder,
    /// The latest CPU or software picture, retained for
    /// scene-less presents. Mutually exclusive with
    /// `last_image`: whichever is set is the picture a
    /// retained present repeats.
    pub(crate) last_picture: Option<DisplayFrame>,
    /// The latest drawn picture still on the GPU,
    /// presented in place from its retained image.
    last_image: Option<GuestFinalImage>,
    /// Identity of `last_picture`, bumped for every new
    /// picture and kept for a retained re-present, so
    /// the quad can skip re-uploading an unchanged
    /// frame.
    picture_seq: u64,
    /// The picture already on screen, as (sequence,
    /// width, height, scaling): a retained present of
    /// the same picture at the same size is skipped
    /// instead of re-presenting the full-screen quad on
    /// every shell loop iteration.
    presented: Option<(u64, u32, u32, Scaling)>,
    /// A picture stands on the panel through this
    /// backend: a retained present with no picture left
    /// must leave it there, never clear over it.
    panel_has_picture: bool,
    drawn_logged: bool,
    /// Refusal details already logged: one line per
    /// distinct detail under its family, capped, so a
    /// title that never qualifies cannot fill the log
    /// per frame and a later site still names itself.
    refusal_logged: HashSet<String>,
    pub(crate) pending_error: Option<String>,
    /// A resize failure waiting for the next present,
    /// which reports it and releases the backend.
    pub(crate) broken: Option<String>,
    /// The presentation surface stands lost, or a
    /// present failed fatally: the window releases
    /// whole and the bridge rebuilds on the next
    /// surface.
    surface_lost: bool,
    frames: u64,
}

// SAFETY: same as the proven backend - the window
// pointer and the recorder are only touched through
// `&mut self`, and every `Gfx` lives behind the bridge
// lock, so no two threads ever hold it at once.
unsafe impl Send for RefoundedGfx {}

impl RefoundedGfx {
    /// Open the Vulkan renderer on an already acquired
    /// native window. Takes ownership of the window
    /// reference only on success; on failure the caller
    /// still owns it and releases it.
    pub(crate) fn open(
        window: *mut c_void,
        width: u32,
        height: u32,
        cache_dir: &std::path::Path,
    ) -> Result<RefoundedGfx, String> {
        #[cfg(target_os = "android")]
        {
            let recorder =
                GuestRecorder::open_android(window, width, height, cache_dir)
                    .map_err(|why| format!("{why:?}"))?;
            // The builder uploads decoded RGBA, never BC blocks.
            vitars_platform::gpu::set_block_family(vitars_platform::gpu::BlockFamily::None);
            tracing::info!(
                target: "vitars::gxm",
                "Vulkan renderer owns the window; eligible GXM frames draw on it \
                 and present their final image in place, a deferrable \
                 chain holding across the next guest frame, other frames \
                 present through its swapchain quad"
            );
            Ok(RefoundedGfx {
                pending: None,
                pending_writebacks: HeldWritebacks::default(),
                owed_writebacks: Vec::new(),
                owed_depth_writebacks: Vec::new(),
                owed_logged: false,
                recorder: Some(recorder),
                window,
                width,
                height,
                scaling: Scaling::Fit,
                adapter_name: "refounded Vulkan".to_string(),
                scene_builder: RenderSceneBuilder::new(),
                last_picture: None,
                last_image: None,
                picture_seq: 0,
                presented: None,
                panel_has_picture: false,
                drawn_logged: false,
                refusal_logged: HashSet::new(),
                pending_error: None,
                broken: None,
                surface_lost: false,
                frames: 0,
            })
        }
        #[cfg(not(target_os = "android"))]
        {
            let _ = (window, width, height, cache_dir);
            Err("refounded renderer needs an Android window".to_string())
        }
    }

    pub(crate) fn window(&self) -> *mut c_void {
        self.window
    }

    pub(crate) fn surface_lost(&self) -> bool {
        self.surface_lost
    }

    /// Mark the backend lost after a fatal present
    /// failure, so the bridge drops and rebuilds it
    /// instead of parking a released backend idle.
    pub(crate) fn mark_lost(&mut self) {
        self.surface_lost = true;
    }

    fn note_surface_lost(&mut self, why: &GuestError) {
        if why.is_surface_lost() {
            self.surface_lost = true;
        }
    }

    pub(crate) fn adapter_name(&self) -> &str {
        &self.adapter_name
    }

    pub(crate) fn resize(&mut self, width: u32, height: u32) -> bool {
        let (width, height) = (width.max(1), height.max(1));
        if width == self.width && height == self.height {
            return false;
        }
        self.presented = None;
        self.panel_has_picture = false;
        // A real resize recreates the swapchain: the
        // held chain finishes first, its writebacks
        // stashing owed to the next present with guest
        // access, so nothing it named stands under the
        // recreation.
        if let Err(why) = self.finish_held_quiet() {
            self.broken = Some(why);
        }
        self.width = width;
        self.height = height;
        if let Some(recorder) = self.recorder.as_mut()
            && let Err(why) = recorder.resize_present(width, height)
        {
            if why.is_surface_lost() {
                self.surface_lost = true;
            }
            self.broken = Some(format!("refounded Vulkan resize failed: {why:?}"));
        }
        true
    }

    pub(crate) fn release(&mut self) {
        self.presented = None;
        self.panel_has_picture = false;
        if let Err(why) = self.finish_held_quiet() {
            tracing::warn!(
                target: "vitars::gxm",
                "held refounded chain finish failed at release ({why})"
            );
        }
        if !self.owed_writebacks.is_empty() || !self.owed_depth_writebacks.is_empty() {
            // No guest access ever came back for these:
            // name the loss instead of dropping silently.
            tracing::warn!(
                target: "vitars::gxm",
                "dropping {} colour and {} depth writeback(s) owed at refounded release",
                self.owed_writebacks.len(),
                self.owed_depth_writebacks.len()
            );
            self.owed_writebacks.clear();
            self.owed_depth_writebacks.clear();
        }
        // The recorder's swapchain and device go before
        // the window reference the caller took releases.
        drop(self.pending.take());
        drop(self.recorder.take());
        release_window(std::mem::replace(&mut self.window, std::ptr::null_mut()));
    }

    /// One frame through the Vulkan swapchain. `Err`
    /// is fatal: the caller finishes the held chain,
    /// releases the backend and lets the bridge rebuild
    /// it. A refused chain is not an error, it
    /// software-renders whole here.
    pub(crate) fn present(
        &mut self,
        scenes: &[Scene],
        presents: &[u32],
        display: (u32, u32),
        fresh: bool,
        cpu_frame: Option<&DisplayFrame>,
        read_guest: &mut impl FnMut(u32, usize) -> Vec<u8>,
        write_guest: &mut impl FnMut(u32, &[u8]),
    ) -> Result<bool, String> {
        if let Some(why) = self.broken.take() {
            self.presented = None;
            return Err(why);
        }
        if cpu_frame.is_some() || fresh {
            self.scene_builder.begin_frame();
        }
        let path = frame_path(scenes, fresh, cpu_frame.is_some());
        if path == FramePath::Retained
            && retained_skip_allowed(
                self.pending.as_ref().map(|pending| pending.held_elapsed()),
                !self.owed_writebacks.is_empty() || !self.owed_depth_writebacks.is_empty(),
            )
            && self.presented
                == Some((self.picture_seq, self.width, self.height, self.scaling))
        {
            // The held chain may skip only while young:
            // an owed finish cannot strand behind a shell
            // loop that presents nothing new.
            return Ok(true);
        }
        if path != FramePath::EligibleScenes {
            // A retained, CPU or software present
            // finishes the held chain first: its fence
            // drain overlapped the guest frame, and its
            // writebacks land before this frame's
            // picture replaces the held one. An eligible
            // frame finishes it inside the draw, after
            // building the next scenes.
            self.finish_held(read_guest, write_guest)?;
        }
        match path {
            FramePath::Cpu => {
                self.last_image = None;
                self.last_picture = cpu_frame.cloned();
                self.picture_seq = self.picture_seq.wrapping_add(1);
            }
            FramePath::Software => {
                self.last_image = None;
                self.last_picture = Some(render_gxm_frame_presenting(scenes, display, presents.last().copied()));
                self.picture_seq = self.picture_seq.wrapping_add(1);
            }
            FramePath::Retained => {}
            FramePath::EligibleScenes => {
                self.draw_chain(scenes, presents.last().copied(), display, read_guest, write_guest)?;
                self.picture_seq = self.picture_seq.wrapping_add(1);
            }
        }
        if path == FramePath::Retained
            && self.last_image.is_none()
            && self.last_picture.is_none()
            && self.panel_has_picture
        {
            // Nothing retained stands behind the picture
            // already on the panel: leave it there instead
            // of clearing black over it.
            if self.refusal_logged.insert("retained-no-picture".to_string()) {
                tracing::warn!(
                    target: "vitars::gxm",
                    "refounded retained present has no picture left; \
                     leaving the panel picture instead of clearing black"
                );
            }
            return Ok(true);
        }
        let landed = self.present_quad()?;
        self.frames += 1;
        if (self.frames.is_multiple_of(30) || self.frames.is_power_of_two())
            && let Some(recorder) = self.recorder.as_ref()
        {
            tracing::info!(target: "vitars::gxm", "{}", recorder.summary());
        }
        Ok(landed)
    }

    /// Draw one fresh guest frame whole, or software
    /// render it whole: never part refounded and part
    /// software. The held chain finishes before this
    /// frame's scenes build, so its writebacks land
    /// before snapshots read guest memory. A
    /// deferrable chain then holds across
    /// the next guest frame, its predicted final image
    /// in `last_image` presenting queued behind it and
    /// its small targets writing back at the next head;
    /// a chain the gate refuses finishes here and its
    /// small targets write back before the present, as
    /// the synchronous proven path lands them.
    fn draw_chain(
        &mut self,
        scenes: &[Scene],
        presented: Option<u32>,
        display: (u32, u32),
        read_guest: &mut impl FnMut(u32, usize) -> Vec<u8>,
        write_guest: &mut impl FnMut(u32, &[u8]),
    ) -> Result<(), String> {
        // The held chain finishes before this frame's
        // scenes build, so its writebacks land in guest
        // memory before texture snapshots and unwritten
        // verdicts read that memory. Building first
        // judged this frame against bytes the held
        // chain was about to overwrite.
        self.finish_held(read_guest, write_guest)?;
        let render_scenes: Vec<RenderScene> =
            scenes.iter().map(|scene| self.scene_builder.build(scene)).collect();
        let Some(recorder) = self.recorder.as_mut() else {
            return Err("refounded renderer was released".to_string());
        };
        if let Some(addr) = presented {
            let last_target = scenes
                .iter()
                .rev()
                .find_map(|scene| scene.color.as_ref().map(|color| color.data_addr));
            if last_target.is_some_and(|last| last != addr)
                && refusal_log_admit(
                    &mut self.refusal_logged,
                    "presented-buffer",
                    &format!("presented {addr:#x} over trailing {last_target:#x?}"),
                )
            {
                tracing::info!(
                    target: "vitars::gxm",
                    "refounded Vulkan renderer: presenting flipped buffer {addr:#x},                      trailing pass target {last_target:#x?} stands unpresented"
                );
            }
        }
        let outcome = recorder.submit_chain_presenting(
            &render_scenes,
            clear_colour(),
            vitars_core::rtt_writeback::rtt_writeback_texels(),
            presented,
        );
        // A deferrable chain holds across the guest's
        // next frame: its predicted final image presents
        // queued behind it on the same queue, and the
        // fence, harvest and colour and depth writebacks
        // wait for the next present head, the writebacks landing
        // one frame late under their fingerprint guard.
        // Anything else finishes synchronously here.
        let outcome = match outcome {
            Ok(pending) if pending.deferrable() => {
                let image = pending
                    .predicted_final_image()
                    .expect("a deferrable chain predicts its final image");
                if !self.drawn_logged {
                    self.drawn_logged = true;
                    tracing::info!(
                        target: "vitars::gxm",
                        "refounded Vulkan renderer drew an eligible \
                         {}-scene GXM frame ({}x{}); presenting its \
                         final image in place, chain held across \
                         the next guest frame",
                        scenes.len(),
                        image.width,
                        image.height
                    );
                }
                self.pending_writebacks = HeldWritebacks::planned(
                    plan_writebacks(scenes, read_guest),
                    plan_depth_writebacks(scenes, read_guest),
                );
                self.pending = Some(pending);
                self.last_image = Some(image);
                self.last_picture = None;
                return Ok(());
            }
            Ok(pending) => {
                let presented_target = pending.presented_target();
                let Some(recorder) = self.recorder.as_mut() else {
                    return Err("refounded renderer was released".to_string());
                };
                recorder
                    .finish_chain(pending, false)
                    .map(|targets| (targets, presented_target))
            }
            Err(why) => Err(why),
        };
        match outcome {
            Ok((targets, presented_target)) => {
                let writebacks = select_writebacks(&targets, scenes);
                if !writebacks.is_empty() {
                    apply_rtt_writebacks(&writebacks, scenes, read_guest, &mut *write_guest);
                }
                if !vitars_core::rtt_writeback::writeback_skips_write() {
                    apply_depth_writebacks(&targets, write_guest);
                }
                let Some(last) = targets.get(presented_target) else {
                    return Err("refounded chain drew no targets".to_string());
                };
                match last.final_image {
                    Some(image) => {
                        if !self.drawn_logged {
                            self.drawn_logged = true;
                            tracing::info!(
                                target: "vitars::gxm",
                                "refounded Vulkan renderer drew an eligible \
                                 {}-scene GXM frame ({}x{}); presenting its \
                                 final image in place",
                                scenes.len(),
                                image.width,
                                image.height
                            );
                        }
                        self.last_image = Some(image);
                        self.last_picture = None;
                    }
                    None => {
                        self.last_image = None;
                        self.last_picture =
                            drawn_picture(Some((last.width, last.height)), last.rgba.clone())
                                .or_else(|| Some(render_gxm_frame_presenting(scenes, display, presented)));
                    }
                }
                Ok(())
            }
            Err(GuestError::Refused { reason, detail }) => {
                self.note_refusal(
                    reason.as_str(),
                    &format!("chain refused whole ({detail})"),
                );
                // A refused chain repeats the last good
                // picture where one stands: software
                // rendering the whole frame costs about a
                // second on the phone and presents a
                // mostly black partial scene, while the
                // guest surfaces it would write are not
                // written by that path either. Software
                // stands only where no picture stands yet.
                if refusal_needs_software(self.last_image.is_some(), self.last_picture.is_some()) {
                    self.last_picture = Some(render_gxm_frame_presenting(scenes, display, presented));
                }
                Ok(())
            }
            Err(GuestError::Unsupported(what)) => {
                self.note_refusal(what, "chain shape outside this slice");
                // A refused chain repeats the last good
                // picture where one stands: software
                // rendering the whole frame costs about a
                // second on the phone and presents a
                // mostly black partial scene, while the
                // guest surfaces it would write are not
                // written by that path either. Software
                // stands only where no picture stands yet.
                if refusal_needs_software(self.last_image.is_some(), self.last_picture.is_some()) {
                    self.last_picture = Some(render_gxm_frame_presenting(scenes, display, presented));
                }
                Ok(())
            }
            Err(GuestError::Recorder(RecorderError::Refused(why))) => {
                self.note_refusal(
                    &format!("plan-{why:?}"),
                    "guest plan refused whole",
                );
                // A refused chain repeats the last good
                // picture where one stands: software
                // rendering the whole frame costs about a
                // second on the phone and presents a
                // mostly black partial scene, while the
                // guest surfaces it would write are not
                // written by that path either. Software
                // stands only where no picture stands yet.
                if refusal_needs_software(self.last_image.is_some(), self.last_picture.is_some()) {
                    self.last_picture = Some(render_gxm_frame_presenting(scenes, display, presented));
                }
                Ok(())
            }
            Err(why) if why.is_final_image_gone() => {
                // The final image no longer stands
                // retained: this frame software-renders
                // whole on the same backend, whose
                // retained surfaces stand, instead of
                // releasing it for a rebuild that
                // discards them all and leaves the next
                // chains refusing on their loss.
                self.note_refusal("final-image-gone", "final image no longer retained");
                // A refused chain repeats the last good
                // picture where one stands: software
                // rendering the whole frame costs about a
                // second on the phone and presents a
                // mostly black partial scene, while the
                // guest surfaces it would write are not
                // written by that path either. Software
                // stands only where no picture stands yet.
                if refusal_needs_software(self.last_image.is_some(), self.last_picture.is_some()) {
                    self.last_picture = Some(render_gxm_frame_presenting(scenes, display, presented));
                }
                Ok(())
            }
            Err(why) => {
                self.note_surface_lost(&why);
                Err(format!("refounded GXM chain draw failed: {why:?}"))
            }
        }
    }

    /// Finish the held chain, if any, and land what it
    /// owed: owed writebacks from a quiet finish land
    /// first, refreshing the held plans where a landing
    /// covers them, then the held chain drains and its
    /// colour and depth writebacks land through the
    /// plans fingerprinted at its submission, so guest memory
    /// sees them in frame order and a region the guest
    /// rewrote meanwhile drops its stale pixels. The
    /// retained picture clears where the finish retired
    /// the final image it named. True where a chain
    /// finished.
    fn finish_held(
        &mut self,
        read_guest: &mut impl FnMut(u32, usize) -> Vec<u8>,
        write_guest: &mut impl FnMut(u32, &[u8]),
    ) -> Result<bool, String> {
        let owed = std::mem::take(&mut self.owed_writebacks);
        let owed_depth = std::mem::take(&mut self.owed_depth_writebacks);
        if !owed.is_empty() || !owed_depth.is_empty() {
            land_owed_writebacks(
                owed,
                owed_depth,
                &mut self.pending_writebacks,
                read_guest,
                write_guest,
            );
        }
        let Some(pending) = self.pending.take() else {
            return Ok(false);
        };
        let plans = std::mem::take(&mut self.pending_writebacks);
        let targets = self.take_finished(pending)?;
        let stashed = stash_owed_writebacks(
            &targets,
            &plans,
            &mut self.owed_writebacks,
            &mut self.owed_depth_writebacks,
        );
        if stashed > 0 {
            land_owed_writebacks(
                std::mem::take(&mut self.owed_writebacks),
                std::mem::take(&mut self.owed_depth_writebacks),
                &mut HeldWritebacks::default(),
                read_guest,
                write_guest,
            );
        }
        Ok(true)
    }

    /// Finish the held chain where no guest access is
    /// at hand - resize, release, swapchain recreation.
    /// Its colour and depth writebacks stash owed to
    /// the next present with guest access instead of dropping,
    /// under the same fingerprint guard.
    fn finish_held_quiet(&mut self) -> Result<bool, String> {
        let Some(pending) = self.pending.take() else {
            return Ok(false);
        };
        let plans = std::mem::take(&mut self.pending_writebacks);
        let targets = self.take_finished(pending)?;
        let stashed = stash_owed_writebacks(
            &targets,
            &plans,
            &mut self.owed_writebacks,
            &mut self.owed_depth_writebacks,
        );
        if stashed > 0 && !self.owed_logged {
            self.owed_logged = true;
            tracing::info!(
                target: "vitars::gxm",
                "refounded present: writebacks harvested without guest \
                 access land at the next present head, dropped where \
                 the guest rewrote the region meanwhile"
            );
        }
        Ok(true)
    }

    /// Drain one held chain through the recorder and
    /// hand back its targets. A failed finish
    /// invalidated the chain's surfaces, so the
    /// retained picture must not present again.
    fn take_finished(
        &mut self,
        pending: GuestPendingChain,
    ) -> Result<Vec<GuestChainTarget>, String> {
        let Some(recorder) = self.recorder.as_mut() else {
            self.last_image = None;
            return Err("held refounded chain outlived its recorder".to_string());
        };
        let presented_target = pending.presented_target();
        let targets = match recorder.finish_chain(pending, true) {
            Ok(targets) => targets,
            Err(why) => {
                self.note_surface_lost(&why);
                self.last_image = None;
                return Err(format!("held refounded chain finish failed: {why:?}"));
            }
        };
        if self.last_image.is_some()
            && targets
                .get(presented_target)
                .and_then(|last| last.final_image)
                .map(|image| image.generation)
                != self.last_image.map(|image| image.generation)
        {
            self.last_image = None;
        }
        Ok(targets)
    }

    /// Finish the held chain and land everything owed
    /// with guest access at hand.
    pub(crate) fn finish_held_with_guest(
        &mut self,
        read_guest: &mut impl FnMut(u32, usize) -> Vec<u8>,
        write_guest: &mut impl FnMut(u32, &[u8]),
    ) -> Result<(), String> {
        self.finish_held(read_guest, write_guest)?;
        Ok(())
    }

    fn note_refusal(&mut self, shape: &str, what: &str) {
        if refusal_log_admit(&mut self.refusal_logged, shape, what) {
            tracing::info!(
                target: "vitars::gxm",
                "refounded Vulkan renderer: {what} ({shape}); \
                 repeating the last good picture where one stands"
            );
        }
    }

    /// Present the retained picture through the quad,
    /// recreating the swapchain once where the outcome
    /// asks and presenting the same picture on it.
    fn present_quad(&mut self) -> Result<bool, String> {
        // A CPU picture or clear present refuses beside
        // a held chain; finish it first instead of
        // failing the present and rebuilding the whole
        // backend, discarding every retained surface.
        if self.last_image.is_none() {
            self.finish_held_quiet()?;
        }
        let mut landed = false;
        let mut sampled_picture = false;
        for attempt in 0..2 {
            let (outcome, picture) = match self.present_once() {
                Ok(done) => done,
                // The final image retired beside a held
                // chain and the clear present refused
                // beside it: finish the chain and present
                // once more on the same backend instead
                // of rebuilding it whole.
                Err(why) if why.contains("already pending") && attempt == 0 => {
                    self.finish_held_quiet()?;
                    self.present_once()?
                }
                Err(why) => return Err(why),
            };
            sampled_picture = picture;
            match outcome {
                RefoundedOutcome::Presented => {
                    landed = true;
                    break;
                }
                RefoundedOutcome::Suboptimal if attempt == 1 => {
                    landed = true;
                    break;
                }
                RefoundedOutcome::OutOfDate if attempt == 1 => break,
                RefoundedOutcome::Suboptimal | RefoundedOutcome::OutOfDate => {
                    // Recreating the swapchain under a
                    // held chain would rewrite what its
                    // present still names: finish it
                    // first, writebacks stashing owed, and
                    // present the same final image on the
                    // recreated swapchain.
                    self.finish_held_quiet()?;
                    let Some(recorder) = self.recorder.as_mut() else {
                        return Err("refounded renderer was released".to_string());
                    };
                    if let Err(why) = recorder.resize_present(self.width, self.height) {
                        if why.is_surface_lost() {
                            self.surface_lost = true;
                        }
                        return Err(format!(
                            "refounded swapchain recreate failed: {why:?}"
                        ));
                    }
                }
            }
        }
        self.panel_has_picture = landed && sampled_picture;
        self.presented = landed.then_some((
            self.picture_seq,
            self.width,
            self.height,
            self.scaling,
        ));
        Ok(true)
    }

    /// One quad attempt: the final image in place, else
    /// the CPU picture by identity, else a clear. The
    /// flag says a picture was sampled.
    fn present_once(&mut self) -> Result<(RefoundedOutcome, bool), String> {
        let scaling = match self.scaling {
            Scaling::Fit => RefoundedScaling::Fit,
            Scaling::Integer => RefoundedScaling::Integer,
            Scaling::Stretch => RefoundedScaling::Stretch,
        };
        let Some(recorder) = self.recorder.as_mut() else {
            return Err("refounded renderer was released".to_string());
        };
        if let Some(image) = self.last_image {
            match recorder.present_final(clear_colour(), image, scaling) {
                Ok(outcome) => return Ok((outcome, true)),
                Err(why) if why.is_final_image_gone() => {
                    // The retained picture retired under
                    // its identity: drop it and present
                    // what stands below on the same
                    // backend, never releasing it for a
                    // rebuild discarding every retained
                    // surface beside it.
                    if refusal_log_admit(
                        &mut self.refusal_logged,
                        "final-image-gone",
                        "final image no longer retained at present",
                    ) {
                        tracing::info!(
                            target: "vitars::gxm",
                            "refounded Vulkan renderer: final image no longer \
                             retained at present (final-image-gone); presenting \
                             what stands on the same backend"
                        );
                    }
                    self.last_image = None;
                }
                Err(why) => {
                    if why.is_surface_lost() {
                        self.surface_lost = true;
                    }
                    return Err(format!("refounded final image present failed: {why:?}"));
                }
            }
        }
        if let Some(cpu) = self.last_picture.as_ref() {
            let (width, height) = (cpu.width.max(1), cpu.height.max(1));
            let whole = (width as usize)
                .checked_mul(height as usize)
                .and_then(|pixels| pixels.checked_mul(4))
                .is_some_and(|bytes| bytes == cpu.rgba.len());
            if whole {
                return match recorder.present_picture(
                    clear_colour(),
                    (width, height),
                    &cpu.rgba,
                    Some(self.picture_seq),
                    scaling,
                ) {
                    Ok(outcome) => Ok((outcome, true)),
                    Err(why) => {
                        if why.is_surface_lost() {
                            self.surface_lost = true;
                        }
                        Err(format!("refounded CPU frame present failed: {why:?}"))
                    }
                };
            }
        }
        match recorder.present_clear(clear_colour()) {
            Ok(outcome) => Ok((outcome, false)),
            Err(why) => {
                if why.is_surface_lost() {
                    self.surface_lost = true;
                }
                Err(format!("refounded clear present failed: {why:?}"))
            }
        }
    }
}

/// A refused chain software-renders only where no
/// good picture stands to repeat.
fn refusal_needs_software(has_image: bool, has_picture: bool) -> bool {
    !has_image && !has_picture
}

impl Drop for RefoundedGfx {
    fn drop(&mut self) {
        self.release();
    }
}


#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_refused_chain_repeats_the_last_good_picture() {
        assert!(!refusal_needs_software(true, false));
        assert!(!refusal_needs_software(false, true));
        assert!(refusal_needs_software(false, false));
    }

    #[test]
    fn each_refusal_detail_logs_once_under_its_family() {
        let mut logged = HashSet::new();
        assert!(refusal_log_admit(
            &mut logged,
            "texture",
            "chain refused whole (first site)"
        ));
        // The same family at a second site still names
        // itself; the same detail again does not.
        assert!(refusal_log_admit(
            &mut logged,
            "texture",
            "chain refused whole (second site)"
        ));
        assert!(!refusal_log_admit(
            &mut logged,
            "texture",
            "chain refused whole (first site)"
        ));
        // The cap bounds address-spelling details.
        for at in 0..128 {
            refusal_log_admit(&mut logged, "texture", &format!("site {at:#x}"));
        }
        assert_eq!(logged.len(), 64);
        assert!(!refusal_log_admit(&mut logged, "texture", "one site more"));
    }

    }
