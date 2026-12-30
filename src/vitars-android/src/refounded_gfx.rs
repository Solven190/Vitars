//! The refounded Vulkan backend in the Android frame
//! loop, the default where Vulkan presentation is on.
//!
//! `VITARS_RENDERER=proven` is the explicit opt-out to
//! the old direct-Vulkan renderer and wgpu stays the
//! fallback tier: this backend owns the window where
//! the Vulkan presentation setting is on and no opt-out
//! is set. Failure to open it falls through to the
//! proven Vulkan attempt and then wgpu; a device
//! failure presenting through it rebuilds wgpu on the
//! same window. A
//! fresh guest frame draws whole on the refounded
//! recorder or not at all: an eligible chain's final
//! image presents in place from its retained GPU
//! image, a byte-kind raw final grid resolving on
//! the GPU at present whatever stride it names, a
//! float raw final handing back its resolved bytes
//! whole, its small targets write back to guest
//! memory, and a refused chain and every CPU or
//! software picture present through the same
//! swapchain quad. A deferrable chain holds across
//! the guest's next frame: its predicted final image
//! presents queued behind it, and the next present
//! head finishes it - fence drain, fingerprint-guarded
//! colour and depth writebacks landing one frame late,
//! their copies queued in the passes that painted them
//! - before anything else records, invalidates or presents a
//! CPU picture. A chain the gate refuses finishes
//! synchronously, as every chain did before the hold.
//! This backend still never enters the proven
//! renderer's present pipe: the hold overlaps the
//! guest frame, not a present worker.

use std::collections::HashSet;
use std::ffi::c_void;
use std::sync::{Arc, Mutex};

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
use vitars_native::{GeneralRenderer, apply_rtt_writebacks};
use vitars_platform::gpu::RenderScene;

use crate::gfx::{
    FramePath, HeldWritebacks, OwedDepthWriteback, OwedWriteback, Scaling,
    apply_depth_writebacks_refounded, clear_colour, crop_writeback, drawn_picture, frame_path,
    held_writebacks_refounded, land_owed_writebacks, plan_depth_writebacks, plan_writebacks,
    release_window, render_gxm_frame, retained_skip_allowed, sampled_addrs,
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

/// Whether the refounded backend may attempt the
/// window: the Vulkan presentation setting on and no
/// explicit proven opt-out. Vulkan off keeps wgpu.
pub(crate) fn refounded_selected(knob_on: bool, value: Option<&str>) -> bool {
    knob_on
        && vitars_gpu::renderer::select_renderer(value)
            == vitars_gpu::renderer::RendererChoice::Refounded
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
    /// Kept so a fallback can build the wgpu backend
    /// without the bridge handing the slot over again.
    pub(crate) renderer: Arc<Mutex<Option<GeneralRenderer>>>,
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
    /// A resize failure waiting for the next present to
    /// fall back on.
    pub(crate) broken: Option<String>,
    /// The presentation surface stands lost: the
    /// window releases whole and the bridge rebuilds
    /// on the next surface, never a wgpu surface on
    /// this window in place.
    surface_lost: bool,
    frames: u64,
}

// SAFETY: same as the proven backend - the window
// pointer and the recorder are only touched through
// `&mut self`, and every `Gfx` lives behind the bridge
// lock, so no two threads ever hold it at once.
unsafe impl Send for RefoundedGfx {}

impl RefoundedGfx {
    /// Open the refounded renderer on an already
    /// acquired native window. Takes ownership of the
    /// window reference only on success; on failure the
    /// caller still owns it and builds wgpu on it.
    pub(crate) fn open(
        window: *mut c_void,
        width: u32,
        height: u32,
        renderer: Arc<Mutex<Option<GeneralRenderer>>>,
        cache_dir: &std::path::Path,
    ) -> Result<RefoundedGfx, String> {
        #[cfg(target_os = "android")]
        {
            let value = vitars_platform::knobs::var("VITARS_RENDERER").ok();
            let recorder =
                GuestRecorder::open_android_selected(value.as_deref(), window, width, height, cache_dir)
                    .map_err(|why| format!("{why:?}"))?;
            // A renderer bound to a previous wgpu device
            // must not survive into a backend that has
            // no wgpu device, and the builder uploads
            // decoded RGBA, never BC blocks.
            *renderer.lock().unwrap_or_else(|e| e.into_inner()) = None;
            vitars_platform::gpu::set_block_family(vitars_platform::gpu::BlockFamily::None);
            tracing::info!(
                target: "vitars::gxm",
                "refounded Vulkan renderer owns the window as the \
                 Android default; eligible GXM frames draw on it \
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
                renderer,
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
            let _ = (window, width, height, renderer, cache_dir);
            Err("refounded renderer needs an Android window".to_string())
        }
    }

    pub(crate) fn window(&self) -> *mut c_void {
        self.window
    }

    pub(crate) fn surface_lost(&self) -> bool {
        self.surface_lost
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

    /// Hand the window reference back for a wgpu
    /// fallback: the recorder drops first, so its
    /// swapchain is gone before any wgpu surface exists
    /// on the window, and the reference itself is handed
    /// over, not released.
    pub(crate) fn hand_over_window(&mut self) -> (*mut c_void, u32, u32, Scaling) {
        // The caller finished the held chain with guest
        // access at hand; dropping any remainder here
        // still idles through the recorder below.
        drop(self.pending.take());
        drop(self.recorder.take());
        (
            std::mem::replace(&mut self.window, std::ptr::null_mut()),
            self.width,
            self.height,
            self.scaling,
        )
    }

    /// One frame through the refounded swapchain, with
    /// the proven backend's contract. `Err` asks the
    /// caller to fall back to wgpu and present this
    /// frame there instead; a refused chain is not an
    /// error, it software-renders whole here.
    pub(crate) fn present(
        &mut self,
        scenes: &[Scene],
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
                self.last_picture = Some(render_gxm_frame(scenes, display));
                self.picture_seq = self.picture_seq.wrapping_add(1);
            }
            FramePath::Retained => {}
            FramePath::EligibleScenes => {
                self.draw_chain(scenes, display, read_guest, write_guest)?;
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
    /// software. The held chain finishes after building
    /// this frame's scenes, so the builder work and the
    /// guest frame behind it overlapped its GPU work,
    /// and its writebacks land before this frame
    /// submits. A deferrable chain then holds across
    /// the next guest frame, its predicted final image
    /// in `last_image` presenting queued behind it and
    /// its small targets writing back at the next head;
    /// a chain the gate refuses finishes here and its
    /// small targets write back before the present, as
    /// the synchronous proven path lands them.
    fn draw_chain(
        &mut self,
        scenes: &[Scene],
        display: (u32, u32),
        read_guest: &mut impl FnMut(u32, usize) -> Vec<u8>,
        write_guest: &mut impl FnMut(u32, &[u8]),
    ) -> Result<(), String> {
        let render_scenes: Vec<RenderScene> =
            scenes.iter().map(|scene| self.scene_builder.build(scene)).collect();
        self.finish_held(read_guest, write_guest)?;
        let Some(recorder) = self.recorder.as_mut() else {
            return Err("refounded renderer was released".to_string());
        };
        let outcome = recorder.submit_chain(
            &render_scenes,
            clear_colour(),
            vitars_core::rtt_writeback::rtt_writeback_texels(),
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
                let Some(recorder) = self.recorder.as_mut() else {
                    return Err("refounded renderer was released".to_string());
                };
                recorder.finish_chain(pending, false)
            }
            Err(why) => Err(why),
        };
        match outcome {
            Ok(targets) => {
                let writebacks = select_writebacks(&targets, scenes);
                if !writebacks.is_empty() {
                    apply_rtt_writebacks(&writebacks, scenes, read_guest, &mut *write_guest);
                }
                if !vitars_core::rtt_writeback::writeback_skips_write() {
                    apply_depth_writebacks_refounded(&targets, write_guest);
                }
                let Some(last) = targets.last() else {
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
                                .or_else(|| Some(render_gxm_frame(scenes, display)));
                    }
                }
                Ok(())
            }
            Err(GuestError::Refused { reason, detail }) => {
                self.note_refusal(
                    reason.as_str(),
                    &format!("chain refused whole ({detail})"),
                );
                self.last_image = None;
                self.last_picture = Some(render_gxm_frame(scenes, display));
                Ok(())
            }
            Err(GuestError::Unsupported(what)) => {
                self.note_refusal(what, "chain shape outside this slice");
                self.last_image = None;
                self.last_picture = Some(render_gxm_frame(scenes, display));
                Ok(())
            }
            Err(GuestError::Recorder(RecorderError::Refused(why))) => {
                self.note_refusal(
                    &format!("plan-{why:?}"),
                    "guest plan refused whole",
                );
                self.last_image = None;
                self.last_picture = Some(render_gxm_frame(scenes, display));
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
        let (owed, owed_depth) = held_writebacks_refounded(&targets, &plans);
        if !owed.is_empty() || !owed_depth.is_empty() {
            land_owed_writebacks(
                owed,
                owed_depth,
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
        let (owed, owed_depth) = held_writebacks_refounded(&targets, &plans);
        if !owed.is_empty() || !owed_depth.is_empty() {
            if !self.owed_logged {
                self.owed_logged = true;
                tracing::info!(
                    target: "vitars::gxm",
                    "refounded present: writebacks harvested without guest \
                     access land at the next present head, dropped where \
                     the guest rewrote the region meanwhile"
                );
            }
            self.owed_writebacks.extend(owed);
            self.owed_depth_writebacks.extend(owed_depth);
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
                .last()
                .and_then(|last| last.final_image)
                .map(|image| image.generation)
                != self.last_image.map(|image| image.generation)
        {
            self.last_image = None;
        }
        Ok(targets)
    }

    /// Finish the held chain and land everything owed
    /// before the window hands over to wgpu: its frame
    /// already presented, so the fallback present is
    /// this frame only, never a double present.
    pub(crate) fn finish_before_fallback(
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
                 software-rendering the whole frame"
            );
        }
    }

    /// Present the retained picture through the quad,
    /// recreating the swapchain once where the outcome
    /// asks and presenting the same picture on it.
    fn present_quad(&mut self) -> Result<bool, String> {
        let mut landed = false;
        let mut sampled_picture = false;
        for attempt in 0..2 {
            let (outcome, picture) = self.present_once()?;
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
            return match recorder.present_final(clear_colour(), image, scaling) {
                Ok(outcome) => Ok((outcome, true)),
                Err(why) => {
                    if why.is_surface_lost() {
                        self.surface_lost = true;
                    }
                    Err(format!("refounded final image present failed: {why:?}"))
                }
            };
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

impl Drop for RefoundedGfx {
    fn drop(&mut self) {
        self.release();
    }
}

/// The drawn targets to put back into guest memory, as
/// `(guest colour address, width, height, straight
/// RGBA8)`: the same selection the proven synchronous
/// path makes - the texel cap, the region a larger
/// target's last draw painted, `skip=sampled`, and only
/// the latest pass at each address. A final image
/// carries no bytes, so it never writes back here;
/// depth writeback planes are a later slice.
fn select_writebacks(
    targets: &[GuestChainTarget],
    scenes: &[Scene],
) -> Vec<(u32, u32, u32, Vec<u8>)> {
    use vitars_core::rtt_writeback::{
        rtt_writeback_texels, writeback_region, writes_back_target,
    };
    let cap = rtt_writeback_texels();
    if cap == 0 {
        return Vec::new();
    }
    let sampled = sampled_addrs(scenes);
    let mut out = Vec::new();
    for (index, target) in targets.iter().enumerate() {
        if targets[index + 1..]
            .iter()
            .any(|later| later.data_addr == target.data_addr)
        {
            continue;
        }
        if target.raw_msaa
            || target.data_addr == 0
            || sampled.contains(&target.data_addr)
            || !writes_back_target(scenes, target.data_addr, target.width, target.height)
        {
            continue;
        }
        let Some(region) =
            writeback_region(scenes, target.data_addr, target.width, target.height, cap)
        else {
            continue;
        };
        if let Some(writeback) =
            crop_writeback(target.width, target.height, &target.rgba, region)
        {
            out.push(writeback);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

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

    #[test]
    fn vulkan_on_selects_the_refounded_default_unless_opted_out() {
        assert!(refounded_selected(true, Some("refounded")));
        assert!(!refounded_selected(false, Some("refounded")));
        assert!(refounded_selected(true, None));
        assert!(!refounded_selected(false, None));
        assert!(!refounded_selected(true, Some("")));
        assert!(!refounded_selected(true, Some("Refounded")));
        assert!(!refounded_selected(true, Some("proven")));
    }
}
