//! Presenting a picture: a textured scene from CPU
//! bytes and a drawn chain's final image directly,
//! through the retained present scene, split from
//! `screen` by responsibility. The filter Settings
//! names is read once a present, so the pipeline
//! variant and the pushed mode cannot disagree.

use super::VulkanError;
use super::scene_renderer::GxmFinalImage;
use super::screen::{PresentOutcome, Presentation};
use super::screen_quad::{SceneVertex, check_scene, create_scene_pipeline};
use super::screen_scene::create_scene;

impl Presentation {
    /// Draw a textured GXM scene into the acquired swapchain image and
    /// present it: clear to `clear_colour`, draw the vertices
    /// sampling the RGBA8 texture, in the image's own format. The
    /// quad is one triangle pair at one depth, so the pass carries
    /// no depth attachment to clear or test against. Inputs are refused
    /// before anything is acquired. The scene's resources are
    /// retained across presents and rewritten in place; `picture`
    /// names the caller's picture identity, and a picture the
    /// retained texture already holds is not uploaded again, so
    /// re-presenting a retained frame pays only the quad. The
    /// static pipeline is cached across presents as before.
    #[allow(clippy::too_many_arguments)]
    pub fn present_scene(
        &mut self,
        clear_colour: [f32; 4],
        vertices: &[SceneVertex],
        texture_width: u32,
        texture_height: u32,
        texture_rgba: &[u8],
        picture: Option<u64>,
    ) -> Result<PresentOutcome, VulkanError> {
        if !clear_colour.iter().all(|channel| channel.is_finite()) {
            return Err(VulkanError::InvalidDraw("clear colour is not finite"));
        }
        check_scene(
            &self.device,
            vertices,
            texture_width,
            texture_height,
            texture_rgba,
        )?;
        let Some(swapchain) = self.swapchain.as_ref() else {
            return Ok(PresentOutcome::OutOfDate);
        };
        let extent = swapchain.extent;
        let render_pass = swapchain.render_pass;
        if self
            .frame
            .as_ref()
            .expect("frame lives with the presentation")
            .broken()
        {
            return Err(VulkanError::InvalidDraw(
                "presentation frame could not recover; reopen it",
            ));
        }
        // The filter Settings names, read once: it keys the
        // pipeline variant and rides the push constant, so
        // the two cannot disagree mid-present.
        let filter = vitars_platform::knobs::present_filter();
        let cache_hit = self
            .scene_pipeline
            .as_ref()
            .is_some_and(|cache| cache.matches(extent, render_pass, filter));
        if !cache_hit {
            // A cache miss replaces the pipeline and sampler
            // the retained scene's descriptor names, so it
            // waits and retires the scene first.
            self.wait_frame_fence()?;
            self.retire_scene_after_idle();
            self.scene_pipeline =
                Some(create_scene_pipeline(&self.device, extent, render_pass, filter)?);
        }
        // The retained scene's buffers may only be rewritten
        // once the submit that read them finished.
        self.wait_frame_fence()?;
        let cache = self.scene_pipeline.as_ref().expect("pipeline cached above");
        let (mut scene, held) = match self.present_slot.take() {
            Some((mut scene, held))
                if scene.reusable(cache, vertices.len(), texture_width, texture_height) =>
            {
                scene.submitted = false;
                (scene, held)
            }
            Some((mut scene, _)) => {
                scene.submitted = false;
                drop(scene);
                (
                    create_scene(
                        &self.device,
                        extent,
                        render_pass,
                        vertices,
                        texture_width,
                        texture_height,
                        texture_rgba,
                        Some(cache),
                        filter,
                    )?,
                    None,
                )
            }
            None => (
                create_scene(
                    &self.device,
                    extent,
                    render_pass,
                    vertices,
                    texture_width,
                    texture_height,
                    texture_rgba,
                    Some(cache),
                    filter,
                )?,
                None,
            ),
        };
        let upload = !(picture.is_some() && picture == held);
        // A direct final-image present may have left the
        // descriptor naming that image; bind the scene's
        // own texture back before sampling it.
        let own = scene.own_view();
        scene.bind_view(own);
        scene.rewrite(vertices, upload.then_some(texture_rgba));
        // From here a submission may use the scene; it is stored
        // either way and rewritten only after a fence wait.
        scene.submitted = true;
        let presented = self.present_frame(|device, command, render_pass, framebuffer, extent| {
            scene.record(
                device,
                command,
                render_pass,
                framebuffer,
                extent,
                clear_colour,
                upload,
                false,
                (texture_width, texture_height),
                filter,
            );
            Ok(())
        });
        // The texture holds this picture only when the upload
        // submission actually presented; an out-of-date or
        // failed cycle uploads again next time rather than
        // sampling whatever the image still holds.
        let held = match &presented {
            Ok(PresentOutcome::Presented | PresentOutcome::Suboptimal) => picture,
            _ if upload => None,
            _ => held,
        };
        self.present_slot = Some((scene, held));
        presented
    }

    /// Present a drawn chain's final image directly: the
    /// quad samples the retained GPU image, with no CPU
    /// picture and no upload. The image rests in
    /// transfer-source layout and returns to it. The
    /// caller waits [`Self::wait_presented`] before the
    /// renderer may evict or overwrite the image.
    pub fn present_image(
        &mut self,
        clear_colour: [f32; 4],
        vertices: &[SceneVertex],
        image: GxmFinalImage,
    ) -> Result<PresentOutcome, VulkanError> {
        if !clear_colour.iter().all(|channel| channel.is_finite())
            || vertices.is_empty()
            || !vertices.len().is_multiple_of(3)
            || image.width == 0
            || image.height == 0
        {
            return Err(VulkanError::InvalidDraw("final image present is malformed"));
        }
        let Some(swapchain) = self.swapchain.as_ref() else {
            return Ok(PresentOutcome::OutOfDate);
        };
        let extent = swapchain.extent;
        let render_pass = swapchain.render_pass;
        if self
            .frame
            .as_ref()
            .expect("frame lives with the presentation")
            .broken()
        {
            return Err(VulkanError::InvalidDraw(
                "presentation frame could not recover; reopen it",
            ));
        }
        // The filter Settings names, read once: it keys the
        // pipeline variant and rides the push constant, so
        // the two cannot disagree mid-present.
        let filter = vitars_platform::knobs::present_filter();
        let cache_hit = self
            .scene_pipeline
            .as_ref()
            .is_some_and(|cache| cache.matches(extent, render_pass, filter));
        if !cache_hit {
            self.wait_frame_fence()?;
            self.retire_scene_after_idle();
            self.scene_pipeline =
                Some(create_scene_pipeline(&self.device, extent, render_pass, filter)?);
        }
        self.wait_frame_fence()?;
        let cache = self.scene_pipeline.as_ref().expect("pipeline cached above");
        let (mut scene, held) = match self.present_slot.take() {
            Some((mut scene, held)) if scene.reusable_external(cache, vertices.len()) => {
                scene.submitted = false;
                (scene, held)
            }
            Some((mut scene, _)) => {
                scene.submitted = false;
                drop(scene);
                (
                    create_scene(
                        &self.device,
                        extent,
                        render_pass,
                        vertices,
                        1,
                        1,
                        &[0, 0, 0, 255],
                        Some(cache),
                        filter,
                    )?,
                    None,
                )
            }
            None => (
                create_scene(
                    &self.device,
                    extent,
                    render_pass,
                    vertices,
                    1,
                    1,
                    &[0, 0, 0, 255],
                    Some(cache),
                    filter,
                )?,
                None,
            ),
        };
        scene.rewrite(vertices, None);
        scene.bind_view(image.view);
        scene.submitted = true;
        let presented = self.present_frame(|device, command, render_pass, framebuffer, extent| {
            scene.record_image(
                device,
                command,
                render_pass,
                framebuffer,
                extent,
                clear_colour,
                image.image,
                (image.width, image.height),
                filter,
            );
            Ok(())
        });
        // The retained texture no longer holds the CPU
        // picture the identity named; a later CPU present
        // uploads again rather than sampling this image.
        let _ = held;
        self.present_slot = Some((scene, None));
        presented
    }
}
