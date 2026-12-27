//! The guest final image presented in place, written
//! from zero for the refounded renderer: the retained
//! colour image a drawn chain left standing, sampled
//! by the present quad where it stands, with no CPU
//! roundtrip and no upload. Its identity is the
//! retained key at the generation its commit recorded;
//! a later scene writing or sampling the surface, or
//! retention retiring it, moves that generation or
//! removes the surface, and presenting the stale
//! identity refuses by name instead of sampling
//! another picture. The image rests in transfer-source
//! layout, transitions to shader-read for the quad and
//! returns, and the next chain waits the present fence
//! before it may overwrite or retire it. The retained
//! CPU picture identity in the quad stands untouched
//! across a final present, so a later CPU present of
//! that picture still uploads nothing.

use ash::vk;

use super::super::present::PresentPlan;
use super::super::retained::ColourKey;
use super::{Recorder, RecorderError, colour_range};

impl Recorder {
    /// Quad presents that sampled a guest final image
    /// in place, among the presents `present_counts`
    /// names: no upload stands behind any of them.
    pub fn present_final_count(&self) -> u64 {
        self.present_quad
            .as_ref()
            .map_or(0, |quad| quad.final_presents)
    }

    /// Stage one guest final image for the quad: the
    /// descriptor names the retained image's own view,
    /// so the quad samples the picture where the chain
    /// left it, with no upload and no CPU roundtrip.
    /// The retained CPU texture and the identity it
    /// holds stand untouched, so a later CPU present
    /// of that picture still uploads nothing. The
    /// caller waited the present fence, so nothing
    /// submitted reads the set this rewrites.
    pub(super) fn prepare_present_final(
        &mut self,
        plan: &PresentPlan,
        view: vk::ImageView,
    ) -> Result<(), RecorderError> {
        if self.present_quad.is_none() {
            self.present_quad = Some(self.create_present_quad(plan.source)?);
        }
        self.write_present_vertices(plan)?;
        self.bind_present_view(view);
        Ok(())
    }

    /// Settle one final-image cycle: it counts among
    /// the quad presents and apart as a final present,
    /// and the retained CPU picture identity stands
    /// exactly as it stood, because the texture still
    /// holds those bytes.
    pub(super) fn finish_present_final(
        &mut self,
        outcome: Option<super::super::present::PresentOutcome>,
    ) {
        if let Some(quad) = &mut self.present_quad
            && outcome.is_some()
        {
            quad.presents += 1;
            quad.final_presents += 1;
        }
    }

    /// Record the quad sampling a guest final image in
    /// place: the retained image rests in
    /// transfer-source layout, transitions to
    /// shader-read for the quad, and returns to
    /// transfer-source after it, so its owner finds
    /// the resting layout the chain commit recorded.
    /// The descriptor already names its view.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn record_present_final(
        &mut self,
        command: vk::CommandBuffer,
        pass: vk::RenderPass,
        framebuffer: vk::Framebuffer,
        extent: (u32, u32),
        format: vk::Format,
        plan: &PresentPlan,
        image: vk::Image,
    ) -> Result<(), RecorderError> {
        let barrier = |from: vk::ImageLayout, to: vk::ImageLayout| {
            vk::ImageMemoryBarrier::default()
                .old_layout(from)
                .new_layout(to)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .image(image)
                .subresource_range(colour_range())
        };
        // SAFETY: recording on the live command buffer;
        // the retained image outlives the submission
        // through the guest surface store, and the next
        // chain waits the present fence before it may
        // overwrite or retire it.
        unsafe {
            self.device.cmd_pipeline_barrier(
                command,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::FRAGMENT_SHADER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[barrier(
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                )
                .src_access_mask(vk::AccessFlags::TRANSFER_READ)
                .dst_access_mask(vk::AccessFlags::SHADER_READ)],
            );
        }
        self.record_present_quad(command, pass, framebuffer, extent, format, plan, false)?;
        unsafe {
            self.device.cmd_pipeline_barrier(
                command,
                vk::PipelineStageFlags::FRAGMENT_SHADER,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[barrier(
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                )
                .src_access_mask(vk::AccessFlags::SHADER_READ)
                .dst_access_mask(vk::AccessFlags::TRANSFER_READ)],
            );
        }
        Ok(())
    }

    /// The generation one retained colour surface
    /// stands at, where it stands at all: the sequence
    /// its last commit or sampled use recorded. A final
    /// image handed back at that generation presents
    /// only while the surface still stands there.
    pub(crate) fn guest_final_generation(&self, key: ColourKey) -> Option<u64> {
        self.guest_surfaces
            .colour
            .iter()
            .find(|surface| surface.key == key)
            .map(|surface| surface.last_used)
    }

    /// The retained colour image and view one final
    /// image presents in place, where the surface still
    /// stands at the generation it was handed back at
    /// and rests in the transfer-source layout the
    /// chain commit left it in. `None` where a later
    /// scene wrote or sampled it, or retention retired
    /// it: presenting then would sample another
    /// picture, so the caller refuses by name.
    pub(crate) fn guest_final_source(
        &self,
        key: ColourKey,
        generation: u64,
    ) -> Option<(vk::Image, vk::ImageView)> {
        self.guest_surfaces
            .colour
            .iter()
            .find(|surface| {
                surface.key == key
                    && surface.last_used == generation
                    && surface.layout == vk::ImageLayout::TRANSFER_SRC_OPTIMAL
            })
            .map(|surface| (surface.image.0, surface.image.2))
    }

}
