//! Recording a planned scene into a command buffer: uploads,
//! converts, draws and readbacks, in the order the plan named.
//!
//! Recorded split of `scene.rs` (the restructure's
//! record-sequencing and sampled-surface slice,
//! `docs/vulkan-restructure.md`, gate 3).

use super::device::Device;
use super::draw::BindCounts;
use super::draw::DynamicOffsets;
use super::scene_alpha_fix_record::record_alpha_fix;
use super::scene_colour_store_record::record_colour_store;
use super::scene_convert_record::record_conversions;
use super::scene_depth_load_record::record_depth_load;
use super::scene_depth_store_record::record_depth_store;
use super::scene_direct_return_record::record_direct_returns;
use super::scene_draw_record::record_draws;
use super::scene_expand_record::record_expand;
use super::scene_plan::ColourStart;
use super::scene_plan_scene::PlannedScene;
use super::scene_record_host::RecordHost;
use super::scene_resources::SceneResources;
use super::scene_seed_draw_record::record_seed_draw;
use super::scene_seed_record::record_seed;
use super::scene_self_start_record::record_self_start;
use super::scene_texture_upload_record::record_texture_uploads;
use super::scene_window_fill_record::record_window_fills;
use super::translate::ColourKind;
use ash::vk;

#[allow(clippy::too_many_arguments)]
pub(crate) fn record_scene(
    host: &impl RecordHost,
    device: &Device,
    planned: &PlannedScene,
    res: &SceneResources,
    render_pass: vk::RenderPass,
    framebuffer: vk::Framebuffer,
    colour_attachment: vk::Image,
    depth_attachment: vk::Image,
    command: vk::CommandBuffer,
    draw_sets: &[[vk::DescriptorSet; 4]],
    draw_offsets: &[DynamicOffsets],
    convert_sets: &[Option<(vk::DescriptorSet, vk::Framebuffer)>],
    patch_sets: &[Vec<vk::DescriptorSet>],
    encode_sets: &[Vec<Option<vk::DescriptorSet>>],
    seed_encode_sets: &[Option<vk::DescriptorSet>],
    seed_offset: u64,
    store_image: Option<vk::Image>,
    store_colour: Option<(vk::Image, bool)>,
    seed_set: Option<(usize, vk::DescriptorSet)>,
    gpu_seed_set: Option<(usize, vk::DescriptorSet, vk::Framebuffer)>,
    resume_pass: Option<vk::RenderPass>,
    alpha_fix: Option<(vk::RenderPass, vk::Pipeline, vk::Framebuffer)>,
    expand_set: Option<(usize, vk::DescriptorSet, vk::Framebuffer)>,
) -> BindCounts {
    let d = device.handle();
    let binds;
    // SAFETY: recording on the live command buffer; every
    // resource named outlives the submission through its
    // owner: `res` and the staged and adopted colour guards
    // in the flight that carries this recording, the
    // pipeline, sampler, conversion, texture and resident
    // vertex caches, and the retained and depth stores. An
    // image a retirement already took out of those stores
    // while this recording may still name it sits in the
    // graveyard, destroyed or recycled only once the chain
    // drains or an error path drops the flights and idles
    // the device first. The load and conversion sources
    // rest in transfer-source layout, their last write made
    // visible by the writer's store barrier across
    // submissions on the same queue, and the store image
    // registers in its store at submission, before any
    // later pass plans against it.
    unsafe {
        record_window_fills(d, command, planned, res);
        let mut scratch_used = record_conversions(
            host,
            d,
            command,
            planned,
            res,
            convert_sets,
            patch_sets,
            encode_sets,
        );
        scratch_used = record_seed(
            host,
            d,
            command,
            planned,
            res,
            colour_attachment,
            seed_encode_sets,
            seed_offset,
            gpu_seed_set,
            scratch_used,
        );

        // The seed copy precedes the texture barriers:
        // a pass may sample the very surface it composes
        // onto, and the copy must read that image in its
        // resting layout before a direct bind moves it
        // to shader-read.
        record_texture_uploads(d, command, planned, res);

        record_depth_load(d, command, planned, depth_attachment);

        record_alpha_fix(d, command, planned, alpha_fix);

        record_self_start(
            host,
            d,
            command,
            planned,
            res,
            colour_attachment,
            convert_sets,
        );

        let clears = [
            vk::ClearValue {
                color: if planned.colour == ColourKind::Raw64 {
                    vk::ClearColorValue { uint32: [0; 4] }
                } else {
                    vk::ClearColorValue {
                        // Ignored under LOAD; named only for CLEAR.
                        float32: match planned.start {
                            ColourStart::Clear(clear) => planned.colour.clear_value(clear),
                            ColourStart::LoadGpu(_)
                            | ColourStart::LoadCpu(_)
                            | ColourStart::LoadSeed(_) => [0.0; 4],
                        },
                    }
                },
            },
            vk::ClearValue {
                depth_stencil: vk::ClearDepthStencilValue {
                    depth: planned.depth_clear,
                    stencil: planned.stencil_clear as u32,
                },
            },
        ];
        // A depth-only pass clears its sole attachment,
        // the depth-stencil value alone; a depthless
        // pass clears colour alone.
        let clears: &[vk::ClearValue] = if planned.depth_only {
            &clears[1..]
        } else if planned.depth_unused {
            &clears[..1]
        } else {
            &clears
        };
        let pass_begin = vk::RenderPassBeginInfo::default()
            .render_pass(render_pass)
            .framebuffer(framebuffer)
            .render_area(vk::Rect2D {
                offset: vk::Offset2D { x: 0, y: 0 },
                extent: vk::Extent2D {
                    width: planned.width,
                    height: planned.height,
                },
            })
            .clear_values(clears);
        // The prerender half stands recorded; the
        // render half begins at the pass.
        res.commands.begin_render();
        d.cmd_begin_render_pass(command, &pass_begin, vk::SubpassContents::INLINE);
        record_seed_draw(host, d, command, planned, seed_set);
        binds = record_draws(
            host,
            d,
            command,
            planned,
            res,
            framebuffer,
            colour_attachment,
            draw_sets,
            draw_offsets,
            convert_sets,
            resume_pass,
            clears,
        );
        d.cmd_end_render_pass(command);

        record_direct_returns(d, command, planned, res);

        record_expand(host, d, command, planned, res, store_colour, expand_set);

        record_colour_store(
            d,
            command,
            planned,
            res,
            colour_attachment,
            store_colour,
            expand_set,
            scratch_used,
        );

        record_depth_store(d, command, planned, depth_attachment, store_image);
    }
    binds
}
