//! Window surface and swapchain for the direct Vulkan renderer.
//!
//! Built beside the wgpu renderer, the fallback the frame loop
//! returns the window to on failure: this opens the
//! chosen device with the swapchain extension, creates the
//! window surface and a swapchain on it, can recreate the
//! swapchain at a new size, and presents a cleared frame or a textured
//! GXM scene drawn into the acquired image through the acquire, submit
//! and present cycle. Wiring never runs two swapchains on one window at
//! once: the direct path takes the window over before any wgpu surface
//! exists, it does not share it, and a failure gives the window back.

use ash::vk;

use super::draw::{
    SceneDraw, ScenePipeline, check_scene, create_image, create_scene, create_scene_pipeline,
    device_depth_format,
};
use super::gxm::GxmFinalImage;
use super::{Device, VulkanError, choose_index, enumerate, open_instance};

/// What one acquire and present cycle concluded. `Suboptimal` presented
/// but the swapchain no longer matches the surface, and `OutOfDate`
/// presented nothing; both ask the caller to `resize` before the next
/// frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PresentOutcome {
    Presented,
    Suboptimal,
    OutOfDate,
}

/// The geometric transform the presentation engine applies to a
/// swapchain image's contents on its way to the display: the
/// eight `VkSurfaceTransformFlagBitsKHR` values that name a
/// rotation or mirror. `INHERIT` names no geometry, so it has
/// no variant here and a surface offering only it cannot open.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PresentTransform {
    Identity,
    Rotate90,
    Rotate180,
    Rotate270,
    Mirror,
    MirrorRotate90,
    MirrorRotate180,
    MirrorRotate270,
}

impl PresentTransform {
    /// Every geometric transform, in flag order.
    const ALL: [Self; 8] = [
        Self::Identity,
        Self::Rotate90,
        Self::Rotate180,
        Self::Rotate270,
        Self::Mirror,
        Self::MirrorRotate90,
        Self::MirrorRotate180,
        Self::MirrorRotate270,
    ];

    fn flag(self) -> vk::SurfaceTransformFlagsKHR {
        match self {
            Self::Identity => vk::SurfaceTransformFlagsKHR::IDENTITY,
            Self::Rotate90 => vk::SurfaceTransformFlagsKHR::ROTATE_90,
            Self::Rotate180 => vk::SurfaceTransformFlagsKHR::ROTATE_180,
            Self::Rotate270 => vk::SurfaceTransformFlagsKHR::ROTATE_270,
            Self::Mirror => vk::SurfaceTransformFlagsKHR::HORIZONTAL_MIRROR,
            Self::MirrorRotate90 =>
                vk::SurfaceTransformFlagsKHR::HORIZONTAL_MIRROR_ROTATE_90,
            Self::MirrorRotate180 =>
                vk::SurfaceTransformFlagsKHR::HORIZONTAL_MIRROR_ROTATE_180,
            Self::MirrorRotate270 =>
                vk::SurfaceTransformFlagsKHR::HORIZONTAL_MIRROR_ROTATE_270,
        }
    }

    fn from_flag(flag: vk::SurfaceTransformFlagsKHR) -> Option<Self> {
        Self::ALL
            .into_iter()
            .find(|transform| transform.flag() == flag)
    }

    /// Whether the transform exchanges the image's axes, so the
    /// image extent is the display extent swapped.
    pub fn swaps_axes(self) -> bool {
        matches!(
            self,
            Self::Rotate90 | Self::Rotate270 | Self::MirrorRotate90 | Self::MirrorRotate270
        )
    }

    /// Where the presentation engine places an image clip point
    /// on the display, in clip space with x right and y down.
    /// `preTransform` names the transform the image content has
    /// already undergone relative to the display's natural
    /// orientation, so the engine undoes it: content declared
    /// rotated 90 degrees clockwise is turned back counter-
    /// clockwise on its way to the display. Mirrors are
    /// horizontal first and then rotated, as the flag names
    /// state, and each mirror combination is its own inverse.
    fn apply_clip(self, [x, y]: [f32; 2]) -> [f32; 2] {
        match self {
            Self::Identity => [x, y],
            Self::Rotate90 => [y, -x],
            Self::Rotate180 => [-x, -y],
            Self::Rotate270 => [-y, x],
            Self::Mirror => [-x, y],
            Self::MirrorRotate90 => [-y, -x],
            Self::MirrorRotate180 => [x, -y],
            Self::MirrorRotate270 => [y, x],
        }
    }

    /// The image clip point that presents at display clip point
    /// `point`: drawing a picture's vertices here keeps it
    /// upright and unmirrored under this transform.
    pub fn inverse_clip(self, point: [f32; 2]) -> [f32; 2] {
        // Quarter turns invert to the opposite quarter turn;
        // every mirror combination is its own inverse.
        match self {
            Self::Rotate90 => Self::Rotate270.apply_clip(point),
            Self::Rotate270 => Self::Rotate90.apply_clip(point),
            _ => self.apply_clip(point),
        }
    }
}

/// The swapchain images and the terms they were created on, with the
/// per-image views, framebuffers and render-finished semaphores a frame
/// presented through it needs. The finished semaphore is per image, not
/// per frame: an image is only re-acquired after its present released
/// it, so its semaphore wait is known complete before it signals again.
pub struct Swapchain {
    loader: ash::khr::swapchain::Device,
    handle: vk::SwapchainKHR,
    format: vk::Format,
    color_space: vk::ColorSpaceKHR,
    /// The image extent, in the image's own orientation.
    extent: vk::Extent2D,
    /// The extent as the display shows it: `extent` turned by
    /// `transform`, swapped for the quarter turns. Scaling a
    /// picture to the surface is judged against this extent.
    display_extent: vk::Extent2D,
    transform: PresentTransform,
    images: Vec<vk::Image>,
    views: Vec<vk::ImageView>,
    framebuffers: Vec<vk::Framebuffer>,
    finished: Vec<vk::Semaphore>,
    render_pass: vk::RenderPass,
    /// One depth attachment shared by every image's framebuffer: only
    /// one frame is in flight, so images never draw concurrently.
    depth_format: vk::Format,
    depth_image: vk::Image,
    depth_memory: vk::DeviceMemory,
    depth_view: vk::ImageView,
}

impl Swapchain {
    pub fn handle(&self) -> vk::SwapchainKHR {
        self.handle
    }

    pub fn format(&self) -> vk::Format {
        self.format
    }

    pub fn color_space(&self) -> vk::ColorSpaceKHR {
        self.color_space
    }

    pub fn extent(&self) -> vk::Extent2D {
        self.extent
    }

    /// The surface extent in display orientation.
    pub fn display_extent(&self) -> vk::Extent2D {
        self.display_extent
    }

    /// The transform presented images are drawn against.
    pub fn transform(&self) -> PresentTransform {
        self.transform
    }

    /// The depth attachment format a scene drawn into an image tests
    /// against.
    pub fn depth_format(&self) -> vk::Format {
        self.depth_format
    }

    /// The swapchain images, in index order.
    pub fn images(&self) -> &[vk::Image] {
        &self.images
    }

    /// Destroy everything created for this swapchain. The caller has
    /// waited the device idle, so nothing presented or submitted still
    /// uses any of it.
    fn destroy(self, device: &ash::Device) {
        // SAFETY: the device is idle and every handle here came from it;
        // framebuffers go before the views and pass they name, and the
        // swapchain last, after its images' views.
        unsafe {
            for framebuffer in self.framebuffers {
                device.destroy_framebuffer(framebuffer, None);
            }
            for view in self.views {
                device.destroy_image_view(view, None);
            }
            for semaphore in self.finished {
                device.destroy_semaphore(semaphore, None);
            }
            device.destroy_render_pass(self.render_pass, None);
            device.destroy_image_view(self.depth_view, None);
            device.destroy_image(self.depth_image, None);
            device.free_memory(self.depth_memory, None);
            self.loader.destroy_swapchain(self.handle, None);
        }
    }
}

/// The one frame in flight: its command buffer, the semaphore acquire
/// signals and the submit waits, and the fence that says the previous
/// submit finished before either is reused. One slot is enough while
/// nothing shipped presents through here; the frame loop that replaces
/// wgpu decides how many it wants.
struct Frame {
    pool: vk::CommandPool,
    command: vk::CommandBuffer,
    available: vk::Semaphore,
    fence: vk::Fence,
    /// Recovery could not release an acquired image; the sync state is
    /// unknown, so presenting again refuses by name instead.
    broken: bool,
}

impl Frame {
    fn new(device: &Device) -> Result<Self, VulkanError> {
        let d = device.handle();
        let family = device
            .candidate()
            .graphics_family
            .expect("selection only picks a graphics family");
        let pool_info = vk::CommandPoolCreateInfo::default()
            .queue_family_index(family)
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
        // SAFETY: pool_info outlives the call.
        let pool = unsafe { d.create_command_pool(&pool_info, None) }?;
        let built = (|| {
            let command_info = vk::CommandBufferAllocateInfo::default()
                .command_pool(pool)
                .level(vk::CommandBufferLevel::PRIMARY)
                .command_buffer_count(1);
            // SAFETY: command_info outlives the call and names the pool
            // just created.
            let command = unsafe { d.allocate_command_buffers(&command_info) }?[0];
            let semaphore_info = vk::SemaphoreCreateInfo::default();
            // SAFETY: semaphore_info outlives the call.
            let available = unsafe { d.create_semaphore(&semaphore_info, None) }?;
            // Signaled, so the first frame's wait passes at once.
            let fence_info = vk::FenceCreateInfo::default().flags(vk::FenceCreateFlags::SIGNALED);
            // SAFETY: fence_info outlives the call; on failure the
            // semaphore is destroyed by the cleanup below.
            let fence = match unsafe { d.create_fence(&fence_info, None) } {
                Ok(fence) => fence,
                Err(error) => {
                    // SAFETY: the semaphore was never submitted or waited.
                    unsafe { d.destroy_semaphore(available, None) };
                    return Err(error.into());
                }
            };
            Ok(Self {
                pool,
                command,
                available,
                fence,
                broken: false,
            })
        })();
        if built.is_err() {
            // SAFETY: nothing from the pool was submitted.
            unsafe { d.destroy_command_pool(pool, None) };
        }
        built
    }

    fn destroy(self, device: &ash::Device) {
        // SAFETY: the device is idle; the pool frees its command buffer.
        unsafe {
            device.destroy_semaphore(self.available, None);
            device.destroy_fence(self.fence, None);
            device.destroy_command_pool(self.pool, None);
        }
    }
}

/// The desktop window systems whose Vulkan surface extension and handle
/// shape this opener implements. AppKit and UIKit are deliberately absent:
/// their raw handles name a view, while Vulkan needs a `CAMetalLayer` whose
/// creation and ownership are a separate slice, not a pointer cast.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DesktopSurface {
    Win32,
    Xlib,
    Xcb,
    Wayland,
}

impl DesktopSurface {
    fn extension(self) -> &'static std::ffi::CStr {
        match self {
            Self::Win32 => vk::KHR_WIN32_SURFACE_NAME,
            Self::Xlib => vk::KHR_XLIB_SURFACE_NAME,
            Self::Xcb => vk::KHR_XCB_SURFACE_NAME,
            Self::Wayland => vk::KHR_WAYLAND_SURFACE_NAME,
        }
    }
}

/// Match a display/window handle pair to its surface opener, refusing a
/// mismatched pair or a handle missing a pointer Vulkan requires instead
/// of guessing from whichever half happens to look usable.
fn desktop_surface(
    display: raw_window_handle::RawDisplayHandle,
    window: raw_window_handle::RawWindowHandle,
) -> Result<DesktopSurface, VulkanError> {
    use raw_window_handle::{RawDisplayHandle as D, RawWindowHandle as W};
    match (display, window) {
        (D::Windows(_), W::Win32(handle)) if handle.hinstance.is_some() => {
            Ok(DesktopSurface::Win32)
        }
        (D::Xlib(display), W::Xlib(window))
            if display.display.is_some() && window.window != 0 =>
        {
            Ok(DesktopSurface::Xlib)
        }
        (D::Xcb(display), W::Xcb(_)) if display.connection.is_some() =>
            Ok(DesktopSurface::Xcb),
        (D::Wayland(_), W::Wayland(_)) => Ok(DesktopSurface::Wayland),
        (D::AppKit(_), _) | (_, W::AppKit(_)) =>
            Err(VulkanError::UnsupportedWindow("AppKit")),
        (D::UiKit(_), _) | (_, W::UiKit(_)) => Err(VulkanError::UnsupportedWindow("UIKit")),
        (D::Android(_), _) | (_, W::AndroidNdk(_)) =>
            Err(VulkanError::UnsupportedWindow(
            "Android through the desktop opener",
        )),
        _ => Err(VulkanError::UnsupportedWindow(
            "this display/window handle pair",
        )),
    }
}

/// A device opened for presentation: surface and swapchain owned here, in
/// front of the device, so teardown destroys the swapchain and surface
/// before the logical device and instance.
pub struct Presentation {
    swapchain: Option<Swapchain>,
    frame: Option<Frame>,
    /// The present scene's resources, retained across presents
    /// with the picture identity its texture already holds:
    /// recreating its image, buffers and descriptor set every
    /// frame, and re-uploading an unchanged picture, was pure
    /// per-frame cost. Dropped on resize (which idles first),
    /// on a pipeline-cache miss, or when its shape stops
    /// matching the picture.
    present_slot: Option<(SceneDraw, Option<u64>)>,
    /// The textured scene's static pipeline, cached across presents
    /// for the live swapchain's extent and render pass; dropped on
    /// resize, which idles the device first.
    scene_pipeline: Option<ScenePipeline>,
    surface_loader: ash::khr::surface::Instance,
    surface: vk::SurfaceKHR,
    device: Device,
}

impl Presentation {
    pub fn device(&self) -> &Device {
        &self.device
    }

    /// The live swapchain, or `None` after a recreation retired the old
    /// one and then failed; `resize` creates a fresh one from there.
    pub fn swapchain(&self) -> Option<&Swapchain> {
        self.swapchain.as_ref()
    }

    /// Recreate the swapchain for a new surface size, retiring the old one
    /// through the new creation as Vulkan requires. A zero size (the
    /// surface is gone or not yet sized) keeps the old swapchain and
    /// reports `false`; the caller retries when a real size arrives.
    pub fn resize(&mut self, width: u32, height: u32) -> Result<bool, VulkanError> {
        if width == 0 || height == 0 {
            return Ok(false);
        }
        self.device.wait_idle()?;
        self.retire_scene_after_idle();
        // The recreated swapchain brings a new render pass, so the
        // cached pipeline no longer matches its target.
        self.scene_pipeline = None;
        let old = self.swapchain.take();
        let old_handle = old.as_ref().map_or(vk::SwapchainKHR::null(), |o| o.handle);
        match create_swapchain(
            &self.device,
            &self.surface_loader,
            self.surface,
            width,
            height,
            old_handle,
        ) {
            Ok(new) => {
                if let Some(old) = old {
                    // The device is idle and the old swapchain was
                    // retired by the creation above.
                    old.destroy(self.device.handle());
                }
                self.swapchain = Some(new);
                Ok(true)
            }
            Err((retired_old, VulkanError::SurfaceUnsized)) if !retired_old => {
                self.swapchain = old;
                Ok(false)
            }
            Err((retired_old, error)) => {
                if retired_old {
                    // The old swapchain is retired and gone; a later
                    // resize creates fresh instead of restoring it.
                    if let Some(old) = old {
                        // The device is idle and the swapchain was
                        // retired by the creation that then failed.
                        old.destroy(self.device.handle());
                    }
                } else {
                    // The failure came before creation was called, so
                    // the old swapchain was never retired.
                    self.swapchain = old;
                }
                Err(error)
            }
        }
    }

    /// Drop the last scene's resources once the caller has idled the
    /// device, so their drop does not idle again.
    fn retire_scene_after_idle(&mut self) {
        if let Some((mut scene, _)) = self.present_slot.take() {
            scene.submitted = false;
        }
    }

    /// Present one frame cleared to `colour` and far depth, through
    /// the same cycle a drawn scene uses.
    pub fn present_clear(&mut self, colour: [f32; 4]) -> Result<PresentOutcome, VulkanError> {
        if !colour.iter().all(|channel| channel.is_finite()) {
            return Err(VulkanError::InvalidDraw("clear colour is not finite"));
        }
        self.present_frame(|device, command, render_pass, framebuffer, extent| {
            let clears = present_clear_values(colour);
            let pass_begin = vk::RenderPassBeginInfo::default()
                .render_pass(render_pass)
                .framebuffer(framebuffer)
                .render_area(vk::Rect2D {
                    offset: vk::Offset2D { x: 0, y: 0 },
                    extent,
                })
                .clear_values(&clears);
            // SAFETY: recording on the live command buffer; the pass
            // and framebuffer belong to the swapchain, which outlives
            // the submission because resize and drop wait the device
            // idle.
            unsafe {
                device.handle().cmd_begin_render_pass(
                    command,
                    &pass_begin,
                    vk::SubpassContents::INLINE,
                );
                device.handle().cmd_end_render_pass(command);
            }
            Ok(())
        })
    }

    /// Draw a textured GXM scene into the acquired swapchain image and
    /// present it: clear to `clear_colour` and far depth, draw the
    /// vertices sampling the RGBA8 texture against the swapchain's
    /// depth attachment, in the image's own format. Inputs are refused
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
        vertices: &[super::SceneVertex],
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
            .broken
        {
            return Err(VulkanError::InvalidDraw(
                "presentation frame could not recover; reopen it",
            ));
        }
        let cache_hit = self
            .scene_pipeline
            .as_ref()
            .is_some_and(|cache| cache.matches(extent, render_pass));
        if !cache_hit {
            // A cache miss replaces the pipeline and sampler
            // the retained scene's descriptor names, so it
            // waits and retires the scene first.
            self.wait_frame_fence()?;
            self.retire_scene_after_idle();
            self.scene_pipeline = Some(create_scene_pipeline(&self.device, extent, render_pass)?);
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
                (texture_width, texture_height),
                vitars_platform::knobs::present_filter(),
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
        vertices: &[super::SceneVertex],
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
            .broken
        {
            return Err(VulkanError::InvalidDraw(
                "presentation frame could not recover; reopen it",
            ));
        }
        let cache_hit = self
            .scene_pipeline
            .as_ref()
            .is_some_and(|cache| cache.matches(extent, render_pass));
        if !cache_hit {
            self.wait_frame_fence()?;
            self.retire_scene_after_idle();
            self.scene_pipeline = Some(create_scene_pipeline(&self.device, extent, render_pass)?);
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
                vitars_platform::knobs::present_filter(),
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

    /// Wait the last present's fence: after this, nothing
    /// submitted names the final image it sampled, so the
    /// renderer may evict, recycle or overwrite it. Guest
    /// and builder work before this call overlaps the
    /// present quad on the GPU.
    pub fn wait_presented(&self) -> Result<(), VulkanError> {
        self.wait_frame_fence()
    }

    /// Wait the one frame's fence: the previous submit is done, so
    /// its command buffer, semaphore, scene resources and cached
    /// pipeline may be reused or replaced.
    fn wait_frame_fence(&self) -> Result<(), VulkanError> {
        let fence = self
            .frame
            .as_ref()
            .expect("frame lives with the presentation")
            .fence;
        // SAFETY: the fence came from this device and stays live here.
        unsafe {
            self.device
                .handle()
                .wait_for_fences(&[fence], true, u64::MAX)
        }?;
        Ok(())
    }

    /// One acquire, record, submit and present cycle. `record` fills
    /// the begun command buffer for the acquired image's framebuffer;
    /// an error after a successful acquire still presents the image,
    /// undrawn, to release the acquisition and consume its semaphore,
    /// and if even that fails the frame is broken and must be reopened.
    fn present_frame(
        &mut self,
        record: impl FnOnce(
            &Device,
            vk::CommandBuffer,
            vk::RenderPass,
            vk::Framebuffer,
            vk::Extent2D,
        ) -> Result<(), VulkanError>,
    ) -> Result<PresentOutcome, VulkanError> {
        let Some(swapchain) = self.swapchain.as_ref() else {
            return Ok(PresentOutcome::OutOfDate);
        };
        let loader = swapchain.loader.clone();
        let handle = swapchain.handle;
        let extent = swapchain.extent;
        let render_pass = swapchain.render_pass;
        let images = swapchain.images.clone();
        let framebuffers = swapchain.framebuffers.clone();
        let finished = swapchain.finished.clone();
        if self
            .frame
            .as_ref()
            .expect("frame lives with the presentation")
            .broken
        {
            return Err(VulkanError::InvalidDraw(
                "presentation frame could not recover; reopen it",
            ));
        }
        // The previous submit must be done before its command buffer,
        // semaphore and fence are reused.
        self.wait_frame_fence()?;
        let d = self.device.handle().clone();
        let frame = self
            .frame
            .as_mut()
            .expect("frame lives with the presentation");
        // SAFETY: the swapchain and semaphore are live; the fence is
        // null because the submit's fence below is the one waited.
        let (index, acquire_suboptimal) = match unsafe {
            loader.acquire_next_image(handle, u64::MAX, frame.available, vk::Fence::null())
        } {
            Ok(acquired) => acquired,
            Err(code) => {
                return match acquire_failed(code) {
                    Some(outcome) => Ok(outcome),
                    None => Err(code.into()),
                };
            }
        };
        let index = index as usize;
        let recorded = (|| -> Result<(), VulkanError> {
            // SAFETY: the fence wait above proves the previous submit
            // using this command buffer finished.
            unsafe { d.reset_command_buffer(frame.command, vk::CommandBufferResetFlags::empty()) }?;
            let begin_info = vk::CommandBufferBeginInfo::default();
            // SAFETY: begin_info outlives the call; the buffer was just
            // reset and is not recording.
            unsafe { d.begin_command_buffer(frame.command, &begin_info) }?;
            record(
                &self.device,
                frame.command,
                render_pass,
                framebuffers[index],
                extent,
            )?;
            // SAFETY: recording ends on the live command buffer; what it
            // names outlives the submission through the swapchain and
            // the caller's scene resources.
            unsafe { d.end_command_buffer(frame.command) }?;
            Ok(())
        })();
        if let Err(error) = recorded {
            recover_acquired(
                &self.device,
                frame,
                &loader,
                handle,
                images[index],
                index,
                finished[index],
            );
            return Err(error);
        }
        // Reset only now: a recording failure above leaves the fence
        // signaled for the recovery submit to reset itself.
        // SAFETY: the fence is live and its previous submit finished.
        if let Err(code) = unsafe { d.reset_fences(&[frame.fence]) } {
            recover_acquired(
                &self.device,
                frame,
                &loader,
                handle,
                images[index],
                index,
                finished[index],
            );
            return Err(code.into());
        }
        let wait_semaphores = [frame.available];
        let wait_stages = [vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT];
        let commands = [frame.command];
        let signal_semaphores = [finished[index]];
        let submit = vk::SubmitInfo::default()
            .wait_semaphores(&wait_semaphores)
            .wait_dst_stage_mask(&wait_stages)
            .command_buffers(&commands)
            .signal_semaphores(&signal_semaphores);
        let swapchains = [handle];
        let indices = [index as u32];
        let present_info = vk::PresentInfoKHR::default()
            .wait_semaphores(&signal_semaphores)
            .swapchains(&swapchains)
            .image_indices(&indices);
        // One queue draws and presents, under its lock across both, so
        // no other thread submits or presents into the cycle meanwhile.
        let _queue = self.device.lock_queue();
        // SAFETY: submit and everything it borrows outlive the call; the
        // queue is the device's one graphics and present queue.
        if let Err(code) =
            unsafe { d.queue_submit(self.device.graphics_queue(), &[submit], frame.fence) }
        {
            drop(_queue);
            recover_acquired(
                &self.device,
                frame,
                &loader,
                handle,
                images[index],
                index,
                finished[index],
            );
            return Err(code.into());
        }
        // SAFETY: present_info outlives the call and names the acquired
        // image of the live swapchain on the present queue.
        let presented =
            unsafe { loader.queue_present(self.device.graphics_queue(), &present_info) };
        present_outcome(acquire_suboptimal, presented)
    }

    /// Open the presenting device for a desktop window.
    ///
    /// This is the desktop migration's surface seam only: it creates the
    /// same swapchain and present cycle Android uses, but no desktop frame
    /// loop calls it yet. The shell's egui overlay, the general GXM
    /// renderer, its scaler and its capture readback still belong to wgpu,
    /// so wiring this in before those move would put two swapchains on
    /// one window.
    ///
    /// # Safety
    /// `display` and `window` must name a live window of one supported
    /// system, the display connection and window must outlive the
    /// returned presentation, and no other surface or swapchain may
    /// exist on that window meanwhile.
    pub unsafe fn open_window(
        display: raw_window_handle::RawDisplayHandle,
        window: raw_window_handle::RawWindowHandle,
        width: u32,
        height: u32,
    ) -> Result<Self, VulkanError> {
        use raw_window_handle::{RawDisplayHandle as D, RawWindowHandle as W};
        let kind = desktop_surface(display, window)?;
        let instance = open_instance(&[vk::KHR_SURFACE_NAME, kind.extension()])?;
        let surface_loader =
            ash::khr::surface::Instance::new(&instance._entry, &instance.instance);
        // SAFETY: the caller guarantees both handles name one live window
        // of the matched system, and each create info outlives its call.
        let surface = unsafe {
            match (kind, display, window) {
                (DesktopSurface::Win32, _, W::Win32(handle)) => {
                    let loader = ash::khr::win32_surface::Instance::new(
                        &instance._entry,
                        &instance.instance,
                    );
                    let create_info = vk::Win32SurfaceCreateInfoKHR::default()
                        .hinstance(
                            handle.hinstance.expect("checked by desktop_surface").get()
                                as vk::HINSTANCE
                        )
                        .hwnd(handle.hwnd.get() as vk::HWND);
                    loader.create_win32_surface(&create_info, None)
                }
                (DesktopSurface::Xlib, D::Xlib(display), W::Xlib(window)) => {
                    let loader = ash::khr::xlib_surface::Instance::new(
                        &instance._entry,
                        &instance.instance
                    );
                    let create_info = vk::XlibSurfaceCreateInfoKHR::default()
                        .dpy(
                            display
                            .display
                            .expect("checked by desktop_surface")
                            .as_ptr()
                            .cast::<vk::Display>(),
                        )
                        .window(window.window);
                    loader.create_xlib_surface(&create_info, None)
                }
                (DesktopSurface::Xcb, D::Xcb(display), W::Xcb(window)) => {
                    let loader = ash::khr::xcb_surface::Instance::new(
                        &instance._entry,
                        &instance.instance
                    );
                    let create_info = vk::XcbSurfaceCreateInfoKHR::default()
                        .connection(
                            display
                                .connection
                                .expect("checked by desktop_surface")
                                .as_ptr()
                                .cast::<vk::xcb_connection_t>(),
                        )
                        .window(window.window.get());
                    loader.create_xcb_surface(&create_info, None)
                }
                (DesktopSurface::Wayland, D::Wayland(display), W::Wayland(window)) => {
                    let loader = ash::khr::wayland_surface::Instance::new(
                        &instance._entry,
                        &instance.instance,
                    );
                    let create_info = vk::WaylandSurfaceCreateInfoKHR::default()
                        .display(display.display.as_ptr().cast::<vk::wl_display>())
                        .surface(window.surface.as_ptr().cast::<vk::wl_surface>());
                    loader.create_wayland_surface(&create_info, None)
                }
                _ => unreachable!("desktop_surface matched this pair"),
            }
        }?;
        Self::open_on_surface(instance, &surface_loader, surface, width, height)
    }

    /// Open the presenting device for an Android native window.
    ///
    /// The window reference stays the caller's: Vulkan keeps its own
    /// reference to the window while the surface lives, and the caller
    /// releases its reference after this drops, exactly as with the wgpu
    /// surface. `width`/`height` are the surface size the shell reports;
    /// the surface's own current extent wins when it states one.
    #[cfg(target_os = "android")]
    pub fn open_android(
        window: *mut std::ffi::c_void,
        width: u32,
        height: u32,
    ) -> Result<Self, VulkanError> {
        if window.is_null() {
            return Err(VulkanError::NullWindow);
        }
        let instance = open_instance(&[vk::KHR_SURFACE_NAME, vk::KHR_ANDROID_SURFACE_NAME])?;
        let surface_loader = ash::khr::surface::Instance::new(&instance._entry, &instance.instance);
        let android_loader =
            ash::khr::android_surface::Instance::new(&instance._entry, &instance.instance);
        let create_info = vk::AndroidSurfaceCreateInfoKHR::default()
            .window(window.cast::<vk::ANativeWindow>());
        // SAFETY: window is the caller's live ANativeWindow reference, and
        // create_info outlives the call.
        let surface = unsafe { android_loader.create_android_surface(&create_info, None) }?;
        // The surface is destroyed inside on every error path, before the
        // instance it belongs to can drop.
        Self::open_on_surface(instance, &surface_loader, surface, width, height)
    }

    /// Choose a device that can draw and present to `surface` from one
    /// queue, open it with the swapchain extension and create the
    /// swapchain. On failure the surface is destroyed here, while the
    /// instance it belongs to is still alive.
    fn open_on_surface(
        instance: super::Instance,
        surface_loader: &ash::khr::surface::Instance,
        surface: vk::SurfaceKHR,
        width: u32,
        height: u32,
    ) -> Result<Self, VulkanError> {
        let mut candidates = match enumerate(&instance.instance) {
            Ok(candidates) => candidates,
            Err(error) => {
                // SAFETY: the surface came from this instance, still alive.
                unsafe { surface_loader.destroy_surface(surface, None) };
                return Err(error);
            }
        };
        // One queue draws and presents, so a candidate only counts when a
        // single family does both; that family replaces the plain graphics
        // family the headless selection recorded.
        for candidate in &mut candidates {
            let mut present_family = None;
            for (index, family) in candidate.families.iter().enumerate() {
                if family.queue_count == 0
                    || !family.queue_flags.contains(vk::QueueFlags::GRAPHICS)
                {
                    continue;
                }
                // SAFETY: physical and surface both came from this instance.
                let presents = match unsafe {
                    surface_loader.get_physical_device_surface_support(
                        candidate.physical,
                        index as u32,
                        surface,
                    )
                } {
                    Ok(presents) => presents,
                    Err(error) => {
                        // SAFETY: the surface came from this instance.
                        unsafe { surface_loader.destroy_surface(surface, None) };
                        return Err(error.into());
                    }
                };
                if presents {
                    present_family = Some(index as u32);
                    break;
                }
            }
            // The swapchain extension is part of selection too, so a
            // present-capable device without it cannot shadow one with it.
            if present_family.is_some() {
                // SAFETY: physical came from this instance's enumeration.
                let offered = match unsafe {
                    instance
                        .instance
                        .enumerate_device_extension_properties(candidate.physical)
                } {
                    Ok(offered) => offered,
                    Err(error) => {
                        // SAFETY: the surface came from this instance.
                        unsafe { surface_loader.destroy_surface(surface, None) };
                        return Err(error.into());
                    }
                };
                if !offered
                    .iter()
                    .any(|p|
                    p.extension_name_as_c_str().unwrap_or(c"") == vk::KHR_SWAPCHAIN_NAME)
                 {
                    present_family = None;
                }
            }
            candidate.candidate.graphics_family = present_family;
        }
        let Some(chosen) = choose_index(candidates.iter().map(|c| &c.candidate)) else {
            // SAFETY: the surface came from this instance, still alive.
            unsafe { surface_loader.destroy_surface(surface, None) };
            return Err(VulkanError::NoPresentDevice);
        };
        let device_count = candidates.len();
        let chosen = candidates.swap_remove(chosen);
        let device = match Device::create(
            instance,
            chosen.physical,
            chosen.candidate,
            device_count,
            &[vk::KHR_SWAPCHAIN_NAME],
        ) {
            Ok(device) => device,
            Err((instance, error)) => {
                // SAFETY: the instance came back with the error, so the
                // surface is destroyed before it drops.
                unsafe { surface_loader.destroy_surface(surface, None) };
                drop(instance);
                return Err(error);
            }
        };
        let swapchain = match create_swapchain(
            &device,
            surface_loader,
            surface,
            width,
            height,
            vk::SwapchainKHR::null(),
        ) {
            Ok(swapchain) => swapchain,
            Err((_, error)) => {
                // SAFETY: no swapchain survives on the surface, and the
                // device drops after this, destroying the instance last.
                unsafe { surface_loader.destroy_surface(surface, None) };
                drop(device);
                return Err(error);
            }
        };
        let frame = match Frame::new(&device) {
            Ok(frame) => frame,
            Err(error) => {
                // Nothing was acquired or submitted; the swapchain and
                // surface go before the device and instance drop.
                swapchain.destroy(device.handle());
                // SAFETY: the swapchain built on the surface is gone.
                unsafe { surface_loader.destroy_surface(surface, None) };
                drop(device);
                return Err(error);
            }
        };
        Ok(Self {
            swapchain: Some(swapchain),
            frame: Some(frame),
            present_slot: None,
            scene_pipeline: None,
            surface_loader: surface_loader.clone(),
            surface,
            device,
        })
    }
}

impl Drop for Presentation {
    fn drop(&mut self) {
        let idled = self.device.wait_idle().is_ok();
        if idled {
            self.retire_scene_after_idle();
        } else {
            // The scene's own drop idles before destroying its
            // resources; nothing else here may go first.
            drop(self.present_slot.take());
        }
        // The device is idle (or the scene drop above idled it), so
        // nothing submitted through the cached pipeline still runs.
        drop(self.scene_pipeline.take());
        if let Some(frame) = self.frame.take() {
            // The device is idle, so the frame's submit and present are
            // done; the device and instance drop after this.
            frame.destroy(self.device.handle());
        }
        if let Some(swapchain) = self.swapchain.take() {
            swapchain.destroy(self.device.handle());
        }
        // SAFETY: the swapchain built on the surface is gone above.
        unsafe { self.surface_loader.destroy_surface(self.surface, None) };
    }
}

/// Create a swapchain on `surface` at the requested size, retiring `old`
/// (null for the first creation). The error says whether `old` was retired
/// before the failure: once creation is called it retires `old` even if
/// it fails, so only a failure in the checks before the call can restore
/// the old swapchain.
fn create_swapchain(
    device: &Device,
    surface_loader: &ash::khr::surface::Instance,
    surface: vk::SurfaceKHR,
    width: u32,
    height: u32,
    old: vk::SwapchainKHR,
) -> Result<Swapchain, (bool, VulkanError)> {
    let physical = device.physical_device();
    // SAFETY: physical and surface both came from the device's instance.
    let caps = unsafe {
        surface_loader.get_physical_device_surface_capabilities(physical, surface)
    }
    .map_err(|e| (false, e.into()))?;
    // SAFETY: same live physical device and surface as above.
    let formats =
        unsafe { surface_loader.get_physical_device_surface_formats(physical, surface) }
            .map_err(|e| (false, e.into()))?;
    // SAFETY: same live physical device and surface as above.
    let modes =
        unsafe { surface_loader.get_physical_device_surface_present_modes(physical, surface) }
            .map_err(|e| (false, e.into()))?;
    if !caps
        .supported_usage_flags
        .contains(vk::ImageUsageFlags::COLOR_ATTACHMENT) {
        return Err((
            false, VulkanError::Vulkan(vk::Result::ERROR_FEATURE_NOT_PRESENT),
        ));
    }
    let Some(transform) = choose_transform(&caps) else {
        return Err((false, VulkanError::UnsupportedTransform));
    };
    let (extent, display_extent) = choose_extents(&caps, width, height, transform);
    eprintln!(
        "gxm vulkan: swapchain current_transform {:?} supported {:?} current_extent {}x{} image {}x{} display {}x{} chosen {:?} present {:?} vsync {}",
        caps.current_transform,
        caps.supported_transforms,
        caps.current_extent.width,
        caps.current_extent.height,
        extent.width,
        extent.height,
        display_extent.width,
        display_extent.height,
        transform,
        choose_present_mode(&modes, vitars_platform::knobs::flag_or("VITARS_VSYNC", true)),
        vitars_platform::knobs::flag_or("VITARS_VSYNC", true)
    );
    if extent.width == 0 || extent.height == 0 {
        return Err((false, VulkanError::SurfaceUnsized));
    }
    let format = choose_format(&formats);
    let (depth_format, depth_aspect) =
        device_depth_format(device).map_err(|error| (false, error))?;
    let create_info = vk::SwapchainCreateInfoKHR::default()
        .surface(surface)
        .min_image_count(choose_image_count(&caps))
        .image_format(format.format)
        .image_color_space(format.color_space)
        .image_extent(extent)
        .image_array_layers(1)
        .image_usage(vk::ImageUsageFlags::COLOR_ATTACHMENT)
        .image_sharing_mode(vk::SharingMode::EXCLUSIVE)
        .pre_transform(transform.flag())
        .composite_alpha(choose_alpha(&caps))
        .present_mode(choose_present_mode(&modes, vitars_platform::knobs::flag_or("VITARS_VSYNC", true)))
        .clipped(true)
        .old_swapchain(old);
    let loader = ash::khr::swapchain::Device::new(&device.instance.instance, device.handle());
    // SAFETY: create_info outlives the call, the surface is live, and the
    // device was opened with the swapchain extension.
    // Calling create with an old swapchain retires it even when the
    // creation itself fails, so that failure reports it retired; only
    // the checks above, before the call, leave it restorable.
    let handle = unsafe { loader.create_swapchain(&create_info, None) }
        .map_err(|e| (old != vk::SwapchainKHR::null(), e.into()))?;
    // SAFETY: the swapchain was just created on this device.
    let images = match unsafe { loader.get_swapchain_images(handle) } {
        Ok(images) => images,
        Err(error) => {
            // SAFETY: nothing was acquired from the new swapchain.
            unsafe { loader.destroy_swapchain(handle, None) };
            return Err((true, error.into()));
        }
    };
    // The pass a presented frame clears or draws through: colour
    // contents are discarded on entry, stored, and left ready to
    // present, with the shared depth attachment cleared far beside
    // them. The entry dependency orders the clears and depth test
    // after the acquire semaphore's wait stage, so a tile-based GPU
    // cannot clear an image still displayed.
    let d = device.handle();
    let attachments = present_attachments(format.format, depth_format);
    let colour_refs = [vk::AttachmentReference::default()
        .attachment(0)
        .layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)];
    let depth_ref = vk::AttachmentReference::default()
        .attachment(1)
        .layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL);
    let subpasses = [vk::SubpassDescription::default()
        .pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS)
        .color_attachments(&colour_refs)
        .depth_stencil_attachment(&depth_ref)];
    let dependencies = [vk::SubpassDependency::default()
        .src_subpass(vk::SUBPASS_EXTERNAL)
        .dst_subpass(0)
        .src_stage_mask(
            vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT
                | vk::PipelineStageFlags::EARLY_FRAGMENT_TESTS
                | vk::PipelineStageFlags::LATE_FRAGMENT_TESTS,
        )
        .dst_stage_mask(
            vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT
                | vk::PipelineStageFlags::EARLY_FRAGMENT_TESTS
                | vk::PipelineStageFlags::LATE_FRAGMENT_TESTS,
        )
        .src_access_mask(vk::AccessFlags::empty())
        .dst_access_mask(
            vk::AccessFlags::COLOR_ATTACHMENT_WRITE
                | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE,
        )];
    let pass_info = vk::RenderPassCreateInfo::default()
        .attachments(&attachments)
        .subpasses(&subpasses)
        .dependencies(&dependencies);
    // SAFETY: pass_info and everything it borrows outlive the call.
    let render_pass = match unsafe { d.create_render_pass(&pass_info, None) } {
        Ok(render_pass) => render_pass,
        Err(error) => {
            // SAFETY: nothing was acquired from the new swapchain.
            unsafe { loader.destroy_swapchain(handle, None) };
            return Err((true, error.into()));
        }
    };
    let (depth_image, depth_memory, depth_view) = match create_image(
        device,
        extent.width,
        extent.height,
        depth_format,
        vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT,
        depth_aspect,
    ) {
        Ok(depth) => depth,
        Err(error) => {
            // SAFETY: nothing was acquired or submitted.
            unsafe {
                d.destroy_render_pass(render_pass, None);
                loader.destroy_swapchain(handle, None);
            }
            return Err((true, error));
        }
    };
    let mut views = Vec::with_capacity(images.len());
    let mut framebuffers = Vec::with_capacity(images.len());
    let mut finished = Vec::with_capacity(images.len());
    let built = (|| -> Result<(), VulkanError> {
        for image in &images {
            let view_info = vk::ImageViewCreateInfo::default()
                .image(*image)
                .view_type(vk::ImageViewType::TYPE_2D)
                .format(format.format)
                .subresource_range(vk::ImageSubresourceRange {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    base_mip_level: 0,
                    level_count: 1,
                    base_array_layer: 0,
                    layer_count: 1,
                });
            // SAFETY: view_info outlives the call and names a swapchain
            // image of this device.
            views.push(unsafe { d.create_image_view(&view_info, None) }?);
            let view = [views[views.len() - 1], depth_view];
            let framebuffer_info = vk::FramebufferCreateInfo::default()
                .render_pass(render_pass)
                .attachments(&view)
                .width(extent.width)
                .height(extent.height)
                .layers(1);
            // SAFETY: framebuffer_info outlives the call and names the
            // view just created with the pass above.
            framebuffers.push(unsafe { d.create_framebuffer(&framebuffer_info, None) }?);
            let semaphore_info = vk::SemaphoreCreateInfo::default();
            // SAFETY: semaphore_info outlives the call.
            finished.push(unsafe { d.create_semaphore(&semaphore_info, None) }?);
        }
        Ok(())
    })();
    if let Err(error) = built {
        // SAFETY: nothing was acquired or submitted, so every partial
        // handle is unused; framebuffers go before their views.
        unsafe {
            for framebuffer in framebuffers {
                d.destroy_framebuffer(framebuffer, None);
            }
            for view in views {
                d.destroy_image_view(view, None);
            }
            for semaphore in finished {
                d.destroy_semaphore(semaphore, None);
            }
            d.destroy_render_pass(render_pass, None);
            d.destroy_image_view(depth_view, None);
            d.destroy_image(depth_image, None);
            d.free_memory(depth_memory, None);
            loader.destroy_swapchain(handle, None);
        }
        return Err((true, error));
    }
    Ok(Swapchain {
        loader,
        handle,
        format: format.format,
        color_space: format.color_space,
        extent: create_info.image_extent,
        display_extent,
        transform,
        images,
        views,
        framebuffers,
        finished,
        render_pass,
        depth_format,
        depth_image,
        depth_memory,
        depth_view,
    })
}

/// The presented pass's attachments: the swapchain colour image, then
/// the shared depth attachment a drawn scene tests against.
fn present_attachments(
    colour_format: vk::Format,
    depth_format: vk::Format,
) -> [vk::AttachmentDescription; 2] {
    [
        vk::AttachmentDescription::default()
            .format(colour_format)
            .samples(vk::SampleCountFlags::TYPE_1)
            .load_op(vk::AttachmentLoadOp::CLEAR)
            .store_op(vk::AttachmentStoreOp::STORE)
            .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
            .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
            .initial_layout(vk::ImageLayout::UNDEFINED)
            .final_layout(vk::ImageLayout::PRESENT_SRC_KHR),
        vk::AttachmentDescription::default()
            .format(depth_format)
            .samples(vk::SampleCountFlags::TYPE_1)
            .load_op(vk::AttachmentLoadOp::CLEAR)
            .store_op(vk::AttachmentStoreOp::DONT_CARE)
            .stencil_load_op(vk::AttachmentLoadOp::CLEAR)
            .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
            .initial_layout(vk::ImageLayout::UNDEFINED)
            .final_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL),
    ]
}

/// Clear values for the presented pass, in attachment order.
fn present_clear_values(colour: [f32; 4]) -> [vk::ClearValue; 2] {
    [
        vk::ClearValue {
            color: vk::ClearColorValue { float32: colour },
        },
        vk::ClearValue {
            depth_stencil: vk::ClearDepthStencilValue {
                depth: 1.0,
                stencil: 0,
            },
        },
    ]
}

/// Release an acquired image after a failure past the acquire: transition
/// it to presentable and present it uncleared, consuming the acquire
/// semaphore through the submit and the image's finished semaphore
/// through the present, exactly as a cleared frame does. Destroying the
/// semaphore or swapchain instead would abandon a signal operation the
/// presentation engine may not have executed yet. If recovery itself
/// fails, the frame is marked broken and presenting refuses by name.
fn recover_acquired(
    device: &Device,
    frame: &mut Frame,
    loader: &ash::khr::swapchain::Device,
    handle: vk::SwapchainKHR,
    image: vk::Image,
    index: usize,
    finished: vk::Semaphore,
) {
    let d = device.handle();
    let recovered = (|| -> Result<(), vk::Result> {
        // SAFETY: the failed submit, if any, was never enqueued, so the
        // command buffer is not pending and can be reset and re-recorded.
        unsafe { d.reset_command_buffer(frame.command, vk::CommandBufferResetFlags::empty()) }?;
        let begin_info = vk::CommandBufferBeginInfo::default();
        // SAFETY: begin_info outlives the call.
        unsafe { d.begin_command_buffer(frame.command, &begin_info) }?;
        let barrier = vk::ImageMemoryBarrier::default()
            .old_layout(vk::ImageLayout::UNDEFINED)
            .new_layout(vk::ImageLayout::PRESENT_SRC_KHR)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .image(image)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 1,
            })
            .src_access_mask(vk::AccessFlags::empty())
            .dst_access_mask(vk::AccessFlags::MEMORY_READ);
        // SAFETY: recording on the live command buffer; the image belongs
        // to the swapchain the caller still owns.
        unsafe {
            d.cmd_pipeline_barrier(
                frame.command,
                vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[barrier],
            );
            d.end_command_buffer(frame.command)?;
            d.reset_fences(&[frame.fence])?;
        }
        let wait_semaphores = [frame.available];
        let wait_stages = [vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT];
        let commands = [frame.command];
        let signal_semaphores = [finished];
        let submit = vk::SubmitInfo::default()
            .wait_semaphores(&wait_semaphores)
            .wait_dst_stage_mask(&wait_stages)
            .command_buffers(&commands)
            .signal_semaphores(&signal_semaphores);
        let swapchains = [handle];
        let indices = [index as u32];
        let present_info = vk::PresentInfoKHR::default()
            .wait_semaphores(&signal_semaphores)
            .swapchains(&swapchains)
            .image_indices(&indices);
        let _queue = device.lock_queue();
        // SAFETY: submit and present_info outlive their calls on the one
        // graphics and present queue, under its lock.
        unsafe {
            d.queue_submit(device.graphics_queue(), &[submit], frame.fence)?;
            match loader.queue_present(device.graphics_queue(), &present_info) {
                // Out of date still enqueued the semaphore wait and
                // released the acquisition; the caller's resize is the
                // recovery from there.
                Ok(_) | Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => Ok(()),
                Err(code) => Err(code),
            }
        }
    })();
    if recovered.is_err() {
        frame.broken = true;
    }
}

/// An acquire failure that is an outcome, not an error: out of date
/// acquired nothing and signaled nothing, so the frame's semaphore and
/// fence are untouched and a resize is the whole recovery.
fn acquire_failed(code: vk::Result) -> Option<PresentOutcome> {
    match code {
        vk::Result::ERROR_OUT_OF_DATE_KHR => Some(PresentOutcome::OutOfDate),
        _ => None,
    }
}

/// Fold the acquire and present verdicts into one outcome: either side
/// reporting suboptimal asks for a resize after this frame, and a
/// present out of date presented nothing.
fn present_outcome(
    acquire_suboptimal: bool,
    presented: Result<bool, vk::Result>,
) -> Result<PresentOutcome, VulkanError> {
    match presented {
        Ok(present_suboptimal) => {
            if acquire_suboptimal || present_suboptimal {
                Ok(PresentOutcome::Suboptimal)
            } else {
                Ok(PresentOutcome::Presented)
            }
        }
        Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => Ok(PresentOutcome::OutOfDate),
        Err(code) => Err(code.into()),
    }
}

/// The guest frame is already sRGB-encoded bytes, so an UNORM surface in
/// the sRGB colour space shows it unchanged; an sRGB surface format would
/// encode it a second time. Prefer UNORM, then sRGB, then whatever the
/// surface offers first. One UNDEFINED entry means any format is allowed.
fn choose_format(formats: &[vk::SurfaceFormatKHR]) -> vk::SurfaceFormatKHR {
    if formats.len() == 1 && formats[0].format == vk::Format::UNDEFINED {
        return vk::SurfaceFormatKHR {
            format: vk::Format::R8G8B8A8_UNORM,
            color_space: vk::ColorSpaceKHR::SRGB_NONLINEAR,
        };
    }
    let wanted = [
        vk::Format::R8G8B8A8_UNORM,
        vk::Format::B8G8R8A8_UNORM,
        vk::Format::R8G8B8A8_SRGB,
        vk::Format::B8G8R8A8_SRGB,
    ];
    for want in wanted {
        if let Some(found) = formats
            .iter()
            .find(|f| f.format == want && f.color_space == vk::ColorSpaceKHR::SRGB_NONLINEAR)
        {
            return *found;
        }
    }
    formats.first().copied().unwrap_or(vk::SurfaceFormatKHR {
        format: vk::Format::R8G8B8A8_UNORM,
        color_space: vk::ColorSpaceKHR::SRGB_NONLINEAR,
    })
}

/// FIFO is the one mode every surface must offer and matches the wgpu
/// surface's vsync, so it is the default. With vsync off, mailbox then
/// immediate win where offered; a surface offering only FIFO keeps it,
/// which the swapchain log names.
fn choose_present_mode(modes: &[vk::PresentModeKHR], vsync: bool) -> vk::PresentModeKHR {
    if !vsync {
        for mode in [vk::PresentModeKHR::MAILBOX, vk::PresentModeKHR::IMMEDIATE] {
            if modes.contains(&mode) {
                return mode;
            }
        }
    }
    if modes.contains(&vk::PresentModeKHR::FIFO) {
        vk::PresentModeKHR::FIFO
    } else {
        modes.first().copied().unwrap_or(vk::PresentModeKHR::FIFO)
    }
}

/// The transform presented images are drawn against. The
/// surface's current transform is preferred: declaring it as
/// `preTransform` is pre-rotation, so the swapchain terms
/// match the surface as it stands and the compositor pays no
/// rotation pass. Any other declaration, identity included,
/// leaves the terms mismatched on a rotated surface, which
/// acquire and present report suboptimal on every frame;
/// recreating on that verdict rebuilds the same mismatched
/// swapchain, idling the device and dropping the cached
/// present pipeline each time. Failing the current transform,
/// identity where supported, then the first supported
/// geometric transform in flag order. `None` when only
/// `INHERIT` is offered, which names no geometry a picture
/// could be drawn against.
fn choose_transform(caps: &vk::SurfaceCapabilitiesKHR) -> Option<PresentTransform> {
    let supported = caps.supported_transforms;
    if let Some(current) = PresentTransform::from_flag(caps.current_transform)
        && supported.contains(current.flag())
    {
        return Some(current);
    }
    if supported.contains(vk::SurfaceTransformFlagsKHR::IDENTITY) {
        return Some(PresentTransform::Identity);
    }
    PresentTransform::ALL
        .into_iter()
        .find(|transform| supported.contains(transform.flag()))
}

/// The image extent to create and the display extent it
/// presents as, for `width`/`height` in display orientation.
/// The surface's current extent is authoritative when it
/// states one; the `u32::MAX` sentinel means the swapchain
/// extent decides, clamped to the surface's allowed range in
/// image orientation. A quarter turn stores the image swapped
/// against the display, so the engine's rotation lands it on
/// the surface's own extent instead of turning a landscape
/// image sideways inside it.
fn choose_extents(
    caps: &vk::SurfaceCapabilitiesKHR,
    width: u32,
    height: u32,
    transform: PresentTransform,
) -> (vk::Extent2D, vk::Extent2D) {
    let turned = |extent: vk::Extent2D| {
        if transform.swaps_axes() {
            vk::Extent2D { width: extent.height, height: extent.width,
            }
        } else {
            extent
        }
    };
    if caps.current_extent.width != u32::MAX {
        let display = caps.current_extent;
        return (turned(display), display);
    }
    let wanted = turned(vk::Extent2D { width, height });
    let image = vk::Extent2D {
        width: wanted
            .width
            .clamp(caps.min_image_extent.width, caps.max_image_extent.width),
        height: wanted
            .height
            .clamp(caps.min_image_extent.height, caps.max_image_extent.height),
    };
    (image, turned(image))
}

/// One image past the minimum, so presenting never waits on the image being
/// drawn; a zero maximum means no upper bound.
fn choose_image_count(caps: &vk::SurfaceCapabilitiesKHR) -> u32 {
    let wanted = caps.min_image_count.saturating_add(1);
    if caps.max_image_count == 0 {
        wanted
    } else {
        wanted.min(caps.max_image_count)
    }
}

/// The guest picture is opaque; prefer no compositing, then the first mode
/// the surface supports in a fixed order.
fn choose_alpha(caps: &vk::SurfaceCapabilitiesKHR) -> vk::CompositeAlphaFlagsKHR {
    let wanted = [
        vk::CompositeAlphaFlagsKHR::OPAQUE,
        vk::CompositeAlphaFlagsKHR::PRE_MULTIPLIED,
        vk::CompositeAlphaFlagsKHR::POST_MULTIPLIED,
        vk::CompositeAlphaFlagsKHR::INHERIT,
    ];
    wanted
        .into_iter()
        .find(|mode| caps.supported_composite_alpha.contains(*mode))
        .unwrap_or(vk::CompositeAlphaFlagsKHR::OPAQUE)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn surface_format(format: vk::Format) -> vk::SurfaceFormatKHR {
        vk::SurfaceFormatKHR { format, color_space: vk::ColorSpaceKHR::SRGB_NONLINEAR,
        }
    }

    #[test]
    fn unorm_beats_srgb_and_undefined_means_any() {
        let formats = [
            surface_format(vk::Format::B8G8R8A8_SRGB),
            surface_format(vk::Format::B8G8R8A8_UNORM),
        ];
        assert_eq!(choose_format(&formats).format, vk::Format::B8G8R8A8_UNORM);
        let any = [surface_format(vk::Format::UNDEFINED)];
        assert_eq!(choose_format(&any).format, vk::Format::R8G8B8A8_UNORM);
        let other = [surface_format(vk::Format::A2B10G10R10_UNORM_PACK32)];
        assert_eq!(
            choose_format(&other).format, vk::Format::A2B10G10R10_UNORM_PACK32
        );
    }

    #[test]
    fn fifo_is_chosen_when_offered() {
        let modes = [vk::PresentModeKHR::IMMEDIATE, vk::PresentModeKHR::FIFO];
        assert_eq!(choose_present_mode(&modes, true), vk::PresentModeKHR::FIFO);
        assert_eq!(choose_present_mode(&[], true), vk::PresentModeKHR::FIFO);
        // Vsync off prefers mailbox, then immediate, then FIFO.
        let all = [
            vk::PresentModeKHR::FIFO,
            vk::PresentModeKHR::IMMEDIATE,
            vk::PresentModeKHR::MAILBOX,
        ];
        assert_eq!(choose_present_mode(&all, false), vk::PresentModeKHR::MAILBOX);
        assert_eq!(choose_present_mode(&modes, false), vk::PresentModeKHR::IMMEDIATE);
        assert_eq!(
            choose_present_mode(&[vk::PresentModeKHR::FIFO], false),
            vk::PresentModeKHR::FIFO
        );
        assert_eq!(choose_present_mode(&[], false), vk::PresentModeKHR::FIFO);
    }

    #[test]
    fn current_extent_wins_and_the_sentinel_clamps() {
        let mut caps = vk::SurfaceCapabilitiesKHR {
            current_extent: vk::Extent2D { width: 1920, height: 1080,
            },
            min_image_extent: vk::Extent2D { width: 64, height: 64,
            },
            max_image_extent: vk::Extent2D { width: 4096, height: 4096,
            },
            ..Default::default()
        };
        let (image, _) = choose_extents(&caps, 800, 600, PresentTransform::Identity);
        assert_eq!(image.width, 1920);
        caps.current_extent = vk::Extent2D { width: u32::MAX, height: u32::MAX,
        };
        let (clamped, _) = choose_extents(&caps, 10, 9999, PresentTransform::Identity);
        assert_eq!((clamped.width, clamped.height), (64, 4096));
        let (inside, _) = choose_extents(&caps, 960, 544, PresentTransform::Identity);
        assert_eq!((inside.width, inside.height), (960, 544));
    }

    #[test]
    fn image_count_is_minimum_plus_one_within_the_maximum() {
        let mut caps = vk::SurfaceCapabilitiesKHR {
            min_image_count: 2,
            max_image_count: 0,
            ..Default::default()
        };
        assert_eq!(choose_image_count(&caps), 3);
        caps.max_image_count = 2;
        assert_eq!(choose_image_count(&caps), 2);
    }

    #[test]
    fn out_of_date_is_an_outcome_and_other_failures_are_errors() {
        assert_eq!(
            acquire_failed(vk::Result::ERROR_OUT_OF_DATE_KHR),
            Some(PresentOutcome::OutOfDate)
        );
        assert_eq!(acquire_failed(vk::Result::ERROR_SURFACE_LOST_KHR), None);
        assert_eq!(
            present_outcome(false, Err(vk::Result::ERROR_OUT_OF_DATE_KHR)).unwrap(),
            PresentOutcome::OutOfDate
        );
        assert!(present_outcome(false, Err(vk::Result::ERROR_SURFACE_LOST_KHR)).is_err());
    }

    #[test]
    fn suboptimal_on_either_side_asks_for_a_resize() {
        assert_eq!(
            present_outcome(false, Ok(false)).unwrap(),
            PresentOutcome::Presented
        );
        assert_eq!(
            present_outcome(true, Ok(false)).unwrap(),
            PresentOutcome::Suboptimal
        );
        assert_eq!(
            present_outcome(false, Ok(true)).unwrap(),
            PresentOutcome::Suboptimal
        );
    }

    #[test]
    fn presented_pass_clears_colour_and_depth_and_leaves_presentable() {
        let attachments =
            present_attachments(vk::Format::B8G8R8A8_UNORM, vk::Format::D32_SFLOAT);
        assert_eq!(attachments[0].format, vk::Format::B8G8R8A8_UNORM);
        assert_eq!(attachments[0].load_op, vk::AttachmentLoadOp::CLEAR);
        assert_eq!(attachments[0].store_op, vk::AttachmentStoreOp::STORE);
        assert_eq!(
            attachments[0].final_layout,
            vk::ImageLayout::PRESENT_SRC_KHR
        );
        assert_eq!(attachments[1].format, vk::Format::D32_SFLOAT);
        assert_eq!(attachments[1].load_op, vk::AttachmentLoadOp::CLEAR);
        assert_eq!(attachments[1].store_op, vk::AttachmentStoreOp::DONT_CARE);
        assert_eq!(
            attachments[1].final_layout,
            vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL
        );
        let clears = present_clear_values([0.25, 0.5, 0.75, 1.0]);
        // SAFETY: each clear value was written through the union field
        // read back here.
        unsafe {
            assert_eq!(clears[0].color.float32, [0.25, 0.5, 0.75, 1.0]);
            assert_eq!(clears[1].depth_stencil.depth, 1.0);
            assert_eq!(clears[1].depth_stencil.stencil, 0);
        }
    }

    #[test]
    fn desktop_surface_pairs_name_their_extension() {
        use raw_window_handle::*;
        use std::num::{NonZeroIsize, NonZeroU32};
        use std::ptr::NonNull;

        let ptr = NonNull::dangling();
        let cases = [
            (
                RawDisplayHandle::Windows(WindowsDisplayHandle::new()),
                RawWindowHandle::Win32(Win32WindowHandle::new(
                    NonZeroIsize::new(1).unwrap()
                )),
                None,
            ),
            (
                RawDisplayHandle::Xlib(XlibDisplayHandle::new(Some(ptr), 0)),
                RawWindowHandle::Xlib(XlibWindowHandle::new(1)),
                Some(vk::KHR_XLIB_SURFACE_NAME),
            ),
            (
                RawDisplayHandle::Xcb(XcbDisplayHandle::new(Some(ptr), 0)),
                RawWindowHandle::Xcb(XcbWindowHandle::new(NonZeroU32::new(1).unwrap())),
                Some(vk::KHR_XCB_SURFACE_NAME),
            ),
            (
                RawDisplayHandle::Wayland(WaylandDisplayHandle::new(ptr)),
                RawWindowHandle::Wayland(WaylandWindowHandle::new(ptr)),
                Some(vk::KHR_WAYLAND_SURFACE_NAME),
            ),
        ];
        for (display, window, extension) in cases {
            match extension {
                // Win32 without an HINSTANCE cannot create a surface.
                None => assert!(matches!(
                    desktop_surface(display, window),
                    Err(VulkanError::UnsupportedWindow(_))
                )),
                Some(extension) => {
                    assert_eq!(
                        desktop_surface(display, window).unwrap().extension(), extension
                    )
                }
            }
        }

        let mut win32 = Win32WindowHandle::new(NonZeroIsize::new(1).unwrap());
        win32.hinstance = NonZeroIsize::new(2);
        assert_eq!(
            desktop_surface(
                RawDisplayHandle::Windows(WindowsDisplayHandle::new()),
                RawWindowHandle::Win32(win32),
            )
            .unwrap()
            .extension(),
            vk::KHR_WIN32_SURFACE_NAME
        );
        // A mismatched pair is refused, never opened from one half.
        assert!(
            desktop_surface(
            RawDisplayHandle::Wayland(WaylandDisplayHandle::new(ptr)),
            RawWindowHandle::Xcb(XcbWindowHandle::new(NonZeroU32::new(1).unwrap())),
        )
        .is_err()
        );
        // AppKit needs a CAMetalLayer slice, not a view-pointer cast.
        assert!(matches!(
            desktop_surface(
                RawDisplayHandle::AppKit(AppKitDisplayHandle::new()),
                RawWindowHandle::AppKit(AppKitWindowHandle::new(ptr)),
            ),
            Err(VulkanError::UnsupportedWindow("AppKit"))
        ));
    }

    #[test]
    fn current_transform_is_preferred_for_pre_rotation() {
        let mut caps = vk::SurfaceCapabilitiesKHR {
            supported_transforms: vk::SurfaceTransformFlagsKHR::IDENTITY
                | vk::SurfaceTransformFlagsKHR::ROTATE_90,
            current_transform: vk::SurfaceTransformFlagsKHR::ROTATE_90,
            ..Default::default()
        };
        // Identity against a rotated surface reports suboptimal
        // on every present, and the caller recreates the
        // swapchain every frame; the current transform is the
        // one term that matches the surface as it stands.
        assert_eq!(choose_transform(&caps), Some(PresentTransform::Rotate90));
        caps.supported_transforms = vk::SurfaceTransformFlagsKHR::ROTATE_90
            | vk::SurfaceTransformFlagsKHR::HORIZONTAL_MIRROR;
        assert_eq!(choose_transform(&caps), Some(PresentTransform::Rotate90));
        // A current transform the surface does not support is not
        // chosen; a supported geometric transform is.
        caps.current_transform = vk::SurfaceTransformFlagsKHR::ROTATE_270;
        assert_eq!(choose_transform(&caps), Some(PresentTransform::Rotate90));
        // Inherit alone names no geometry to invert.
        caps.supported_transforms = vk::SurfaceTransformFlagsKHR::INHERIT;
        caps.current_transform = vk::SurfaceTransformFlagsKHR::INHERIT;
        assert_eq!(choose_transform(&caps), None);
    }

    #[test]
    fn every_transform_inverts_to_an_upright_picture() {
        use PresentTransform::*;
        // The image's top-left corner as the presentation engine
        // places it, in display clip space (x right, y down).
        // The engine undoes the declared preTransform, so a
        // quarter turn places it the opposite way round from
        // the flag's name; the mirror combinations are worked
        // through mirror-then-rotate and are their own inverse.
        let corners = [
            (Identity, [-1.0, -1.0]),
            (Rotate90, [-1.0, 1.0]),
            (Rotate180, [1.0, 1.0]),
            (Rotate270, [1.0, -1.0]),
            (Mirror, [1.0, -1.0]),
            (MirrorRotate90, [1.0, 1.0]),
            (MirrorRotate180, [-1.0, 1.0]),
            (MirrorRotate270, [-1.0, -1.0]),
        ];
        for (transform, placed) in corners {
            assert_eq!(transform.apply_clip([-1.0, -1.0]), placed, "{transform:?}");
            // Drawing the display's top-left at the inverse point
            // lands it back at the display's top-left.
            let drawn = transform.inverse_clip([-1.0, -1.0]);
            assert_eq!(transform.apply_clip(drawn), [-1.0, -1.0], "{transform:?}");
            for point in [[0.25, -0.5], [1.0, 0.75], [-0.125, 1.0]] {
                assert_eq!(
                    transform.apply_clip(transform.inverse_clip(point)),
                    point,
                    "{transform:?}"
                );
            }
        }
        assert!(Rotate90.swaps_axes() && Rotate270.swaps_axes());
        assert!(MirrorRotate90.swaps_axes() && MirrorRotate270.swaps_axes());
        assert!(!Identity.swaps_axes() && !Rotate180.swaps_axes());
        assert!(!Mirror.swaps_axes() && !MirrorRotate180.swaps_axes());
    }

    #[test]
    fn rotated_extents_swap_between_image_and_display() {
        let mut caps = vk::SurfaceCapabilitiesKHR {
            current_extent: vk::Extent2D { width: 2400, height: 1080,
            },
            min_image_extent: vk::Extent2D { width: 64, height: 64,
            },
            max_image_extent: vk::Extent2D { width: 4096, height: 4096,
            },
            ..Default::default()
        };
        // Identity and half turns keep the logical extent; quarter
        // turns store the portrait image the engine rotates back.
        let (image, display) = choose_extents(&caps, 800, 600, PresentTransform::Identity);
        assert_eq!((image.width, image.height), (2400, 1080));
        assert_eq!((display.width, display.height), (2400, 1080));
        let (image, display) = choose_extents(&caps, 800, 600, PresentTransform::Rotate90);
        assert_eq!((image.width, image.height), (1080, 2400));
        assert_eq!((display.width, display.height), (2400, 1080));
        // The sentinel clamps in image space, and the display
        // extent is the clamped image turned back.
        caps.current_extent = vk::Extent2D { width: u32::MAX, height: u32::MAX,
        };
        let (image, display) = choose_extents(&caps, 9999, 10, PresentTransform::MirrorRotate270);
        assert_eq!((image.width, image.height), (64, 4096));
        assert_eq!((display.width, display.height), (4096, 64));
    }

    #[test]
    fn opaque_alpha_is_preferred() {
        let caps = vk::SurfaceCapabilitiesKHR {
            supported_composite_alpha: vk::CompositeAlphaFlagsKHR::INHERIT
                | vk::CompositeAlphaFlagsKHR::OPAQUE,
            ..Default::default()
        };
        assert_eq!(choose_alpha(&caps), vk::CompositeAlphaFlagsKHR::OPAQUE);
        let caps = vk::SurfaceCapabilitiesKHR {
            supported_composite_alpha: vk::CompositeAlphaFlagsKHR::INHERIT,
            ..Default::default()
        };
        assert_eq!(choose_alpha(&caps), vk::CompositeAlphaFlagsKHR::INHERIT);
    }
}
