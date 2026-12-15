//! Surface-texture acquisition for the desktop windows: the one place a
//! refused present is classified, shared by the retail and shell windows.

/// Acquire the next surface texture, or say why there is none - and refuse to go on producing
/// frames nobody will ever see.
///
/// >>> "SUCCESS OR SUBOPTIMAL, ELSE `return`" IS A PERMANENTLY BLACK WINDOW.
///
/// It is the right answer for a timeout and wrong for everything else. `Outdated` and `Lost` do
/// NOT clear themselves: a surface in either state answers the same way for every subsequent
/// frame, so skipping means the emulator runs at full cost forever against a window that will
/// never update again, with nothing said. `Validation` is this renderer's own bug and nothing
/// would ever have printed it. The browser half of this had the same defect and the same fix -
/// see `vitaslop_web`'s `PresentOutcome`.
///
/// Returns `None` for a frame that is legitimately skipped, having already reconfigured the
/// surface where that is what recovers it. Panics - which on a CLI is the loud failure - once
/// the surface has refused for `limit` presents in a row, because past that it is not a
/// transient and continuing is the silent failure this exists to remove.
pub(crate) fn acquire(
    surface: &wgpu::Surface<'static>,
    device: &wgpu::Device,
    config: &wgpu::SurfaceConfiguration,
    failures: &mut u32,
    limit: u32,
) -> Option<wgpu::SurfaceTexture> {
    let give_up = |what: &str, n: u32| -> ! {
        panic!(
            "the surface has not produced a texture for {n} presents in a row (last answer: {what}). Nothing rendered since then reached the screen, so the run stops here rather than keep paying for frames nobody will see."
        )
    };
    match surface.get_current_texture() {
        wgpu::CurrentSurfaceTexture::Success(t) => {
            *failures = 0;
            Some(t)
        }
        // Acquired, but no longer matching the surface: render it and reconfigure for the next.
        wgpu::CurrentSurfaceTexture::Suboptimal(t) => {
            *failures = 0;
            surface.configure(device, config);
            Some(t)
        }
        // A minimised or hidden window is occluded for as long as the user leaves it that way,
        // so this never escalates - it is not a failure, it is a window nobody is looking at.
        wgpu::CurrentSurfaceTexture::Occluded => None,
        wgpu::CurrentSurfaceTexture::Timeout => {
            *failures += 1;
            if *failures >= limit {
                give_up("Timeout", *failures);
            }
            None
        }
        other @ (wgpu::CurrentSurfaceTexture::Outdated | wgpu::CurrentSurfaceTexture::Lost) => {
            *failures += 1;
            if *failures >= limit {
                give_up(&format!("{other:?}"), *failures);
            }
            surface.configure(device, config);
            None
        }
        wgpu::CurrentSurfaceTexture::Validation => panic!(
            "the surface refused to hand out a texture with a VALIDATION error, which means it was configured with something this device will not accept. Nothing can be drawn."
        ),
    }
}

/// How many presents in a row may fail before [`acquire`] gives up. Deliberately generous - a
/// reconfigure takes effect on the next frame - and far below "forever".
pub(crate) const ACQUIRE_FAILURE_LIMIT: u32 = 240;
