//! Renderer knob helpers: the process-cached answers
//! the guest judgement reads, spelled once. Each knob
//! is value-sensitive where its arm back is `=0`, so a
//! stored off reaches the reader as an explicit value.

/// `VITARS_GXP_DEST=0` restores the pre-destination-read behaviour: a fragment program that
/// reads its output bank reads ZEROS instead of the framebuffer colour, and no render pass is
/// split. An A/B arm - VALUE-sensitive, on by default - because the split is the one cost this
/// feature has and a measurement of it needs both halves. With it off, a title that composites
/// through its output registers goes black. 
pub(crate) fn gxp_dest_enabled() -> bool {
    use std::sync::OnceLock;
    static CELL: OnceLock<bool> = OnceLock::new();
    *CELL.get_or_init(|| {
        let on = vitars_platform::knobs::var("VITARS_GXP_DEST").map(|v| v.trim() != "0").unwrap_or(true);
        // Pushed into the shader crate so the module does not DECLARE a destination texture the
        // pass will not supply - see `module::DEST_COLOR_READ` for the third behaviour that
        // gating only the copy produced. The knob is READ on every build, `gpu` or not, so the
        // knobs.md index and the browser override table stay honest; only the push needs the
        // recompiler, which is a `gpu`-only dependency.
        vitars_shader::module::set_dest_color_read(on);
        on
    })
}


/// `VITARS_GXP_DEST_BLEND=0` stops the recompiler recovering an ALU blend over the destination
/// as PIPELINE state, so every such program keeps its ALU form and pays a render-pass split. An
/// A/B arm - VALUE-sensitive, on by default - and the one that proves a lowering equivalent: the
/// two arms must produce the same picture, and where they differ it is only the 8-bit rounding
/// the ROP does that the shader's f32 arithmetic does not.
///
/// Pushed into the shader crate rather than read there, so the value arrives
/// through the knob seam a no-environment front end (Android) can reach.
pub(crate) fn gxp_dest_blend_lowering() -> bool {
    use std::sync::OnceLock;
    static CELL: OnceLock<bool> = OnceLock::new();
    *CELL.get_or_init(|| {
        // Read on every build, `gpu` or not, so the knobs.md index describes the same set of knobs.
        let spec = vitars_platform::knobs::var("VITARS_GXP_DEST_BLEND");
        {
            use vitars_shader::module as m;
            let forms = match spec.as_deref().map(str::trim) {
                Err(_) | Ok("1") => m::FORM_DEFAULT,
                Ok("all") => m::FORM_ALL,
                Ok("0") => 0,
                // A comma list bisects a wrong picture to ONE shape without a rebuild.
                Ok(list) => list.split(',').fold(0u32, |acc, w| {
                    acc | match w.trim() {
                        "lerp" => m::FORM_LERP,
                        "modulate" => m::FORM_MODULATE,
                        "additive" => m::FORM_ADDITIVE,
                        "lerp-src" => m::FORM_LERP_SRC,
                        _ => 0,
                    }
                }),
            };
            m::set_dest_blend_lowering(forms);
            forms != 0
        }
    })
}


/// `VITARS_RTT_SELF_WINDOW=0` is the arm back for a draw sampling a window of the target its
/// own pass is writing - see the self-window judgement.
pub(crate) fn self_window_sampling() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| vitars_platform::knobs::var("VITARS_RTT_SELF_WINDOW").map(|v| v.trim() != "0").unwrap_or(true))
}


/// Whether a self window lying under its reader's own pixels is filled from the attachment as
/// the pass found it (the tile GPU's answer) rather than as the earlier draws left it - see the
/// self-window block in `encode_chain`. `VITARS_RTT_SELF_WINDOW_SCENE_START=0` is the arm back.
pub(crate) fn self_window_scene_start() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| vitars_platform::knobs::var("VITARS_RTT_SELF_WINDOW_SCENE_START").map(|v| v.trim() != "0").unwrap_or(true))
}


/// Whether a depth-stencil surface's FORCE_LOAD / FORCE_STORE bits carry its depth between passes
/// (see `the Vulkan renderer::depth_saved`). `VITARS_GXM_ZLS=0` is the arm back.
pub(crate) fn zls_on() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| vitars_platform::knobs::var("VITARS_GXM_ZLS").map(|v| v.trim() != "0").unwrap_or(true))
}


/// `VITARS_GXM_RTT_CLEAR_EVERY_FRAME=1` - restore the pre-2026-09-12 behaviour, in which the
/// frame's FIRST pass into an offscreen render target cleared it to transparent black even
/// though earlier frames had rendered into it.
///
/// The default is now to LOAD, which is what a GXM tiler does at `sceGxmBeginScene`. This knob
/// exists because the two failure modes - a target that wrongly accumulates and one that wrongly
/// loses its accumulation - are indistinguishable in a picture, so any title whose frame moves
/// needs the A/B rather than an argument.
pub(crate) fn rtt_clear_every_frame() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| matches!(vitars_platform::knobs::var("VITARS_GXM_RTT_CLEAR_EVERY_FRAME").as_deref(), Ok("1")))
}


