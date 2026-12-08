//! The GPU-side state and knob readers that the GXM renderer, the cube
//! pipeline, the GPU transcoder and the present scaler share: pipeline-build
//! splits, texture working sets, frame tags, precompile accounting and the
//! per-draw probe flags. Split out of `vitaslop-platform::gpu`, which keeps
//! only the neutral seam types every engine uses.

use vitaslop_platform::gpu::{BlockFamily, BlockFormat, GxmDraw, LAST_WORKING_SET, RegionClip, UNCLIPPED_DEPTH, block_family, float_color_format, set_block_family, set_unclipped_depth, tex_cache_budget_bytes};


/// A diagnostic with ONE shape and MANY subjects: the first subject in full, the rest folded
/// into a single line that only advances a count.
///
/// # Why this exists, and it is not a style point
/// The diagnostics panel each front end shows - the only channel a phone has, and the only
/// one a shipped desktop build has - keeps DISTINCT WARN lines (`diag::RING_CAP`, 96 of them)
/// and folds two lines that differ only in
/// a trailing `count=<n>` (`vitaslop_platform::diag::dedupe_key`). A report that NAMES its
/// subject is distinct per subject, so a shape with hundreds of subjects fills the panel by
/// itself and evicts every other finding.
///
/// MEASURED, on a phone capture the user sent of one title's round: the panel read
/// `648 earlier DISTINCT line(s) dropped` and **every one of the 96 lines it kept was one of
/// two shapes** - the region-clip alignment note and the narrow-attribute fill note. A desktop
/// run of the same title emits 512 distinct rectangles and 177 distinct (pair, location)
/// pairs. The person asking why the picture is wrong got back two findings repeated 96 times
/// and nothing else. [[vitaslop-a-diagnostic-can-bury-the-findings]]
///
/// So: subject one reads exactly as it did before (a title with a single occurrence loses
/// nothing), every later subject emits its full text at `debug` and advances ONE folded
/// `warn` line. The count is the whole population, not a sample, and it is the number that
/// says whether a shape is an exception or the norm - which is itself information the
/// per-subject form never carried.
pub(crate) struct Census {
    /// Subjects seen, including the first.
    n: std::sync::atomic::AtomicU64,
    /// The first subject's name, so the folded line still points somewhere concrete.
    first: std::sync::OnceLock<String>,
}

impl Census {
    pub(crate) const fn new() -> Self {
        Self { n: std::sync::atomic::AtomicU64::new(0), first: std::sync::OnceLock::new() }
    }

    /// Report one subject. `headline` must be the SAME string for every subject of this
    /// census (it is what the folded line is keyed on); `subject` names this one.
    ///
    /// The caller is responsible for having already deduplicated repeat sightings of the same
    /// subject - a census of the same rectangle seen a thousand times counts occurrences, not
    /// subjects, and the two answer different questions.
    pub(crate) fn note(&self, headline: &str, subject: &str) {
        self.note_at(true, headline, subject);
    }

    /// The same census on the STATUS channel: for a shape that is expected and measured
    /// rather than owed a fix, so it reaches the panel's STATUS section and never the
    /// console of a clean run.
    pub(crate) fn note_status(&self, headline: &str, subject: &str) {
        self.note_at(false, headline, subject);
    }

    fn note_at(&self, warn: bool, headline: &str, subject: &str) {
        use std::sync::atomic::Ordering;
        let n = self.n.fetch_add(1, Ordering::Relaxed) + 1;
        if n == 1 {
            let _ = self.first.set(subject.to_string());
            if warn {
                report_warn!("{headline} {subject}");
            } else {
                report_status!("{headline} {subject}");
            }
            return;
        }
        // The full text still exists, one level down, for anyone chasing a specific subject.
        report!("{headline} {subject}");
        // Everything before `count=` is byte-for-byte identical on every emission, which is
        // what lets the panel fold these into one line and show the LATEST count. Nothing
        // that varies with `n` may appear before the suffix, or the fold stops working and
        // this becomes the flood it replaced.
        let first = self.first.get().map_or("?", String::as_str);
        if warn {
            report_warn!(
                "{headline} [more than one subject - this line carries the running total; the \
                 first was: {first}] count={n}"
            );
        } else {
            report_status!(
                "{headline} [more than one subject - this line carries the running total; the \
                 first was: {first}] count={n}"
            );
        }
    }
}


/// The guest frame the renderer is presenting, as the engine last said (0 if no engine does).
/// The renderer counts its own presents, which are not guest frames; a frame-windowed
/// diagnostic has to key on the number scripted input and a shot are labelled with.
pub(crate) static GUEST_FRAME: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);


/// Tell the renderer which guest frame it is about to present - see [`GUEST_FRAME`].
pub fn set_guest_frame(frame: u64) {
    GUEST_FRAME.store(frame, std::sync::atomic::Ordering::Relaxed);
}


pub(crate) fn guest_frame() -> u64 {
    GUEST_FRAME.load(std::sync::atomic::Ordering::Relaxed)
}

/// The fixed-function cube shader, the blob-free equivalent of the guest's
/// placeholder GXP shaders. It transforms each vertex by the captured MVP and
/// interpolates per-vertex color. The `clip.z` remap converts GL-style clip space
/// (z in [-1, 1], which the guest's projection targets) to WebGPU clip space
/// (z in [0, 1]).
pub const CUBE_SHADER: &str = r#"
struct Uniforms { mvp: mat4x4<f32> };
@group(0) @binding(0) var<uniform> u: Uniforms;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) color: vec4<f32>,
};

@vertex
fn vs(@location(0) position: vec3<f32>, @location(1) color: vec4<f32>) -> VsOut {
    var out: VsOut;
    var clip = u.mvp * vec4<f32>(position, 1.0);
    clip.z = (clip.z + clip.w) * 0.5;
    out.pos = clip;
    out.color = color;
    return out;
}

@fragment
fn fs(in: VsOut) -> @location(0) vec4<f32> {
    return in.color;
}
"#;


/// The optional device features this renderer wants, of those the adapter offers.
///
/// # Every device asked for `Features::empty()`, and that was the whole reason a Vita frame
/// needed 260 MB
/// A guest frame that references 260 MB of texture is not referencing 260 MB - a Vita has
/// nowhere near it. Every compressed surface was being CPU-decoded to RGBA8 on the way in,
/// which is a 4-8x expansion, and past the cache budget the allocation fails on a phone and
/// the draw comes out WHITE. Asking for `TEXTURE_COMPRESSION_BC` is the precondition for
/// handing the guest's own blocks over instead.
///
/// It is requested only where the adapter HAS it - `request_device` fails outright otherwise -
/// so an adapter without it simply keeps the decode path, and [`CompressedUpload`] is ignored.
/// This is one function rather than four copies because four copies is how three of them come
/// to be right and one silently is not.
/// The limits every engine in this project asks a device for: the conservative downlevel floor,
/// with the resolution-derived limits AND `max_buffer_size` raised to what the adapter really
/// offers.
///
/// # Why this is one function rather than four copies
/// The floor has to be the SAME on the desktop and in the browser or the native renderer is not
/// the browser's pixel oracle - a pipeline that exceeds a limit is not a fallback the recompiler
/// reports, it is an invalid pipeline whose render pass draws nothing. That argument was already
/// written down twice, in two of the four places that request a device, and the four had drifted
/// anyway.
///
/// # Why `max_buffer_size` had to move
/// `downlevel_defaults()` caps a buffer at 256 MB. MEASURED on a retail sports title's gameplay
/// frame, on BOTH engines: one pass's repacked vertex data is **362 MB**, the arena rounds that
/// up to 512 MB, and `create_buffer` is refused -
/// `Buffer size 536870912 is greater than the maximum buffer size (268435456)`. What follows is
/// not a degraded frame, it is a LOST one: the buffer is invalid, so the `write_buffer`, the
/// `set_vertex_buffer` and the submit that names it all fail in turn
/// [[vitaslop-a-failed-submit-loses-the-whole-frame]]. The browser's own error text says the
/// adapter supports 2 GB and tells you to ask for it.
///
/// Asking for the adapter's figure costs nothing - a limit is a ceiling, not an allocation - and
/// a device that genuinely cannot go above 256 MB reports 256 MB here and is unchanged. It does
/// NOT make the 362 MB arena acceptable: that is the guest's 50 MB of geometry expanded to f32
/// by the repack, and shrinking it is a separate and larger job. This only stops the frame being
/// thrown away while that stands.
pub fn device_limits(adapter: &wgpu::Adapter) -> wgpu::Limits {
    let have = adapter.limits();
    let mut limits = wgpu::Limits::downlevel_defaults().using_resolution(have.clone());
    limits.max_buffer_size = limits.max_buffer_size.max(have.max_buffer_size);
    // >>> THE UNIFORM BINDING CEILING IS WEBGPU'S 64 KiB, NOT THE DOWNLEVEL 16 KiB. The
    // recompiler admits a guest-memory window binding up to
    // `vitaslop_gxp_shader::module::MEM_WINDOW_BINDING_MAX` (WebGPU's guaranteed
    // `maxUniformBufferBindingSize`), and `downlevel_defaults()` caps a binding at 16 KiB - so
    // a program with one 16 KiB window plus its 16-byte header was ACCEPTED and then its bind
    // group was invalid: `Buffer binding 1 range 16400 exceeds max_*_buffer_binding_size limit
    // 16384`, and every submit that named it was lost. MEASURED: one title's first mission,
    // every frame black. Every WebGPU adapter offers 64 KiB; one that offers less keeps its own.
    let want_ubo = vitaslop_gxp_shader::module::MEM_WINDOW_BINDING_MAX;
    limits.max_uniform_buffer_binding_size = limits
        .max_uniform_buffer_binding_size
        .max(want_ubo.min(have.max_uniform_buffer_binding_size));
    // A window past that binds as read-only STORAGE (`module::mem_window_storage`), which the
    // downlevel defaults already grant at WebGPU's 128 MiB in every stage that may use it.
    // Whether the VERTEX stage may is an adapter capability rather than a limit, so it is
    // noted here, where every engine's device is made, for the pipeline builder to ask.
    VERTEX_STORAGE.store(
        adapter.get_downlevel_capabilities().flags.contains(wgpu::DownlevelFlags::VERTEX_STORAGE),
        std::sync::atomic::Ordering::Relaxed,
    );
    // A fragment program that STORES to guest memory binds a WRITABLE storage buffer in the
    // fragment stage - core WebGPU, but a downlevel capability elsewhere (and absent from
    // WebGPU's compatibility mode), so it is recorded the same way.
    FRAGMENT_STORAGE.store(
        adapter
            .get_downlevel_capabilities()
            .flags
            .contains(wgpu::DownlevelFlags::FRAGMENT_WRITABLE_STORAGE),
        std::sync::atomic::Ordering::Relaxed,
    );
    limits
}


/// Whether the adapter lets a FRAGMENT shader write a storage buffer - see [`device_limits`].
pub(crate) static FRAGMENT_STORAGE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);


/// [`FRAGMENT_STORAGE`]: `false` until a device has been made through [`device_limits`].
pub fn fragment_storage_ok() -> bool {
    FRAGMENT_STORAGE.load(std::sync::atomic::Ordering::Relaxed)
}


/// Whether the adapter the device came from lets a VERTEX shader read a storage buffer - see
/// [`device_limits`], which records it.
pub(crate) static VERTEX_STORAGE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);


/// [`VERTEX_STORAGE`]: `false` until a device has been made through [`device_limits`].
pub fn vertex_storage_ok() -> bool {
    VERTEX_STORAGE.load(std::sync::atomic::Ordering::Relaxed)
}


pub fn wanted_features(adapter: &wgpu::Adapter) -> wgpu::Features {
    // BC AND ETC2, because the two together are what covers both halves of the hardware this
    // runs on. BC is preferred where both exist: the guest's own `UBC1/2/3` blocks ARE BC, so
    // that adapter can take them with no re-encode at all, while ETC2 always costs a lossy
    // transcode. An adapter that offers neither keeps the RGBA8 decode.
    let mut have = adapter.features();
    // >>> `VITASLOP_NO_BC=1` MAKES A DESKTOP BEHAVE LIKE THE TARGET DEVICE.
    //
    // The phone's adapter exposes `etc2, astc` and no BC, so it takes the transcode path for
    // EVERY compressed texture - which is where the GPU encoder, the ETC2 target and the whole
    // `CompressedData::Gpu` plan live. A desktop with BC never enters any of it, so all of it
    // was unexercised locally and its first real execution was on the user's phone. That has
    // already cost one shipped build.
    //
    // On this machine the Intel iGPU exposes BOTH families over Vulkan, so
    // `WGPU_ADAPTER_NAME=Arc WGPU_BACKEND=vulkan VITASLOP_NO_BC=1` is the device's texture
    // configuration, on real content, with the headless renderer.
    //
    // It only ever REMOVES a capability - the same shape as `VITASLOP_TEX_COMPRESS=0`, and the
    // reason a knob is admissible here at all ([[vitaslop-knob-is-the-gate-not-the-level]]): it
    // cannot make this build do something a real adapter would not.
    if vitaslop_platform::knobs::var("VITASLOP_NO_BC").ok().as_deref() == Some("1") {
        have.remove(wgpu::Features::TEXTURE_COMPRESSION_BC);
        report_warn!(
            "gxm textures: VITASLOP_NO_BC=1 - pretending this adapter has no BC, so every \
             compressed texture takes the TRANSCODE path exactly as the target device does"
        );
    }
    let mut want =
        have & (wgpu::Features::TEXTURE_COMPRESSION_BC | wgpu::Features::TEXTURE_COMPRESSION_ETC2);
    // >>> GPU TIMESTAMPS, WHERE THE ADAPTER OFFERS THEM. The work-done latency the browser
    // measures cannot separate GPU execution from the event loop's dispatch of its callback
    // ([`GpuTimestamps`] is the instrument that can), and a device that reads 44 ms of
    // latency against a 27 ms period has no other way to say whether its GPU is the bottleneck.
    // A pair of timestamps per render pass costs the GPU nothing it can measure.
    // >>> DUAL-SOURCE BLENDING, WHERE THE ADAPTER OFFERS IT. A fragment program that blends
    // for itself in ALU and is LINEAR in the destination (`out = dst*F + G`, F and G per-pixel)
    // is lowered to a two-output shader and a `src0 + dst*src1` pipeline blend instead of a
    // render-pass split with an attachment copy. MEASURED on a baseball title: 130 splits and
    // 260 MB copied PER FRAME on one menu screen, 70-102 splits per pass in gameplay, from
    // three such programs. The target device has the feature; where an adapter lacks it the
    // split path stays. See `vitaslop_gxp_shader::module::dual_source_eligible`.
    if have.contains(wgpu::Features::DUAL_SOURCE_BLENDING) {
        want |= wgpu::Features::DUAL_SOURCE_BLENDING;
    } else {
        report_status!(
            "gxm: this adapter offers no `dual-source-blending`, so a fragment program that \
             blends itself over the destination costs a render-pass split here."
        );
    }
    // >>> `shader-f16`, BECAUSE EVERY HALF-PRECISION STORE THE RECOMPILER EMITS HAS TO ROUND
    // >>> TO NEAREST EVEN AND THE CHEAP WAY TO DO THAT IS THE LANGUAGE'S OWN CONVERSION.
    //
    // A USSE 16-bit register is emulated as a `u32` holding two halves, and the narrowing used
    // to be `pack2x16float` - whose rounding mode WGSL leaves to the implementation, and which
    // this machine's adapter TRUNCATES (`probe-f16round.mjs`: 48/48 round-toward-zero, 28/48
    // round-to-nearest-even). The CPU reference rounds to nearest even, as the guest's hardware
    // does, so every f16 store disagreed with it in a direction that BIASES. Fragment programs
    // on real titles are 70-90% F16, so that was essentially all fragment arithmetic - and two
    // devices lowering the builtin differently means the same title renders differently on each.
    //
    // Both arms of the fix round the same way; the feature only decides whether the narrowing
    // is one instruction or about ten. Without it the portable bit arithmetic still ships, and
    // this says so rather than leaving the phone's cost unexplained.
    // See `vitaslop_gxp_shader::wgsl::HALF_LO_FN`.
    if have.contains(wgpu::Features::SHADER_F16) {
        want |= wgpu::Features::SHADER_F16;
    } else {
        report_status!(
            "gxp f16: this adapter offers no `shader-f16`, so every half-precision store rounds \
             through portable bit arithmetic (about ten operations) instead of one conversion \
             instruction. The NUMBERS are the same either way - only the cost differs."
        );
    }
    if have.contains(wgpu::Features::TIMESTAMP_QUERY) {
        want |= wgpu::Features::TIMESTAMP_QUERY;
    } else {
        report_status!(
            "gxm: this adapter offers no `timestamp-query`, so the GPU TIME line cannot be \
             measured on this run - only the work-done latency, which includes the event loop."
        );
    }
    // >>> `depth-clip-control`, BECAUSE POWERVR CLAMPS DEPTH WHERE WEBGPU CLIPS IT.
    //
    // A primitive that runs past the near or far plane is drawn AT that plane on the guest's
    // hardware, not thrown away. Without this feature the clip fixup has to imitate that in the
    // vertex stage, and a per-VERTEX clamp is not a clamp: it moves one corner of a triangle
    // and the rasteriser then interpolates a plane that no longer passes through the geometry.
    // With it the rasteriser clamps per FRAGMENT, which is what the hardware does.
    //
    // Reported either way, in the section people paste off a device: whether a primitive past
    // the far plane is drawn or discarded is a difference you can see, and "no line" is not an
    // answer to which of the two this run did.
    if have.contains(wgpu::Features::DEPTH_CLIP_CONTROL) {
        want |= wgpu::Features::DEPTH_CLIP_CONTROL;
        report_status!(
            "gxm depth: this adapter offers `depth-clip-control`. It is NOT taken by default - \
             it disables the near and far z clip planes TOGETHER, and without the near one a \
             primitive straddling the camera plane is drawn AT the plane instead of being cut \
             (a baseball title's post-hit wedge). `VITASLOP_GXP_UNCLIPPED_DEPTH=1` turns the clamp back on."
        );
    } else {
        report_warn!(
            "gxm depth: this adapter offers no `depth-clip-control`, so a primitive that runs \
             past the near or far plane is CLIPPED where the guest's hardware would draw it at \
             the plane. Recompiled draws still write the guest's own window depth; what is lost \
             is only the geometry outside the guest's clip volume."
        );
    }
    // >>> DEPTH IS CLIPPED AT THE NEAR PLANE, NOT CLAMPED. `unclipped_depth` (the
    // `depth-clip-control` feature) turns off the near AND far z clip planes together and
    // clamps instead, which was taken on for the FAR plane - PowerVR really does draw
    // far geometry at the plane rather than losing it. The near plane is a different story,
    // and this is what it cost:
    //
    // MEASURED on a baseball title, the post-hit "wedge" the user has reported since it was first
    // playable. It is the field-decal pair `764e083d01208aa3`, four vertices of a flat ground
    // quad (y = 0, x in [-132.6, 132.6], z in [-164.4, 100.75]) textured with the 512x512
    // top-down infield atlas `0x8ca7efc0`. Through the draw's own view-projection (read out of
    // the vertex memory window it loads through) its corners land at clip
    // **w = -2,858, -2,858, +101,609, +101,609** - it STRADDLES the camera plane. With the near
    // clip disabled the half behind the eye is drawn AT the plane instead of being cut: a
    // magnified decal covering **163,057 samples, 55% of the 720x408 world pass**, with its
    // depth clamped to the nearest value so it beats the field it should be lying on. The
    // camera only drops to ground level after a hit, which is why it appears then and grows
    // frame over frame as the camera keeps moving.
    //
    // A guest whose hardware HAS a near plane and clips at it is not served by a renderer that
    // does not. What clipping costs instead is geometry past the FAR plane, which the guest
    // would have drawn at the plane - a far smaller error than painting a decal over half the
    // frame, and one no title here has been shown to depend on.
    //
    // `VITASLOP_GXP_UNCLIPPED_DEPTH=1` restores the clamp for anyone who wants to re-measure
    // the far-plane half of this.
    // Stencil rides with depth; see [`depth_format`]. Without the feature the attachment is
    // `Depth24PlusStencil8`, which every WebGPU device has.
    // `VITASLOP_GXP_DEPTH24=1` declines the feature where it is offered, so a desktop renders
    // with the `Depth24PlusStencil8` attachment a device without it (the PowerVR phone) gets.
    let depth24 = vitaslop_platform::knobs::var("VITASLOP_GXP_DEPTH24").map(|v| v == "1").unwrap_or(false);
    let depth32 = have.contains(wgpu::Features::DEPTH32FLOAT_STENCIL8) && !depth24;
    if depth32 {
        want |= wgpu::Features::DEPTH32FLOAT_STENCIL8;
    }
    DEPTH32F_STENCIL8.store(depth32, std::sync::atomic::Ordering::Relaxed);
    report_status!("gxm depth: depth attachments are {:?}.", depth_format());
    let unclipped = want.contains(wgpu::Features::DEPTH_CLIP_CONTROL)
        && vitaslop_platform::knobs::var("VITASLOP_GXP_UNCLIPPED_DEPTH").map(|v| v == "1").unwrap_or(false);
    set_unclipped_depth(unclipped);
    set_block_family(if want.contains(wgpu::Features::TEXTURE_COMPRESSION_BC) {
        BlockFamily::Bc
    } else if want.contains(wgpu::Features::TEXTURE_COMPRESSION_ETC2) {
        BlockFamily::Etc2
    } else {
        BlockFamily::None
    });
    // >>> PUBLISHED AS A WARNING, ON EVERY ENGINE, BECAUSE IT DECIDES A WHOLE PIECE OF WORK.
    //
    // Which block formats an adapter takes is the single fact that says whether the compressed
    // upload is available at all, and getting it off a device has failed TWICE for different
    // reasons: the browser published it under the same `Report` id as the adapter summary, so
    // the 100 ms rate limiter dropped it; and once that was fixed it landed on a panel id the
    // diagnostics dump does not carry. It is not a per-frame diagnostic and it is not something
    // a knob should have to ask for - it is one line, once, in the section people paste.
    let f = adapter.features();
    let have: Vec<&str> = [
        (wgpu::Features::TEXTURE_COMPRESSION_BC, "bc"),
        (wgpu::Features::TEXTURE_COMPRESSION_ETC2, "etc2"),
        (wgpu::Features::TEXTURE_COMPRESSION_ASTC, "astc"),
    ]
    .iter()
    .filter(|(bit, _)| f.contains(*bit))
    .map(|(_, name)| *name)
    .collect();
    report_status!(
        "gxm textures: adapter compressed-texture support: {}. This build implements `bc` \
         (passthrough of the guest's own blocks, plus transcode) and `etc2` (transcode only, \
         4 bpp opaque / 8 bpp with alpha); taking {} for this run. A format in neither family is \
         decoded to RGBA8 at 4-8x its size.",
        if have.is_empty() { "NONE".to_string() } else { have.join(", ") },
        match block_family() {
            BlockFamily::Bc => "BC",
            BlockFamily::Etc2 => "ETC2",
            BlockFamily::None => "NOTHING",
        }
    );
    want
}


/// Whether this renderer is running on a WebGPU COMPATIBILITY-MODE adapter.
///
/// # Not a performance tier - a different validation regime
/// Compat mode is what a device gets when the full one is unavailable, and on the target device
/// that is not hypothetical: Chrome blocklisted the Imagination 25.1 driver
/// (crbug.com/520126488) and left only the compatibility adapter standing. Two of its rules bite
/// this renderer directly:
///
/// * a texture may NOT carry a view of a different format, so the sRGB twin this code declares
///   on every render target makes the target itself fail to create; and
/// * `textureLoad` is refused on a depth texture.
///
/// Neither degrades gracefully. The first produces an INVALID texture, and every view, bind
/// group, pass and submit built on it is invalid in turn - which reaches the screen as black,
/// with the cause thousands of validation errors earlier. MEASURED on the device: 5 failed
/// targets, 4,776 invalid bind groups, 1,173 invalid render passes, one black frame.
pub(crate) static COMPAT_MODE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);


/// Record that the adapter in use is a compatibility-mode one. Set by the host before any
/// texture is created.
pub fn set_compat_mode(yes: bool) {
    COMPAT_MODE.store(yes, std::sync::atomic::Ordering::Relaxed);
}


/// Whether the adapter in use is a compatibility-mode one. See [`set_compat_mode`].
pub fn compat_mode() -> bool {
    COMPAT_MODE.load(std::sync::atomic::Ordering::Relaxed)
}


/// Whether a pipeline built now may set `unclipped_depth`. See [`set_unclipped_depth`].
pub fn unclipped_depth_available() -> bool {
    UNCLIPPED_DEPTH.load(std::sync::atomic::Ordering::Relaxed)
}


/// Whether the device took `depth32float-stencil8`. Set by [`wanted_features`], before any
/// depth attachment exists. See [`depth_format`].
pub(crate) static DEPTH32F_STENCIL8: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);


/// `VITASLOP_GXP_NO_STENCIL=1`: the arm back to a depth-only attachment (`Depth32Float`) with
/// no stencil at all - what every pass had before stencil was modelled.
pub fn stencil_disabled() -> bool {
    use std::sync::OnceLock;
    static OFF: OnceLock<bool> = OnceLock::new();
    *OFF.get_or_init(|| vitaslop_platform::knobs::var("VITASLOP_GXP_NO_STENCIL").map(|v| v == "1").unwrap_or(false))
}


/// The depth(-stencil) format of every depth attachment this renderer, and any host handing it
/// one, creates.
///
/// >>> IT CARRIES STENCIL, because titles draw with it. A football title builds its whole HUD
/// out of stencil masks: `NEVER` quads whose fail op REPLACEs a bit into the stencil, then
/// dozens of `EQUAL ref=1` draws that may only paint inside the cut-out. With no stencil every
/// one of those painted its full quad - the white team-name boxes over the scoreboard, the white
/// play-call panel. `Depth32FloatStencil8` keeps the depth exactly as it was when the device
/// offers it; `Depth24PlusStencil8` is core WebGPU and is the fallback.
pub fn depth_format() -> wgpu::TextureFormat {
    if stencil_disabled() {
        wgpu::TextureFormat::Depth32Float
    } else if DEPTH32F_STENCIL8.load(std::sync::atomic::Ordering::Relaxed) {
        wgpu::TextureFormat::Depth32FloatStencil8
    } else {
        wgpu::TextureFormat::Depth24PlusStencil8
    }
}


/// How many bytes of GPU texture the view cache may RETAIN, as opposed to how many the
/// re-encode gate is allowed to believe are available. `VITASLOP_TEX_RETAIN_MB` overrides it.
///
/// # >>> THE BUDGET AND THE RETENTION BOUND WERE ONE NUMBER, AND THEY ARE TWO QUESTIONS
///
/// [`tex_cache_budget_bytes`] is the CONSOLE's resident ceiling, and it has a second job that
/// has nothing to do with retention: [`texture_budget_pressure`] reads it to decide whether a
/// BC texture is re-encoded to ETC2, which is a SECOND lossy step over the guest's own
/// compression. Lowering that number to bound retention therefore buys memory with PICTURE -
/// silently, on the one engine that cannot be looked at - which is why the deliberate decision
/// not to scale budgets from `deviceMemory` was the right one and is left alone.
///
/// Retention is a different question with no quality in it at all. Every key in this cache is a
/// content fingerprint, so shedding an entry costs a re-upload and can never change a texel
/// [[vitaslop-never-trade-quality]]. Splitting the two lets the retention bound be set from what
/// a frame actually needs while the re-encode gate keeps reading the full budget and keeps
/// declaring "there is room, do not spend quality".
///
/// MEASURED on the user's device, two gameplay windows ~1,900 and ~2,100 frames in: `texture
/// views 296 (296 stamped, 156 dead, 140 slots)` holding **343 MB**, against a ONE-FRAME
/// working set of **14 MB** and a 477 MB budget the eviction pass had therefore never reached.
/// More than half the entries were superseded - contents the guest had already overwritten -
/// and nothing could ever shed them, because the only thing that sheds anything here is the
/// budget.
///
/// The bound is a FLOOR-PROTECTED one: the use site takes `max(this, views_frame_high)`, so a
/// title whose one frame genuinely needs more than this keeps every byte of it and this number
/// bounds only the cross-frame TAIL. That is what makes a figure well under the console ceiling
/// safe rather than a cliff - see `GxpLive::views_frame_high` for the measurement that killed
/// the wholesale clear.
pub(crate) fn tex_retain_budget_bytes() -> usize {
    use std::sync::OnceLock;
    static CELL: OnceLock<usize> = OnceLock::new();
    let base = *CELL.get_or_init(|| {
        vitaslop_platform::knobs::var("VITASLOP_TEX_RETAIN_MB")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .unwrap_or(TEX_RETAIN_MB)
            * 1024
            * 1024
    });
    // Scaled like every other budget, and never ABOVE the texture budget itself: an operator who
    // tightens `VITASLOP_TEX_CACHE_MB` is tightening the whole cache, and a retention bound that
    // sat above it would quietly make that knob a no-op for retention.
    vitaslop_platform::knobs::scale_budget(base).min(tex_cache_budget_bytes())
}


/// >>> A TEXTURE IS KEPT WHILE THE GUEST STILL HOLDS ITS BYTES - THE VITA HAS NO TEXTURE CACHE.
///
/// The console's GPU samples straight out of guest memory, so a texture is "resident" for
/// exactly as long as the title keeps those bytes in place, and the title's own memory is what
/// bounds its texture set. The faithful retention rule is the same: an entry goes when the guest
/// OVERWRITES it (superseded - `view_dead`), and otherwise stays, with the texture BUDGET as the
/// only byte ceiling (past it, anything this frame did not use goes, oldest first). A copy whose
/// memory the guest reused for something else can never match again (keys are content
/// fingerprints) and is simply the oldest thing there when the budget is reached.
///
/// This returns the number of frames an entry idle-but-live is protected from the 96 MB
/// RETENTION bound: unset = 600 (see below); `VITASLOP_TEX_RECENT_FRAMES=<n>` = `n` frames, and
/// `18446744073709551615` restores the old "forever" (the rule above); `0` = the oldest rule,
/// where anything this frame did not use was a candidate.
///
/// # >>> 600 FRAMES, NOT FOREVER: "FOREVER" MEANT "UNTIL THE 477 MB BUDGET"
/// With idle entries protected for ever the retention bound shed only superseded ones, so the
/// view cache sat at the texture BUDGET, not at the working set. MEASURED on a first-person
/// shooter's level in the desktop browser, one build, this knob the only difference (with the
/// decode and snapshot caches at 96 MB in both): `recompiler views` 400 -> 176 MB, GPU census
/// textures 473 -> 250 MB live, `RE-uploaded after eviction` 0.0 a frame in the steady window,
/// speed 97% -> 98%. On the phone that is unified memory the tab shares. 600 frames is 10-20 s:
/// the golf title's two cameras (below) alternate well inside it, so its thrash is not
/// reintroduced; what goes is what has not been drawn for that long, and an eviction never
/// changes a texel.
///
/// The retention bound is floored at the largest ONE-frame working set, and that is the wrong
/// floor for a title that cycles views: MEASURED on the user's phone in a golf title
/// (2026-09-27), `recompiler views 138 MB ... ONE FRAME needs 138 MB, learned floor 139 MB`
/// against the 96 MB bound, with **3.8 textures RE-uploaded after eviction per frame** on
/// average and **108 in the worst frame** (16.5 MB, 90 of them re-encoded on the GPU, 42
/// eviction passes) - the shot camera and the player camera each fit, their union did not,
/// and each switch threw out what the other was about to use. The desktop measurement that set
/// the bound read 0.25 a frame.
///
/// An eviction here never changes a texel (every key is a content fingerprint), so this trades
/// only memory, and only up to the texture budget: past that the old oldest-first rule applies
/// to everything. SUPERSEDED entries stay evictable at any age, which is what the bound was
/// introduced for (343 MB retained, 14 MB frame, more than half superseded).
pub(crate) fn tex_recent_frames() -> u64 {
    use std::sync::OnceLock;
    static CELL: OnceLock<u64> = OnceLock::new();
    *CELL.get_or_init(|| {
        vitaslop_platform::knobs::var("VITASLOP_TEX_RECENT_FRAMES")
            .ok()
            .and_then(|s| s.trim().parse::<u64>().ok())
            .unwrap_or(TEX_RECENT_FRAMES)
    })
}


/// The default for [`tex_recent_frames`].
pub(crate) const TEX_RECENT_FRAMES: u64 = 600;


/// The default retention bound, in MiB. See [`tex_retain_budget_bytes`].
///
/// Chosen from the working set rather than from the device, and it is a FLOOR on the tail rather
/// than a ceiling on the cache - the use site never takes it below `views_frame_high`, so a
/// title whose frame is larger than this is simply not bounded by it. MEASURED on three titles,
/// each run twice off one build with this knob as the only difference:
///
/// | title, desktop headless, encode budget OFF | retained at 477 | retained at 96 | one frame | shots |
/// |---|---|---|---|---|
/// | a fighting title, 3,000 frames | 276 MB | **95 MB** | 8 MB | 12 of 12 identical |
/// | a golf title, 4,700 frames | 476 MB | **139 MB** | 130 MB | 12 of 12 identical |
/// | a racing title, 9,400 frames | 476 MB | **234 MB** | 162 MB | 12 of 12 identical |
///
/// The last two show the floor doing its work: their bound resolves to 139 and 235, not 96, and
/// the only title actually cut to this number is the one whose frame is small. The COST is the
/// re-uploads the shed entries pay for when they come back: 325 -> 1,156 GPU texture expansions
/// over the golf run (0.07 -> 0.25 a frame) and 292 -> 416 over the racing one (0.03 -> 0.04).
pub(crate) const TEX_RETAIN_MB: usize = 96;


/// `VITASLOP_RTT_BG_CACHE=0` restores the OLD behaviour: a sampler bind group naming a render
/// target is rebuilt every frame instead of being keyed by `rtt_epoch`. An A/B ARM, so it is
/// VALUE-sensitive rather than presence-only - a knob used as an arm that reads `NAME=0` as ON
/// has already cost this project a whole measurement
/// ([[vitaslop-knob-is-the-gate-not-the-level]]).
/// `VITASLOP_DRAW_RANGE=<lo>-<hi>`: encode only draws `lo..=hi` of every pass. See the use
/// site in `encode_chain` for what it is for and why it is not a mode.
pub(crate) fn draw_range() -> Option<(usize, usize)> {
    use std::sync::OnceLock;
    static CELL: OnceLock<Option<(usize, usize)>> = OnceLock::new();
    *CELL.get_or_init(|| {
        let v = vitaslop_platform::knobs::var("VITASLOP_DRAW_RANGE").ok()?;
        let (a, b) = v.split_once('-')?;
        Some((a.trim().parse().ok()?, b.trim().parse().ok()?))
    })
}


/// Diagnostic (`VITASLOP_GXP_BIND_TRACE=1`): say, once per pair and plan shape, WHICH view each
/// of a draw's sampler units is actually given - a rendered target, a depth buffer, a cube, a
/// decode of the guest's own bytes, or a fallback. See the trace site in the sampler bind group
/// builder for why the guest's descriptor does not answer this.
pub(crate) fn bind_trace() -> bool {
    use std::sync::OnceLock;
    static CELL: OnceLock<bool> = OnceLock::new();
    *CELL.get_or_init(|| vitaslop_platform::knobs::flag("VITASLOP_GXP_BIND_TRACE"))
}


/// `VITASLOP_GXP_ELIDE_NOOP=0` - the negative control for dropping the colour work of a draw
/// that provably writes the DESTINATION BACK UNCHANGED. Default ON.
///
/// The elision is BIT-IDENTICAL by construction, not by measurement: the colour a dropped draw
/// would have written is the colour already there, proven from the draw's own uniform bytes
/// (`draw_colour_is_noop`). What the control is for is the OTHER half - a draw also writes
/// DEPTH, and this renderer keeps that half rather than assuming nobody reads it, so the arm
/// exists to price the saving and to answer "is the picture the same" without an argument.
pub(crate) fn elide_noop_draws() -> bool {
    use std::sync::OnceLock;
    static CELL: OnceLock<bool> = OnceLock::new();
    *CELL.get_or_init(|| vitaslop_platform::knobs::var("VITASLOP_GXP_ELIDE_NOOP").map(|v| v.trim() != "0").unwrap_or(true))
}


pub(crate) fn rtt_bg_cache() -> bool {
    use std::sync::OnceLock;
    static CELL: OnceLock<bool> = OnceLock::new();
    *CELL.get_or_init(|| vitaslop_platform::knobs::var("VITASLOP_RTT_BG_CACHE").map(|v| v.trim() != "0").unwrap_or(true))
}


/// Whether a sampler over a GAMMA-CORRECT render target decodes by the TEXTURE's own gamma mode
/// (the default) rather than always - see the `Bind::RenderedLinear` arm of `make_sampler_bg`.
/// `VITASLOP_RTT_GAMMA_BY_TEXTURE=0` is the arm back to always decoding.
pub(crate) fn rtt_gamma_by_texture() -> bool {
    use std::sync::OnceLock;
    static CELL: OnceLock<bool> = OnceLock::new();
    *CELL.get_or_init(|| vitaslop_platform::knobs::var("VITASLOP_RTT_GAMMA_BY_TEXTURE").map(|v| v.trim() != "0").unwrap_or(true))
}

/// `VITASLOP_GXP_PASS_SPLIT_EVERY=<n>` cuts a render pass every `n` draws, with no shader
/// changed and no destination read added.
///
/// The control the destination-blend A/B never had. `VITASLOP_GXP_DEST_BLEND=0` changes TWO
/// things at once - the ALU form the recompiler then emits, and the render-pass CUT that form
/// forces - so a picture that goes wrong under it says nothing about which. This brings the cut
/// alone. **MEASURED: 49 forced splits, attachment copies included, over one title's 145-draw
/// pass are BIT-IDENTICAL to none**, which is what retired "the split path is itself broken".
///
/// Cached: this is asked per PASS, and reading an unset environment variable on Windows is not
/// free - the same reason every other per-draw knob in this file sits behind a `OnceLock`.
/// `VITASLOP_GPU_TIME_ALL=1`: the GPU TIME report lists every pass in frame order, not the
/// costliest five. Cached: asked per report.
pub(crate) fn gpu_time_all_passes() -> bool {
    use std::sync::OnceLock;
    static CELL: OnceLock<bool> = OnceLock::new();
    *CELL.get_or_init(|| vitaslop_platform::knobs::flag("VITASLOP_GPU_TIME_ALL"))
}


pub(crate) fn forced_pass_split() -> Option<usize> {
    use std::sync::OnceLock;
    static N: OnceLock<Option<usize>> = OnceLock::new();
    *N.get_or_init(|| {
        vitaslop_platform::knobs::var("VITASLOP_GXP_PASS_SPLIT_EVERY")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .filter(|n| *n > 0)
    })
}



/// `VITASLOP_GXM_DEST_SPLIT_AB=<n>`: alternate the destination-colour pass SPLIT on and off every
/// `n` frames, and report the GPU time each arm measured. Off (0/unset) is the normal renderer.
///
/// # >>> WHY AN IN-RUN ALTERNATION AND NOT TWO RUNS
/// The question is what ~230 render-pass splits a frame cost a TILING GPU, and the only machine
/// that can answer it is a phone. But a phone's GPU time swings with what is on screen - a
/// close-up and a wide field are not the same frame - so two runs, or a run against a diagnostic
/// captured on some earlier day, compare SCENES and not arms. There is no baseline to compare a
/// new capture against, because past captures were taken when something looked wrong, not at
/// random [[vitaslop-browser-ab-needs-a-negative-control]].
///
/// Alternating INSIDE one run makes the two arms sample the same gameplay a few frames apart,
/// which is the closest thing to holding the scene fixed that a live title allows. The user
/// plays normally for a minute and one diagnostic carries both halves.
///
/// # And why this is not `VITASLOP_GXP_DEST=0`
/// That knob is the wrong instrument for this question twice over. It is a `OnceLock` pushed into
/// the recompiler, so it cannot be flipped mid-run at all; and it changes the SHADER as well as
/// the cut, which is the exact confusion that made "the split path is itself broken" a wrong
/// finding for months [[vitaslop-the-render-pass-split-is-inert]]. This changes ONE thing: the
/// pass is not cut and the attachment is not copied. Same shaders, same draws, same order.
///
/// The OFF arm's picture is WRONG - a destination reader samples whatever the dest texture last
/// held - and that is expected and temporary: it is a stopwatch, not a fix, and the flicker
/// between arms is what tells the user it is armed.
/// `VITASLOP_GXM_ARENA_FLOOR_KB=<n>`: the smallest arena buffer the renderer will create.
/// **Default 4 KB, which is what this always did.**
///
/// # >>> RAISING IT IS MEASURED AND NULL ON THIS MACHINE - the arm is kept for the DEVICE
/// The mechanism behind it is real and is recorded on `GxmRenderer::cap_for`: a buffer's FIRST
/// write costs hundreds of milliseconds where the same bytes written again to the same buffer
/// cost a tenth of one. The inference was that an arena climbing a ladder of ever-bigger
/// destinations pays that price at every rung, so starting high would skip the ladder.
///
/// A paired run of the browser rig says it does not, HERE: `512` gives 4 stalls / 1,630 ms
/// against `4` giving 3 stalls / 1,489 ms, which is a null against a same-code spread that has
/// read 114-305 ms on a single stall. The reason is in the stall lines themselves - this rig's
/// stalls are FIRST-SIGHT creations (a pass ordinal allocating its three arenas the first time
/// that pass is ever encoded), and no floor can remove a buffer that has to exist.
///
/// It is not deleted because the DEVICE's stalls look different: the user's capture shows them
/// with `4 new buffers` in steady gameplay, which is the growth shape this would remove, and
/// the phone is the only instrument that can say. Raising it costs GPU memory a small pass does
/// not use - three buffers per pass ordinal, so ~1.5 MB per ordinal at 512 - which is why the
/// DEFAULT stays where the measurement is.
pub(crate) fn arena_floor_bytes() -> u64 {
    use std::sync::OnceLock;
    static N: OnceLock<u64> = OnceLock::new();
    *N.get_or_init(|| {
        vitaslop_platform::knobs::var("VITASLOP_GXM_ARENA_FLOOR_KB")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .filter(|n| *n > 0)
            .unwrap_or(4)
            .saturating_mul(1024)
            .max(4096)
    })
}


/// One staging-belt chunk, in bytes - see `GxmRenderer::gxp_staging`.
///
/// Above the largest arena write MEASURED on the user's device (2,315 KB) with room on top, so
/// an ordinary frame's three arena writes come out of one chunk and the belt allocates nothing
/// in the steady state. A write larger than this still succeeds; the belt just gives it a
/// buffer of its own, which is the case worth avoiding rather than the case worth forbidding.
pub(crate) const GXP_STAGING_CHUNK: u64 = 4 * 1024 * 1024;


/// Whether a frame whose last scene is not a flipped (display) buffer shows its last display
/// scene - or, with none, the flipped buffer's kept image - instead of that last scene
/// (default) - see `GxmRenderer::display_choice`. `VITASLOP_GXM_HOLD_FLIP=0` is the old rule.
pub(crate) fn hold_flip_enabled() -> bool {
    use std::sync::OnceLock;
    static CELL: OnceLock<bool> = OnceLock::new();
    *CELL.get_or_init(|| vitaslop_platform::knobs::var("VITASLOP_GXM_HOLD_FLIP").map(|v| v.trim() != "0").unwrap_or(true))
}


/// The 2026-09-28 memory bounds, each with its arm back (`=0`): `VITASLOP_SUBRECT_POOL`
/// (reuse sub-rectangle copy textures), `VITASLOP_RESIDENT_COMPACT_EARLY` (compact a resident
/// heap below its budget instead of doubling), `VITASLOP_ARENA_TRIM` (drop idle trailing pass
/// arenas), `VITASLOP_STAGING_TRIM` (destroy surplus free staging chunks).
pub(crate) fn memory_bound_on(name: &'static str) -> bool {
    use std::collections::HashMap;
    use std::sync::{Mutex, OnceLock};
    static CELL: OnceLock<Mutex<HashMap<&'static str, bool>>> = OnceLock::new();
    let mut m = CELL.get_or_init(Default::default).lock().unwrap_or_else(|e| e.into_inner());
    *m.entry(name).or_insert_with(|| vitaslop_platform::knobs::var(name).map(|v| v.trim() != "0").unwrap_or(true))
}


/// Free staging-belt chunks kept across the periodic trim - see the recall site in
/// `encode_chain`. A steady frame uses one or two; the rest of the reserve absorbs a burst.
pub(crate) const STAGING_KEEP_CHUNKS: usize = 6;


/// Whether the arena upload goes through the STAGING BELT (default) rather than
/// `queue.write_buffer`. `VITASLOP_GXM_STAGING=0` is the arm back, so the two paths can be
/// compared from ONE build.
///
/// VALUE-sensitive and read through the knob seam, not the environment: the browser is where
/// the old path costs hundreds of milliseconds and the browser has no environment.
pub(crate) fn gxm_staging_on() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| !matches!(vitaslop_platform::knobs::var("VITASLOP_GXM_STAGING").as_deref(), Ok("0")))
}


/// `VITASLOP_GXP_ARENA_RING=<n>`: how many COPIES of each render pass's recompiled-path
/// vertex/index/uniform arenas are kept and rotated, one per frame. **Default 1 - the single
/// buffer per pass ordinal this has always used.** `n > 1` rotates.
///
/// # >>> A FALSIFIER, NOT A FIX. THE HYPOTHESIS BEHIND IT IS REFUTED; READ THIS BEFORE RAISING IT
/// It was built for one measurement: on the user's phone, a gameplay window of a retail
/// fighting title, a single `queue.write_buffer` of 298 KB BLOCKED for 309.6 ms - the whole of
/// that frame's 312 ms encode - while the GPU's own timestamp query read 13.1 ms against a
/// 34.6 ms period. The reading was "a write aimed at a buffer a pending submit still reads can
/// only be staged, so rotate the destination".
///
/// THAT CANNOT BE WHAT BLOCKS. `GPUQueue.writeBuffer` is specified as a QUEUE operation: the
/// data is taken at the call and the copy is ordered on the queue timeline, so the
/// destination's in-flight state does not gate it. Whatever blocks is upstream of the
/// destination - the staging allocator, or the wire to the GPU process - and neither is
/// addressed by having more destinations.
///
/// AND THE EVENT WAS OVER-RANKED, which its own control says: a second window of the SAME
/// title, 1,926 frames, worst write of the whole run 3.0 ms for 148 KB. The 310 ms block
/// happened ONCE, in the run that was in PORTRAIT after the device was rotated and that
/// hard-paused twice for 13.8 s. A surface reconfigure explains a one-off far better than
/// gameplay does.
///
/// It is kept because it is built and PROVEN PICTURE-NEUTRAL (24 of 24 shots bit-identical
/// across `1` and `3`, two titles, one build twice), and costs nothing at the default - so if
/// a device capture ever does implicate the destination, the arm is one knob away. What it
/// would cost: `n` times the arena bytes and `n` times the uniform bind groups, since each ring
/// entry is its own cache key (a group is BUILT once per (pass, phase), then reused every `n`
/// frames rather than rebuilt). A frame that opens two hundred passes takes a slot per ordinal
/// and the ring multiplies that, which is the reason not to raise the default on a guess.
///
/// >>> LAZY ZERO-INITIALISATION IS REFUTED AS THE CAUSE OF THE BLOCKING WRITE, and the arm that
/// tested it is gone rather than left behind as a knob that does nothing.
///
/// The theory was good: WebGPU guarantees a new buffer reads as zero, implementations defer that
/// until first use, and every stall here IS the first write into a buffer created that frame -
/// which would explain a 128 KB write costing 138 ms. Zeroing every new buffer with
/// `clear_buffer` on the queue, so the write that follows is a plain copy, changed nothing:
/// 791/508/191 ms against 653/286/138 for the same three stalls, inside a run-to-run spread that
/// has read 763/259/305 and 616/293/131 on identical code.
pub(crate) fn gxp_arena_ring() -> usize {
    use std::sync::OnceLock;
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(|| {
        vitaslop_platform::knobs::var("VITASLOP_GXP_ARENA_RING")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .filter(|n| *n > 0)
            .unwrap_or(1)
            .min(8)
    })
}


pub(crate) fn dest_split_ab() -> Option<u32> {
    use std::sync::OnceLock;
    static N: OnceLock<Option<u32>> = OnceLock::new();
    *N.get_or_init(|| {
        vitaslop_platform::knobs::var("VITASLOP_GXM_DEST_SPLIT_AB")
            .ok()
            .and_then(|v| v.trim().parse::<u32>().ok())
            .filter(|n| *n > 0)
    })
}


/// Frames encoded since the run began, for [`dest_split_ab`]. Bumped once per frame by the
/// renderer, so every pass in one frame agrees on which arm it is in - a counter bumped per PASS
/// would split a single frame across both arms and average the answer away.
pub(crate) static DEST_AB_FRAME: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);


/// >>> A TEXTURE'S ETC2 ENCODE IS SPREAD OVER LATER FRAMES, AND THE FRAME THAT BINDS IT DRAWS
/// >>> THE EXACT DECODE MEANWHILE - see `texenc::Transcoder::run_deferred`.
///
/// MEASURED on the phone (a fighting title, runner jobs 078/085): screens that bind dozens of new textures
/// spent 240-955 ms of GPU in ONE frame encoding them, freezing the display for up to 1.4 s.
/// `VITASLOP_TEX_ENCODE_DEFER=0` is the arm back: every encode inline, in the frame that binds it.
pub(crate) fn tex_encode_defer() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| vitaslop_platform::knobs::var("VITASLOP_TEX_ENCODE_DEFER").ok().as_deref() != Some("0"))
}


/// Block WORK UNITS the deferred encoder spends per frame (`VITASLOP_TEX_ENCODE_DEFER_UNITS`):
/// an RGB block is one, an RGBA block two. MEASURED on the phone (`texenc-bench`, job 084): about
/// 0.8 us of GPU per RGB block in a big dispatch, so the default is ~5 ms of the frame; a
/// texture's small levels cost a dispatch's latency (1-2 ms) whatever the budget.
pub(crate) fn tex_encode_defer_units() -> u64 {
    static N: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        vitaslop_platform::knobs::var("VITASLOP_TEX_ENCODE_DEFER_UNITS")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .filter(|n: &u64| *n > 0)
            .unwrap_or(6144)
    })
}


/// Whether `warm_pipelines` predicts a never-encoded target's pipelines from its guest colour
/// format (`GxmRenderer::pass_shapes_by_format`). `VITASLOP_WARM_BY_FORMAT=0` is the arm back.
pub(crate) fn warm_by_format() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| vitaslop_platform::knobs::var("VITASLOP_WARM_BY_FORMAT").ok().as_deref() != Some("0"))
}


/// Whether `warm_pipelines` guesses the shape of a target with no recorded one from the
/// offscreen arm's rule (`GxmRenderer::offscreen_shape`) instead of leaving its pipelines to a
/// synchronous build in the encode. `VITASLOP_WARM_NEW_TARGETS=0` is the arm back.
pub(crate) fn warm_new_targets() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| vitaslop_platform::knobs::var("VITASLOP_WARM_NEW_TARGETS").ok().as_deref().map(str::trim) != Some("0"))
}


/// Deferred encodes swapped into the view cache, and finished after their entry had already
/// gone (evicted) - for the report beside `texenc::defer_stats`.
pub(crate) static DEFER_SWAPPED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

pub(crate) static DEFER_ORPHANED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);


/// The guest frame the frontend is on, set once per frame (see [`set_frame_tag`]). This crate
/// has no scheduler of its own, and a GPU measurement that cannot be named by guest frame cannot
/// be lined up with the page's display-gap and slow-frame panels, which are.
pub(crate) static FRAME_TAG: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);


/// Tell the renderer which guest frame it is drawing, for its reports. Diagnostic only.
pub fn set_frame_tag(frame: u64) {
    FRAME_TAG.store(frame, std::sync::atomic::Ordering::Relaxed);
}


pub(crate) fn frame_tag() -> u64 {
    FRAME_TAG.load(std::sync::atomic::Ordering::Relaxed)
}


/// A timestamp pair for a texture-transcode compute pass, if the frame being prepared is
/// measured - see `crate::gxm::lent_ts_pair`. `None` outside a frame's texture preparation.
pub(crate) fn transcode_ts_pair(
    label: impl FnOnce() -> String,
) -> Option<(std::sync::Arc<wgpu::QuerySet>, u32)> {
    crate::gxm::lent_ts_pair(label)
}


/// Whether THIS frame is in the arm that takes splits. `true` whenever the A/B is off, so the
/// ordinary path is unchanged.
pub(crate) fn dest_split_armed() -> bool {
    let Some(n) = dest_split_ab() else { return true };
    let frame = DEST_AB_FRAME.load(std::sync::atomic::Ordering::Relaxed);
    (frame / n).is_multiple_of(2)
}


/// `VITASLOP_GXM_DEST_COALESCE=0`: cut the pass and take a WHOLE destination copy in front of
/// every destination reader, as before. On by default: a reader whose footprint meets nothing
/// written since the last copy shares that copy, and each later copy refreshes only what was
/// written since - see `crate::gxm::DestDirty`. The off arm is the identity check (both arms must be
/// bit-identical).
pub(crate) fn dest_coalesce_enabled() -> bool {
    use std::sync::OnceLock;
    static CELL: OnceLock<bool> = OnceLock::new();
    *CELL.get_or_init(|| vitaslop_platform::knobs::var("VITASLOP_GXM_DEST_COALESCE").map(|v| v.trim() != "0").unwrap_or(true))
}


/// `VITASLOP_GXM_DEST_GEOM=0`: bound the destination-copy coalescing by each draw's VIEWPORT
/// only, as before, instead of by where its own vertices project - see
/// `crate::gxm::clip::draw_pixel_bounds`. The arm back; both arms must be bit-identical.
pub(crate) fn dest_geom_bounds_enabled() -> bool {
    use std::sync::OnceLock;
    static CELL: OnceLock<bool> = OnceLock::new();
    *CELL.get_or_init(|| vitaslop_platform::knobs::var("VITASLOP_GXM_DEST_GEOM").map(|v| v.trim() != "0").unwrap_or(true))
}


/// `VITASLOP_GXM_DEST_GEOM_SLICE=0`: interpret a draw's WHOLE vertex program for its footprint,
/// as before, instead of only the instructions that reach its position
/// (`vitaslop_gxp_shader::module::output_slice`). The arm back; both arms must be bit-identical.
pub(crate) fn dest_geom_slice_enabled() -> bool {
    use std::sync::OnceLock;
    static CELL: OnceLock<bool> = OnceLock::new();
    *CELL.get_or_init(|| vitaslop_platform::knobs::var("VITASLOP_GXM_DEST_GEOM_SLICE").map(|v| v.trim() != "0").unwrap_or(true))
}


/// `VITASLOP_GXM_DEST_GEOM_GATE=0`: ask for vertex footprints in every pass, every frame, with
/// no CPU budget - the arm back from the per-pass profitability gate (`crate::gxm::DestGeomGate`). The
/// gate only decides how much CPU is spent proving copies shareable; every arm is bit-identical.
pub(crate) fn dest_geom_gate_enabled() -> bool {
    use std::sync::OnceLock;
    static CELL: OnceLock<bool> = OnceLock::new();
    *CELL.get_or_init(|| vitaslop_platform::knobs::var("VITASLOP_GXM_DEST_GEOM_GATE").map(|v| v.trim() != "0").unwrap_or(true))
}


/// Diagnostic (`VITASLOP_GXP_VP_TRACE`): report the viewport rectangle every recompiled draw is
/// actually given, beside the guest viewport it was derived from. See the trace site in
/// `encode_pass`.
pub(crate) fn vp_trace() -> bool {
    use std::sync::OnceLock;
    static CELL: OnceLock<bool> = OnceLock::new();
    *CELL.get_or_init(|| vitaslop_platform::knobs::flag("VITASLOP_GXP_VP_TRACE"))
}


/// `VITASLOP_GXP_DEST=0` restores the pre-destination-read behaviour: a fragment program that
/// reads its output bank reads ZEROS instead of the framebuffer colour, and no render pass is
/// split. An A/B arm - VALUE-sensitive, on by default - because the split is the one cost this
/// feature has and a measurement of it needs both halves. With it off, a title that composites
/// through its output registers goes black. See [`GxmRenderer::dest_color`].
pub(crate) fn gxp_dest_enabled() -> bool {
    use std::sync::OnceLock;
    static CELL: OnceLock<bool> = OnceLock::new();
    *CELL.get_or_init(|| {
        let on = vitaslop_platform::knobs::var("VITASLOP_GXP_DEST").map(|v| v.trim() != "0").unwrap_or(true);
        // Pushed into the shader crate so the module does not DECLARE a destination texture the
        // pass will not supply - see `module::DEST_COLOR_READ` for the third behaviour that
        // gating only the copy produced. The knob is READ on every build, `gpu` or not, so the
        // KNOBS.md index and the browser override table stay honest; only the push needs the
        // recompiler, which is a `gpu`-only dependency.
        vitaslop_gxp_shader::module::set_dest_color_read(on);
        on
    })
}


/// `VITASLOP_GXP_DEST_BLEND=0` stops the recompiler recovering an ALU blend over the destination
/// as PIPELINE state, so every such program keeps its ALU form and pays a render-pass split. An
/// A/B arm - VALUE-sensitive, on by default - and the one that proves a lowering equivalent: the
/// two arms must produce the same picture, and where they differ it is only the 8-bit rounding
/// the ROP does that the shader's f32 arithmetic does not.
///
/// Pushed into the shader crate rather than read there, because that crate is compiled for the
/// browser and the browser has no environment [[vitaslop-browser-has-no-env]].
pub(crate) fn gxp_dest_blend_lowering() -> bool {
    use std::sync::OnceLock;
    static CELL: OnceLock<bool> = OnceLock::new();
    *CELL.get_or_init(|| {
        // Read on every build, `gpu` or not, so the KNOBS.md index and the browser override
        // table describe the same set of knobs whatever the crate was compiled with; only the
        // push into the recompiler needs it, and without the GPU stack nothing draws anyway.
        let spec = vitaslop_platform::knobs::var("VITASLOP_GXP_DEST_BLEND");
        {
            use vitaslop_gxp_shader::module as m;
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


/// `VITASLOP_GXP_VERTEX_PASSTHROUGH=0` makes every recompiled draw repack its vertex stream into
/// tightly-packed f32, which is what this renderer did unconditionally until 2026-09-10d. An A/B
/// arm - VALUE-sensitive, ON by default - and the arm back for the whole passthrough path (see
/// `passthrough_vertex_format`).
///
/// The repack writes EVERY component as a 4-byte f32 padded to the SHADER's declared width, so an
/// `F16x2` texcoord (4 guest bytes) costs 8 and a `U8N` colour costs 16. MEASURED on a retail
/// sports title: 50.3 MB of guest vertex streams a frame became a 362 MB arena - about 7x - and
/// that one number is the packed-geometry cache's size, the per-frame `write_buffer` volume, and
/// most of the `prepare` stage that was 82% of a 265 ms browser render frame.
pub(crate) fn gxp_vertex_passthrough() -> bool {
    use std::sync::OnceLock;
    static CELL: OnceLock<bool> = OnceLock::new();
    *CELL.get_or_init(|| {
        vitaslop_platform::knobs::var("VITASLOP_GXP_VERTEX_PASSTHROUGH").map(|v| v.trim() != "0").unwrap_or(true)
    })
}


/// `VITASLOP_GXP_CULL=0` restores the pre-2026-08-19b "draw both windings". An A/B arm, so it is
/// VALUE-sensitive rather than presence-only.
pub(crate) fn gxp_cull() -> bool {
    use std::sync::OnceLock;
    static CELL: OnceLock<bool> = OnceLock::new();
    *CELL.get_or_init(|| vitaslop_platform::knobs::var("VITASLOP_GXP_CULL").map(|v| v.trim() != "0").unwrap_or(true))
}


/// Whether the shader pairs the guest's patcher names are TRANSLATED ahead of the draws that bind
/// them - see [`crate::gxm::GxmRenderer::precompile_pairs`]. OFF; `VITASLOP_GXP_PRECOMPILE=1` arms it.
///
/// >>> OFF BECAUSE OF WHAT THE PATCHER NAMES, NOT BECAUSE OF THE KEY. MEASURED on the phone
/// (a football title, job 105): the patcher named 4,096 pairs (the list cap), the walk translated them in
/// 8,072 ms of render-worker time, and 43 draws used one - 1% of the work, spread as up to 6 ms
/// of every frame across the loads and the coin toss. The translation speedups and the draw-time
/// memo (`vitaslop_gxp_shader::link_programs_memo`) are unconditional and are what cut the
/// in-frame cost; what would make this worth a default is bounding the walk by DEMAND.
///
/// This replaced a warmer that was OFF for good reason: it created shader MODULES filed under
/// the two blobs alone while the draw looked them up under a key folded with the blend, raw-slot
/// and vertex-layout state, so for every skinned pair it paid the work and the draw paid it
/// again (the football title's hitches -81% worse at the worst window with it on). The translation memo keys on
/// the link's FULL inputs, and the patcher-time entry carries the vertex layout the title created
/// its program with, so the draw's lookup is the same key by construction.
pub(crate) fn gxp_precompile() -> bool {
    use std::sync::OnceLock;
    static CELL: OnceLock<bool> = OnceLock::new();
    *CELL.get_or_init(|| {
        vitaslop_platform::knobs::var("VITASLOP_GXP_PRECOMPILE").map(|v| v.trim() != "0").unwrap_or(false)
    })
}


/// >>> PIPELINES ARE STARTED ASYNC, AHEAD OF THE FRAME THAT DRAWS THEM - see
/// >>> `GxmRenderer::warm_pipelines`. `VITASLOP_ASYNC_PIPELINES=0` is the arm back.
///
/// MEASURED on the user's phone (runner job kind `pipeline-compile`, 100 real corpus pairs): a
/// synchronous `createRenderPipeline` compiles on Chrome's GPU MAIN thread - the compositor - so
/// after 10 of them a submit + `onSubmittedWorkDone` probe took 2,024 ms (idle: 1.7 ms) and the
/// whole browser froze (a golf title 5.6 s, a baseball title 7.8 s). With 10 `createRenderPipelineAsync` in
/// flight the same probe took 193 ms.
pub(crate) fn async_pipelines() -> bool {
    use std::sync::OnceLock;
    static CELL: OnceLock<bool> = OnceLock::new();
    *CELL.get_or_init(|| {
        vitaslop_platform::knobs::var("VITASLOP_ASYNC_PIPELINES").map(|v| v.trim() != "0").unwrap_or(true)
    })
}


/// Draws linked with / without the vertex program their fragment was patched against - the
/// form `GxmRenderer::premodule_pairs` builds ahead in.
pub(crate) static DRAWS_PATCHED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

pub(crate) static DRAWS_UNPATCHED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);


/// Native: a frame's new pipelines are built on several threads ahead of the encode - see
/// `GxmRenderer::prebuild_pipelines`. `VITASLOP_PARALLEL_PIPELINES=0` is the arm back.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn parallel_pipelines() -> bool {
    use std::sync::OnceLock;
    static CELL: OnceLock<bool> = OnceLock::new();
    *CELL.get_or_init(|| {
        std::env::var("VITASLOP_PARALLEL_PIPELINES").map(|v| v.trim() != "0").unwrap_or(true)
    })
}


/// Microseconds spent inside `create_shader_module` and `create_render_pipeline` for recompiled
/// pairs, and how many pipelines that was. See the timing site in `build_gxp_pipeline`.
pub(crate) static PIPE_MODULE_US: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

pub(crate) static PIPE_CREATE_US: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Microseconds spent in OUR OWN translation before the driver sees anything: `link_programs`
/// (decoding both USSE programs, building the IR, emitting the WGSL) plus the clip fixup. It is
/// separate from [`PIPE_MODULE_US`] because "the shader build is slow" has two halves with
/// unrelated fixes - our Rust, and the driver's compiler - and one number cannot say which.
/// Counted for a REFUSED link too: a pair that fails to link still paid for the attempt.
pub(crate) static PIPE_LINK_US: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Microseconds spent compiling WGSL AHEAD of any draw, when the guest's shader patcher named
/// the pair - see `GxmRenderer::precompile_pairs`. Reported separately from `PIPE_MODULE_US`
/// because the whole point is that this time is NOT in a gameplay frame: adding the two together
/// would hide the only thing the change is trying to move.
pub(crate) static PIPE_PRECOMPILE_US: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);


/// Takes MILLISECONDS from `crate::gxm::Stopwatch`, never a `std::time::Instant`.
///
/// >>> `std::time::Instant::now()` PANICS ON wasm32-unknown-unknown - "time not implemented on
/// > > > this platform" - and it panics inside `GxpLive::prepare`, i.e. on the first frame the browser
/// > > > renders anything. It shipped that way for one build and killed the run worker outright.
/// > > > `Stopwatch` exists a few hundred lines above precisely for this and is the only clock this
/// > > > module may use. [[vitaslop-count-bytes-when-there-is-no-clock]] is the same lesson from the
/// > > > other direction: the browser has no phase timer, so reach for a COUNT before a clock.
pub(crate) fn add_build_ms(slot: &std::sync::atomic::AtomicU64, ms: f64) {
    slot.fetch_add((ms * 1000.0).max(0.0) as u64, std::sync::atomic::Ordering::Relaxed);
}


/// `(shader-module ms, pipeline-create ms)` since the last call, and reset. The split that says
/// whether building pipelines AHEAD of the draw that needs them is worth doing, and which half
/// of it could be moved.
pub fn take_pipeline_build_split() -> (f64, f64, f64) {
    use std::sync::atomic::Ordering::Relaxed;
    let (l, m, c) = (PIPE_LINK_US.swap(0, Relaxed), PIPE_MODULE_US.swap(0, Relaxed), PIPE_CREATE_US.swap(0, Relaxed));
    RUN_LINK_US.fetch_add(l, Relaxed);
    RUN_MODULE_US.fetch_add(m, Relaxed);
    RUN_CREATE_US.fetch_add(c, Relaxed);
    (l as f64 / 1000.0, m as f64 / 1000.0, c as f64 / 1000.0)
}


/// What every `take_pipeline_build_split` has taken, for the run - so a span's difference of
/// two peeks does not read a panel window's reset as zero (see `run_encode_work`).
pub(crate) static RUN_LINK_US: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

pub(crate) static RUN_MODULE_US: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

pub(crate) static RUN_CREATE_US: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);


/// The same three as RUN totals (taken + not yet taken) - for a caller that differences two
/// reads around one slow span while the panel keeps its own `take`; a `take` in between does
/// not move them.
pub fn peek_pipeline_build_split() -> (f64, f64, f64) {
    use std::sync::atomic::Ordering::Relaxed;
    (
        (RUN_LINK_US.load(Relaxed) + PIPE_LINK_US.load(Relaxed)) as f64 / 1000.0,
        (RUN_MODULE_US.load(Relaxed) + PIPE_MODULE_US.load(Relaxed)) as f64 / 1000.0,
        (RUN_CREATE_US.load(Relaxed) + PIPE_CREATE_US.load(Relaxed)) as f64 / 1000.0,
    )
}


/// Milliseconds spent compiling WGSL ahead of the draw, since the last call, and reset.
pub fn take_precompile_ms() -> f64 {
    PIPE_PRECOMPILE_US.swap(0, std::sync::atomic::Ordering::Relaxed) as f64 / 1000.0
}


/// Shader pairs whose PIPELINE the device itself refused, keyed the way every other report
/// here keys a pair, and the device generation that refused them.
///
/// The generation is what bounds the damage: a refusal is a fact about ONE device, so it
/// must not outlive that device. Without the bound, a transient driver rejection (a Mali
/// pipeline compile that fails once under memory pressure, say) deleted that pair's draws
/// for the life of the PROCESS, across every later surface, device and title.
struct PoisonedPairs {
    generation: u64,
    pairs: std::collections::HashSet<u64>,
}

fn poisoned_pairs() -> &'static std::sync::Mutex<PoisonedPairs> {
    static POISONED: std::sync::OnceLock<std::sync::Mutex<PoisonedPairs>> =
        std::sync::OnceLock::new();
    POISONED.get_or_init(|| {
        std::sync::Mutex::new(PoisonedPairs { generation: 0, pairs: std::collections::HashSet::new() })
    })
}

/// Start a new device generation: forget every pair a previous device refused, so the new
/// device gets to build each pipeline once and refuse it on its own evidence.
///
/// Called from `GxmRenderer::new`, which every front end builds on the device it is about
/// to draw with - and on Android a new surface means a new device AND a new renderer (the
/// old renderer slot is cleared when the surface is built), so surface recreation is
/// covered by the same call. The new renderer's pipeline cache is empty, so a forgotten
/// pair really is rebuilt rather than re-bound from a cache holding the refused pipeline.
/// A pair the new device also refuses is poisoned again by its own error, at the cost of
/// the one frame that binds it.
pub(crate) fn begin_poison_generation() {
    let cleared = {
        let mut state = poisoned_pairs().lock().unwrap_or_else(|e| e.into_inner());
        state.generation = state.generation.wrapping_add(1);
        let cleared = state.pairs.len();
        state.pairs.clear();
        // Under the lock, so a refusal landing on the new device cannot have its
        // fast-path flag cleared from under it by this generation change.
        ANY_POISONED.store(false, std::sync::atomic::Ordering::Relaxed);
        cleared
    };
    if cleared > 0 {
        report_status!(
            "gxp poison: {cleared} pair(s) a previous device refused are being retried on \
             this device - a refusal belongs to the device that made it, not to the process"
        );
    }
}


/// Learn from a WebGPU uncaptured error which shader pair the DEVICE could not build, so the
/// next frame can leave that one draw out instead of losing the whole picture.
///
/// # >>> ONE REFUSED PIPELINE BLANKS THE ENTIRE FRAME, AND THAT IS THE FAILURE THIS PREVENTS
/// A `setPipeline` with an invalid pipeline invalidates the render pass, which invalidates the
/// command buffer, which makes `queue.submit` a no-op. So a device that refuses FOUR of a
/// title's shader pairs does not lose four objects - it loses **every** draw of every frame,
/// and the screen is black with no visible relationship to the four errors scrolling past. That
/// is exactly how an Android PowerVR device presented a race: 1,554 draws prepared, 0 pixels.
///
/// The device's own message names the pipeline by its label, which is the pair key
/// (`[Invalid RenderPipeline "gxp:873eb144f958a48b"]`), so the text IS the diagnosis. Parsing it
/// back is not elegant, but the alternative - `pop_error_scope` - is asynchronous and the render
/// path is not, and no amount of elegance is worth the frame.
///
/// Returns how many distinct pairs this message newly poisoned.
pub fn note_device_error(kind: &str, msg: &str) -> usize {
    let mut newly = 0usize;
    let mut rest = msg;
    while let Some(at) = rest.find("gxp:") {
        rest = &rest[at + "gxp:".len()..];
        let hex = rest.len() - rest.trim_start_matches(|c: char| c.is_ascii_hexdigit()).len();
        let Ok(key) = u64::from_str_radix(&rest[..hex], 16) else { continue };
        rest = &rest[hex..];
        if poisoned_pairs().lock().unwrap_or_else(|e| e.into_inner()).pairs.insert(key) {
            ANY_POISONED.store(true, std::sync::atomic::Ordering::Relaxed);
            newly += 1;
            report_warn!(
                "gxp pair {key:016x}: THE DEVICE REFUSED THIS PIPELINE [{kind}] and every draw \
                 that uses it is being DROPPED on this device. One invalid pipeline invalidates \
                 the whole command buffer, so leaving it in loses the entire frame - this trades \
                 one object for every other object in it. THE PICTURE IS NOW INCOMPLETE and this \
                 is not a fix: the pair is named so it can be dumped with \
                 `VITASLOP_GXP_WGSL_DIR` and taken back to its two blobs by content hash. The \
                 device said: {msg}"
            );
        }
    }
    newly
}


/// Say - once per pair - that a prepared GXP draw was encoded with NO geometry.
///
/// A draw whose index count or vertex/index slice is empty is submitted and rasterises
/// nothing, and from the finished frame that is identical to a draw the renderer never
/// issued, to one the device refused, and to one that shaded transparent. Those are four
/// different bugs and only this one is silent.
pub fn report_empty_gxp_geometry(key: u64, index_count: u32, v_len: u64, i_len: u64) {
    if index_count != 0 && v_len != 0 && i_len != 0 {
        return;
    }
    use std::collections::HashSet;
    use std::sync::Mutex;
    static SEEN: Mutex<Option<HashSet<u64>>> = Mutex::new(None);
    let mut g = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if !g.get_or_insert_with(HashSet::new).insert(key) {
        return;
    }
    report_warn!(
        "gxp pair {key:016x}: encoded with EMPTY geometry - {index_count} indices, {v_len} vertex bytes, {i_len} index bytes. The draw is submitted and rasterises nothing, which on screen is indistinguishable from a draw that was never issued."
    );
}


/// Whether [`note_device_error`] has seen the device refuse this pair's pipeline.
///
/// The atomic is checked FIRST and is the whole point of it: this runs once per recompiled
/// draw, a race frame here submits ~560 of them, and taking a mutex per draw to ask a question
/// whose answer is "no" on every device that works would put the damage control in the hot
/// path of the case it exists to protect.
pub fn gxp_pair_poisoned(key: u64) -> bool {
    if !ANY_POISONED.load(std::sync::atomic::Ordering::Relaxed) {
        return false;
    }
    poisoned_pairs().lock().unwrap_or_else(|e| e.into_inner()).pairs.contains(&key)
}


/// Set while the current device generation has poisoned anything; cleared with the set by
/// [`begin_poison_generation`]. See [`gxp_pair_poisoned`].
pub(crate) static ANY_POISONED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);


/// The LAST frame's texture working set in bytes - what [`texture_budget_pressure`] judges,
/// published so a running heartbeat can carry it.
///
/// The high-water report (`report_texture_working_set`) only speaks on a new 32 MB high, so a
/// working set that climbs and then stays there is invisible after its first frame. A run that
/// gets slower as it goes needs the CURRENT value on every heartbeat, not the record.
pub fn texture_working_set_bytes() -> usize {
    LAST_WORKING_SET.load(std::sync::atomic::Ordering::Relaxed)
}


/// The texture-cache budget actually in force, in bytes - what the panel should print beside the
/// working set.
///
/// >>> BECAUSE "scaled x1.00" IS NOT THE SAME STATEMENT AS "THE BUDGET IS 477 MB", AND THE
/// >>> DIFFERENCE IS THE WHOLE POINT ON A PHONE.
///
/// The default is the CONSOLE's resident ceiling (`GAME_RESIDENT_CEILING_MB`), scaled by
/// `navigator.deviceMemory`. MEASURED on the user's device: it reports **8 GB**, which is the
/// value the specification caps at, so the scale is 1.00 and the phone is handed a 477 MB
/// texture budget - the same one a workstation gets. The scaling added for exactly this device
/// is therefore INERT on it, and the panel said `scaled x1.00` without ever saying what it was
/// scaling, so the gap was invisible.
///
/// Printing the number is not the fix; it is what makes the fix arguable. `deviceMemory` cannot
/// tell a phone from a desktop, and the ADAPTER can - `vendor=img-tec` is a PowerVR part and
/// nothing else ships one.
pub fn tex_cache_budget_now() -> usize {
    tex_cache_budget_bytes()
}


/// The RETENTION bound - what the view cache may hold ACROSS frames, as opposed to the budget
/// above, which is also the re-encode gate. See [`tex_retain_budget_bytes`]. Reported beside the
/// budget because a panel that prints only the budget is what let 343 MB sit behind a line
/// saying `14 MB of a 477 MB budget` and read as healthy.
pub fn tex_retain_budget_now() -> usize {
    tex_retain_budget_bytes()
}


/// The wgpu format a [`BlockFormat`] uploads through, in its plain or sRGB twin.
///
/// The renderer's own `block_wgpu_format` is the definition; this forwards to it so the GPU
/// transcoder ([`crate::texenc`]) creates its texture through exactly the same mapping the
/// uploader would have. Two spellings of "which wgpu format is this" is how a gamma decode ends
/// up applied on one path and not the other.
pub fn block_wgpu_format_pub(f: BlockFormat, gamma: bool) -> wgpu::TextureFormat {
    crate::gxm::block_wgpu_format_pub(f, gamma)
}


/// Name each distinct region clip that reaches a draw, and say whether it actually narrows
/// anything.
///
/// A scissor that equals the whole target issues no `set_scissor_rect` at all (the pass
/// already starts there), so `scissor_sets` reads zero for a title that sets a whole-target
/// default and never narrows it - which is indistinguishable from a scissor that never
/// reached the renderer. One line per distinct rectangle tells those apart, and it is the
/// only way to know the capture is carrying the state at all.
pub(crate) fn report_region_clip_applied(clip: RegionClip, w: u32, h: u32) {
    use std::collections::HashSet;
    use std::sync::Mutex;
    let (mode, rect) = (clip.mode, clip.rect);
    if mode & 0xC000_0000 == RegionClip::NONE {
        return;
    }
    static SEEN: Mutex<Option<HashSet<(u32, [u32; 4])>>> = Mutex::new(None);
    let mut g = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if !g.get_or_insert_with(HashSet::new).insert((mode, rect)) {
        return;
    }
    let whole = rect[0] == 0 && rect[1] == 0 && rect[2] + 1 >= w && rect[3] + 1 >= h;
    // ONE line for the whole run, not one per rectangle. The stated purpose is to prove the
    // capture is carrying scissor state at all - `scissor_sets` reads zero both for a title
    // that only ever sets a whole-target default and for a scissor that never reached the
    // renderer, and one line tells those apart. That purpose is served by the FIRST rectangle;
    // the rest are normal operation. Deduping per (mode, rect) instead was written expecting
    // "a title with a stable scissor pays one line", which a real title refutes: one paginates
    // a 128x128 atlas through eight distinct rectangles and paid eight.
    //
    // The two rectangles that are NOT merely informational still report every time they are
    // seen, below - narrowing this line does not narrow those.
    static ANNOUNCED: Mutex<bool> = Mutex::new(false);
    let mut announced = ANNOUNCED.lock().unwrap_or_else(|e| e.into_inner());
    if !*announced {
        *announced = true;
        report_status!(
            "gxm region clip: state is LIVE - first rectangle mode {mode:#x} over {},{} .. {},{} \
             on a {w}x{h} target - {}. Further rectangles are normal operation and are not \
             printed; an ALL or a non-tile-aligned OUTSIDE still reports.",
            rect[0], rect[1], rect[2], rect[3],
            if whole { "the WHOLE target, so no scissor is issued" } else { "SCISSORED" }
        );
    }
    drop(announced);
    // The two cases that are not merely informational, checked here rather than in
    // `RegionClip::rect_in` so that the pure geometry stays pure and neither check costs a
    // lock on the per-draw path.
    if mode & 0xC000_0000 == RegionClip::ALL {
        report_region_clip_all(rect);
    }
    if mode & 0xC000_0000 == RegionClip::OUTSIDE
        && (rect[0] % RegionClip::TILE != 0
            || rect[1] % RegionClip::TILE != 0
            || (rect[2] + 1) % RegionClip::TILE != 0
            || (rect[3] + 1) % RegionClip::TILE != 0)
    {
        report_region_clip_not_tile_aligned(rect);
    }
}


/// Say so that an `OUTSIDE` region clip arrived with an edge off a 32-pixel boundary.
///
/// # What this check was for, and what it has now ANSWERED
/// [`RegionClip`]'s doc records the inference this was built to test: that the two enabled
/// modes both keep the inside of the rectangle and differ in GRANULARITY, because every
/// `OUTSIDE` rectangle measured on the two titles available at the time was a multiple of 32
/// while the `INSIDE` ones were arbitrary. If that inference held, an unaligned `OUTSIDE`
/// rectangle would be the one case where "clip whole tiles" and "clip exactly" paint
/// different pixels, so it had to fire rather than pass silently.
///
/// **A third title refutes the granularity half of it.** One retail sports title issues
/// **512 distinct `OUTSIDE` rectangles in a single round**, nearly all unaligned, and their
/// shape names what they are: centred bands that shrink and grow by ONE pixel a frame over a
/// mip chain of 192, 160, 128, 96 and 64-pixel targets - `0,33..191,157`, `0,31..191,159`,
/// `0,38..191,152`, and so on. Nobody authors a smooth per-pixel animation through a scissor
/// that quantises to 32 pixels; the title plainly expects, and gets, an exact rectangle. So
/// `OUTSIDE` is a pixel-exact scissor, this renderer already applies it as one, and the
/// picture is right.
///
/// The check is KEPT because the census it now produces is still worth having (it is how the
/// above was measured at all), but it is no longer one warning per rectangle: see [`Census`]
/// for what 512 of those did to the only diagnostics channel a phone has.
pub(crate) fn report_region_clip_not_tile_aligned(rect: [u32; 4]) {
    use std::collections::HashSet;
    use std::sync::Mutex;
    static SEEN: Mutex<Option<HashSet<[u32; 4]>>> = Mutex::new(None);
    let mut g = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if !g.get_or_insert_with(HashSet::new).insert(rect) {
        return;
    }
    drop(g);
    static CENSUS: Census = Census::new();
    CENSUS.note(
        "gxm region clip: an OUTSIDE rectangle is not a multiple of 32, so tile-granular and \
         pixel-exact clipping would differ here - it is applied EXACTLY, which is what a \
         title animating a scissor one pixel at a time asks for. Rectangle:",
        &format!("{},{} .. {},{}", rect[0], rect[1], rect[2], rect[3]),
    );
}


/// Say so, once, that a draw asked for `SCE_GXM_REGION_CLIP_ALL`. It clips inside AND
/// outside the region, so nothing rasterises - which is indistinguishable from a bug
/// unless it is announced.
pub(crate) fn report_region_clip_all(rect: [u32; 4]) {
    use std::sync::atomic::{AtomicBool, Ordering};
    static SAID: AtomicBool = AtomicBool::new(false);
    if SAID.swap(true, Ordering::Relaxed) {
        return;
    }
    report_warn!(
        "gxm region clip: SCE_GXM_REGION_CLIP_ALL over {},{} .. {},{} - it clips both inside \
         and outside the region, so every draw under it rasterises NOTHING. That is what the \
         guest asked for; it is reported because an empty pass otherwise reads as a defect.",
        rect[0], rect[1], rect[2], rect[3]
    );
}


/// Report, once per run, that a draw with no fixed-function representation could not be drawn
/// by the recompiler either - so it is missing from the frame. Suppressed after the first so a
/// per-frame occurrence cannot flood the log; the first one carries what matters.
pub(crate) fn report_shader_only_skip(d: &GxmDraw, gxp_enabled: bool) {
    use std::sync::atomic::{AtomicBool, Ordering};
    static SAID: AtomicBool = AtomicBool::new(false);
    if SAID.swap(true, Ordering::Relaxed) {
        return;
    }
    // At WARN, and this one is not a style point. A title's FINAL COMPOSITE is a fullscreen
    // blit whose colour lives entirely in its fragment shader, so it is shader-only: without
    // `VITASLOP_GXP_LIVE` the whole visible frame is this one skipped draw, the headless shot
    // comes back as the flat CLEAR COLOUR, and at `debug` nothing said so. Every offscreen
    // pass still renders, so `VITASLOP_GPU_CHAIN_DIR` shows a correct world target beside a
    // blank presented frame - which reads as "the composite is broken" and is really "the
    // recompiler was never switched on". The message already names the knob; it just could
    // not be seen at the filter every documented repro command uses.
    report_warn!(
        "render: a draw with NO fixed-function representation (position-only geometry, its \
         colour lives in the guest fragment shader) is MISSING from the frame - {}. \
         {} indices, {} vertex bytes.",
        if !gxp_enabled {
            "the GXP recompiler is not enabled (set VITASLOP_GXP_LIVE)"
        } else if d.gxp.is_none() {
            "the runtime captured no shader payload for it"
        } else {
            "its shader pair did not link (the fallback above names the reason)"
        },
        d.index_count,
        d.vertices.len(),
    );
}


/// Whether a guest `SceGxmColorFormat` is F11F11F10 held in a float attachment - a surface with
/// NO ALPHA CHANNEL, which on the console samples as alpha 1.0 whatever the fragment wrote. See
/// `GxmRenderer::fill_alpha_one`.
pub fn no_alpha_float_format(format: u32) -> bool {
    format & 0xff80_0000 == 0x2100_0000 && float_color_format(format)
}


/// Whether a guest `SceGxmColorFormat` is a SINGLE-CHANNEL surface that stores the fragment's
/// ALPHA (`U8_A`, `S8_A`: the U8/S8 base with `SWIZZLE1_A`, bit 20).
///
/// The renderer holds every 32-bit-or-narrower target as RGBA8 and treats the single-channel
/// family's one channel as RED - that is what its write-back encodes and what a U8 texture
/// reads back (see `rtt_writeback::encode_row`). So for an `_A` surface the fragment's alpha has
/// to be the value that lands in red: the link splats it (`LinkOptions::alpha_to_red`), the
/// pipeline blends that channel by the guest's ALPHA equation, and the guest's alpha write bit
/// gates it. MEASURED on a fighting title: its fight renders four draws a frame into
/// a 128x256 `U8_A` target (0x80900000), which stored red instead.
/// `VITASLOP_GXM_ALPHA_SINGLE=0` is the arm back to storing red.
/// The bytes one texel of a guest `SceGxmColorFormat` occupies in memory - what turns a
/// texture address INSIDE a render target into the texel it names. `None` for a base this
/// renderer has not established (packed U8U8U8), which then gets no window.
///
/// MEASURED: a platformer renders its ambient-occlusion atlas into a `U16` surface (2 bytes a
/// texel) and samples a 384x384 quadrant of it at `base + 768` bytes. Read at four bytes a
/// texel that quadrant was "not a window" (its row bytes were half the pitch's), the sampler
/// decoded guest bytes the GPU never wrote, and every lit character rendered black.
pub fn gxm_color_bytes_per_pixel(format: u32) -> Option<u32> {
    Some(match format & 0xF180_0000 {
        0x0000_0000 | 0x0080_0000 | 0x1080_0000 | 0x3080_0000 | 0x5080_0000 | 0x6080_0000 | 0xD080_0000
        | 0xE080_0000 | 0x2100_0000 | 0x3100_0000 | 0x4100_0000 => 4,
        0x3000_0000 | 0x4000_0000 | 0x5000_0000 | 0x6000_0000 | 0xF000_0000 | 0x2080_0000 | 0x4080_0000
        | 0xA080_0000 | 0xB080_0000 | 0xC080_0000 => 2,
        0x8080_0000 | 0x9080_0000 => 1,
        0x0100_0000 | 0x1100_0000 => 8,
        _ => return None,
    })
}


pub fn alpha_single_color_format(format: u32) -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    matches!(format & 0xF180_0000, 0x8080_0000 | 0x9080_0000)
        && format & 0x0010_0000 != 0
        && *ON.get_or_init(|| vitaslop_platform::knobs::var("VITASLOP_GXM_ALPHA_SINGLE").map(|v| v.trim() != "0").unwrap_or(true))
}


/// Whether a held render target is refused as a sampler source when this frame has written its
/// address at a DIFFERENT extent (see the `live_extents` rule in the pass encoder).
/// `VITASLOP_RTT_STALE_EXTENT=0` is the arm back to offering it.
pub(crate) fn stale_extent_guard() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| vitaslop_platform::knobs::var("VITASLOP_RTT_STALE_EXTENT").map(|v| v.trim() != "0").unwrap_or(true))
}


/// Whether a sampler naming a SUB-RECTANGLE of a rendered target (an interior address with the
/// target's own pitch) gets that window rather than the whole target - see `encode_pass`.
/// `VITASLOP_RTT_SUBRECT=0` is the arm back.
pub(crate) fn subrect_sampling() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| vitaslop_platform::knobs::var("VITASLOP_RTT_SUBRECT").map(|v| v.trim() != "0").unwrap_or(true))
}


/// Whether the sub-rectangle rule also covers a texture at a target's BASE address that is
/// smaller than the target, and a target held from an EARLIER frame - see `encode_pass`.
/// `VITASLOP_RTT_SUBRECT_HELD=0` is the arm back to interior windows of this frame's targets.
pub(crate) fn subrect_held_sampling() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| vitaslop_platform::knobs::var("VITASLOP_RTT_SUBRECT_HELD").map(|v| v.trim() != "0").unwrap_or(true))
}


/// Whether an INTERIOR window of a render target held from an earlier frame is sampled from that
/// target (`VITASLOP_RTT_SUBRECT_HELD_INTERIOR=1`), rather than left to the guest's bytes.
///
/// >>> OFF BY DEFAULT, AND WHY. It is the same memory rule as the base-address window
/// [`subrect_held_sampling`] turns on, but the only reads it reaches today (MEASURED: a shooter
/// whose first pass samples three windows of the previous frame's post-process atlas into a
/// temporal history strip) feed a chain that is not yet right live - with them on the first-person
/// weapon bleaches white with a bright fringe. Turn it on by default once that chain renders right.
pub(crate) fn subrect_held_interior() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| vitaslop_platform::knobs::var("VITASLOP_RTT_SUBRECT_HELD_INTERIOR").is_ok_and(|v| v.trim() == "1"))
}


/// `VITASLOP_GXM_TILE_SHADOW=0` is the arm back for the half-precision tile shadow of an 8-bit
/// scene whose programs blend at register precision - see `GxmRenderer::tile_shadow`.
pub(crate) fn tile_shadow_enabled() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| vitaslop_platform::knobs::var("VITASLOP_GXM_TILE_SHADOW").map(|v| v.trim() != "0").unwrap_or(true))
}


/// `VITASLOP_RTT_SELF_WINDOW=0` is the arm back for a draw sampling a window of the target its
/// own pass is writing - see the self-window block in `encode_chain`.
pub(crate) fn self_window_sampling() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| vitaslop_platform::knobs::var("VITASLOP_RTT_SELF_WINDOW").map(|v| v.trim() != "0").unwrap_or(true))
}


/// Whether a self window lying under its reader's own pixels is filled from the attachment as
/// the pass found it (the tile GPU's answer) rather than as the earlier draws left it - see the
/// self-window block in `encode_chain`. `VITASLOP_RTT_SELF_WINDOW_SCENE_START=0` is the arm back.
pub(crate) fn self_window_scene_start() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| vitaslop_platform::knobs::var("VITASLOP_RTT_SELF_WINDOW_SCENE_START").map(|v| v.trim() != "0").unwrap_or(true))
}


/// Say, once per address, why a sampler naming an address inside a rendered target was NOT
/// given a sub-rectangle window.
pub(crate) fn report_subrect_refused(addr: u32, base: u32, why: String) {
    use std::sync::{Mutex, OnceLock};
    static SEEN: OnceLock<Mutex<std::collections::HashSet<u32>>> = OnceLock::new();
    let seen = SEEN.get_or_init(|| Mutex::new(std::collections::HashSet::new()));
    if seen.lock().unwrap_or_else(|e| e.into_inner()).insert(addr) {
        tracing::info!(
            target: "vitaslop::render",
            "gxm rtt subrect: a sampler at {addr:#x} lies inside the target at {base:#x} but gets no window: {why}"
        );
    }
}


/// Say, once per address, that a sampler was served a sub-rectangle of a rendered target.
pub(crate) fn report_subrect(addr: u32, base: u32, x0: u32, y0: u32, w: u32, h: u32) {
    use std::sync::{Mutex, OnceLock};
    static SEEN: OnceLock<Mutex<std::collections::HashSet<u32>>> = OnceLock::new();
    let seen = SEEN.get_or_init(|| Mutex::new(std::collections::HashSet::new()));
    if seen.lock().unwrap_or_else(|e| e.into_inner()).insert(addr) {
        tracing::info!(
            target: "vitaslop::render",
            "gxm rtt subrect: a sampler at {addr:#x} reads the {w}x{h} window at ({x0}, {y0}) of the target at {base:#x} (same pitch) - bound as that window, not the whole target"
        );
    }
}


/// Say, once per address, that a draw reads a window of the target its OWN pass is writing, so
/// the pass is cut in front of it and the window copied out of the attachment.
pub(crate) fn report_self_window(addr: u32, base: u32, x0: u32, y0: u32, w: u32, h: u32) {
    use std::sync::{Mutex, OnceLock};
    static SEEN: OnceLock<Mutex<std::collections::HashSet<u32>>> = OnceLock::new();
    let seen = SEEN.get_or_init(|| Mutex::new(std::collections::HashSet::new()));
    if seen.lock().unwrap_or_else(|e| e.into_inner()).insert(addr) {
        tracing::info!(
            target: "vitaslop::render",
            "gxm rtt self-window: a sampler at {addr:#x} reads the {w}x{h} window at ({x0}, {y0}) of {base:#x}, the target its own pass is writing - the pass is cut before each such draw and the window copied from the attachment"
        );
    }
}


/// Whether a sampler reading one 32-bit word of a raw 64-bit surface as a double-width texture
/// is bound to that word view (see the pass encoder). `VITASLOP_RAW_WORD_VIEW=0` is the arm back.
/// Whether a depth-stencil surface's FORCE_LOAD / FORCE_STORE bits carry its depth between passes
/// (see `GxmRenderer::depth_saved`). `VITASLOP_GXM_ZLS=0` is the arm back.
pub(crate) fn zls_on() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| vitaslop_platform::knobs::var("VITASLOP_GXM_ZLS").map(|v| v.trim() != "0").unwrap_or(true))
}


/// Whether a scene whose depth-stencil surface FORCE_LOADs a separate STENCIL plane that a
/// fragment program's guest-memory stores wrote loads that plane from the renderer's mirror of
/// the memory, and whether a FORCE_STORE of such a plane writes the mirror back (see
/// `GxmRenderer::load_guest_stencil`). `VITASLOP_GXM_GUEST_STENCIL=0` is the arm back: the
/// stencil starts at the surface's background value, as every build did before.
pub(crate) fn guest_stencil_on() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| vitaslop_platform::knobs::var("VITASLOP_GXM_GUEST_STENCIL").map(|v| v.trim() != "0").unwrap_or(true))
}


/// `VITASLOP_DISPLAY_SNAPSHOT=0`: the arm back to a display pass that samples its own buffer
/// reading the guest's bytes there - see `GxmRenderer::snapshot_display`.
pub(crate) fn display_snapshot() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| vitaslop_platform::knobs::var("VITASLOP_DISPLAY_SNAPSHOT").map(|v| v.trim() != "0").unwrap_or(true))
}


/// Say, once per depth address, that a FORCE_LOAD pass could not be given the stored depth (a
/// multisampled attachment, or a stored copy of another extent or format) and started cleared.
pub(crate) fn report_zls_unserved(addr: u32, w: u32, h: u32) {
    use std::sync::{Mutex, OnceLock};
    static SEEN: OnceLock<Mutex<std::collections::HashSet<u32>>> = OnceLock::new();
    let seen = SEEN.get_or_init(|| Mutex::new(std::collections::HashSet::new()));
    if seen.lock().unwrap_or_else(|e| e.into_inner()).insert(addr) {
        tracing::warn!(
            target: "vitaslop::render",
            "gxm depth FORCE_LOAD at {addr:#x} ({w}x{h}): a pass asks to start from the depth a FORCE_STORE pass left there, but its attachment is multisampled or of another size/format than the stored copy - it starts CLEARED instead, and its depth tests run against nothing"
        );
    }
}


pub(crate) fn raw_word_view() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| vitaslop_platform::knobs::var("VITASLOP_RAW_WORD_VIEW").map(|v| v.trim() != "0").unwrap_or(true))
}


/// Say, once per address, that a sampler was bound to a word view of a raw 64-bit surface.
pub(crate) fn report_raw_word_view(addr: u32, base: u32, w: u32, h: u32, base_format: u32) {
    use std::sync::{Mutex, OnceLock};
    static SEEN: OnceLock<Mutex<std::collections::HashSet<u32>>> = OnceLock::new();
    let seen = SEEN.get_or_init(|| Mutex::new(std::collections::HashSet::new()));
    if seen.lock().unwrap_or_else(|e| e.into_inner()).insert(addr) {
        tracing::info!(
            target: "vitaslop::render",
            "gxm rtt raw word view: a sampler at {addr:#x} (base format {base_format:#x}) reads word {} of the raw 64-bit surface at {base:#x} ({w}x{h}) as a {}x{h} texture - bound to that word view",
            (addr - base) / 4,
            w * 2
        );
    }
}


/// Say, once per window address, that a memory window was filled from a rendered target - or,
/// with `refused`, that it overlaps one and could not be, and why.
pub(crate) fn report_window_from_target(addr: u32, len: u32, base: u32, w: u32, h: u32, refused: Option<&str>) {
    use std::sync::{Mutex, OnceLock};
    static SEEN: OnceLock<Mutex<std::collections::HashSet<u32>>> = OnceLock::new();
    let seen = SEEN.get_or_init(|| Mutex::new(std::collections::HashSet::new()));
    if !seen.lock().unwrap_or_else(|e| e.into_inner()).insert(addr) {
        return;
    }
    match refused {
        None => tracing::info!(
            target: "vitaslop::render",
            "gxm memory window {addr:#x}+{len} lies on the raw 64-bit surface at {base:#x} ({w}x{h}) this frame rendered - its bytes are copied from that target on the GPU, not read from guest memory the GPU never wrote back"
        ),
        Some(why) => tracing::warn!(
            target: "vitaslop::render",
            "gxm memory window {addr:#x}+{len} lies on the raw 64-bit surface at {base:#x} ({w}x{h}) this frame rendered, and is NOT filled from it ({why}) - the shader reads the guest's bytes there, which the GPU never wrote"
        ),
    }
}


/// The attachment format a [`float_color_format`] surface is rendered into.
pub const FLOAT_TARGET_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;


/// The attachment format a [`raw64_color_format`] surface is rendered into.
pub const RAW64_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rg32Uint;


pub fn gxm_sample_count(multisample_mode: u32) -> u32 {
    match multisample_mode {
        // SCE_GXM_MULTISAMPLE_2X and _4X. Anything else is NONE: the enum has no other
        // members, and an unrecognised value is not a licence to invent a sample count.
        1 | 2 => MSAA_SAMPLES,
        _ => 1,
    }
}


/// The one multisampled count this renderer builds pipelines for.
///
/// WebGPU guarantees sample counts 1 and 4 and nothing between, so honouring the guest's
/// modes takes exactly two pipeline variants rather than a family - which is what lets the
/// fixed-function pair be built eagerly instead of discovered mid-frame.
pub const MSAA_SAMPLES: u32 = 4;


/// `VITASLOP_GXM_RTT_CLEAR_EVERY_FRAME=1` - restore the pre-2026-09-12 behaviour, in which the
/// frame's FIRST pass into an offscreen render target cleared it to transparent black even
/// though earlier frames had rendered into it.
///
/// The default is now to LOAD, which is what a GXM tiler does at `sceGxmBeginScene`. This knob
/// exists because the two failure modes - a target that wrongly accumulates and one that wrongly
/// loses its accumulation - are indistinguishable in a picture, so any title whose frame moves
/// needs the A/B rather than an argument.
pub fn rtt_clear_every_frame() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| matches!(vitaslop_platform::knobs::var("VITASLOP_GXM_RTT_CLEAR_EVERY_FRAME").as_deref(), Ok("1")))
}


/// `VITASLOP_GXM_ARENA_REPEAT=1` - count how many of the bytes uploaded into the per-pass
/// geometry arenas are BYTE-IDENTICAL to what the same arena was given last frame.
///
/// Off by default because it hashes every uploaded byte, which is the cost it is measuring. It
/// exists to decide one question before any machinery is built for it: the worker profile puts
/// `writeBuffer` at 7.6% of the browser and the counters show a single 2,448 KB call a frame,
/// so IF those bytes repeat they should be resident geometry and not an upload - and if they do
/// not repeat, residency cannot help and the answer is somewhere else. The previous attempt at
/// this (keying residency on the packed content) was built, measured and REFUTED; this is the
/// measurement that should have come first.
pub fn arena_repeat_probe() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| matches!(vitaslop_platform::knobs::var("VITASLOP_GXM_ARENA_REPEAT").as_deref(), Ok("1")))
}


/// `VITASLOP_ARENA_UPLOAD_PROBE=1` - time the SAME bytes through the other upload path, a
/// handful of times, and say which is cheaper on THIS engine.
///
/// >>> THE QUESTION IT ANSWERS, WHICH NOTHING ELSE CAN. A V8 worker profile of a baseball
/// title's live gameplay puts `queue.writeBuffer` at **8.2% of the busy worker thread**, 2,735
/// of its 2,780 samples under `ensure_gxp_arena`, for 1.76 MB a frame in ten calls - about
/// 1.3 GB/s, which is an order of magnitude under a memcpy. The bytes themselves are not
/// reducible (they are the frame's genuinely changed geometry and its skinning windows), so
/// the only lever left is the MECHANISM, and there is exactly one alternative: a staging buffer
/// created MAPPED, filled through its mapped range, unmapped, and copied on the GPU.
///
/// So this times both, on the same bytes, back to back, and reports the pair. It is a knob and
/// not a default because the alternative allocates a buffer per call - the shape that has
/// already cost this project a regression once
/// [[vitaslop-mapped-at-creation-exhausts-a-staging-arena]] - and nothing should be built on it
/// until the two numbers are side by side. The staging buffer is DROPPED without being copied
/// from: this measures the CPU cost of getting the bytes to the GPU's side of the boundary,
/// which is the whole of what `write_buffer` is being charged for.
pub fn arena_upload_probe() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| matches!(vitaslop_platform::knobs::var("VITASLOP_ARENA_UPLOAD_PROBE").as_deref(), Ok("1")))
}


/// `VITASLOP_GXM_SWEEP_EVERY=<n>` - how many frames apart the packed-geometry budget check and
/// the promotion-map dead sweep run. Default 8; `1` restores the per-frame behaviour and is the
/// OFF arm of that change. Both are MEMORY BOUNDS, not correctness invariants - see the site in
/// `encode_chain`, and the device number that prompted it (1.1-1.4 ms of a 35 ms frame).
pub fn sweep_every() -> u64 {
    static N: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        vitaslop_platform::knobs::var("VITASLOP_GXM_SWEEP_EVERY")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .filter(|n| *n > 0)
            .unwrap_or(8)
    })
}


/// `VITASLOP_GXP_CLIP_RETRY_EVERY_FRAME=1` - re-measure a pair whose clip measurement found no
/// geometry on EVERY appearance, as this did before the retry was put on a backoff. See
/// `GxpLive::negw_retry` for what that cost: 5.02 ms of a 6.62 ms encode on a baseball title's
/// gameplay frame, for ever, over five pairs that can never produce evidence.
///
/// The OFF arm of the identity check, and VALUE-sensitive like the knobs beside it, so one build
/// answers both arms.
pub fn gxp_clip_retry_every_frame() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| matches!(vitaslop_platform::knobs::var("VITASLOP_GXP_CLIP_RETRY_EVERY_FRAME").as_deref(), Ok("1")))
}


#[cfg(test)]
mod poison_tests {
    use super::*;

    #[test]
    fn a_refusal_is_forgotten_on_the_next_device_generation() {
        let key = 0x0123_4567_89ab_cdefu64;
        let msg = format!("[Invalid RenderPipeline \"gxp:{key:016x}\"]");
        begin_poison_generation();
        assert_eq!(note_device_error("test", &msg), 1);
        assert!(gxp_pair_poisoned(key));
        // The same refusal again on the same device is not new.
        assert_eq!(note_device_error("test", &msg), 0);
        // A new device retries the pair, and can refuse it again on its own evidence.
        begin_poison_generation();
        assert!(!gxp_pair_poisoned(key));
        assert_eq!(note_device_error("test", &msg), 1);
        assert!(gxp_pair_poisoned(key));
        begin_poison_generation();
    }
}
