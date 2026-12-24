//! The settings record, its defaults, and the global-plus-per-title merge.
//!
//! One record shape everywhere. The GLOBAL settings are a full record; a TITLE's
//! settings are a JSON patch over it - only the keys the person changed for that
//! title, so a later change to the global default reaches every title that did not
//! override it. [`effective`] is the merge, and it is the only place the rule lives.
//!
//! The record is also what a run is configured FROM: [`Settings::run_knobs`] turns it
//! into the `VITARS_*` map the engine reads, so the page and the desktop cannot
//! disagree about which knob a checkbox means.

use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;

/// Where the on-screen pad goes, on a touch device.
#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum PadMode {
    /// Portrait: below the screen. Landscape: over it. The default.
    Auto,
    /// Always drawn over the game.
    Overlay,
    /// Always beside/below the game, which is drawn smaller.
    Beside,
    /// Never shown (a gamepad or keyboard is in use).
    Hidden,
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(default, rename_all = "camelCase")]
pub struct PadSettings {
    pub mode: PadMode,
    /// 0..1, the overlay's opacity over the game.
    pub opacity: f32,
    /// Size multiplier for the on-screen controls.
    pub scale: f32,
    /// Haptic tick on a press, where the device offers one.
    pub vibrate: bool,
}

impl Default for PadSettings {
    fn default() -> Self {
        PadSettings { mode: PadMode::Auto, opacity: 0.55, scale: 1.0, vibrate: true }
    }
}

/// Whether a run takes over the screen when it starts. Only the desktop
/// shell reads it, and only `Always` takes over; the rest stays a window.
#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum FullscreenStart {
    /// The default: a window on the desktop. (The retired browser host went
    /// fullscreen on a touch screen under this value.)
    Auto,
    Always,
    Never,
}

/// How the 960x544 panel is fitted to the screen.
#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum Scaling {
    /// Largest size that fits. The default: a phone lays the panel
    /// out at a non-integer ratio. The present filter decides how
    /// the picture is resampled into it.
    Fit,
    /// Largest INTEGER multiple that fits. Crisp on a desktop,
    /// with the present filter still deciding the resample.
    Integer,
    /// Fill the screen, ignoring the aspect ratio.
    Stretch,
}

/// Anti-aliasing: the guest's own multisample request, none, or
/// a forced MSAA count on eligible passes.
#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum AntiAliasing {
    /// Honour each title's multisample mode, as the device does. The default.
    Native,
    /// Force single-sample passes. Faster, rougher edges.
    Off,
    /// Force MSAA 2x where the pass shape allows it. A surface
    /// storing raw samples keeps the guest count, because its
    /// memory layout is that count's sample grid.
    #[serde(rename = "msaa2x")]
    Msaa2x,
    /// Force MSAA 4x, with the same raw-surface exception.
    #[serde(rename = "msaa4x")]
    Msaa4x,
}

/// How the finished picture is filtered in the final scale to the
/// screen.
#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq)]
pub enum PresentFilter {
    /// Exact texel colour inside a source pixel, one output pixel
    /// of blend across each seam. The default, and the behaviour
    /// every present had before the setting existed.
    #[serde(rename = "sharp-bilinear")]
    SharpBilinear,
    /// Plain linear resample across the whole picture.
    #[serde(rename = "bilinear")]
    Bilinear,
    /// The nearest source texel, hard edges.
    #[serde(rename = "nearest")]
    Nearest,
    /// FXAA edge smoothing over the source picture.
    #[serde(rename = "fxaa")]
    Fxaa,
    /// FSR upscaling: edge adaptive reconstruction with
    /// contrast adaptive sharpening.
    #[serde(rename = "fsr")]
    Fsr,
}

/// Internal resolution: the guest's own extent, or twice it.
#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum InternalResolution {
    /// Render at the extent each title asks for, as the device
    /// does. The default.
    Native,
    /// Render the final pass at twice the guest extent in each
    /// axis and box-resolve it back, where the pass shape allows
    /// it. Sharper edges, more fill cost.
    Double,
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(default, rename_all = "camelCase")]
pub struct Settings {
    /// Leaving the page or losing the window's focus stops the emulator (not the
    /// title's own pause menu). On, as a device in a pocket would be.
    pub pause_on_blur: bool,
    /// The frame-rate overlay on the game.
    pub show_fps: bool,
    /// Desktop only: the frame rate in the window's title bar.
    pub fps_in_title: bool,
    pub scaling: Scaling,
    /// Direct Vulkan presentation on Android: the frame loop opens the
    /// direct Vulkan swapchain first and eligible GXM frames draw on
    /// Vulkan pipelines, with wgpu as the automatic fallback. On by
    /// default; off keeps the wgpu presentation.
    pub vulkan_present: bool,
    /// Parallel guest threads (SMP): up to the guest core count
    /// resumed at once on worker threads instead of one at a time
    /// on the deterministic baton. Off by default; read once when
    /// a title boots, so a change applies when the game restarts.
    /// A title patch can turn it off under a global on (and the
    /// reverse), which is the per-title fallback for a title the
    /// parallel loop breaks.
    pub smp: bool,
    /// Anti-aliasing, native by default like the device.
    pub anti_aliasing: AntiAliasing,
    /// Texture anisotropy cap: 1 is the device behaviour, 2/4/8/16 sharpen
    /// grazing-angle textures. Anything else reads as 1.
    pub texture_anisotropy: u32,
    /// Match presentation to the screen refresh. On, as the device does.
    pub vsync: bool,
    /// Frame rate cap in completed frames per second: 0 is Auto, the
    /// current pacing with no added wait, and 10..=60 caps the frame
    /// loop. The Android player loop enforces it; no run knob is set.
    pub frame_rate_limit: u32,
    /// Internal resolution, native by default like the device.
    pub internal_resolution: InternalResolution,
    /// Present filter, sharp bilinear by default.
    pub present_filter: PresentFilter,
    /// Whether pressing Play takes over the screen.
    pub fullscreen_on_start: FullscreenStart,
    /// Touch devices: hold the screen in landscape while fullscreen. Off, a
    /// phone rotates the game with the device.
    pub lock_landscape: bool,
    pub pad: PadSettings,
    /// Button name -> `KeyboardEvent.code`.
    pub keyboard: BTreeMap<String, String>,
    /// Button name -> Standard Gamepad control (see `input::GAMEPAD_CONTROLS`).
    pub gamepad: BTreeMap<String, String>,
    /// Stick dead zone, 0..1 of full deflection.
    pub stick_deadzone: f32,
    /// Live input for the REAR touch panel, which few titles use: off, the rear panel is never
    /// touched and every pointer goes to the front exactly as before. Desktop: the right
    /// mouse button. Touch: a REAR toggle on the on-screen controls.
    pub rear_touch: bool,
    /// Which game-data profile a run saves into. `"default"` is the unnamed one.
    pub profile: String,
    /// Advanced: `VITARS_*` knobs merged over the base set, verbatim.
    pub knobs: BTreeMap<String, String>,
    /// Advanced: run unpaced and unpresented to this display frame first.
    pub fast_forward: u32,
    /// Advanced: time every host call (roughly doubles the frame cost).
    pub debug_capture: bool,
    /// Advanced: mirror the run's notes to the console.
    pub console_notes: bool,
}

impl Default for Settings {
    fn default() -> Self {
        Settings {
            pause_on_blur: true,
            show_fps: false,
            fps_in_title: false,
            scaling: Scaling::Fit,
            vulkan_present: true,
            smp: false,
            anti_aliasing: AntiAliasing::Native,
            texture_anisotropy: 1,
            vsync: true,
            frame_rate_limit: 0,
            internal_resolution: InternalResolution::Native,
            present_filter: PresentFilter::SharpBilinear,
            fullscreen_on_start: FullscreenStart::Auto,
            lock_landscape: true,
            pad: PadSettings::default(),
            keyboard: crate::input::default_keyboard(),
            gamepad: crate::input::default_gamepad(),
            stick_deadzone: 0.14,
            rear_touch: false,
            profile: "default".to_string(),
            knobs: BTreeMap::new(),
            fast_forward: 0,
            debug_capture: false,
            console_notes: false,
        }
    }
}

/// The knobs every run starts from. These were the launcher's per-title defaults
/// for every run it ever made, so they are the product's defaults.
///
/// # `VITARS_LOG=warn` used to be here, and it made every product run a debugging session
/// `warn` is already the default level on both front ends, so the knob looked like a
/// harmless restatement of it. It is not: `knobs::log_filter` treats the knob being SET as
/// the signal that a human is investigating this run, and several diagnostics are gated on
/// exactly that - the status channel is forced onto the output, and the transpiler's own
/// size report prints. So the shell shipped with a terminal full of link inventories and
/// lifted-statement counts, which is what a rig wants to see and the opposite of what a
/// player should be shown. A product run names no filter; a person debugging one names it
/// themselves.
pub fn base_knobs() -> BTreeMap<String, String> {
    // NOTHING DIAGNOSTIC IS ARMED HERE, AND ONE MEASUREMENT IS WHY.
    //
    // `VITARS_PREPARE_SPLIT=1` and `VITARS_AMBIENT_PROBE=all` were both put in this list to
    // make the next device dump answer two open questions. Neither writes anything, neither
    // touches a pipeline, and both are documented as changing no rendering. On the desktop
    // retired BROWSER, same bundle, same input, same frame, they changed the PICTURE: without them the
    // frame mean is 121,101,97 and with them it is 215,199,161 - the washed-out frame the user
    // is reporting from the device.
    //
    // They do it by being SLOW. A baseball title drives its exposure from a light probe the renderer copies
    // back into guest memory asynchronously, and that loop is marginal: add a few hundred
    // microseconds a frame and the copies land late, the probe is read stale or unwritten, and
    // the auto-exposure pins itself. So a diagnostic armed by default here would have shipped
    // the very defect it was added to diagnose, and the device dump would have confirmed a bug
    // the dump itself caused.
    //
    // The lesson is not "those two knobs are bad" - it is that on this title the product build
    // must carry NO per-frame instrumentation, and that the wash is a LATENCY fault. Running the
    // retired desktop browser WITH these knobs was the local reproduction of the
    // device's wash, which is where the fix was tested [[vitars-instrument-failure-imitating-its-subject]].
    [
        ("VITARS_FRAME_TOPUP", "0"),
        ("VITARS_GXP_LIVE", "1"),
        // No `VITARS_SMP` here: the `smp` setting names it in
        // `run_knobs`, off unless the person turned it on.
    ]
        .into_iter()
        .map(|(k, v)| (k.to_string(), v.to_string()))
        .collect()
}

impl Settings {
    pub fn from_value(v: &Value) -> Settings {
        serde_json::from_value(v.clone()).unwrap_or_default()
    }

    pub fn to_value(&self) -> Value {
        serde_json::to_value(self).unwrap_or(Value::Null)
    }

    /// The `VITARS_*` map a run of these settings is configured with: the base set,
    /// then the checkbox-backed knobs, then the person's own knobs LAST so the
    /// advanced box can override anything.
    pub fn run_knobs(&self) -> BTreeMap<String, String> {
        let mut k = base_knobs();
        // Always named, both arms: the reader's own default is on, so a
        // stored "off" only reaches it as an explicit value.
        k.insert(
            "VITARS_VULKAN_PRESENT".into(),
            if self.vulkan_present { "1" } else { "0" }.into(),
        );
        // Always named, both arms, like the Vulkan present knob
        // above: overrides are process-wide and sticky across
        // titles, so an unnamed off would inherit the previous
        // title's on. The scheduler reads it once at boot, which
        // is what freezes the choice for the run.
        k.insert(
            "VITARS_SMP".into(),
            if self.smp { "1" } else { "0" }.into(),
        );
        // Always named, both arms, like the Vulkan present knob above:
        // overrides are process-wide and sticky across titles.
        k.insert(
            "VITARS_GXM_NO_MULTISAMPLE".into(),
            match self.anti_aliasing {
                AntiAliasing::Off => "1",
                _ => "0",
            }
            .into(),
        );
        k.insert(
            "VITARS_MSAA".into(),
            match self.anti_aliasing {
                AntiAliasing::Native => "native",
                AntiAliasing::Off => "off",
                AntiAliasing::Msaa2x => "2",
                AntiAliasing::Msaa4x => "4",
            }
            .into(),
        );
        k.insert(
            "VITARS_TEXTURE_ANISOTROPY".into(),
            match self.texture_anisotropy {
                2 | 4 | 8 | 16 => self.texture_anisotropy.to_string(),
                _ => "1".into(),
            },
        );
        k.insert(
            "VITARS_VSYNC".into(),
            if self.vsync { "1" } else { "0" }.into(),
        );
        k.insert(
            "VITARS_INTERNAL_RESOLUTION".into(),
            match self.internal_resolution {
                InternalResolution::Native => "1",
                InternalResolution::Double => "2",
            }
            .into(),
        );
        if self.debug_capture {
            k.insert("VITARS_DEBUG_CAPTURE".into(), "1".into());
        }
        if self.fast_forward > 0 {
            k.insert("VITARS_FAST_FORWARD".into(), self.fast_forward.to_string());
        }
        if !self.pause_on_blur {
            k.insert("VITARS_PAUSE_ON_BLUR".into(), "0".into());
        }
        if self.console_notes {
            k.insert("VITARS_CONSOLE".into(), "1".into());
        }
        // Always named, every arm, like the rows above: overrides are
        // process-wide and sticky across titles.
        k.insert(
            "VITARS_PRESENT_FILTER".into(),
            match self.present_filter {
                PresentFilter::SharpBilinear => "sharp-bilinear",
                PresentFilter::Bilinear => "bilinear",
                PresentFilter::Nearest => "nearest",
                PresentFilter::Fxaa => "fxaa",
                PresentFilter::Fsr => "fsr",
            }
            .into(),
        );
        for (name, value) in &self.knobs {
            k.insert(name.clone(), value.clone());
        }
        k
    }
}

/// Deep-merge `patch` over `base`: objects recurse, anything else replaces, and a
/// `null` in the patch removes the key (so a title can clear a global knob).
pub fn merge(base: &Value, patch: &Value) -> Value {
    match (base, patch) {
        (Value::Object(b), Value::Object(p)) => {
            let mut out = b.clone();
            for (k, v) in p {
                if v.is_null() {
                    out.remove(k);
                } else {
                    let merged = match out.get(k) {
                        Some(existing) => merge(existing, v),
                        None => v.clone(),
                    };
                    out.insert(k.clone(), merged);
                }
            }
            Value::Object(out)
        }
        (_, p) => p.clone(),
    }
}

/// The settings a run of one title uses: defaults, then the global record, then the
/// title's patch.
pub fn effective(global: &Value, title_patch: Option<&Value>) -> Settings {
    let mut v = merge(&Settings::default().to_value(), global);
    if let Some(p) = title_patch {
        v = merge(&v, p);
    }
    Settings::from_value(&v)
}

/// Parse a `NAME=VALUE` per line knobs box into a map. Lines that are not a knob are
/// ignored; a name is `VITARS_`-prefixed upper-case.
pub fn parse_knobs(text: &str) -> BTreeMap<String, String> {
    let mut out = BTreeMap::new();
    for line in text.lines() {
        let line = line.trim();
        if let Some((k, v)) = line.split_once('=') {
            let k = k.trim();
            if !k.is_empty() && k.chars().all(|c| c.is_ascii_uppercase() || c.is_ascii_digit() || c == '_') {
                out.insert(k.to_string(), v.trim().to_string());
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn defaults_round_trip_and_a_title_patch_wins() {
        let d = Settings::default();
        assert_eq!(Settings::from_value(&d.to_value()), d);
        let global = json!({ "showFps": true, "knobs": { "VITARS_X": "1" } });
        let patch = json!({ "showFps": false, "knobs": { "VITARS_X": null, "VITARS_Y": "2" } });
        let e = effective(&global, Some(&patch));
        assert!(!e.show_fps);
        assert!(e.pause_on_blur, "an untouched default survives both layers");
        assert_eq!(e.knobs.get("VITARS_X"), None);
        assert_eq!(e.knobs.get("VITARS_Y").map(String::as_str), Some("2"));
        let k = e.run_knobs();
        assert_eq!(k["VITARS_GXP_LIVE"], "1");
        assert_eq!(k["VITARS_Y"], "2");
    }

    #[test]
    fn an_unknown_field_in_a_stored_record_does_not_reset_everything() {
        let v = json!({ "showFps": true, "somethingFromTheFuture": 3 });
        assert!(Settings::from_value(&v).show_fps);
    }

    #[test]
    fn vulkan_presentation_is_on_unless_turned_off() {
        // A record stored before the setting existed gets the default.
        assert!(Settings::from_value(&json!({ "showFps": true })).vulkan_present);
        assert!(Settings::default().vulkan_present);
        assert_eq!(Settings::default().run_knobs()["VITARS_VULKAN_PRESENT"], "1");
        let off = Settings::from_value(&json!({ "vulkanPresent": false }));
        assert!(!off.vulkan_present);
        assert_eq!(off.run_knobs()["VITARS_VULKAN_PRESENT"], "0");
        // The advanced box still wins over the checkbox.
        let arm = Settings::from_value(&json!({
            "vulkanPresent": false,
            "knobs": { "VITARS_VULKAN_PRESENT": "1" }
        }));
        assert_eq!(arm.run_knobs()["VITARS_VULKAN_PRESENT"], "1");
    }

    #[test]
    fn graphics_basics_default_to_the_device() {
        let d = Settings::default();
        assert_eq!(d.anti_aliasing, AntiAliasing::Native);
        assert_eq!(d.texture_anisotropy, 1);
        assert!(d.vsync);
        assert_eq!(d.internal_resolution, InternalResolution::Native);
        assert_eq!(d.present_filter, PresentFilter::SharpBilinear);
        let k = d.run_knobs();
        assert_eq!(k["VITARS_GXM_NO_MULTISAMPLE"], "0");
        assert_eq!(k["VITARS_MSAA"], "native");
        assert_eq!(k["VITARS_TEXTURE_ANISOTROPY"], "1");
        assert_eq!(k["VITARS_VSYNC"], "1");
        assert_eq!(k["VITARS_INTERNAL_RESOLUTION"], "1");
        assert_eq!(k["VITARS_PRESENT_FILTER"], "sharp-bilinear");
        // A record stored before these settings existed gets the defaults.
        let old = Settings::from_value(&json!({ "showFps": true }));
        assert_eq!(old.anti_aliasing, AntiAliasing::Native);
        assert!(old.vsync);
        assert_eq!(old.internal_resolution, InternalResolution::Native);
        assert_eq!(old.present_filter, PresentFilter::SharpBilinear);
        let off = Settings::from_value(&json!({
            "antiAliasing": "off", "textureAnisotropy": 8, "vsync": false,
            "internalResolution": "double", "presentFilter": "nearest"
        }));
        let k = off.run_knobs();
        assert_eq!(k["VITARS_GXM_NO_MULTISAMPLE"], "1");
        assert_eq!(k["VITARS_MSAA"], "off");
        assert_eq!(k["VITARS_TEXTURE_ANISOTROPY"], "8");
        assert_eq!(k["VITARS_VSYNC"], "0");
        assert_eq!(k["VITARS_INTERNAL_RESOLUTION"], "2");
        assert_eq!(k["VITARS_PRESENT_FILTER"], "nearest");
        let bilinear = Settings::from_value(&json!({
            "presentFilter": "bilinear", "textureAnisotropy": 2
        }));
        assert_eq!(bilinear.present_filter, PresentFilter::Bilinear);
        assert_eq!(bilinear.run_knobs()["VITARS_PRESENT_FILTER"], "bilinear");
        for (value, want, knob) in [
            ("msaa2x", AntiAliasing::Msaa2x, "2"),
            ("msaa4x", AntiAliasing::Msaa4x, "4"),
        ] {
            let forced = Settings::from_value(&json!({ "antiAliasing": value }));
            assert_eq!(forced.anti_aliasing, want, "{value}");
            assert_eq!(forced.run_knobs()["VITARS_MSAA"], knob, "{value}");
            assert_eq!(forced.run_knobs()["VITARS_GXM_NO_MULTISAMPLE"], "0", "{value}");
        }
        for (value, want) in [
            ("fxaa", PresentFilter::Fxaa),
            ("fsr", PresentFilter::Fsr),
        ] {
            let filter = Settings::from_value(&json!({ "presentFilter": value }));
            assert_eq!(filter.present_filter, want, "{value}");
            assert_eq!(filter.run_knobs()["VITARS_PRESENT_FILTER"], value);
        }
        assert_eq!(bilinear.run_knobs()["VITARS_TEXTURE_ANISOTROPY"], "2");
        // An unlisted anisotropy level clamps to the device behaviour.
        let odd = Settings::from_value(&json!({ "textureAnisotropy": 3 }));
        assert_eq!(odd.run_knobs()["VITARS_TEXTURE_ANISOTROPY"], "1");
        // The advanced box still wins over the rows.
        let arm = Settings::from_value(&json!({
            "vsync": false,
            "knobs": { "VITARS_VSYNC": "1" }
        }));
        assert_eq!(arm.run_knobs()["VITARS_VSYNC"], "1");
    }

    #[test]
    fn frame_rate_limit_defaults_to_auto() {
        // A record stored before the setting existed gets Auto, as
        // does the default record itself.
        assert_eq!(Settings::default().frame_rate_limit, 0);
        assert_eq!(
            Settings::from_value(&json!({ "showFps": true })).frame_rate_limit,
            0
        );
        let capped = Settings::from_value(&json!({ "frameRateLimit": 30 }));
        assert_eq!(capped.frame_rate_limit, 30);
        assert_eq!(capped.to_value()["frameRateLimit"], 30);
    }

    #[test]
    fn smp_is_off_unless_turned_on() {
        // A record stored before the setting existed stays on the
        // deterministic baton, and the knob is named in both arms:
        // overrides are process-wide and sticky across titles, so an
        // unnamed off would inherit the previous title's on.
        assert_eq!(Settings::default().run_knobs()["VITARS_SMP"], "0");
        let old = Settings::from_value(&json!({ "showFps": true }));
        assert_eq!(old.run_knobs()["VITARS_SMP"], "0");
        let on = Settings::from_value(&json!({ "smp": true }));
        assert_eq!(on.to_value()["smp"], true);
        assert_eq!(on.run_knobs()["VITARS_SMP"], "1");
        // A title patch is the per-title fallback both ways: it can
        // turn SMP off under a global on, and on under a global off.
        let global_on = json!({ "smp": true });
        let title_off = effective(&global_on, Some(&json!({ "smp": false })));
        assert_eq!(title_off.run_knobs()["VITARS_SMP"], "0");
        let global_off = json!({ "smp": false });
        let title_on = effective(&global_off, Some(&json!({ "smp": true })));
        assert_eq!(title_on.run_knobs()["VITARS_SMP"], "1");
        // The advanced box still wins over the toggle.
        let arm = Settings::from_value(&json!({
            "smp": true,
            "knobs": { "VITARS_SMP": "0" }
        }));
        assert_eq!(arm.run_knobs()["VITARS_SMP"], "0");
    }

    #[test]
    fn rear_touch_is_off_unless_asked_for() {
        // A record stored before the setting existed keeps every pointer on the front panel.
        assert!(!Settings::from_value(&json!({ "showFps": true })).rear_touch);
        assert!(!Settings::default().rear_touch);
        assert!(Settings::from_value(&json!({ "rearTouch": true })).rear_touch);
    }

    #[test]
    fn knob_lines_parse() {
        let k = parse_knobs("VITARS_A=1\n  junk\nVITARS_B = two words \n");
        assert_eq!(k.len(), 2);
        assert_eq!(k["VITARS_B"], "two words");
    }
}
