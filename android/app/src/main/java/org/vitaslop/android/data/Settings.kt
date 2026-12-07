package org.vitaslop.android.data

import com.google.gson.Gson
import com.google.gson.annotations.SerializedName
import org.vitaslop.android.ui.theme.DEFAULT_THEME
import org.vitaslop.android.ui.theme.themeByName
import java.io.File
import java.io.IOException

// Atomic write: temp file, fsync, rename; previous copy kept as .bak.
internal fun writeTextAtomic(file: File, text: String) {
    val parent = file.parentFile ?: throw IOException("No parent directory for ${file.name}")
    if (!parent.exists()) parent.mkdirs()
    val tmp = File(parent, file.name + ".tmp")
    tmp.outputStream().use { out ->
        out.write(text.toByteArray(Charsets.UTF_8))
        out.flush()
        out.fd.sync()
    }
    val backup = File(parent, file.name + ".bak")
    if (file.exists()) {
        backup.delete()
        file.renameTo(backup)
    }
    if (!tmp.renameTo(file)) {
        tmp.delete()
        throw IOException("Failed to replace ${file.name}")
    }
}

// Settings record: same JSON shape as vitaslop-frontend Settings.
data class PadSettings(
    @SerializedName("mode") val mode: String = "auto",
    @SerializedName("opacity") val opacity: Float = 0.55f,
    @SerializedName("scale") val scale: Float = 1.0f,
    @SerializedName("vibrate") val vibrate: Boolean = true
)

// Pad values after load: missing fields fall back, ranges clamped.
private fun PadSettings.normalized(): PadSettings = copy(
    mode = if (mode.isNullOrEmpty()) "auto" else mode,
    opacity = if (opacity == 0f) 0.55f else opacity.coerceIn(0f, 1f),
    scale = if (scale == 0f) 1.0f else scale.coerceIn(0.5f, 2.0f),
    vibrate = vibrate
)

data class Settings(
    @SerializedName("pauseOnBlur") val pauseOnBlur: Boolean = true,
    @SerializedName("showFps") val showFps: Boolean = false,
    @SerializedName("scaling") val scaling: String = "fit",
    @SerializedName("fullscreenOnStart") val fullscreenOnStart: String = "auto",
    @SerializedName("lockLandscape") val lockLandscape: Boolean = true,
    @SerializedName("pad") val pad: PadSettings = PadSettings(),
    @SerializedName("stickDeadzone") val stickDeadzone: Float = 0.14f,
    @SerializedName("rearTouch") val rearTouch: Boolean = false,
    @SerializedName("profile") val profile: String = "default",
    @SerializedName("fastForward") val fastForward: Int = 0,
    @SerializedName("debugCapture") val debugCapture: Boolean = false,
    @SerializedName("consoleNotes") val consoleNotes: Boolean = false
)

// Loaded settings after merge: missing fields fall back, ranges clamped.
private fun Settings.normalized(): Settings = copy(
    scaling = if (scaling.isNullOrEmpty()) "fit" else scaling,
    fullscreenOnStart = if (fullscreenOnStart.isNullOrEmpty()) "auto" else fullscreenOnStart,
    pad = (pad ?: PadSettings()).normalized(),
    stickDeadzone = stickDeadzone.coerceIn(0f, 0.5f),
    profile = if (profile.isNullOrEmpty()) "default" else profile
)

// Per-title patch: only changed keys are kept, null means use global.
data class SettingsPatch(
    @SerializedName("pauseOnBlur") val pauseOnBlur: Boolean? = null,
    @SerializedName("showFps") val showFps: Boolean? = null,
    @SerializedName("scaling") val scaling: String? = null,
    @SerializedName("stickDeadzone") val stickDeadzone: Float? = null,
    @SerializedName("rearTouch") val rearTouch: Boolean? = null,
    @SerializedName("profile") val profile: String? = null,
    @SerializedName("pad") val pad: PadSettings? = null,
    @SerializedName("fastForward") val fastForward: Int? = null,
    @SerializedName("debugCapture") val debugCapture: Boolean? = null,
    @SerializedName("consoleNotes") val consoleNotes: Boolean? = null
) {
    fun hasAny(): Boolean {
        return pauseOnBlur != null || showFps != null || scaling != null ||
            stickDeadzone != null || rearTouch != null || profile != null ||
            pad != null || fastForward != null || debugCapture != null || consoleNotes != null
    }
}

fun Settings.effective(patch: SettingsPatch?): Settings {
    val base = normalized()
    if (patch == null) return base
    val patchPad = patch.pad
    return base.copy(
        pauseOnBlur = patch.pauseOnBlur ?: base.pauseOnBlur,
        showFps = patch.showFps ?: base.showFps,
        scaling = patch.scaling?.takeIf { it.isNotEmpty() } ?: base.scaling,
        stickDeadzone = patch.stickDeadzone?.coerceIn(0f, 0.5f) ?: base.stickDeadzone,
        rearTouch = patch.rearTouch ?: base.rearTouch,
        profile = patch.profile?.takeIf { it.isNotEmpty() } ?: base.profile,
        pad = if (patchPad == null) {
            base.pad
        } else {
            base.pad.copy(
                mode = if (patchPad.mode.isNullOrEmpty()) base.pad.mode else patchPad.mode,
                opacity = if (patchPad.opacity == 0f) base.pad.opacity else patchPad.opacity.coerceIn(0f, 1f),
                scale = if (patchPad.scale == 0f) base.pad.scale else patchPad.scale.coerceIn(0.5f, 2.0f),
                vibrate = patchPad.vibrate
            )
        },
        fastForward = patch.fastForward ?: base.fastForward,
        debugCapture = patch.debugCapture ?: base.debugCapture,
        consoleNotes = patch.consoleNotes ?: base.consoleNotes
    )
}

// Settings store: JSON files under the app files dir.
class SettingsStore(private val filesDir: File) {
    private val gson = Gson()

    fun globalFile(): File = File(filesDir, "settings.json")

    fun titleFile(titleId: String): File {
        val dir = File(filesDir, "titles")
        if (!dir.exists()) dir.mkdirs()
        return File(dir, "$titleId.json")
    }

    fun loadGlobal(): Settings {
        val file = globalFile()
        if (!file.exists()) return Settings()
        return try {
            gson.fromJson(file.readText(), Settings::class.java)?.normalized() ?: Settings()
        } catch (e: Exception) {
            Settings()
        }
    }

    fun saveGlobal(settings: Settings) {
        writeTextAtomic(globalFile(), gson.toJson(settings))
    }

    fun loadPatch(titleId: String): SettingsPatch? {
        val file = titleFile(titleId)
        if (!file.exists()) return null
        return try {
            gson.fromJson(file.readText(), SettingsPatch::class.java)
        } catch (e: Exception) {
            null
        }
    }

    fun savePatch(titleId: String, patch: SettingsPatch?) {
        val file = titleFile(titleId)
        if (patch == null || !patch.hasAny()) {
            if (file.exists()) file.delete()
            return
        }
        writeTextAtomic(file, gson.toJson(patch))
    }

    fun toJson(settings: Settings): String = gson.toJson(settings)

    // Persist the edited settings: global save, or a per-title patch diff.
    fun persist(titleId: String?, global: Settings, current: Settings) {
        if (titleId == null) {
            saveGlobal(current)
            return
        }
        val patch = SettingsPatch(
            pauseOnBlur = current.pauseOnBlur.takeIf { it != global.pauseOnBlur },
            showFps = current.showFps.takeIf { it != global.showFps },
            scaling = current.scaling.takeIf { it != global.scaling },
            stickDeadzone = current.stickDeadzone.takeIf { it != global.stickDeadzone },
            rearTouch = current.rearTouch.takeIf { it != global.rearTouch },
            profile = current.profile.takeIf { it != global.profile },
            pad = current.pad.takeIf { it != global.pad },
            fastForward = current.fastForward.takeIf { it != global.fastForward },
            debugCapture = current.debugCapture.takeIf { it != global.debugCapture },
            consoleNotes = current.consoleNotes.takeIf { it != global.consoleNotes }
        )
        savePatch(titleId, patch)
    }
}

// UI-only preferences: kept apart from the engine settings JSON.
data class UiPrefs(
    @SerializedName("libraryView") val libraryView: String = "grid",
    @SerializedName("hudPosition") val hudPosition: String = "topCenter",
    @SerializedName("hudLayout") val hudLayout: String = "horizontal"
)

private val HUD_POSITIONS = setOf("topStart", "topCenter", "topEnd", "bottomStart", "bottomCenter", "bottomEnd")

// Loaded UI prefs after merge: unknown values fall back to defaults.
private fun UiPrefs.normalized(): UiPrefs = copy(
    libraryView = if (libraryView == "grid" || libraryView == "list") libraryView else "grid",
    hudPosition = if (hudPosition in HUD_POSITIONS) hudPosition else "topCenter",
    hudLayout = if (hudLayout == "horizontal" || hudLayout == "vertical") hudLayout else "horizontal"
)

class UiPrefsStore(private val filesDir: File) {
    private val gson = Gson()

    fun load(): UiPrefs {
        val file = File(filesDir, "ui_prefs.json")
        if (!file.exists()) return UiPrefs()
        return try {
            gson.fromJson(file.readText(), UiPrefs::class.java)?.normalized() ?: UiPrefs()
        } catch (e: Exception) {
            UiPrefs()
        }
    }

    fun save(prefs: UiPrefs) {
        writeTextAtomic(File(filesDir, "ui_prefs.json"), gson.toJson(prefs))
    }
}

// Theme choice: preset name, kept apart from engine settings.
class ThemeStore(private val filesDir: File) {
    fun load(): String {
        val file = File(filesDir, "theme.txt")
        if (!file.exists()) return DEFAULT_THEME.name
        val raw = try {
            file.readText().trim()
        } catch (e: Exception) {
            ""
        }
        if (raw.isEmpty()) return DEFAULT_THEME.name
        return themeByName(raw).name
    }

    fun save(name: String) {
        writeTextAtomic(File(filesDir, "theme.txt"), name)
    }
}
