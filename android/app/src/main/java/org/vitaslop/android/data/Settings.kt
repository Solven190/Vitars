package org.vitaslop.android.data

import android.system.Os
import android.system.OsConstants
import android.util.Log
import com.google.gson.Gson
import com.google.gson.JsonParser
import com.google.gson.annotations.SerializedName
import java.io.File
import java.io.IOException

private const val TAG = "SettingsStore"

// One lock for all atomic writes.
private val atomicWriteLock = Any()

// Atomic write: temp file, fsync, rename, directory fsync.
internal fun writeTextAtomic(file: File, text: String) {
    synchronized(atomicWriteLock) {
        val parent = file.parentFile ?: throw IOException("No parent directory for ${file.name}")
        if (!parent.exists()) parent.mkdirs()
        val tmp = File(parent, file.name + ".tmp")
        try {
            tmp.outputStream().use { out ->
                out.write(text.toByteArray(Charsets.UTF_8))
                out.flush()
                out.fd.sync()
            }
        } catch (e: IOException) {
            tmp.delete()
            throw e
        }
        if (!tmp.renameTo(file)) {
            tmp.delete()
            throw IOException("Failed to replace ${file.name}")
        }
        syncDirectory(parent)
    }
}

// Directory fsync: makes the rename durable.
private fun syncDirectory(dir: File) {
    try {
        val fd = Os.open(dir.absolutePath, OsConstants.O_RDONLY, 0)
        try {
            Os.fsync(fd)
        } finally {
            Os.close(fd)
        }
    } catch (e: Exception) {
        Log.w(TAG, "Failed to sync directory ${dir.name}", e)
    }
}

// Backup file left by older installs.
private fun backupFile(file: File): File = File(file.parentFile, file.name + ".bak")

// Read candidates: main file first, then the backup.
private fun readTextCandidates(file: File): List<String> {
    val out = mutableListOf<String>()
    try {
        if (file.exists()) out.add(file.readText())
    } catch (e: Exception) {
        Log.w(TAG, "Failed to read ${file.name}", e)
    }
    val backup = backupFile(file)
    try {
        if (backup.exists()) {
            val text = backup.readText()
            if (text !in out) out.add(text)
        }
    } catch (e: Exception) {
        Log.w(TAG, "Failed to read ${backup.name}", e)
    }
    return out
}

// Settings record: same JSON shape as the frontend Settings.
data class PadSettings(
    @SerializedName("opacity") val opacity: Float = 0.55f,
    @SerializedName("scale") val scale: Float = 1.0f,
    @SerializedName("vibrate") val vibrate: Boolean = true
)

// Pad values after load: ranges clamped.
private fun PadSettings.normalized(): PadSettings = copy(
    opacity = if (opacity == 0f) 0.55f else opacity.coerceIn(0f, 1f),
    scale = if (scale == 0f) 1.0f else scale.coerceIn(0.5f, 2.0f),
    vibrate = vibrate
)

// Per-title pad patch: only changed fields are kept, null means use global.
data class PadSettingsPatch(
    @SerializedName("opacity") val opacity: Float? = null,
    @SerializedName("scale") val scale: Float? = null,
    @SerializedName("vibrate") val vibrate: Boolean? = null
) {
    fun hasAny(): Boolean = opacity != null || scale != null || vibrate != null
}

private val SCALING_VALUES = setOf("fit", "integer", "stretch")

data class Settings(
    @SerializedName("pauseOnBlur") val pauseOnBlur: Boolean = true,
    @SerializedName("showFps") val showFps: Boolean = false,
    @SerializedName("scaling") val scaling: String = "fit",
    @SerializedName("lockLandscape") val lockLandscape: Boolean = true,
    @SerializedName("pad") val pad: PadSettings = PadSettings(),
    @SerializedName("stickDeadzone") val stickDeadzone: Float = 0.14f,
    @SerializedName("rearTouch") val rearTouch: Boolean = false,
    @SerializedName("motion") val motion: Boolean = true,
    @SerializedName("profile") val profile: String = "default",
    @SerializedName("fastForward") val fastForward: Int = 0,
    @SerializedName("debugCapture") val debugCapture: Boolean = false,
    @SerializedName("consoleNotes") val consoleNotes: Boolean = false
)

// Loaded settings after merge: unknown values fall back, ranges clamped.
private fun Settings.normalized(): Settings = copy(
    scaling = if (scaling in SCALING_VALUES) scaling else "fit",
    pad = (pad ?: PadSettings()).normalized(),
    stickDeadzone = stickDeadzone.coerceIn(0f, 0.5f),
    profile = if (profile.isNullOrEmpty()) "default" else profile
)

// Per-title patch: only changed keys are kept, null means use global.
data class SettingsPatch(
    @SerializedName("pauseOnBlur") val pauseOnBlur: Boolean? = null,
    @SerializedName("showFps") val showFps: Boolean? = null,
    @SerializedName("scaling") val scaling: String? = null,
    @SerializedName("lockLandscape") val lockLandscape: Boolean? = null,
    @SerializedName("stickDeadzone") val stickDeadzone: Float? = null,
    @SerializedName("rearTouch") val rearTouch: Boolean? = null,
    @SerializedName("motion") val motion: Boolean? = null,
    @SerializedName("profile") val profile: String? = null,
    @SerializedName("pad") val pad: PadSettingsPatch? = null,
    @SerializedName("fastForward") val fastForward: Int? = null,
    @SerializedName("debugCapture") val debugCapture: Boolean? = null,
    @SerializedName("consoleNotes") val consoleNotes: Boolean? = null
) {
    fun hasAny(): Boolean {
        return pauseOnBlur != null || showFps != null || scaling != null || lockLandscape != null ||
            stickDeadzone != null || rearTouch != null || motion != null || profile != null ||
            pad?.hasAny() == true || fastForward != null || debugCapture != null || consoleNotes != null
    }
}

fun Settings.effective(patch: SettingsPatch?): Settings {
    val base = normalized()
    if (patch == null) return base
    val patchPad = patch.pad
    return base.copy(
        pauseOnBlur = patch.pauseOnBlur ?: base.pauseOnBlur,
        showFps = patch.showFps ?: base.showFps,
        scaling = patch.scaling?.takeIf { it in SCALING_VALUES } ?: base.scaling,
        lockLandscape = patch.lockLandscape ?: base.lockLandscape,
        stickDeadzone = patch.stickDeadzone?.coerceIn(0f, 0.5f) ?: base.stickDeadzone,
        rearTouch = patch.rearTouch ?: base.rearTouch,
        motion = patch.motion ?: base.motion,
        profile = patch.profile?.takeIf { it.isNotEmpty() } ?: base.profile,
        pad = if (patchPad == null) {
            base.pad
        } else {
            base.pad.copy(
                opacity = patchPad.opacity?.coerceIn(0f, 1f) ?: base.pad.opacity,
                scale = patchPad.scale?.coerceIn(0.5f, 2.0f) ?: base.pad.scale,
                vibrate = patchPad.vibrate ?: base.pad.vibrate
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
        for (text in readTextCandidates(globalFile())) {
            try {
                val merged = gson.toJsonTree(Settings()).asJsonObject
                val parsed = JsonParser.parseString(text)
                if (!parsed.isJsonObject) continue
                for ((key, value) in parsed.asJsonObject.entrySet()) {
                    val defaultValue = merged.get(key)
                    if (key == "pad" && value.isJsonObject && defaultValue?.isJsonObject == true) {
                        val pad = defaultValue.asJsonObject
                        for ((padKey, padValue) in value.asJsonObject.entrySet()) {
                            pad.add(padKey, padValue)
                        }
                        merged.add(key, pad)
                    } else {
                        merged.add(key, value)
                    }
                }
                gson.fromJson(merged, Settings::class.java)?.normalized()?.let { return it }
            } catch (e: Exception) {
                Log.w(TAG, "Failed to parse settings.json", e)
            }
        }
        return Settings()
    }

    fun saveGlobal(settings: Settings) {
        writeTextAtomic(globalFile(), gson.toJson(settings))
    }

    fun loadPatch(titleId: String): SettingsPatch? {
        for (text in readTextCandidates(titleFile(titleId))) {
            try {
                gson.fromJson(text, SettingsPatch::class.java)?.let { return it }
            } catch (e: Exception) {
                Log.w(TAG, "Failed to parse patch for $titleId", e)
            }
        }
        return null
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
            lockLandscape = current.lockLandscape.takeIf { it != global.lockLandscape },
            stickDeadzone = current.stickDeadzone.takeIf { it != global.stickDeadzone },
            rearTouch = current.rearTouch.takeIf { it != global.rearTouch },
            motion = current.motion.takeIf { it != global.motion },
            profile = current.profile.takeIf { it != global.profile },
            pad = PadSettingsPatch(
                opacity = current.pad.opacity.takeIf { it != global.pad.opacity },
                scale = current.pad.scale.takeIf { it != global.pad.scale },
                vibrate = current.pad.vibrate.takeIf { it != global.pad.vibrate }
            ).takeIf { it.hasAny() },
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
    @SerializedName("hudLayout") val hudLayout: String = "horizontal",
    @SerializedName("welcomeSeen") val welcomeSeen: Boolean = false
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
        for (text in readTextCandidates(file)) {
            try {
                gson.fromJson(text, UiPrefs::class.java)?.normalized()?.let { return it }
            } catch (e: Exception) {
                Log.w(TAG, "Failed to parse ui_prefs.json", e)
            }
        }
        return UiPrefs()
    }

    fun save(prefs: UiPrefs) {
        writeTextAtomic(File(filesDir, "ui_prefs.json"), gson.toJson(prefs))
    }
}

// Theme choice: preset name, kept apart from engine settings.
class ThemeStore(private val filesDir: File) {
    fun load(): String {
        val file = File(filesDir, "theme.txt")
        for (text in readTextCandidates(file)) {
            val raw = text.trim()
            if (raw.isNotEmpty()) return raw
        }
        return ""
    }

    fun save(name: String) {
        writeTextAtomic(File(filesDir, "theme.txt"), name)
    }
}
