package org.vitars.android.data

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
    @SerializedName("enabled") val enabled: Boolean = true,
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

private val SCALING_VALUES = setOf("fit", "integer", "stretch")
private val ANTI_ALIASING_VALUES = setOf("native", "off", "msaa2x", "msaa4x")
private val ANISOTROPY_VALUES = setOf(1, 2, 4, 8, 16)
private val INTERNAL_RESOLUTION_VALUES = setOf("native", "double")
private val PRESENT_FILTER_VALUES = setOf("sharp-bilinear", "bilinear", "nearest", "fxaa", "fsr")

data class Settings(
    @SerializedName("pauseOnBlur") val pauseOnBlur: Boolean = true,
    @SerializedName("showFps") val showFps: Boolean = false,
    @SerializedName("scaling") val scaling: String = "fit",
    @SerializedName("vulkanPresent") val vulkanPresent: Boolean = true,
    @SerializedName("smp") val smp: Boolean = false,
    @SerializedName("antiAliasing") val antiAliasing: String = "native",
    @SerializedName("textureAnisotropy") val textureAnisotropy: Int = 1,
    @SerializedName("vsync") val vsync: Boolean = true,
    @SerializedName("frameRateLimit") val frameRateLimit: Int = 0,
    @SerializedName("internalResolution") val internalResolution: String = "native",
    @SerializedName("presentFilter") val presentFilter: String = "sharp-bilinear",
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
    antiAliasing = if (antiAliasing in ANTI_ALIASING_VALUES) antiAliasing else "native",
    textureAnisotropy = if (textureAnisotropy in ANISOTROPY_VALUES) textureAnisotropy else 1,
    frameRateLimit = if (frameRateLimit in 10..60) frameRateLimit else 0,
    internalResolution = if (internalResolution in INTERNAL_RESOLUTION_VALUES) internalResolution else "native",
    presentFilter = if (presentFilter in PRESENT_FILTER_VALUES) presentFilter else "sharp-bilinear",
    pad = (pad ?: PadSettings()).normalized(),
    stickDeadzone = stickDeadzone.coerceIn(0f, 0.5f),
    profile = if (profile.isNullOrEmpty()) "default" else profile
)

// Settings store: JSON files under the app files dir.
class SettingsStore(private val filesDir: File) {
    private val gson = Gson()

    fun globalFile(): File = File(filesDir, "settings.json")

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

    fun toJson(settings: Settings): String = gson.toJson(settings)

}

// UI-only preferences: kept apart from the engine settings JSON.
data class UiPrefs(
    @SerializedName("libraryView") val libraryView: String = "grid",
    @SerializedName("hudPosition") val hudPosition: String = "topCenter",
    @SerializedName("hudLayout") val hudLayout: String = "horizontal",
    @SerializedName("language") val language: String = "system"
)

private val LANGUAGES = setOf("system", "en", "ar")

private val HUD_POSITIONS = setOf("topStart", "topCenter", "topEnd", "bottomStart", "bottomCenter", "bottomEnd")

// Loaded UI prefs after merge: unknown values fall back to defaults.
private fun UiPrefs.normalized(): UiPrefs = copy(
    libraryView = if (libraryView == "grid" || libraryView == "list") libraryView else "grid",
    hudPosition = if (hudPosition in HUD_POSITIONS) hudPosition else "topCenter",
    hudLayout = if (hudLayout == "horizontal" || hudLayout == "vertical") hudLayout else "horizontal",
    language = if (language in LANGUAGES) language else "system"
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
