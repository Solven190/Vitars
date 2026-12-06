package org.vitaslop.android.data

import com.google.gson.Gson
import com.google.gson.annotations.SerializedName
import java.io.File

// Settings record: same JSON shape as vitaslop-frontend Settings.
data class PadSettings(
    @SerializedName("mode") val mode: String = "auto",
    @SerializedName("opacity") val opacity: Float = 0.55f,
    @SerializedName("scale") val scale: Float = 1.0f,
    @SerializedName("vibrate") val vibrate: Boolean = true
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
    if (patch == null) return this
    return copy(
        pauseOnBlur = patch.pauseOnBlur ?: pauseOnBlur,
        showFps = patch.showFps ?: showFps,
        scaling = patch.scaling ?: scaling,
        stickDeadzone = patch.stickDeadzone ?: stickDeadzone,
        rearTouch = patch.rearTouch ?: rearTouch,
        profile = patch.profile ?: profile,
        pad = patch.pad ?: pad,
        fastForward = patch.fastForward ?: fastForward,
        debugCapture = patch.debugCapture ?: debugCapture,
        consoleNotes = patch.consoleNotes ?: consoleNotes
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
            gson.fromJson(file.readText(), Settings::class.java) ?: Settings()
        } catch (e: Exception) {
            Settings()
        }
    }

    fun saveGlobal(settings: Settings) {
        globalFile().writeText(gson.toJson(settings))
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
        file.writeText(gson.toJson(patch))
    }

    fun toJson(settings: Settings): String = gson.toJson(settings)
}
