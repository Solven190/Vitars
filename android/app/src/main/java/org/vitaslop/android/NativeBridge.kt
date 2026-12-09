package org.vitaslop.android

import android.view.Surface
import java.util.concurrent.atomic.AtomicLong

/**
 * JNI bridge to the Rust engine (`projects/vitaslop-android`, cdylib
 * `vitaslop_android`). Every function name here must match a
 * `Java_org_vitaslop_android_NativeBridge_*` export in Rust exactly.
 *
 * Threading: call [nativeBoot] once, then [nativeRunFrames] and
 * [nativePresent] from one render thread. [nativeSetCtrl],
 * [nativeSetTouch] and the `nativeIme*` calls may be called from any thread.
 */
object NativeBridge {

    /** AudioTrack rate and channel count; the Rust sink resamples to this. */
    const val SAMPLE_RATE = 48000
    const val CHANNEL_COUNT = 2

    private val bootTokens = AtomicLong(0)

    /** Fresh token claimed by [nativeBoot] and required by [nativeShutdown]. */
    fun nextBootToken(): Long = bootTokens.incrementAndGet()

    /** True once the native library loaded; false when load failed. */
    var libraryLoaded = false
        private set

    init {
        try {
            System.loadLibrary("vitaslop_android")
            libraryLoaded = true
        } catch (t: Throwable) {
            libraryLoaded = false
        }
    }

    /** Store dirs and version, arm the base knobs. Call once at startup. */
    external fun nativeInit(filesDir: String, cacheDir: String, version: String): Boolean

    /**
     * Boot a title from its extracted directory.
     * @param gameDir extracted title dir the Rust side can read directly
     * @param settingsJson global settings JSON (same schema as the desktop shell)
     * @param saveRoot app-private dir holding `<titleId>/gamedata.zip`
     */
    external fun nativeBoot(gameDir: String, settingsJson: String, saveRoot: String, token: Long): Boolean

    /**
     * Run the guest for up to [maxFrames] display frames.
     * Returns 0 frames reached, 1 finished, 2 error, 3 deadlock, 4 round limit.
     * A `sceAppMgrLoadExec` request reboots the new title in place and also returns 0.
     */
    external fun nativeRunFrames(maxFrames: Long, maxRounds: Long): Int

    /** Present the newest guest frame to [surface] at [width] x [height]. */
    external fun nativePresent(surface: Surface, width: Int, height: Int): Boolean

    /** Pad frame: [buttons] is the SceCtrlButtons bitmask, sticks 0..255. */
    external fun nativeSetCtrl(buttons: Int, lx: Int, ly: Int, rx: Int, ry: Int)

    /**
     * Touch frame for a panel ([port] 0 front, 1 back): flat
     * `[id, x, y, force]` quads in panel coordinates
     * (front 1920x1088, back 1920x890), at most 8 points.
     */
    external fun nativeSetTouch(port: Int, points: IntArray)

    /** Motion sample in Vita axes: accel g, gyro rad/s, quaternion x/y/z/w. */
    external fun nativeSetMotion(ax: Float, ay: Float, az: Float, gx: Float, gy: Float, gz: Float, qx: Float, qy: Float, qz: Float, qw: Float)

    /**
     * Guest on-screen keyboard (SceIme) session: 0 when closed, otherwise a
     * generation that changes each time the guest opens it again. Polled by
     * the player loop; the value is refreshed after every guest run chunk.
     */
    external fun nativeImeGeneration(): Int

    /**
     * Submit [text] to the guest keyboard session [generation] as the whole
     * entry: any text the guest already holds is cleared first, then the
     * text and Enter are queued for its next `sceImeUpdate`. Dropped when
     * that session is no longer the open one.
     */
    external fun nativeImeSubmit(generation: Int, text: String)

    /**
     * Cancel guest text entry for session [generation]: queues Escape
     * (`PRESS_CLOSE`) for the guest.
     */
    external fun nativeImeCancel(generation: Int)

    /** Open save-data slot list as JSON, empty while none is waiting. */
    external fun nativeSaveDataDialogRequest(): String

    /** Select [slotId] for save-data dialog [generation], or cancel with -1. */
    external fun nativeSaveDataDialogAnswer(generation: Int, slotId: Int)

    /** Pause the guest and flush saves. [epoch] is the [nativeBoot] token. */
    external fun nativePause(epoch: Long)

    /** Resume the guest after a pause. [epoch] is the [nativeBoot] token. */
    external fun nativeResume(epoch: Long)

    /** Set one overridable knob; false when the name is not overridable. */
    external fun nativeSetKnob(name: String, value: String): Boolean

    /**
     * Pull up to [maxSamples] interleaved PCM samples into [out] for the
     * AudioTrack. Returns the sample count written, 0 when the ring is empty.
     */
    external fun nativePollAudio(out: ShortArray, maxSamples: Int): Int

    /**
     * Drop the scheduler and renderer, flush saves, release the surface.
     * [epoch] is the token passed to [nativeBoot]; any other token is
     * ignored, so a delayed shutdown cannot kill a newer title.
     */
    external fun nativeShutdown(epoch: Long)

    /** Build stamp for Diagnostics. */
    external fun nativeVersion(): String

    /** Adapter, frame count and audio drops for Diagnostics. */
    external fun nativeEngineInfo(): String

    /** Last recorded bridge error, empty when there is none. */
    external fun nativeLastError(): String

    /**
     * Import a title into the library: [sourcePath] is a picked folder,
     * .pkg, .zip or .vpk staged under the app files dir; [workBinPath] is
     * the licence path for a .pkg, empty otherwise; [libraryRoot] is the
     * library dir. Returns JSON {"titleId","title","appVersion","bytes"}
     * on success, empty string on failure (see [nativeLastError]).
     */
    external fun nativeImport(sourcePath: String, workBinPath: String, libraryRoot: String): String

    /** Import addon, update or repatch content for [titleId]. */
    external fun nativeImportContent(
        sourcePath: String,
        workBinPath: String,
        filesRoot: String,
        titleId: String,
        kind: String,
        sourceName: String
    ): String

    /** Ask the running import to stop at its next chunk. */
    external fun nativeCancelImport()

    /** Clear a cancellation left by a previous import attempt. */
    external fun nativeClearImportCancel()

    /** Import progress as JSON {"stage","done","total","active"}. */
    external fun nativeImportProgress(): String

    external fun nativeSetCaptureAvailability(front: Boolean, back: Boolean, mic: Boolean)
    external fun nativePollCaptureRequest(out: LongArray)
    external fun nativePushCameraFrame(device: Int, gen: Long, width: Int, height: Int, rgba: ByteArray)
    external fun nativePushMic(gen: Long, samples: ShortArray, count: Int)
    external fun nativeReportCaptureState(kind: Int, gen: Long, state: Int)
    external fun nativeSetPower(percent: Int, charging: Boolean, online: Boolean, present: Boolean, tempTenths: Int, voltageMv: Int)
    external fun nativeSetNetwork(connected: Boolean, wifi: Boolean, ip: Int)
    external fun nativePollPhotoExport(): ByteArray?
    external fun nativePollScreenshotExport(): ByteArray?
    external fun nativeReportCaptureOutcome(token: Long, success: Boolean)
    external fun nativeClaimCapture(token: Long): Boolean
    external fun nativeReleaseCaptureClaim(token: Long)
}
