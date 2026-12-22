package org.vitars.android.ui

import android.Manifest
import android.content.Context
import android.content.pm.PackageManager
import android.content.res.Configuration
import android.hardware.Sensor
import android.hardware.SensorEvent
import android.hardware.SensorEventListener
import android.hardware.SensorManager
import android.hardware.input.InputManager
import android.view.InputDevice
import android.view.KeyEvent
import android.view.MotionEvent
import android.view.Surface
import android.media.AudioAttributes
import android.media.AudioFocusRequest
import android.media.AudioFormat
import android.media.AudioManager
import android.media.AudioTrack
import android.view.SurfaceHolder
import android.view.SurfaceView
import androidx.activity.ComponentActivity
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.verticalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.Pause
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.TextField
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.key
import androidx.compose.runtime.rememberUpdatedState
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.alpha
import androidx.compose.ui.focus.FocusRequester
import androidx.compose.ui.focus.focusRequester
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.input.pointer.changedToUp
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.platform.LocalConfiguration
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.ui.viewinterop.AndroidView
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.LifecycleEventObserver
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.delay
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.withTimeoutOrNull
import org.json.JSONObject
import org.vitars.android.BuildConfig
import org.vitars.android.CaptureController
import org.vitars.android.NativeBridge
import org.vitars.android.PhysicalInput
import org.vitars.android.R
import org.vitars.android.data.LibraryStore
import org.vitars.android.data.SettingsStore
import org.vitars.android.data.TitleInfo
import org.vitars.android.data.UiPrefsStore
import org.vitars.android.ui.theme.GlassSurface
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicLong
import java.util.concurrent.atomic.AtomicReference
import kotlin.math.roundToInt

// Round-limit message set by the native side.
private const val ROUND_LIMIT_ERROR = "guest round limit"

// Frame loop round budget.
private const val RUN_FRAMES_ROUND_BUDGET = 60_000_000L
private const val PRESENT_FAILURE_LIMIT = 30
private const val SHUTDOWN_JOIN_TIMEOUT_MS = 2000L
private const val GUEST_DISPLAY_WIDTH = 960
private const val GUEST_DISPLAY_HEIGHT = 544
private const val FRONT_PANEL_WIDTH = 1920
private const val FRONT_PANEL_HEIGHT = 1088
private const val REAR_PANEL_HEIGHT = 890
private const val MAX_TOUCH_POINTS = 8
private const val AUDIO_DUCK_GAIN = 0.2f
private const val AUDIO_MIN_BUFFER_BYTES = 8192

// Player: full-screen game surface + render loop + AudioTrack + touch pad + game menu.
@Composable
fun PlayerScreen(
    title: TitleInfo,
    library: LibraryStore,
    settingsStore: SettingsStore,
    uiPrefsStore: UiPrefsStore,
    onQuit: () -> Unit
) {
    val context = LocalContext.current
    var bootToken by remember { mutableStateOf(0L) }
    var booted by remember { mutableStateOf(false) }
    var error by remember { mutableStateOf("") }
    var finished by remember { mutableStateOf(false) }
    var paused by remember { mutableStateOf(false) }
    var autoPaused by remember { mutableStateOf(false) }
    var showMenu by remember { mutableStateOf(false) }
    var fps by remember { mutableStateOf(0) }
    var frameTimeMs by remember { mutableStateOf(0) }
    var menuPaused by remember { mutableStateOf(false) }
    // Guest keyboard session: 0 closed, else its generation (see NativeBridge).
    var imeGeneration by remember { mutableStateOf(0) }
    var imeDismissedGeneration by remember { mutableStateOf(0) }
    var saveDialogJson by remember { mutableStateOf("") }
    var saveDialogDismissedGeneration by remember { mutableStateOf(0) }
    val surfaceViewRef = remember { AtomicReference<SurfaceView?>(null) }
    val surfaceReadyRef = remember { AtomicBoolean(false) }
    val presentFailuresRef = remember { AtomicInteger(0) }
    val capture = remember { CaptureController(context) }
    val cameraAskedGen = remember { AtomicLong(Long.MIN_VALUE) }
    val micAskedGen = remember { AtomicLong(Long.MIN_VALUE) }
    val cameraWasGranted = remember { AtomicBoolean(false) }
    val micWasGranted = remember { AtomicBoolean(false) }
    val cameraAwaiting = remember { AtomicBoolean(false) }
    val micAwaiting = remember { AtomicBoolean(false) }
    val cameraPendingGen = remember { AtomicLong(0) }
    val micPendingGen = remember { AtomicLong(0) }
    var foreground by remember { mutableStateOf(true) }
    val cameraPermission = rememberLauncherForActivityResult(ActivityResultContracts.RequestPermission()) { grantedResult ->
        cameraAwaiting.set(false)
        if (!grantedResult) {
            capture.stopCamera()
            capture.reportCameraDenied(cameraPendingGen.get())
        }
    }
    val micPermission = rememberLauncherForActivityResult(ActivityResultContracts.RequestPermission()) { grantedResult ->
        micAwaiting.set(false)
        if (!grantedResult) {
            capture.stopMic()
            capture.reportMicDenied(micPendingGen.get())
        }
    }
    fun granted(permission: String) =
        context.checkSelfPermission(permission) == PackageManager.PERMISSION_GRANTED
    fun drainExports() {
        if (!NativeBridge.libraryLoaded) return
        fun leLong(bytes: ByteArray, offset: Int): Long {
            var value = 0L
            for (i in 0 until 8) value = value or ((bytes[offset + i].toLong() and 0xFF) shl (8 * i))
            return value
        }
        fun leInt(bytes: ByteArray, offset: Int): Int {
            var value = 0
            for (i in 0 until 4) value = value or ((bytes[offset + i].toInt() and 0xFF) shl (8 * i))
            return value
        }
        fun strictUtf8(bytes: ByteArray, offset: Int, length: Int): String =
            Charsets.UTF_8.newDecoder()
                .onMalformedInput(java.nio.charset.CodingErrorAction.REPORT)
                .onUnmappableCharacter(java.nio.charset.CodingErrorAction.REPORT)
                .decode(java.nio.ByteBuffer.wrap(bytes, offset, length))
                .toString()
        fun ackMalformed(token: Long) {
            if (token != 0L) NativeBridge.nativeReportCaptureOutcome(token, false)
        }
        while (true) {
            val photo = NativeBridge.nativePollPhotoExport() ?: break
            var token = 0L
            try {
                if (photo.size < 10) {
                    if (photo.size >= 8) ackMalformed(leLong(photo, 0))
                    continue
                }
                token = leLong(photo, 0)
                val nameLen = photo[8].toInt() and 0xFF
                if (token == 0L || nameLen == 0 || photo.size <= 9 + nameLen) {
                    ackMalformed(token)
                    continue
                }
                val name = strictUtf8(photo, 9, nameLen)
                val bytes = photo.copyOfRange(9 + nameLen, photo.size)
                val jpeg = bytes.size >= 3 &&
                    bytes[0] == 0xFF.toByte() && bytes[1] == 0xD8.toByte() && bytes[2] == 0xFF.toByte()
                val png = bytes.size >= 8 &&
                    bytes[0] == 0x89.toByte() && bytes[1] == 0x50.toByte() &&
                    bytes[2] == 0x4E.toByte() && bytes[3] == 0x47.toByte() &&
                    bytes[4] == 0x0D.toByte() && bytes[5] == 0x0A.toByte() &&
                    bytes[6] == 0x1A.toByte() && bytes[7] == 0x0A.toByte()
                if (name.isBlank() || name.contains('/') || name.contains('\\') || (!jpeg && !png)) {
                    ackMalformed(token)
                    continue
                }
                capture.saveToGallery(
                    if (png) name.replace(".jpg", ".png") else name.replace(".png", ".jpg"),
                    if (png) "image/png" else "image/jpeg",
                    bytes,
                    token
                )
            } catch (e: Exception) {
                ackMalformed(token)
            }
        }
        while (true) {
            val shot = NativeBridge.nativePollScreenshotExport() ?: break
            var token = 0L
            try {
                if (shot.size < 17) {
                    if (shot.size >= 8) ackMalformed(leLong(shot, 0))
                    continue
                }
                token = leLong(shot, 0)
                if (token == 0L || (shot[8].toInt() != 0 && shot[8].toInt() != 1)) {
                    ackMalformed(token)
                    continue
                }
                val notification = shot[8].toInt() != 0
                val overlayX = leInt(shot, 9)
                val overlayY = leInt(shot, 13)
                var offset = 17
                val texts = ArrayList<String>()
                var malformed = false
                repeat(3) {
                    if (offset + 2 > shot.size) {
                        malformed = true
                    } else {
                        val len = (shot[offset].toInt() and 0xFF) or ((shot[offset + 1].toInt() and 0xFF) shl 8)
                        offset += 2
                        if (offset + len > shot.size) {
                            malformed = true
                        } else {
                            texts.add(strictUtf8(shot, offset, len))
                            offset += len
                        }
                    }
                }
                if (malformed || texts.size != 3) {
                    ackMalformed(token)
                } else {
                    capture.screenshot(
                        surfaceViewRef.get(),
                        token,
                        notification,
                        shot.copyOfRange(offset, shot.size),
                        overlayX,
                        overlayY,
                        texts[0],
                        texts[1],
                        texts[2]
                    )
                }
            } catch (e: Exception) {
                ackMalformed(token)
            }
        }
        capture.drainPending(surfaceViewRef.get())
    }
    LaunchedEffect(Unit) {
        val request = LongArray(8)
        var tick = 0
        while (isActive) {
            if (NativeBridge.libraryLoaded) {
                NativeBridge.nativePollCaptureRequest(request)
                val captureLive = booted && foreground && !paused && !autoPaused
                if (captureLive && request[4] != 0L && request[1] >= 0) {
                    if (granted(Manifest.permission.CAMERA)) {
                        cameraWasGranted.set(true)
                        capture.startCamera(
                            request[1].toInt(), request[0], request[2].toInt(),
                            request[3].toInt(), request[7].toInt()
                        )
                    } else {
                        capture.stopCamera()
                        val revoked = cameraWasGranted.getAndSet(false)
                        if (!cameraAwaiting.get() && (revoked || cameraAskedGen.get() != request[0])) {
                            cameraAskedGen.set(request[0])
                            cameraPendingGen.set(request[0])
                            cameraAwaiting.set(true)
                            try {
                                cameraPermission.launch(Manifest.permission.CAMERA)
                            } catch (e: Exception) {
                                cameraAwaiting.set(false)
                                capture.reportCameraDenied(request[0])
                            }
                        } else if (!cameraAwaiting.get()) {
                            capture.reportCameraDenied(request[0])
                        }
                    }
                } else {
                    capture.stopCamera()
                    if (request[4] != 0L && request[1] >= 0) {
                        capture.reportCameraStopped(request[0])
                    }
                }
                if (captureLive && request[6] > 0) {
                    if (granted(Manifest.permission.RECORD_AUDIO)) {
                        micWasGranted.set(true)
                        capture.startMic(request[5], request[6].toInt())
                    } else {
                        capture.stopMic()
                        val revoked = micWasGranted.getAndSet(false)
                        if (!micAwaiting.get() && (revoked || micAskedGen.get() != request[5])) {
                            micAskedGen.set(request[5])
                            micPendingGen.set(request[5])
                            micAwaiting.set(true)
                            try {
                                micPermission.launch(Manifest.permission.RECORD_AUDIO)
                            } catch (e: Exception) {
                                micAwaiting.set(false)
                                capture.reportMicDenied(request[5])
                            }
                        } else if (!micAwaiting.get()) {
                            capture.reportMicDenied(request[5])
                        }
                    }
                } else {
                    capture.stopMic()
                    if (request[6] > 0) {
                        capture.reportMicStopped(request[5])
                    }
                }
                drainExports()
                if (tick % 10 == 0) {
                    capture.publishPower()
                    capture.publishNetwork()
                }
                if (tick % 50 == 0) {
                    capture.publishAvailability()
                }
                tick++
            }
            delay(100)
        }
    }
    DisposableEffect(Unit) {
        onDispose {
            drainExports()
            capture.stopAll()
        }
    }
    val activeTouch = remember { mutableMapOf<Int, TouchPoint>() }
    var settings by remember { mutableStateOf(settingsStore.loadGlobal()) }
    val frozenScaling = remember(title.titleId) { settings.scaling }
    val frozenFrameRateLimit = remember(title.titleId) { settings.frameRateLimit }
    var uiPrefs by remember { mutableStateOf(uiPrefsStore.load()) }
    val touchCtrlRef = remember { AtomicReference(CtrlState()) }
    val physicalKeysRef = remember { AtomicReference<Map<Int, Set<Int>>>(emptyMap()) }
    val physicalAxesRef = remember { AtomicReference<Map<Int, CtrlState>>(emptyMap()) }
    val lastAxisDeviceRef = remember { AtomicReference<Int?>(null) }
    var rearHeld by remember { mutableStateOf(false) }
    val lastRawMotionQuatRef = remember { AtomicReference(floatArrayOf(0f, 0f, 0f, 1f)) }
    fun rotatedMotionQuat(raw: FloatArray, rotation: Int): FloatArray {
        val angle = when (rotation) {
            Surface.ROTATION_90 -> -1.5707964f
            Surface.ROTATION_180 -> 3.1415927f
            Surface.ROTATION_270 -> 1.5707964f
            else -> 0f
        }
        val s = kotlin.math.sin(angle / 2f)
        val c = kotlin.math.cos(angle / 2f)
        return floatArrayOf(
            raw[0] * c + raw[1] * s,
            -raw[0] * s + raw[1] * c,
            raw[2] * c + raw[3] * s,
            -raw[2] * s + raw[3] * c
        )
    }
    @Suppress("DEPRECATION")
    fun sendNeutralMotion() {
        if (!NativeBridge.libraryLoaded) return
        val rotation = (context as? android.app.Activity)?.windowManager?.defaultDisplay?.rotation ?: Surface.ROTATION_0
        val q = rotatedMotionQuat(lastRawMotionQuatRef.get(), rotation)
        NativeBridge.nativeSetMotion(0f, 0f, 1f, 0f, 0f, 0f, q[0], q[1], q[2], q[3])
    }
    var inputResetGeneration by remember { mutableStateOf(0) }
    val rearHeldState = rememberUpdatedState(rearHeld)
    val rearTouchState = rememberUpdatedState(settings.rearTouch)
    fun publishCtrl() {
        if (!NativeBridge.libraryLoaded) return
        val t = touchCtrlRef.get()
        val keyButtons = physicalKeysRef.get().values.flatten().fold(0) { acc, code -> acc or vitaButtonForKey(code) }
        val axes = physicalAxesRef.get()
        val axisButtons = axes.values.fold(0) { acc, state -> acc or state.buttons }
        val p = lastAxisDeviceRef.get()?.let { axes[it] } ?: CtrlState()
        NativeBridge.nativeSetCtrl(
            keyButtons or axisButtons or t.buttons,
            if (p.lx != 128 || p.ly != 128) p.lx else t.lx,
            if (p.lx != 128 || p.ly != 128) p.ly else t.ly,
            if (p.rx != 128 || p.ry != 128) p.rx else t.rx,
            if (p.rx != 128 || p.ry != 128) p.ry else t.ry
        )
    }
    fun clearPhysicalInput() {
        physicalKeysRef.set(emptyMap()); physicalAxesRef.set(emptyMap()); lastAxisDeviceRef.set(null)
    }
    fun resetInput() {
        touchCtrlRef.set(CtrlState()); clearPhysicalInput(); rearHeld = false; inputResetGeneration++
        activeTouch.clear()
        if (!NativeBridge.libraryLoaded) return
        NativeBridge.nativeSetCtrl(0, 128, 128, 128, 128)
        NativeBridge.nativeSetTouch(0, IntArray(0))
        NativeBridge.nativeSetTouch(1, IntArray(0))
    }
    val audioAttributes = remember {
        AudioAttributes.Builder()
            .setUsage(AudioAttributes.USAGE_GAME)
            .setContentType(AudioAttributes.CONTENT_TYPE_MUSIC)
            .build()
    }
    val audioManager = remember {
        context.getSystemService(Context.AUDIO_SERVICE) as? AudioManager
    }
    // Focus gain: muted until granted, ducked for a transient duck request.
    val focusGain = remember { AtomicReference(0f) }
    val focusRequested = remember { AtomicBoolean(false) }
    val focusDelayed = remember { AtomicBoolean(false) }
    val focusRequest = remember {
        AudioFocusRequest.Builder(AudioManager.AUDIOFOCUS_GAIN)
            .setAudioAttributes(audioAttributes)
            .setAcceptsDelayedFocusGain(true)
            .setOnAudioFocusChangeListener { focusChange ->
                focusDelayed.set(false)
                focusGain.set(
                    when (focusChange) {
                        AudioManager.AUDIOFOCUS_GAIN -> 1f
                        AudioManager.AUDIOFOCUS_LOSS_TRANSIENT_CAN_DUCK -> AUDIO_DUCK_GAIN
                        else -> 0f
                    }
                )
            }
            .build()
    }
    fun requestAudioFocus() {
        focusRequested.set(true)
        val manager = audioManager
        if (manager == null) {
            focusDelayed.set(false)
            focusGain.set(1f)
            return
        }
        when (manager.requestAudioFocus(focusRequest)) {
            AudioManager.AUDIOFOCUS_REQUEST_GRANTED -> {
                focusDelayed.set(false)
                focusGain.set(1f)
            }
            AudioManager.AUDIOFOCUS_REQUEST_DELAYED -> {
                focusDelayed.set(true)
                focusGain.set(0f)
            }
            else -> {
                focusDelayed.set(false)
                focusGain.set(0f)
            }
        }
    }
    fun retryAudioFocus() {
        if (focusRequested.get() && !focusDelayed.get() && focusGain.get() == 0f) {
            requestAudioFocus()
        }
    }
    val track = remember(title.titleId) {
        val minBufferBytes = AudioTrack.getMinBufferSize(
            NativeBridge.SAMPLE_RATE,
            AudioFormat.CHANNEL_OUT_STEREO,
            AudioFormat.ENCODING_PCM_16BIT
        )
        AudioTrack.Builder()
            .setAudioAttributes(audioAttributes)
            .setAudioFormat(AudioFormat.Builder().setEncoding(AudioFormat.ENCODING_PCM_16BIT).setSampleRate(NativeBridge.SAMPLE_RATE).setChannelMask(AudioFormat.CHANNEL_OUT_STEREO).build())
            .setTransferMode(AudioTrack.MODE_STREAM)
            .setBufferSizeInBytes(maxOf(minBufferBytes * 4, AUDIO_MIN_BUFFER_BYTES))
            .build()
    }

    // Lifecycle pause: backgrounding auto-pauses when the setting is on.
    val lifecycle = (context as? ComponentActivity)?.lifecycle
    val autoPauseActive = remember { AtomicBoolean(false) }
    DisposableEffect(lifecycle, settings.pauseOnBlur) {
        if (lifecycle == null) return@DisposableEffect onDispose {}
        val observer = LifecycleEventObserver { _, event ->
            when (event) {
                Lifecycle.Event.ON_PAUSE -> { foreground = false; capture.stopCamera(); capture.stopMic(); resetInput(); if (settings.pauseOnBlur) {
                    autoPaused = true
                    if (booted) {
                        NativeBridge.nativePause(bootToken)
                        autoPauseActive.set(true)
                    } }
                }
                Lifecycle.Event.ON_RESUME -> {
                    foreground = true
                    autoPaused = false
                    retryAudioFocus()
                    if (autoPauseActive.getAndSet(false) && booted && !paused) {
                        NativeBridge.nativeResume(bootToken)
                    }
                }
                else -> {}
            }
        }
        lifecycle.addObserver(observer)
        onDispose { lifecycle.removeObserver(observer) }
    }

    DisposableEffect(title.titleId) {
        if (!focusRequested.get()) requestAudioFocus()
        track.setVolume(focusGain.get())
        track.play()
        val running = AtomicBoolean(true)
        val token = NativeBridge.nextBootToken()
        bootToken = token
        val job = CoroutineScope(Dispatchers.Default).launch {
            try {
                if (!NativeBridge.libraryLoaded) {
                    error = context.getString(R.string.boot_failed)
                    return@launch
                }
                val version = BuildConfig.VERSION_NAME + "-" + BuildConfig.VERSION_CODE + "-" + BuildConfig.BUILD_ID
                val okInit = NativeBridge.nativeInit(context.filesDir.absolutePath, context.cacheDir.absolutePath, version)
                if (!okInit) {
                    error = NativeBridge.nativeLastError()
                    return@launch
                }
                capture.publishAvailability()
                capture.publishPower()
                capture.publishNetwork()
                val okBoot = NativeBridge.nativeBoot(library.gameDir(title.titleId).absolutePath, settingsStore.toJson(settings), library.saveRoot().absolutePath, token)
                if (!okBoot) {
                    error = NativeBridge.nativeLastError().ifEmpty { context.getString(R.string.boot_failed) }
                    return@launch
                }
                booted = true
                val pcm = ShortArray(4096)
                // Samples the track could not take yet, kept for the
                // next loop instead of blocking this thread on write:
                // a full 4096-short poll is ~42 ms of audio, and the
                // blocking write stalled the guest/present loop for it.
                var pendingPcm = ShortArray(0)
                var pendingOffset = 0
                var frames = 0
                var last = System.currentTimeMillis()
                var trackPaused = false
                var appliedFocusGain = -1f
                var lastPresentTime = 0L
                // Frame rate limit: frozen at start, 0 is Auto.
                val frameIntervalNs = if (frozenFrameRateLimit in 10..60) {
                    1_000_000_000L / frozenFrameRateLimit
                } else {
                    0L
                }
                presentFailuresRef.set(0)
                while (isActive && running.get()) {
                    val iterationStartNs = System.nanoTime()
                    val gain = focusGain.get()
                    if (gain != appliedFocusGain) {
                        track.setVolume(gain)
                        appliedFocusGain = gain
                    }
                    val effPaused = paused || autoPaused
                    if (effPaused != trackPaused) {
                        if (effPaused) track.pause() else track.play()
                        trackPaused = effPaused
                    }
                    if (effPaused) {
                        delay(50)
                        continue
                    }
                    val result = NativeBridge.nativeRunFrames(1, RUN_FRAMES_ROUND_BUDGET)
                    imeGeneration = NativeBridge.nativeImeGeneration()
                    saveDialogJson = NativeBridge.nativeSaveDataDialogRequest()
                    when (result) {
                        1 -> {
                            booted = false
                            fps = 0
                            finished = true
                            break
                        }
                        2, 3 -> {
                            error = lastErrorIgnoringRoundLimit().ifEmpty { context.getString(R.string.boot_failed) }
                            booted = false
                            fps = 0
                            break
                        }
                        4 -> {
                            // Round limit, keep looping.
                        }
                    }
                    var presented = false
                    var presentFailed = false
                    val view = surfaceViewRef.get()
                    // Missing surface parks; only valid-surface failures count.
                    if (view != null && surfaceReadyRef.get() && view.holder.surface.isValid) {
                        if (NativeBridge.nativePresent(view.holder.surface, view.width, view.height)) {
                            presentFailuresRef.set(0)
                            presented = true
                            val nowPresent = System.currentTimeMillis()
                            if (lastPresentTime != 0L) frameTimeMs = (nowPresent - lastPresentTime).toInt()
                            lastPresentTime = nowPresent
                        } else {
                            presentFailed = true
                            presentFailuresRef.incrementAndGet()
                        }
                    }
                    if (presentFailed && presentFailuresRef.get() >= PRESENT_FAILURE_LIMIT) {
                        error = lastErrorIgnoringRoundLimit().ifEmpty { context.getString(R.string.present_failed) }
                        booted = false
                        fps = 0
                        break
                    }
                    // Drain what the track owes first, then poll only
                    // once it is empty so the native ring, not this
                    // loop, holds the backlog. Writes never block.
                    if (pendingOffset < pendingPcm.size) {
                        val written = track.write(
                            pendingPcm, pendingOffset,
                            pendingPcm.size - pendingOffset,
                            AudioTrack.WRITE_NON_BLOCKING
                        )
                        if (written > 0 && written % NativeBridge.CHANNEL_COUNT == 0) {
                            pendingOffset += written
                        }
                    }
                    if (pendingOffset >= pendingPcm.size) {
                        pendingPcm = ShortArray(0)
                        pendingOffset = 0
                        val n = NativeBridge.nativePollAudio(pcm, pcm.size)
                        if (n > 0) {
                            val written = track.write(pcm, 0, n, AudioTrack.WRITE_NON_BLOCKING)
                            val taken = if (written > 0 && written % NativeBridge.CHANNEL_COUNT == 0) written else 0
                            if (taken < n) {
                                pendingPcm = pcm.copyOfRange(taken, n)
                                pendingOffset = 0
                            }
                        }
                    }
                    if (result == 0 && presented) frames++
                    val now = System.currentTimeMillis()
                    if (now - last >= 1000) {
                        fps = frames
                        frames = 0
                        last = now
                    }
                    // Frame rate limit: wait out the rest of the
                    // interval anchored at this iteration's start,
                    // only after a completed frame. A slow frame
                    // waits nothing, so there is no catch-up burst.
                    var throttled = false
                    if (result == 0 && frameIntervalNs > 0L) {
                        val remainingNs = frameIntervalNs - (System.nanoTime() - iterationStartNs)
                        if (remainingNs > 0L) {
                            delay((remainingNs + 999_999L) / 1_000_000L)
                            throttled = true
                        }
                    }
                    // Pace only a loop that presented nothing
                    // (no surface, a failed present): after a
                    // presented frame the delay is pure wall
                    // time between frames. Paused already
                    // delays above.
                    if (!presented && !throttled) delay(1)
                }
            } catch (e: Throwable) {
                error = e.message ?: ""
            }
        }
        onDispose {
            resetInput()
            running.set(false)
            job.cancel()
            track.stop()
            track.release()
            audioManager?.abandonAudioFocusRequest(focusRequest)
            focusRequested.set(false)
            focusDelayed.set(false)
            focusGain.set(0f)
            CoroutineScope(Dispatchers.Default).launch {
                withTimeoutOrNull(SHUTDOWN_JOIN_TIMEOUT_MS) { job.join() }
                NativeBridge.nativeShutdown(token)
            }
        }
    }


    // Physical controller and keyboard, registered only for this player.
    DisposableEffect(title.titleId, settings.stickDeadzone, showMenu, imeGeneration, paused, booted, finished, error) {
        if (!booted || finished || error.isNotEmpty()) return@DisposableEffect onDispose {}
        val inputManager = context.getSystemService(Context.INPUT_SERVICE) as? InputManager
        val rightStickPairs = mutableMapOf<Int, Pair<Int, Int>>()
        val deviceListener = object : InputManager.InputDeviceListener {
            override fun onInputDeviceAdded(deviceId: Int) {}
            override fun onInputDeviceChanged(deviceId: Int) { rightStickPairs.remove(deviceId) }
            override fun onInputDeviceRemoved(deviceId: Int) {
                physicalKeysRef.set(physicalKeysRef.get() - deviceId)
                physicalAxesRef.set(physicalAxesRef.get() - deviceId)
                if (lastAxisDeviceRef.get() == deviceId) lastAxisDeviceRef.set(physicalAxesRef.get().keys.lastOrNull())
                rightStickPairs.remove(deviceId)
                publishCtrl()
            }
        }
        inputManager?.registerInputDeviceListener(deviceListener, null)
        PhysicalInput.keyHandler = handler@{ event ->
            if (showMenu || paused || imeGeneration != 0) return@handler false
            if (event.keyCode == KeyEvent.KEYCODE_BACK || event.keyCode == KeyEvent.KEYCODE_VOLUME_UP || event.keyCode == KeyEvent.KEYCODE_VOLUME_DOWN) return@handler false
            if (vitaButtonForKey(event.keyCode) == 0) return@handler false
            val devices = physicalKeysRef.get().toMutableMap()
            val held = devices[event.deviceId].orEmpty().toMutableSet()
            when (event.action) {
                KeyEvent.ACTION_DOWN -> held.add(event.keyCode)
                KeyEvent.ACTION_UP -> held.remove(event.keyCode)
                else -> return@handler false
            }
            if (held.isEmpty()) devices.remove(event.deviceId) else devices[event.deviceId] = held
            physicalKeysRef.set(devices); publishCtrl(); true
        }
        PhysicalInput.motionHandler = handler@{ event ->
            if (showMenu || paused || imeGeneration != 0) return@handler false
            if (event.action != MotionEvent.ACTION_MOVE) return@handler false
            if (!event.isFromSource(InputDevice.SOURCE_JOYSTICK) && !event.isFromSource(InputDevice.SOURCE_GAMEPAD)) return@handler false
            val device = InputDevice.getDevice(event.deviceId)
            fun range(axis: Int) = device?.getMotionRange(axis, event.source)
            fun axis(axis: Int): Int {
                val v = event.getAxisValue(axis)
                val dz = maxOf(settings.stickDeadzone, range(axis)?.flat ?: 0f)
                val a = kotlin.math.abs(v)
                val scaled = if (a < dz) 0f else (a - dz) / (1f - dz).coerceAtLeast(0.001f) * kotlin.math.sign(v)
                return (128f + scaled * 127f).roundToInt().coerceIn(0, 255)
            }
            val rightPair = rightStickPairs.getOrPut(event.deviceId) {
                val z = range(MotionEvent.AXIS_Z); val rz = range(MotionEvent.AXIS_RZ)
                if (z != null && rz != null && z.min < 0f && rz.min < 0f) {
                    MotionEvent.AXIS_Z to MotionEvent.AXIS_RZ
                } else {
                    MotionEvent.AXIS_RX to MotionEvent.AXIS_RY
                }
            }
            var buttons = 0
            val hatX = event.getAxisValue(MotionEvent.AXIS_HAT_X)
            val hatY = event.getAxisValue(MotionEvent.AXIS_HAT_Y)
            if (hatX < -0.5f) buttons = buttons or VitaButtons.LEFT
            if (hatX > 0.5f) buttons = buttons or VitaButtons.RIGHT
            if (hatY < -0.5f) buttons = buttons or VitaButtons.UP
            if (hatY > 0.5f) buttons = buttons or VitaButtons.DOWN
            if (maxOf(event.getAxisValue(MotionEvent.AXIS_LTRIGGER), event.getAxisValue(MotionEvent.AXIS_BRAKE)) > 0.5f) buttons = buttons or VitaButtons.L
            if (maxOf(event.getAxisValue(MotionEvent.AXIS_RTRIGGER), event.getAxisValue(MotionEvent.AXIS_GAS)) > 0.5f) buttons = buttons or VitaButtons.R
            val state = CtrlState(
                buttons,
                axis(MotionEvent.AXIS_X),
                axis(MotionEvent.AXIS_Y),
                axis(rightPair.first),
                axis(rightPair.second)
            )
            physicalAxesRef.set(physicalAxesRef.get() + (event.deviceId to state))
            lastAxisDeviceRef.set(event.deviceId)
            publishCtrl(); true
        }
        onDispose {
            PhysicalInput.keyHandler = null
            PhysicalInput.motionHandler = null
            inputManager?.unregisterInputDeviceListener(deviceListener)
            clearPhysicalInput(); publishCtrl()
        }
    }

    // Real motion sensors while playing.
    val landscape = LocalConfiguration.current.orientation == Configuration.ORIENTATION_LANDSCAPE
    @Suppress("DEPRECATION")
    val displayRotation = (context as? android.app.Activity)?.windowManager?.defaultDisplay?.rotation ?: Surface.ROTATION_0
    DisposableEffect(booted, paused, autoPaused, settings.motion, landscape, displayRotation) {
        if (!booted || paused || autoPaused || !settings.motion) {
            if (booted) sendNeutralMotion()
            return@DisposableEffect onDispose {}
        }
        val manager = context.getSystemService(Context.SENSOR_SERVICE) as? SensorManager
        if (manager == null) return@DisposableEffect onDispose {}
        var accel = floatArrayOf(0f, 0f, 1f)
        var gyro = floatArrayOf(0f, 0f, 0f)
        var quat = lastRawMotionQuatRef.get()
        var accelAt = 0L
        var gyroAt = 0L
        var quatAt = 0L
        @Suppress("DEPRECATION")
        fun send() {
            if (!NativeBridge.libraryLoaded) return
            val rotation = (context as? android.app.Activity)?.windowManager?.defaultDisplay?.rotation ?: displayRotation
            val now = android.os.SystemClock.elapsedRealtimeNanos()
            val liveAccel = if (accelAt != 0L && now - accelAt > 1_000_000_000L) floatArrayOf(0f, 0f, 1f) else accel
            val liveGyro = if (gyroAt == 0L || now - gyroAt > 250_000_000L) floatArrayOf(0f, 0f, 0f) else gyro
            val liveQuat = if (quatAt != 0L && now - quatAt > 1_000_000_000L) lastRawMotionQuatRef.get() else quat
            val (ax, ay) = when (rotation) {
                Surface.ROTATION_90 -> -liveAccel[1] to liveAccel[0]
                Surface.ROTATION_180 -> -liveAccel[0] to -liveAccel[1]
                Surface.ROTATION_270 -> liveAccel[1] to -liveAccel[0]
                else -> liveAccel[0] to liveAccel[1]
            }
            val (gx, gy) = when (rotation) {
                Surface.ROTATION_90 -> -liveGyro[1] to liveGyro[0]
                Surface.ROTATION_180 -> -liveGyro[0] to -liveGyro[1]
                Surface.ROTATION_270 -> liveGyro[1] to -liveGyro[0]
                else -> liveGyro[0] to liveGyro[1]
            }
            val q = rotatedMotionQuat(liveQuat, rotation)
            NativeBridge.nativeSetMotion(ax, ay, liveAccel[2], gx, gy, liveGyro[2], q[0], q[1], q[2], q[3])
        }
        val listener = object : SensorEventListener {
            override fun onAccuracyChanged(sensor: Sensor?, accuracy: Int) {}
            override fun onSensorChanged(event: SensorEvent) {
                when (event.sensor.type) {
                    Sensor.TYPE_ACCELEROMETER -> { accel = floatArrayOf(event.values[0] / 9.80665f, event.values[1] / 9.80665f, event.values[2] / 9.80665f); accelAt = android.os.SystemClock.elapsedRealtimeNanos() }
                    Sensor.TYPE_GYROSCOPE -> { gyro = floatArrayOf(event.values[0], event.values[1], event.values[2]); gyroAt = android.os.SystemClock.elapsedRealtimeNanos() }
                    Sensor.TYPE_GAME_ROTATION_VECTOR, Sensor.TYPE_ROTATION_VECTOR -> {
                        val q = FloatArray(4)
                        SensorManager.getQuaternionFromVector(q, event.values)
                        // Android returns w,x,y,z.
                        quat = floatArrayOf(q[1], q[2], q[3], q[0]); lastRawMotionQuatRef.set(quat); quatAt = android.os.SystemClock.elapsedRealtimeNanos()
                    }
                    else -> return
                }
                send()
            }
        }
        var registered = 0
        listOf(Sensor.TYPE_ACCELEROMETER, Sensor.TYPE_GYROSCOPE, Sensor.TYPE_GAME_ROTATION_VECTOR)
            .forEach { type -> manager.getDefaultSensor(type)?.let { if (manager.registerListener(listener, it, SensorManager.SENSOR_DELAY_GAME)) registered++ } }
        if (manager.getDefaultSensor(Sensor.TYPE_GAME_ROTATION_VECTOR) == null) {
            manager.getDefaultSensor(Sensor.TYPE_ROTATION_VECTOR)?.let { if (manager.registerListener(listener, it, SensorManager.SENSOR_DELAY_GAME)) registered++ }
        }
        if (registered == 0) sendNeutralMotion()
        onDispose {
            manager.unregisterListener(listener)
            sendNeutralMotion()
        }
    }

    Box(modifier = Modifier.fillMaxSize().background(Color.Black)) {
        AndroidView(
            factory = { ctx ->
                SurfaceView(ctx).also { view ->
                    surfaceViewRef.set(view)
                    view.holder.addCallback(object : SurfaceHolder.Callback {
                        override fun surfaceCreated(holder: SurfaceHolder) {
                            presentFailuresRef.set(0)
                            surfaceReadyRef.set(true)
                        }

                        override fun surfaceChanged(holder: SurfaceHolder, format: Int, width: Int, height: Int) {
                            surfaceReadyRef.set(true)
                        }

                        override fun surfaceDestroyed(holder: SurfaceHolder) {
                            surfaceReadyRef.set(false)
                        }
                    })
                }
            },
            modifier = Modifier.fillMaxSize()
        )
        // Front touch: game-surface region, below the pad and menu button.
        Box(
            modifier = Modifier.fillMaxSize().pointerInput(frozenScaling) {
                val active = activeTouch
                awaitPointerEventScope {
                    while (true) {
                        val event = awaitPointerEvent()
                        var changed = false
                        for (change in event.changes) {
                            val id = change.id.value.toInt()
                            if (change.changedToUp() || !change.pressed) {
                                if (active.remove(id) != null) changed = true
                            } else {
                                val point = toPanelPoint(change.position.x, change.position.y, size.width, size.height, frozenScaling)
                                if (point != null) {
                                    val existing = active[id]
                                    val port = existing?.port ?: if (rearTouchState.value && rearHeldState.value) 1 else 0
                                    val y = if (port == 1) (point.second * REAR_PANEL_HEIGHT / FRONT_PANEL_HEIGHT).coerceAtMost(REAR_PANEL_HEIGHT - 1) else point.second
                                    active[id] = TouchPoint(point.first, y, change.pressure, port)
                                    changed = true
                                } else if (active.remove(id) != null) {
                                    changed = true
                                }
                                change.consume()
                            }
                        }
                        if (changed) sendTouchFrame(active)
                    }
                }
            }
        )
        if (!booted && error.isEmpty() && !finished) {
            Column(
                modifier = Modifier.align(Alignment.Center).padding(16.dp),
                horizontalAlignment = Alignment.CenterHorizontally,
                verticalArrangement = Arrangement.spacedBy(12.dp)
            ) {
                CircularProgressIndicator()
                Text(stringResource(R.string.loading_game), color = Color.White)
            }
        }
        if (finished) {
            Column(
                modifier = Modifier.align(Alignment.Center).padding(16.dp),
                horizontalAlignment = Alignment.CenterHorizontally,
                verticalArrangement = Arrangement.spacedBy(12.dp)
            ) {
                GlassSurface(
                    shape = RoundedCornerShape(16.dp),
                    modifier = Modifier.padding(16.dp)
                ) {
                    Text(stringResource(R.string.game_finished), modifier = Modifier.padding(16.dp))
                }
                Button(onClick = onQuit) {
                    Text(stringResource(R.string.quit))
                }
            }
        }
        if (error.isNotEmpty()) {
            GlassSurface(
                shape = RoundedCornerShape(16.dp),
                modifier = Modifier.align(Alignment.Center).padding(16.dp)
            ) {
                Text(error, modifier = Modifier.padding(16.dp))
            }
        }
        if (booted && settings.showFps) {
            Box(
                modifier = Modifier
                    .align(hudAlignment(uiPrefs.hudPosition))
                    .padding(6.dp)
            ) {
                PerformanceOverlay(fps = fps, frameTimeMs = frameTimeMs, layout = uiPrefs.hudLayout)
            }
        }
        if (booted && !settings.pad.enabled) {
            Box(
                modifier = Modifier
                    .align(Alignment.TopCenter)
                    .padding(top = 8.dp)
                    .size(40.dp)
                    .clickable {
                        resetInput()
                        if (!paused) {
                            NativeBridge.nativePause(bootToken)
                            paused = true
                            menuPaused = true
                        }
                        showMenu = true
                    },
                contentAlignment = Alignment.Center
            ) {
                GlassSurface(shape = CircleShape, isPopup = true, modifier = Modifier.fillMaxSize()) {
                    Box(contentAlignment = Alignment.Center, modifier = Modifier.fillMaxSize()) {
                        Icon(Icons.Filled.Pause, contentDescription = stringResource(R.string.game_menu), modifier = Modifier.size(20.dp))
                    }
                }
            }
        }
        if (booted && settings.pad.enabled) {
            key(inputResetGeneration) {
            TouchPad(
                settingsScale = settings.pad.scale,
                deadzone = settings.stickDeadzone,
                vibrate = settings.pad.vibrate,
                rearTouch = settings.rearTouch,
                onRearHold = { rearHeld = it },
                onMenu = {
                    resetInput()
                    if (!paused) {
                        NativeBridge.nativePause(bootToken)
                        paused = true
                        menuPaused = true
                    }
                    showMenu = true
                },
                onCtrl = { buttons, lx, ly, rx, ry -> touchCtrlRef.set(CtrlState(buttons, lx, ly, rx, ry)); publishCtrl() },
                modifier = Modifier.fillMaxSize().alpha(settings.pad.opacity)
            )
            }
        }
    }
    if (showMenu) {
        GameMenu(
            title = title.title,
            settings = settings,
            uiPrefs = uiPrefs,
            paused = paused,
            onPauseResume = {
                if (paused) {
                    retryAudioFocus()
                    NativeBridge.nativeResume(bootToken)
                    paused = false
                } else {
                    NativeBridge.nativePause(bootToken)
                    paused = true
                }
                menuPaused = false
            },
            onSettingsChange = { newSettings ->
                settings = newSettings
                settingsStore.saveGlobal(newSettings)
            },
            onUiPrefsChange = { newPrefs ->
                uiPrefs = newPrefs
                uiPrefsStore.save(newPrefs)
            },
            onQuit = {
                if (!paused) {
                    NativeBridge.nativePause(bootToken)
                    paused = true
                }
                onQuit()
            },
            onDismiss = {
                showMenu = false
                if (menuPaused && paused) {
                    retryAudioFocus()
                    NativeBridge.nativeResume(bootToken)
                    paused = false
                }
                menuPaused = false
            }
        )
    }
    if (booted && !showMenu && saveDialogJson.isNotEmpty()) {
        SaveDataSlotDialog(
            json = saveDialogJson,
            dismissedGeneration = saveDialogDismissedGeneration,
            onAnswer = { generation, slotId ->
                saveDialogDismissedGeneration = generation
                saveDialogJson = ""
                NativeBridge.nativeSaveDataDialogAnswer(generation, slotId)
            }
        )
    }
    if (booted && !showMenu && imeGeneration != 0 && imeGeneration != imeDismissedGeneration) {
        ImeTextDialog(
            generation = imeGeneration,
            onSubmit = { generation, text -> NativeBridge.nativeImeSubmit(generation, text) },
            onCancel = { generation ->
                imeDismissedGeneration = generation
                NativeBridge.nativeImeCancel(generation)
            }
        )
    }
}

// Guest save-data slot list.
@Composable
private fun SaveDataSlotDialog(
    json: String,
    dismissedGeneration: Int,
    onAnswer: (Int, Int) -> Unit
) {
    val request = remember(json) { runCatching { JSONObject(json) }.getOrNull() } ?: return
    val generation = request.optInt("generation", 0)
    if (generation == 0 || generation == dismissedGeneration) return
    val slots = request.optJSONArray("slots") ?: return
    if (request.optString("kind") == "confirm") {
        val slot = slots.optJSONObject(0) ?: return
        val slotId = slot.optInt("id", -1)
        if (slotId < 0) return
        val message = stringResource(
            when (request.optInt("dispType", 0)) {
                1 -> R.string.save_slot_confirm
                2 -> R.string.load_slot_confirm
                3 -> R.string.delete_slot_confirm
                else -> R.string.savedata_confirm
            },
            slotId
        )
        val slotTitle = slot.optString("title")
        val slotSubtitle = slot.optString("subtitle")
        AlertDialog(
            onDismissRequest = { onAnswer(generation, -1) },
            title = { Text(stringResource(R.string.savedata_confirm_title)) },
            text = {
                Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
                    Text(message)
                    if (slotTitle.isNotEmpty()) {
                        Text(slotTitle, style = MaterialTheme.typography.bodySmall)
                    }
                    if (slotSubtitle.isNotEmpty()) {
                        Text(slotSubtitle, style = MaterialTheme.typography.bodySmall)
                    }
                }
            },
            confirmButton = {
                TextButton(onClick = { onAnswer(generation, slotId) }) {
                    Text(stringResource(R.string.yes))
                }
            },
            dismissButton = {
                TextButton(onClick = { onAnswer(generation, -1) }) {
                    Text(stringResource(R.string.no))
                }
            }
        )
        return
    }
    val guestTitle = request.optString("title")
    val title = guestTitle.ifEmpty {
        stringResource(
            when (request.optInt("dispType", 1)) {
                2 -> R.string.load_slot_title
                3 -> R.string.delete_slot_title
                else -> R.string.save_slot_title
            }
        )
    }
    AlertDialog(
        onDismissRequest = { onAnswer(generation, -1) },
        title = { Text(title) },
        text = {
            Column(
                modifier = Modifier
                    .fillMaxWidth()
                    .heightIn(max = 420.dp)
                    .verticalScroll(rememberScrollState()),
                verticalArrangement = Arrangement.spacedBy(8.dp)
            ) {
                for (index in 0 until slots.length()) {
                    val slot = slots.optJSONObject(index) ?: continue
                    val slotId = slot.optInt("id", -1)
                    if (slotId < 0) continue
                    val slotTitle = slot.optString("title").ifEmpty {
                        stringResource(R.string.save_slot_number, slotId)
                    }
                    val detail = slot.optString("subtitle").ifEmpty {
                        stringResource(
                            if (slot.optBoolean("exists")) {
                                R.string.save_slot_existing
                            } else {
                                R.string.save_slot_empty
                            }
                        )
                    }
                    Button(
                        onClick = { onAnswer(generation, slotId) },
                        modifier = Modifier.fillMaxWidth()
                    ) {
                        Column(modifier = Modifier.fillMaxWidth()) {
                            Text(slotTitle)
                            Text(detail, style = MaterialTheme.typography.bodySmall)
                        }
                    }
                }
            }
        },
        confirmButton = {},
        dismissButton = {
            TextButton(onClick = { onAnswer(generation, -1) }) {
                Text(stringResource(R.string.cancel))
            }
        }
    )
}

// Guest text entry: the Android keyboard types into this field, Done submits
// the whole entry to the guest and Cancel closes its keyboard. The dialog
// stays up after Done until the guest closes its keyboard, so a guest that
// keeps it open (multiline entry, or a rejected name) can be typed into again.
@Composable
private fun ImeTextDialog(
    generation: Int,
    onSubmit: (Int, String) -> Unit,
    onCancel: (Int) -> Unit
) {
    var text by remember(generation) { mutableStateOf("") }
    val focusRequester = remember { FocusRequester() }
    LaunchedEffect(generation) { focusRequester.requestFocus() }
    AlertDialog(
        onDismissRequest = { onCancel(generation) },
        title = { Text(stringResource(R.string.ime_title)) },
        text = {
            TextField(
                value = text,
                onValueChange = { text = it },
                placeholder = { Text(stringResource(R.string.ime_hint)) },
                singleLine = true,
                modifier = Modifier.fillMaxWidth().focusRequester(focusRequester)
            )
        },
        confirmButton = {
            TextButton(onClick = {
                onSubmit(generation, text)
                text = ""
            }) { Text(stringResource(R.string.ime_done)) }
        },
        dismissButton = {
            TextButton(onClick = { onCancel(generation) }) { Text(stringResource(R.string.cancel)) }
        }
    )
}

// HUD position to screen alignment.
private fun hudAlignment(position: String): Alignment = when (position) {
    "topStart" -> Alignment.TopStart
    "topEnd" -> Alignment.TopEnd
    "bottomStart" -> Alignment.BottomStart
    "bottomCenter" -> Alignment.BottomCenter
    "bottomEnd" -> Alignment.BottomEnd
    else -> Alignment.TopCenter
}

private fun vitaButtonForKey(keyCode: Int): Int = when (keyCode) {
    KeyEvent.KEYCODE_DPAD_UP_LEFT -> VitaButtons.UP or VitaButtons.LEFT
    KeyEvent.KEYCODE_DPAD_UP_RIGHT -> VitaButtons.UP or VitaButtons.RIGHT
    KeyEvent.KEYCODE_DPAD_DOWN_LEFT -> VitaButtons.DOWN or VitaButtons.LEFT
    KeyEvent.KEYCODE_DPAD_DOWN_RIGHT -> VitaButtons.DOWN or VitaButtons.RIGHT
    KeyEvent.KEYCODE_BUTTON_A, KeyEvent.KEYCODE_X -> VitaButtons.CROSS
    KeyEvent.KEYCODE_BUTTON_B, KeyEvent.KEYCODE_Z -> VitaButtons.CIRCLE
    KeyEvent.KEYCODE_BUTTON_X, KeyEvent.KEYCODE_A -> VitaButtons.SQUARE
    KeyEvent.KEYCODE_BUTTON_Y, KeyEvent.KEYCODE_S -> VitaButtons.TRIANGLE
    KeyEvent.KEYCODE_BUTTON_L1, KeyEvent.KEYCODE_Q -> VitaButtons.L
    KeyEvent.KEYCODE_BUTTON_R1, KeyEvent.KEYCODE_E -> VitaButtons.R
    KeyEvent.KEYCODE_BUTTON_L2 -> VitaButtons.L
    KeyEvent.KEYCODE_BUTTON_R2 -> VitaButtons.R
    KeyEvent.KEYCODE_BUTTON_THUMBL -> VitaButtons.L3
    KeyEvent.KEYCODE_BUTTON_THUMBR -> VitaButtons.R3
    KeyEvent.KEYCODE_BUTTON_START, KeyEvent.KEYCODE_ENTER -> VitaButtons.START
    KeyEvent.KEYCODE_BUTTON_SELECT, KeyEvent.KEYCODE_SHIFT_LEFT, KeyEvent.KEYCODE_SHIFT_RIGHT -> VitaButtons.SELECT
    KeyEvent.KEYCODE_DPAD_UP -> VitaButtons.UP
    KeyEvent.KEYCODE_DPAD_DOWN -> VitaButtons.DOWN
    KeyEvent.KEYCODE_DPAD_LEFT -> VitaButtons.LEFT
    KeyEvent.KEYCODE_DPAD_RIGHT -> VitaButtons.RIGHT
    else -> 0
}

// Live front-touch finger: panel pixels + pressure.
private data class TouchPoint(val x: Int, val y: Int, val pressure: Float, val port: Int = 0)
private data class CtrlState(val buttons: Int = 0, val lx: Int = 128, val ly: Int = 128, val rx: Int = 128, val ry: Int = 128)

// View pixels to front-panel pixels, inverting the Fit letterbox.
private fun toPanelPoint(px: Float, py: Float, viewW: Int, viewH: Int, scaling: String): Pair<Int, Int>? {
    val rect = scaleRect(scaling, viewW, viewH)
    val rx = rect[0]
    val ry = rect[1]
    val rw = rect[2]
    val rh = rect[3]
    if (rw <= 0 || rh <= 0) return null
    val gx = ((px - rx) * GUEST_DISPLAY_WIDTH / rw).roundToInt().coerceIn(0, GUEST_DISPLAY_WIDTH - 1)
    val gy = ((py - ry) * GUEST_DISPLAY_HEIGHT / rh).roundToInt().coerceIn(0, GUEST_DISPLAY_HEIGHT - 1)
    if (px < rx || px >= rx + rw || py < ry || py >= ry + rh) return null
    return Pair((gx * (FRONT_PANEL_WIDTH - 1) / (GUEST_DISPLAY_WIDTH - 1)), (gy * (FRONT_PANEL_HEIGHT - 1) / (GUEST_DISPLAY_HEIGHT - 1)))
}

// Guest picture rect inside the surface, mirroring gfx.rs scale_rect.
private fun scaleRect(scaling: String, fw: Int, fh: Int): IntArray {
    return when (scaling) {
        "stretch" -> intArrayOf(0, 0, fw, fh)
        "integer" -> {
            val k = (fw / GUEST_DISPLAY_WIDTH).coerceAtMost(fh / GUEST_DISPLAY_HEIGHT).coerceAtLeast(1)
            val w = GUEST_DISPLAY_WIDTH * k
            val h = GUEST_DISPLAY_HEIGHT * k
            if (w > fw || h > fh) fitRect(fw, fh) else intArrayOf((fw - w) / 2, (fh - h) / 2, w, h)
        }
        else -> fitRect(fw, fh)
    }
}

// Fit rect: largest 960x544 rect inside the surface, letterboxed.
private fun fitRect(fw: Int, fh: Int): IntArray {
    val scale = minOf(fw.toDouble() / GUEST_DISPLAY_WIDTH, fh.toDouble() / GUEST_DISPLAY_HEIGHT)
    val w = (GUEST_DISPLAY_WIDTH * scale).toInt()
    val h = (GUEST_DISPLAY_HEIGHT * scale).toInt()
    return intArrayOf((fw - w) / 2, (fh - h) / 2, w, h)
}

// Send live fingers per panel as [id, x, y, force] quads.
private fun sendTouchFrame(active: Map<Int, TouchPoint>) {
    if (!NativeBridge.libraryLoaded) return
    for (port in 0..1) {
        val points = IntArray(MAX_TOUCH_POINTS * 4)
        var count = 0
        for ((id, point) in active) {
            if (point.port != port || count >= MAX_TOUCH_POINTS) continue
            val force = (point.pressure * 128f).roundToInt().coerceIn(1, 128)
            points[count * 4] = id
            points[count * 4 + 1] = point.x
            points[count * 4 + 2] = point.y
            points[count * 4 + 3] = force
            count++
        }
        NativeBridge.nativeSetTouch(port, points.copyOf(count * 4))
    }
}

// Last native error, ignoring the stale round-limit message.
private fun lastErrorIgnoringRoundLimit(): String {
    val message = NativeBridge.nativeLastError()
    return if (message == ROUND_LIMIT_ERROR) "" else message
}

// Performance HUD: dense stats, colour-coded FPS, flat surface (not glass).
@Composable
private fun PerformanceOverlay(fps: Int, frameTimeMs: Int, layout: String) {
    val scheme = MaterialTheme.colorScheme
    val fpsColor = when {
        fps >= 50 -> Color(0xFF4CAF50)
        fps >= 30 -> Color(0xFFFFC107)
        else -> Color(0xFFF44336)
    }
    Surface(
        shape = RoundedCornerShape(10.dp),
        color = scheme.surface.copy(alpha = 0.85f),
        border = BorderStroke(1.dp, scheme.outlineVariant.copy(alpha = 0.5f)),
        modifier = Modifier.padding(6.dp)
    ) {
        if (layout == "vertical") {
            Column(modifier = Modifier.padding(horizontal = 10.dp, vertical = 6.dp), verticalArrangement = Arrangement.spacedBy(2.dp)) {
                Row(modifier = Modifier.width(180.dp), horizontalArrangement = Arrangement.SpaceBetween) {
                    Text(stringResource(R.string.fps), fontSize = 11.sp, color = scheme.onSurface.copy(alpha = 0.7f))
                    Text("$fps", fontSize = 11.sp, fontWeight = FontWeight.Medium)
                }
                Row(modifier = Modifier.width(180.dp), horizontalArrangement = Arrangement.SpaceBetween) {
                    Text(if (frameTimeMs > 0) "$frameTimeMs ms" else "-", fontSize = 11.sp, fontWeight = FontWeight.Medium, textAlign = TextAlign.End, modifier = Modifier.weight(1f))
                }
            }
        } else {
            Row(
                modifier = Modifier
                    .padding(horizontal = 10.dp, vertical = 6.dp)
                    .horizontalScroll(rememberScrollState()),
                horizontalArrangement = Arrangement.spacedBy(8.dp),
                verticalAlignment = Alignment.CenterVertically
            ) {
                Row(verticalAlignment = Alignment.CenterVertically) {
                    Text("$fps", fontSize = 17.sp, fontWeight = FontWeight.Bold, color = fpsColor)
                    Text(stringResource(R.string.fps), fontSize = 10.sp, color = scheme.onSurface.copy(alpha = 0.7f), modifier = Modifier.padding(start = 2.dp))
                }
                Column(horizontalAlignment = Alignment.CenterHorizontally) {
                    Text(if (frameTimeMs > 0) "$frameTimeMs ms" else "-", fontSize = 11.sp, fontWeight = FontWeight.Medium)
                }
            }
        }
    }
}
