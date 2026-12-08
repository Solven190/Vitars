package org.vitaslop.android.ui

import android.content.Context
import android.media.AudioAttributes
import android.media.AudioFocusRequest
import android.media.AudioFormat
import android.media.AudioManager
import android.media.AudioTrack
import android.view.SurfaceHolder
import android.view.SurfaceView
import androidx.activity.ComponentActivity
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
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
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.alpha
import androidx.compose.ui.focus.FocusRequester
import androidx.compose.ui.focus.focusRequester
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.input.pointer.changedToUp
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.text.font.FontWeight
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
import org.vitaslop.android.BuildConfig
import org.vitaslop.android.NativeBridge
import org.vitaslop.android.R
import org.vitaslop.android.data.LibraryStore
import org.vitaslop.android.data.SettingsStore
import org.vitaslop.android.data.TitleInfo
import org.vitaslop.android.data.UiPrefsStore
import org.vitaslop.android.data.effective
import org.vitaslop.android.ui.theme.GlassSurface
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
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
    val surfaceViewRef = remember { AtomicReference<SurfaceView?>(null) }
    val surfaceReadyRef = remember { AtomicBoolean(false) }
    val presentFailuresRef = remember { AtomicInteger(0) }
    val activeTouch = remember { mutableMapOf<Int, TouchPoint>() }
    val globalSettings = remember { settingsStore.loadGlobal() }
    var settings by remember { mutableStateOf(globalSettings.effective(settingsStore.loadPatch(title.titleId))) }
    var uiPrefs by remember { mutableStateOf(uiPrefsStore.load()) }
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
                Lifecycle.Event.ON_PAUSE -> if (settings.pauseOnBlur) {
                    autoPaused = true
                    if (booted) {
                        NativeBridge.nativePause()
                        autoPauseActive.set(true)
                    }
                }
                Lifecycle.Event.ON_RESUME -> {
                    autoPaused = false
                    retryAudioFocus()
                    if (autoPauseActive.getAndSet(false) && booted && !paused) {
                        NativeBridge.nativeResume()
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
        val bootToken = NativeBridge.nextBootToken()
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
                val okBoot = NativeBridge.nativeBoot(library.gameDir(title.titleId).absolutePath, settingsStore.toJson(settings), library.saveRoot().absolutePath, bootToken)
                if (!okBoot) {
                    error = NativeBridge.nativeLastError().ifEmpty { context.getString(R.string.boot_failed) }
                    return@launch
                }
                booted = true
                val pcm = ShortArray(4096)
                var frames = 0
                var last = System.currentTimeMillis()
                var trackPaused = false
                var appliedFocusGain = -1f
                var lastPresentTime = 0L
                presentFailuresRef.set(0)
                while (isActive && running.get()) {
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
                    val n = NativeBridge.nativePollAudio(pcm, pcm.size)
                    var offset = 0
                    while (offset < n && running.get()) {
                        val written = track.write(pcm, offset, n - offset)
                        if (written <= 0 || written % NativeBridge.CHANNEL_COUNT != 0) break
                        offset += written
                    }
                    if (result == 0 && presented) frames++
                    val now = System.currentTimeMillis()
                    if (now - last >= 1000) {
                        fps = frames
                        frames = 0
                        last = now
                    }
                    delay(1)
                }
            } catch (e: Throwable) {
                error = e.message ?: ""
            }
        }
        onDispose {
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
                NativeBridge.nativeShutdown(bootToken)
            }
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
            modifier = Modifier.fillMaxSize().pointerInput(settings.scaling) {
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
                                val point = toPanelPoint(change.position.x, change.position.y, size.width, size.height, settings.scaling)
                                if (point != null) {
                                    active[id] = TouchPoint(point.first, point.second, change.pressure)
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
        if (booted) {
            Box(
                modifier = Modifier
                    .align(Alignment.TopEnd)
                    .padding(8.dp)
                    .size(40.dp)
                    .clickable {
                        if (!paused) {
                            NativeBridge.nativePause()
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
        if (booted) {
            TouchPad(
                settingsScale = settings.pad.scale,
                deadzone = settings.stickDeadzone,
                onCtrl = { buttons, lx, ly, rx, ry -> sendCtrl(buttons, lx, ly, rx, ry) },
                modifier = Modifier.align(Alignment.BottomCenter).alpha(settings.pad.opacity)
            )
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
                    NativeBridge.nativeResume()
                    paused = false
                } else {
                    NativeBridge.nativePause()
                    paused = true
                }
                menuPaused = false
            },
            onSettingsChange = { newSettings ->
                settings = newSettings
                settingsStore.persist(title.titleId, globalSettings, newSettings)
            },
            onUiPrefsChange = { newPrefs ->
                uiPrefs = newPrefs
                uiPrefsStore.save(newPrefs)
            },
            onQuit = {
                if (!paused) {
                    NativeBridge.nativePause()
                    paused = true
                }
                onQuit()
            },
            onDismiss = {
                showMenu = false
                if (menuPaused && paused) {
                    retryAudioFocus()
                    NativeBridge.nativeResume()
                    paused = false
                }
                menuPaused = false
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

// Live front-touch finger: panel pixels + pressure.
private data class TouchPoint(val x: Int, val y: Int, val pressure: Float)

// View pixels to front-panel pixels, inverting the Fit letterbox.
private fun toPanelPoint(px: Float, py: Float, viewW: Int, viewH: Int, scaling: String): Pair<Int, Int>? {
    val rect = scaleRect(scaling, viewW, viewH)
    val rx = rect[0]
    val ry = rect[1]
    val rw = rect[2]
    val rh = rect[3]
    if (rw <= 0 || rh <= 0) return null
    val gx = ((px - rx) * GUEST_DISPLAY_WIDTH / rw).toInt()
    val gy = ((py - ry) * GUEST_DISPLAY_HEIGHT / rh).toInt()
    if (gx < 0 || gx >= GUEST_DISPLAY_WIDTH || gy < 0 || gy >= GUEST_DISPLAY_HEIGHT) return null
    return Pair(gx * FRONT_PANEL_WIDTH / GUEST_DISPLAY_WIDTH, gy * FRONT_PANEL_HEIGHT / GUEST_DISPLAY_HEIGHT)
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

// Send live fingers as [id, x, y, force] quads; empty when none are down.
private fun sendTouchFrame(active: Map<Int, TouchPoint>) {
    val points = IntArray(MAX_TOUCH_POINTS * 4)
    var count = 0
    for ((id, point) in active) {
        if (count >= MAX_TOUCH_POINTS) break
        val force = (point.pressure * 255f).roundToInt().coerceIn(1, 255)
        points[count * 4] = id
        points[count * 4 + 1] = point.x
        points[count * 4 + 2] = point.y
        points[count * 4 + 3] = force
        count++
    }
    NativeBridge.nativeSetTouch(0, points.copyOf(count * 4))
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
                    Text(stringResource(R.string.frame_time), fontSize = 11.sp, color = scheme.onSurface.copy(alpha = 0.7f))
                    Text(if (frameTimeMs > 0) "$frameTimeMs ms" else "-", fontSize = 11.sp, fontWeight = FontWeight.Medium)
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
                    Text(stringResource(R.string.frame_time), fontSize = 9.sp, color = scheme.onSurface.copy(alpha = 0.7f))
                    Text(if (frameTimeMs > 0) "$frameTimeMs ms" else "-", fontSize = 11.sp, fontWeight = FontWeight.Medium)
                }
            }
        }
    }
}
