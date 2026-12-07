package org.vitaslop.android.ui

import android.media.AudioAttributes
import android.media.AudioFormat
import android.media.AudioTrack
import android.view.SurfaceView
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.Pause
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.alpha
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.ui.viewinterop.AndroidView
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import org.vitaslop.android.NativeBridge
import org.vitaslop.android.R
import org.vitaslop.android.data.LibraryStore
import org.vitaslop.android.data.SettingsStore
import org.vitaslop.android.data.TitleInfo
import org.vitaslop.android.data.UiPrefsStore
import org.vitaslop.android.data.effective
import org.vitaslop.android.ui.theme.GlassSurface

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
    var paused by remember { mutableStateOf(false) }
    var showMenu by remember { mutableStateOf(false) }
    var fps by remember { mutableStateOf(0) }
    val globalSettings = remember { settingsStore.loadGlobal() }
    var settings by remember { mutableStateOf(globalSettings.effective(settingsStore.loadPatch(title.titleId))) }
    var uiPrefs by remember { mutableStateOf(uiPrefsStore.load()) }
    var surfaceView by remember { mutableStateOf<SurfaceView?>(null) }

    DisposableEffect(title.titleId) {
        val track = AudioTrack.Builder()
            .setAudioAttributes(AudioAttributes.Builder().setUsage(AudioAttributes.USAGE_GAME).setContentType(AudioAttributes.CONTENT_TYPE_MUSIC).build())
            .setAudioFormat(AudioFormat.Builder().setEncoding(AudioFormat.ENCODING_PCM_16BIT).setSampleRate(NativeBridge.SAMPLE_RATE).setChannelMask(AudioFormat.CHANNEL_OUT_STEREO).build())
            .setTransferMode(AudioTrack.MODE_STREAM)
            .setBufferSizeInBytes(AudioTrack.getMinBufferSize(NativeBridge.SAMPLE_RATE, AudioFormat.CHANNEL_OUT_STEREO, AudioFormat.ENCODING_PCM_16BIT) * 4)
            .build()
        track.play()
        var running = true
        val job = CoroutineScope(Dispatchers.Default).launch {
            try {
                val okInit = NativeBridge.nativeInit(context.filesDir.absolutePath, context.cacheDir.absolutePath, "0.1.0")
                if (!okInit) {
                    error = NativeBridge.nativeLastError()
                    return@launch
                }
                val okBoot = NativeBridge.nativeBoot(library.gameDir(title.titleId).absolutePath, settingsStore.toJson(settings), library.saveRoot().absolutePath)
                if (!okBoot) {
                    error = NativeBridge.nativeLastError().ifEmpty { context.getString(R.string.boot_failed) }
                    return@launch
                }
                booted = true
                val pcm = ShortArray(4096)
                var frames = 0
                var last = System.currentTimeMillis()
                while (isActive && running) {
                    val result = NativeBridge.nativeRunFrames(1, 100)
                    if (result == 1 || result == 2) break
                    val view = surfaceView
                    if (view != null && view.holder.surface.isValid) {
                        NativeBridge.nativePresent(view.holder.surface, view.width, view.height)
                    }
                    val n = NativeBridge.nativePollAudio(pcm, pcm.size)
                    if (n > 0) track.write(pcm, 0, n)
                    frames++
                    val now = System.currentTimeMillis()
                    if (now - last >= 1000) {
                        fps = frames
                        frames = 0
                        last = now
                    }
                    withContext(Dispatchers.Default) { Thread.sleep(1) }
                }
            } catch (e: Exception) {
                error = e.message ?: ""
            }
        }
        onDispose {
            running = false
            job.cancel()
            track.stop()
            track.release()
            NativeBridge.nativeShutdown()
        }
    }

    Box(modifier = Modifier.fillMaxSize().background(Color.Black)) {
        AndroidView(
            factory = { ctx ->
                SurfaceView(ctx).also { surfaceView = it }
            },
            modifier = Modifier.fillMaxSize()
        )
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
                PerformanceOverlay(fps = fps, layout = uiPrefs.hudLayout)
            }
        }
        if (booted) {
            Box(
                modifier = Modifier
                    .align(Alignment.TopEnd)
                    .padding(8.dp)
                    .size(40.dp)
                    .clickable { showMenu = true },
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
                    NativeBridge.nativeResume()
                    paused = false
                } else {
                    NativeBridge.nativePause()
                    paused = true
                }
            },
            onSettingsChange = { newSettings ->
                settings = newSettings
                settingsStore.persist(title.titleId, globalSettings, newSettings)
            },
            onUiPrefsChange = { newPrefs ->
                uiPrefs = newPrefs
                uiPrefsStore.save(newPrefs)
            },
            onQuit = onQuit,
            onDismiss = { showMenu = false }
        )
    }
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

// Performance HUD: dense stats, colour-coded FPS, flat surface (not glass).
@Composable
private fun PerformanceOverlay(fps: Int, layout: String) {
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
                    Text(if (fps > 0) "${1000 / fps} ms" else "—", fontSize = 11.sp, fontWeight = FontWeight.Medium)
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
                    Text(if (fps > 0) "${1000 / fps} ms" else "—", fontSize = 11.sp, fontWeight = FontWeight.Medium)
                }
            }
        }
    }
}
