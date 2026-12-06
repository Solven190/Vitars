package org.vitaslop.android.ui

import android.media.AudioAttributes
import android.media.AudioFormat
import android.media.AudioTrack
import android.view.SurfaceView
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.material.Button
import androidx.compose.material.Scaffold
import androidx.compose.material.Text
import androidx.compose.material.TopAppBar
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.unit.dp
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
import org.vitaslop.android.data.effective

// Player: SurfaceView host + render loop + AudioTrack + touch pad + game menu.
@Composable
fun PlayerScreen(
    title: TitleInfo,
    library: LibraryStore,
    settingsStore: SettingsStore,
    onQuit: () -> Unit
) {
    val context = LocalContext.current
    var booted by remember { mutableStateOf(false) }
    var error by remember { mutableStateOf("") }
    var paused by remember { mutableStateOf(false) }
    var showMenu by remember { mutableStateOf(false) }
    var fps by remember { mutableStateOf(0) }
    val settings = remember { settingsStore.loadGlobal().effective(settingsStore.loadPatch(title.titleId)) }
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

    Scaffold(
        topBar = {
            TopAppBar(title = { Text(title.title + if (settings.showFps) " - $fps ${stringResource(R.string.fps)}" else "") })
        }
    ) { padding ->
        Column(modifier = Modifier.fillMaxSize().padding(padding)) {
            Box(modifier = Modifier.fillMaxWidth().weight(1f)) {
                AndroidView(
                    factory = { ctx ->
                        SurfaceView(ctx).also { surfaceView = it }
                    },
                    modifier = Modifier.fillMaxSize()
                )
                if (error.isNotEmpty()) {
                    Text(error, modifier = Modifier.padding(16.dp))
                }
            }
            Row(modifier = Modifier.fillMaxWidth().padding(8.dp)) {
                Button(onClick = {
                    if (paused) {
                        NativeBridge.nativeResume()
                        paused = false
                    } else {
                        NativeBridge.nativePause()
                        paused = true
                    }
                }) { Text(stringResource(if (paused) R.string.resume else R.string.pause)) }
                Button(onClick = { showMenu = true }) { Text(stringResource(R.string.game_menu)) }
                Button(onClick = onQuit) { Text(stringResource(R.string.quit)) }
            }
            if (booted) {
                TouchPad(
                    settingsScale = settings.pad.scale,
                    deadzone = settings.stickDeadzone,
                    onCtrl = { buttons, lx, ly, rx, ry -> sendCtrl(buttons, lx, ly, rx, ry) }
                )
            }
        }
    }
    if (showMenu) {
        GameMenu(
            paused = paused,
            onPauseResume = {
                if (paused) {
                    NativeBridge.nativeResume()
                    paused = false
                } else {
                    NativeBridge.nativePause()
                    paused = true
                }
                showMenu = false
            },
            onQuit = onQuit,
            onDismiss = { showMenu = false }
        )
    }
}
