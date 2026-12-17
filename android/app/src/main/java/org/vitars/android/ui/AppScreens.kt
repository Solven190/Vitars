package org.vitars.android.ui

import android.content.Intent
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Button
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import java.io.File
import java.io.RandomAccessFile
import org.vitars.android.NativeBridge
import org.vitars.android.R
import org.vitars.android.ui.theme.GlassSurface

// Run log file written by the native bridge.
private const val LOG_FILE_NAME = "vitars.log"

// Bytes of the log shared at most, from the tail.
private const val MAX_SHARE_BYTES = 128 * 1024

// Diagnostics: engine version, info, last error.
@Composable
fun DiagnosticsScreen(onBack: () -> Unit) {
    val context = LocalContext.current
    val scheme = MaterialTheme.colorScheme
    var version by remember { mutableStateOf("") }
    var engineInfo by remember { mutableStateOf("") }
    var lastError by remember { mutableStateOf("") }
    var hasLog by remember { mutableStateOf(false) }
    var loadFailed by remember { mutableStateOf(!NativeBridge.libraryLoaded) }
    fun refresh() {
        if (!NativeBridge.libraryLoaded) {
            loadFailed = true
            return
        }
        try {
            version = NativeBridge.nativeVersion()
            engineInfo = NativeBridge.nativeEngineInfo()
            lastError = NativeBridge.nativeLastError()
            hasLog = File(context.filesDir, LOG_FILE_NAME).exists()
            loadFailed = false
        } catch (e: Exception) {
            loadFailed = true
        } catch (e: LinkageError) {
            loadFailed = true
        }
    }
    fun shareLog() {
        val file = File(context.filesDir, LOG_FILE_NAME)
        // Bounded tail read.
        val (bytes, truncated) = try {
            RandomAccessFile(file, "r").use { log ->
                val length = log.length()
                val count = minOf(length, MAX_SHARE_BYTES.toLong()).toInt()
                val tail = ByteArray(count)
                log.seek(length - count)
                log.readFully(tail)
                tail to (length > count)
            }
        } catch (e: Exception) {
            return
        }
        if (bytes.isEmpty()) return
        var start = 0
        if (truncated) {
            while (start < bytes.size && bytes[start] != '\n'.code.toByte()) start++
            if (start < bytes.size) start++
        }
        val text = String(bytes, start, bytes.size - start, Charsets.UTF_8)
        // Fault summary first, then the tail.
        val marker = "fault summary:"
        val at = text.lastIndexOf(marker)
        val sharedText = if (at < 0) {
            text
        } else {
            val lineStart = text.lastIndexOf('\n', at - 1) + 1
            val summary = text.substring(lineStart).trimEnd()
            val rest = text.substring(0, lineStart).trimEnd()
            if (rest.isEmpty()) summary else summary + "\n\n" + rest
        }
        val intent = Intent(Intent.ACTION_SEND).apply {
            type = "text/plain"
            putExtra(Intent.EXTRA_SUBJECT, "vitars log")
            putExtra(Intent.EXTRA_TEXT, sharedText)
        }
        context.startActivity(Intent.createChooser(intent, null))
    }
    LaunchedEffect(Unit) { refresh() }
    Scaffold(
        containerColor = Color.Transparent,
        topBar = { ManageTopBar(stringResource(R.string.diagnostics), onBack) }
    ) { padding ->
        Column(modifier = Modifier.fillMaxSize().padding(padding).padding(16.dp)) {
            GlassSurface(shape = RoundedCornerShape(24.dp), modifier = Modifier.fillMaxWidth()) {
                Column(modifier = Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                    if (loadFailed) {
                        Text(stringResource(R.string.native_library_missing), color = scheme.error)
                    }
                    Text(stringResource(R.string.version) + ": " + version.ifEmpty { "-" })
                    Text(stringResource(R.string.engine_info) + ": " + engineInfo.ifEmpty { "-" })
                    Text(stringResource(R.string.last_error) + ": " + lastError.ifEmpty { "-" })
                }
            }
            Spacer(modifier = Modifier.height(16.dp))
            Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                Button(onClick = onBack, modifier = Modifier.height(48.dp).weight(1f), shape = RoundedCornerShape(24.dp)) {
                    Text(stringResource(R.string.back))
                }
                Button(onClick = { refresh() }, modifier = Modifier.height(48.dp).weight(1f), shape = RoundedCornerShape(24.dp)) {
                    Text(stringResource(R.string.refresh))
                }
                Button(onClick = { shareLog() }, enabled = hasLog, modifier = Modifier.height(48.dp).weight(1f), shape = RoundedCornerShape(24.dp)) {
                    Text(stringResource(R.string.share_log))
                }
            }
        }
    }
}

// About.
@Composable
fun AboutScreen(onBack: () -> Unit) {
    Scaffold(
        containerColor = Color.Transparent,
        topBar = { ManageTopBar(stringResource(R.string.about), onBack) }
    ) { padding ->
        Column(modifier = Modifier.fillMaxSize().padding(padding).padding(16.dp)) {
            GlassSurface(shape = RoundedCornerShape(24.dp), modifier = Modifier.fillMaxWidth()) {
                Column(modifier = Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                    Text("vitars 0.1.0", style = MaterialTheme.typography.titleLarge, fontWeight = FontWeight.Bold)
                    Text(stringResource(R.string.about_body))
                }
            }
            Spacer(modifier = Modifier.height(16.dp))
            Button(onClick = onBack, modifier = Modifier.height(48.dp), shape = RoundedCornerShape(24.dp)) {
                Text(stringResource(R.string.back))
            }
        }
    }
}
