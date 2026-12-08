package org.vitaslop.android.ui

import android.net.Uri
import android.text.format.Formatter
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Button
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import org.vitaslop.android.R
import org.vitaslop.android.data.LibraryStore
import org.vitaslop.android.data.SaveImportException
import org.vitaslop.android.data.SaveInfo
import org.vitaslop.android.data.TitleInfo
import org.vitaslop.android.ui.theme.GlassDialogPanel
import org.vitaslop.android.ui.theme.GlassSurface
import java.io.IOException
import java.text.DateFormat
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

// Saves: the title's save container, with export, backup, import and clear.
@Composable
fun SavesScreen(title: TitleInfo, onBack: () -> Unit) {
    val context = LocalContext.current
    val resolver = context.contentResolver
    val library = remember { LibraryStore(context.filesDir) }
    val scope = rememberCoroutineScope()
    val scheme = MaterialTheme.colorScheme
    var info by remember { mutableStateOf<SaveInfo?>(null) }
    var loaded by remember { mutableStateOf(false) }
    var busy by remember { mutableStateOf(false) }
    var message by remember { mutableStateOf("") }
    var messageIsError by remember { mutableStateOf(false) }
    var confirmClear by remember { mutableStateOf(false) }
    var confirmImport by remember { mutableStateOf(false) }

    suspend fun refresh() {
        try {
            info = withContext(Dispatchers.IO) { library.saveInfo(title.titleId) }
        } catch (e: CancellationException) {
            throw e
        } catch (e: Exception) {
            message = context.getString(R.string.saves_load_failed)
            messageIsError = true
        }
        loaded = true
    }

    LaunchedEffect(title.titleId) { refresh() }

    fun runOperation(success: Int, failure: Int, block: () -> Unit) {
        if (busy) return
        busy = true
        message = ""
        messageIsError = false
        scope.launch {
            try {
                withContext(Dispatchers.IO) { block() }
                message = context.getString(success)
                refresh()
            } catch (e: CancellationException) {
                throw e
            } catch (e: SaveImportException) {
                message = context.getString(
                    if (e.wrongTitle) R.string.saves_import_wrong_title else R.string.saves_import_invalid
                )
                messageIsError = true
                refresh()
            } catch (e: Exception) {
                message = context.getString(failure)
                messageIsError = true
                refresh()
            } finally {
                busy = false
            }
        }
    }

    fun exportTo(uri: Uri, success: Int) {
        runOperation(success, R.string.saves_export_failed) {
            val output = resolver.openOutputStream(uri, "wt")
                ?: throw IOException("cannot open the picked file")
            output.use { library.exportSave(title.titleId, it) }
        }
    }

    val exportSave = rememberLauncherForActivityResult(
        ActivityResultContracts.CreateDocument("application/zip")
    ) { uri ->
        if (uri != null) exportTo(uri, R.string.saves_exported)
    }
    val backupSave = rememberLauncherForActivityResult(
        ActivityResultContracts.CreateDocument("application/zip")
    ) { uri ->
        if (uri != null) exportTo(uri, R.string.saves_backed_up)
    }
    val importSave = rememberLauncherForActivityResult(
        ActivityResultContracts.OpenDocument()
    ) { uri ->
        if (uri != null) {
            runOperation(R.string.saves_imported, R.string.saves_import_failed) {
                val input = resolver.openInputStream(uri)
                    ?: throw IOException("cannot open the picked file")
                input.use { library.importSave(title.titleId, it) }
            }
        }
    }

    val current = info
    val hasSave = current != null
    Scaffold(
        containerColor = Color.Transparent,
        topBar = { ManageTopBar(stringResource(R.string.saves) + " - " + title.title, onBack) }
    ) { padding ->
        Column(
            modifier = Modifier
                .fillMaxSize()
                .padding(padding)
                .padding(16.dp)
                .verticalScroll(rememberScrollState())
        ) {
            GlassSurface(shape = RoundedCornerShape(24.dp), modifier = Modifier.fillMaxWidth()) {
                Column(modifier = Modifier.padding(16.dp)) {
                    Text(title.title, style = MaterialTheme.typography.titleLarge, fontWeight = FontWeight.Bold)
                    Text(
                        title.titleId,
                        style = MaterialTheme.typography.bodySmall,
                        color = scheme.onSurfaceVariant
                    )
                    Spacer(modifier = Modifier.height(12.dp))
                    if (!loaded) {
                        Text(stringResource(R.string.saves_working), style = MaterialTheme.typography.bodyMedium)
                    } else if (current == null) {
                        Text(stringResource(R.string.no_saves), style = MaterialTheme.typography.bodyMedium)
                    } else {
                        Text(
                            stringResource(
                                R.string.saves_size,
                                Formatter.formatFileSize(context, current.bytes)
                            ),
                            style = MaterialTheme.typography.bodyMedium
                        )
                        Text(
                            stringResource(
                                R.string.saves_modified,
                                DateFormat.getDateTimeInstance().format(Date(current.modifiedMillis))
                            ),
                            style = MaterialTheme.typography.bodyMedium,
                            color = scheme.onSurfaceVariant
                        )
                    }
                }
            }
            Spacer(modifier = Modifier.height(16.dp))
            Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                Button(
                    onClick = { exportSave.launch("vitaslop-${title.titleId}-gamedata.zip") },
                    enabled = hasSave && !busy,
                    modifier = Modifier.height(48.dp).weight(1f),
                    shape = RoundedCornerShape(24.dp)
                ) { Text(stringResource(R.string.saves_export)) }
                Button(
                    onClick = {
                        val stamp = SimpleDateFormat("yyyyMMdd-HHmmss", Locale.US).format(Date())
                        backupSave.launch("vitaslop-${title.titleId}-gamedata-backup-$stamp.zip")
                    },
                    enabled = hasSave && !busy,
                    modifier = Modifier.height(48.dp).weight(1f),
                    shape = RoundedCornerShape(24.dp)
                ) { Text(stringResource(R.string.saves_backup)) }
            }
            Spacer(modifier = Modifier.height(8.dp))
            Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                Button(
                    onClick = {
                        if (hasSave) {
                            confirmImport = true
                        } else {
                            importSave.launch(arrayOf("application/zip", "application/octet-stream"))
                        }
                    },
                    enabled = loaded && !busy,
                    modifier = Modifier.height(48.dp).weight(1f),
                    shape = RoundedCornerShape(24.dp)
                ) { Text(stringResource(R.string.saves_import)) }
                Button(
                    onClick = { confirmClear = true },
                    enabled = hasSave && !busy,
                    modifier = Modifier.height(48.dp).weight(1f),
                    shape = RoundedCornerShape(24.dp)
                ) { Text(stringResource(R.string.saves_clear)) }
            }
            if (busy) {
                Spacer(modifier = Modifier.height(16.dp))
                LinearProgressIndicator(modifier = Modifier.fillMaxWidth())
                Text(
                    stringResource(R.string.saves_working),
                    style = MaterialTheme.typography.bodyMedium,
                    modifier = Modifier.padding(top = 8.dp)
                )
            }
            if (message.isNotEmpty()) {
                Spacer(modifier = Modifier.height(16.dp))
                Text(message, color = if (messageIsError) scheme.error else scheme.onSurface)
            }
            Spacer(modifier = Modifier.height(16.dp))
            Button(
                onClick = onBack,
                enabled = !busy,
                modifier = Modifier.height(48.dp),
                shape = RoundedCornerShape(24.dp)
            ) {
                Text(stringResource(R.string.back))
            }
        }
    }

    if (confirmImport) {
        GlassDialogPanel(onDismissRequest = { confirmImport = false }) {
            Column(modifier = Modifier.padding(20.dp), horizontalAlignment = Alignment.CenterHorizontally) {
                Text(
                    stringResource(R.string.saves_import),
                    style = MaterialTheme.typography.titleLarge,
                    fontWeight = FontWeight.Bold,
                    textAlign = TextAlign.Center,
                    modifier = Modifier.fillMaxWidth().padding(bottom = 16.dp)
                )
                Text(
                    stringResource(R.string.saves_import_replace_confirm),
                    style = MaterialTheme.typography.bodyMedium,
                    textAlign = TextAlign.Center
                )
                Spacer(modifier = Modifier.height(16.dp))
                Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    Button(
                        onClick = {
                            confirmImport = false
                            importSave.launch(arrayOf("application/zip", "application/octet-stream"))
                        },
                        modifier = Modifier.height(48.dp).weight(1f),
                        shape = RoundedCornerShape(24.dp)
                    ) { Text(stringResource(R.string.saves_import)) }
                    TextButton(
                        onClick = { confirmImport = false },
                        modifier = Modifier.height(48.dp).weight(1f),
                        shape = RoundedCornerShape(24.dp)
                    ) { Text(stringResource(R.string.cancel)) }
                }
            }
        }
    }

    if (confirmClear) {
        GlassDialogPanel(onDismissRequest = { confirmClear = false }) {
            Column(modifier = Modifier.padding(20.dp), horizontalAlignment = Alignment.CenterHorizontally) {
                Text(
                    stringResource(R.string.saves_clear),
                    style = MaterialTheme.typography.titleLarge,
                    fontWeight = FontWeight.Bold,
                    textAlign = TextAlign.Center,
                    modifier = Modifier.fillMaxWidth().padding(bottom = 16.dp)
                )
                Text(
                    stringResource(R.string.saves_clear_confirm),
                    style = MaterialTheme.typography.bodyMedium,
                    textAlign = TextAlign.Center
                )
                Spacer(modifier = Modifier.height(16.dp))
                Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    Button(
                        onClick = {
                            confirmClear = false
                            runOperation(R.string.saves_cleared, R.string.saves_clear_failed) {
                                library.clearSave(title.titleId)
                            }
                        },
                        modifier = Modifier.height(48.dp).weight(1f),
                        shape = RoundedCornerShape(24.dp)
                    ) { Text(stringResource(R.string.saves_clear)) }
                    TextButton(
                        onClick = { confirmClear = false },
                        modifier = Modifier.height(48.dp).weight(1f),
                        shape = RoundedCornerShape(24.dp)
                    ) { Text(stringResource(R.string.cancel)) }
                }
            }
        }
    }
}
