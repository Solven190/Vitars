package org.vitaslop.android.ui

import android.content.Intent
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
import androidx.compose.foundation.lazy.LazyRow
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Button
import androidx.compose.material3.FilterChip
import androidx.compose.material3.FilterChipDefaults
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.TextField
import androidx.compose.material3.TextFieldDefaults
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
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
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.NonCancellable
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.delay
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import org.json.JSONObject
import org.vitaslop.android.NativeBridge
import org.vitaslop.android.R
import org.vitaslop.android.data.LibraryStore
import org.vitaslop.android.data.TitleInfo
import org.vitaslop.android.ui.theme.GlassDialogPanel
import org.vitaslop.android.ui.theme.GlassSurface
import org.vitaslop.android.ui.theme.LocalGlassColors
import java.io.File

// Add-ons for a title.
@Composable
fun AddonsScreen(title: TitleInfo, onBack: () -> Unit) {
    ContentScreen(
        title = title,
        headingRes = R.string.addons,
        emptyRes = R.string.no_addons,
        kind = "addon",
        allowPkg = true,
        load = { library ->
            library.listAddons(title.titleId).map { addon ->
                ContentItem(
                    key = addon.dir,
                    heading = addon.title.ifBlank { addon.dir },
                    detail = listOf(addon.contentId, addon.version)
                        .filter { it.isNotBlank() }
                        .joinToString(" · "),
                    bytes = addon.bytes,
                    enabled = !addon.disabled
                )
            }
        },
        setEnabled = { library, key, enabled ->
            library.setAddonEnabled(title.titleId, key, enabled)
        },
        remove = { library, key -> library.removeAddon(title.titleId, key) },
        onBack = onBack
    )
}

// Official update for a title.
@Composable
fun UpdatesScreen(title: TitleInfo, onBack: () -> Unit) {
    ContentScreen(
        title = title,
        headingRes = R.string.updates,
        emptyRes = R.string.no_update,
        kind = "update",
        allowPkg = true,
        load = { library ->
            val update = library.updateInfo(title.titleId)
            if (update == null) {
                emptyList()
            } else {
                listOf(
                    ContentItem(
                        key = update.titleId,
                        heading = update.title.ifBlank { title.title },
                        detail = listOf(update.contentId, update.version)
                            .filter { it.isNotBlank() }
                            .joinToString(" · "),
                        bytes = update.bytes,
                        enabled = !update.disabled
                    )
                )
            }
        },
        setEnabled = { library, _, enabled ->
            library.setUpdateEnabled(title.titleId, enabled)
        },
        remove = { library, _ -> library.removeUpdate(title.titleId) },
        onBack = onBack
    )
}

// rePatch data for a title.
@Composable
fun RepatchScreen(title: TitleInfo, onBack: () -> Unit) {
    ContentScreen(
        title = title,
        headingRes = R.string.repatch,
        emptyRes = R.string.no_repatch,
        kind = "repatch",
        allowPkg = false,
        load = { library ->
            val repatch = library.repatchInfo(title.titleId)
            if (repatch == null) {
                emptyList()
            } else {
                listOf(
                    ContentItem(
                        key = repatch.titleId,
                        heading = repatch.source.ifBlank { title.title },
                        detail = "",
                        bytes = repatch.bytes,
                        enabled = !repatch.disabled
                    )
                )
            }
        },
        setEnabled = { library, _, enabled ->
            library.setRepatchEnabled(title.titleId, enabled)
        },
        remove = { library, _ -> library.removeRepatch(title.titleId) },
        onBack = onBack
    )
}

// Installed content row.
private data class ContentItem(
    val key: String,
    val heading: String,
    val detail: String,
    val bytes: Long,
    val enabled: Boolean
)

// Content list with enable, delete and import. Picked files are copied
// to app-private staging first, then the Rust import installs them.
// Importing runs off the main thread.
@Composable
private fun ContentScreen(
    title: TitleInfo,
    headingRes: Int,
    emptyRes: Int,
    kind: String,
    allowPkg: Boolean,
    load: (LibraryStore) -> List<ContentItem>,
    setEnabled: (LibraryStore, String, Boolean) -> Unit,
    remove: (LibraryStore, String) -> Unit,
    onBack: () -> Unit
) {
    val context = LocalContext.current
    val resolver = context.contentResolver
    val library = remember { LibraryStore(context.filesDir) }
    val scope = rememberCoroutineScope()
    val scheme = MaterialTheme.colorScheme
    var items by remember { mutableStateOf<List<ContentItem>>(emptyList()) }
    var loaded by remember { mutableStateOf(false) }
    var busy by remember { mutableStateOf(false) }
    var message by remember { mutableStateOf("") }
    var messageIsError by remember { mutableStateOf(false) }
    var pendingDelete by remember { mutableStateOf<ContentItem?>(null) }
    var tab by remember { mutableStateOf(0) }
    var pkgUri by remember { mutableStateOf<Uri?>(null) }
    var pkgWorkUri by remember { mutableStateOf<Uri?>(null) }
    var pkgZrif by remember { mutableStateOf("") }
    var folderUri by remember { mutableStateOf<Uri?>(null) }
    var zipUri by remember { mutableStateOf<Uri?>(null) }
    var importing by remember { mutableStateOf(false) }
    var importJob by remember { mutableStateOf<Job?>(null) }
    var progressFraction by remember { mutableStateOf<Float?>(null) }
    var progressStage by remember { mutableStateOf("") }

    // Import mode: 0 package, 1 folder, 2 zip.
    val mode = if (allowPkg) tab else tab + 1

    DisposableEffect(Unit) {
        onDispose {
            if (importing) {
                NativeBridge.nativeCancelImport()
                importJob?.cancel()
            }
        }
    }

    suspend fun refresh() {
        try {
            items = withContext(Dispatchers.IO) { load(library) }
        } catch (e: CancellationException) {
            throw e
        } catch (e: Exception) {
            message = context.getString(R.string.content_load_failed)
            messageIsError = true
        }
        loaded = true
    }

    LaunchedEffect(title.titleId) { refresh() }

    fun runOperation(successRes: Int, block: () -> Unit) {
        if (busy || importing) return
        busy = true
        message = ""
        messageIsError = false
        scope.launch {
            try {
                withContext(Dispatchers.IO) { block() }
                message = context.getString(successRes)
                refresh()
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                message = context.getString(R.string.content_action_failed)
                messageIsError = true
                refresh()
            } finally {
                busy = false
            }
        }
    }

    fun takePersistable(uri: Uri) {
        try {
            resolver.takePersistableUriPermission(uri, Intent.FLAG_GRANT_READ_URI_PERMISSION)
        } catch (e: SecurityException) {
        }
    }

    val pickPkg = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocument()) { uri ->
        if (uri != null) {
            takePersistable(uri)
            pkgUri = uri
        }
    }
    val pickPkgWork = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocument()) { uri ->
        if (uri != null) {
            takePersistable(uri)
            pkgWorkUri = uri
        }
    }
    val pickZip = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocument()) { uri ->
        if (uri != null) {
            takePersistable(uri)
            zipUri = uri
        }
    }
    val pickFolder = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocumentTree()) { uri ->
        if (uri != null) {
            takePersistable(uri)
            folderUri = uri
        }
    }

    fun canImport(): Boolean = when (mode) {
        0 -> pkgUri != null && (pkgWorkUri != null || pkgZrif.isNotBlank())
        1 -> folderUri != null
        else -> zipUri != null
    }

    fun runImport() {
        if (busy || importing) return
        if (!NativeBridge.libraryLoaded) {
            message = context.getString(R.string.native_library_missing)
            messageIsError = true
            return
        }
        val snapMode = mode
        val snapPkg = pkgUri
        val snapPkgWork = pkgWorkUri
        val snapPkgZrif = pkgZrif
        val snapFolder = folderUri
        val snapZip = zipUri
        NativeBridge.nativeClearImportCancel()
        importing = true
        message = ""
        messageIsError = false
        progressFraction = null
        progressStage = ""
        importJob = CoroutineScope(SupervisorJob() + Dispatchers.Main).launch {
            val poller = launch {
                while (true) {
                    delay(250)
                    try {
                        val progress = JSONObject(NativeBridge.nativeImportProgress())
                        val total = progress.optLong("total", 0)
                        val done = progress.optLong("done", 0)
                        val active = progress.optBoolean("active", false)
                        progressStage = if (active) progress.optString("stage", "") else ""
                        progressFraction = if (active && total > 0) {
                            (done.toDouble() / total.toDouble()).coerceIn(0.0, 1.0).toFloat()
                        } else {
                            null
                        }
                    } catch (e: CancellationException) {
                        throw e
                    } catch (e: Exception) {
                        // Progress is advisory; the import result decides success.
                    }
                }
            }
            try {
            try {
                val outcome = withContext(Dispatchers.IO) {
                    val staging = File(context.filesDir, "import-staging-${System.nanoTime()}")
                    try {
                        val nativeActive = try {
                            JSONObject(NativeBridge.nativeImportProgress()).optBoolean("active", false)
                        } catch (e: Exception) {
                            false
                        }
                        if (nativeActive) throw IllegalStateException("another import is already running")
                        context.filesDir.listFiles()
                            ?.filter { it.name.startsWith("import-staging") }
                            ?.forEach { it.deleteRecursively() }
                        staging.mkdirs()
                        val source: String
                        val sourceName: String
                        var work = ""
                        when (snapMode) {
                            0 -> {
                                val pkgSource = snapPkg ?: throw IllegalStateException("No file picked")
                                val pkg = File(staging, "content.pkg")
                                ensureSpace(context.filesDir, documentSize(resolver, pkgSource))
                                copyUri(resolver, pkgSource, pkg)
                                val workFile = if (snapPkgZrif.isNotBlank()) {
                                    File(staging, "zrif.txt").apply { writeText(snapPkgZrif) }
                                } else {
                                    val workSource = snapPkgWork ?: throw IllegalStateException("No file picked")
                                    File(staging, "work.bin").apply { copyUri(resolver, workSource, this, 1024 * 1024) }
                                }
                                source = pkg.absolutePath
                                sourceName = fileName(resolver, pkgSource)
                                work = workFile.absolutePath
                            }
                            1 -> {
                                val folderSource = snapFolder ?: throw IllegalStateException("No file picked")
                                copyTree(resolver, folderSource, staging)
                                source = staging.absolutePath
                                sourceName = fileName(resolver, folderSource)
                            }
                            else -> {
                                val zipSource = snapZip ?: throw IllegalStateException("No file picked")
                                val file = File(staging, "content.zip")
                                ensureSpace(context.filesDir, documentSize(resolver, zipSource))
                                copyUri(resolver, zipSource, file)
                                source = file.absolutePath
                                sourceName = fileName(resolver, zipSource)
                            }
                        }
                        currentCoroutineContext().ensureActive()
                        withContext(NonCancellable) {
                            val json = NativeBridge.nativeImportContent(
                                source,
                                work,
                                library.filesRoot().absolutePath,
                                title.titleId,
                                kind,
                                sourceName
                            )
                            if (json.isEmpty()) {
                                Result.failure<Unit>(Exception("native import failed"))
                            } else {
                                Result.success(Unit)
                            }
                        }
                    } catch (e: CancellationException) {
                        throw e
                    } catch (e: Exception) {
                        Result.failure(e)
                    } catch (e: UnsatisfiedLinkError) {
                        Result.failure(e)
                    } finally {
                        // Native import has returned by here, even after cancel.
                        staging.deleteRecursively()
                    }
                }
                outcome.onSuccess {
                    message = context.getString(R.string.content_imported)
                    messageIsError = false
                    refresh()
                }.onFailure { e ->
                    val nativeError = if (e.message == "native import failed") {
                        NativeBridge.nativeLastError()
                    } else {
                        ""
                    }
                    message = when {
                        nativeError.contains("cancelled") ->
                            context.getString(R.string.import_cancelled)
                        nativeError.contains("not enough free space") ->
                            context.getString(R.string.import_no_space)
                        nativeError.contains("unsafe path") ->
                            context.getString(R.string.import_unsafe)
                        e.message?.contains("not enough free space") == true ->
                            context.getString(R.string.import_no_space)
                        e.message?.contains("Unsafe") == true ->
                            context.getString(R.string.import_unsafe)
                        e is IllegalStateException ->
                            context.getString(R.string.import_open_failed)
                        nativeError.isNotEmpty() -> nativeError
                        else -> context.getString(R.string.content_import_failed)
                    }
                    messageIsError = true
                    refresh()
                }
            } finally {
                poller.cancel()
                importing = false
            }
            } catch (e: CancellationException) {
                message = context.getString(R.string.import_cancelled)
                messageIsError = true
                scope.launch { refresh() }
            }
        }
    }

    val tabs = if (allowPkg) {
        listOf(
            stringResource(R.string.import_package),
            stringResource(R.string.import_folder),
            stringResource(R.string.import_zip)
        )
    } else {
        listOf(
            stringResource(R.string.import_folder),
            stringResource(R.string.import_zip)
        )
    }

    Scaffold(
        containerColor = Color.Transparent,
        topBar = { ManageTopBar(stringResource(headingRes) + " - " + title.title, onBack) }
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
                }
            }
            Spacer(modifier = Modifier.height(16.dp))
            if (!loaded) {
                LinearProgressIndicator(modifier = Modifier.fillMaxWidth())
                Text(
                    stringResource(R.string.saves_working),
                    style = MaterialTheme.typography.bodyMedium,
                    modifier = Modifier.padding(top = 8.dp)
                )
                Spacer(modifier = Modifier.height(16.dp))
            } else if (items.isEmpty()) {
                GlassSurface(shape = RoundedCornerShape(24.dp), modifier = Modifier.fillMaxWidth()) {
                    Text(stringResource(emptyRes), modifier = Modifier.padding(16.dp))
                }
                Spacer(modifier = Modifier.height(16.dp))
            } else {
                for (item in items) {
                    GlassSurface(shape = RoundedCornerShape(24.dp), modifier = Modifier.fillMaxWidth()) {
                        Column(modifier = Modifier.padding(16.dp)) {
                            Text(
                                item.heading,
                                style = MaterialTheme.typography.titleMedium,
                                fontWeight = FontWeight.Bold
                            )
                            if (item.detail.isNotEmpty()) {
                                Text(
                                    item.detail,
                                    style = MaterialTheme.typography.bodySmall,
                                    color = scheme.onSurfaceVariant
                                )
                            }
                            if (item.bytes > 0) {
                                Text(
                                    stringResource(
                                        R.string.saves_size,
                                        Formatter.formatFileSize(context, item.bytes)
                                    ),
                                    style = MaterialTheme.typography.bodyMedium
                                )
                            }
                            Spacer(modifier = Modifier.height(8.dp))
                            Row(verticalAlignment = Alignment.CenterVertically) {
                                Text(
                                    stringResource(R.string.content_enabled),
                                    style = MaterialTheme.typography.bodyLarge,
                                    modifier = Modifier.weight(1f)
                                )
                                Switch(
                                    checked = item.enabled,
                                    onCheckedChange = { checked ->
                                        runOperation(R.string.content_updated) {
                                            setEnabled(library, item.key, checked)
                                        }
                                    }
                                )
                            }
                            TextButton(
                                onClick = { pendingDelete = item },
                                enabled = !busy && !importing,
                                modifier = Modifier.height(48.dp),
                                shape = RoundedCornerShape(24.dp)
                            ) {
                                Text(stringResource(R.string.content_delete), color = scheme.error)
                            }
                        }
                    }
                    Spacer(modifier = Modifier.height(16.dp))
                }
            }
            LazyRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                items(tabs.size) { i ->
                    FilterChip(
                        selected = tab == i,
                        onClick = { tab = i },
                        label = { Text(tabs[i]) },
                        colors = FilterChipDefaults.filterChipColors(
                            selectedContainerColor = scheme.primary.copy(alpha = 0.28f),
                            containerColor = LocalGlassColors.current.fillTop
                        ),
                        border = FilterChipDefaults.filterChipBorder(
                            enabled = true,
                            selected = tab == i,
                            borderColor = scheme.outlineVariant,
                            selectedBorderColor = scheme.primary,
                            disabledBorderColor = scheme.outlineVariant,
                            disabledSelectedBorderColor = scheme.primary,
                            borderWidth = 1.dp,
                            selectedBorderWidth = 1.5.dp
                        )
                    )
                }
            }
            GlassSurface(shape = RoundedCornerShape(24.dp), modifier = Modifier.fillMaxWidth().padding(top = 8.dp)) {
                Column(modifier = Modifier.padding(16.dp)) {
                    when (mode) {
                        0 -> {
                            PickRow(
                                label = stringResource(R.string.import_package),
                                pickedName = pkgUri?.let { fileName(resolver, it) },
                                onPick = { pickPkg.launch(arrayOf("application/octet-stream")) }
                            )
                            PickRow(
                                label = stringResource(R.string.import_licence),
                                pickedName = pkgWorkUri?.let { fileName(resolver, it) },
                                onPick = { pickPkgWork.launch(arrayOf("*/*")) }
                            )
                            TextField(
                                value = pkgZrif,
                                onValueChange = { pkgZrif = it.take(2048) },
                                label = { Text(stringResource(R.string.import_zrif)) },
                                placeholder = { Text(stringResource(R.string.import_zrif_hint)) },
                                maxLines = 3,
                                colors = TextFieldDefaults.colors(
                                    focusedContainerColor = Color.Transparent,
                                    unfocusedContainerColor = Color.Transparent,
                                    disabledContainerColor = Color.Transparent,
                                    focusedIndicatorColor = Color.Transparent,
                                    unfocusedIndicatorColor = Color.Transparent,
                                    cursorColor = scheme.primary
                                ),
                                modifier = Modifier.fillMaxWidth().padding(vertical = 8.dp)
                            )
                            Text(stringResource(R.string.import_pkg_note), style = MaterialTheme.typography.bodyMedium, color = scheme.onSurfaceVariant)
                        }
                        1 -> {
                            PickRow(
                                label = stringResource(R.string.import_folder),
                                pickedName = folderUri?.let { fileName(resolver, it) },
                                onPick = { pickFolder.launch(null) }
                            )
                        }
                        else -> {
                            PickRow(
                                label = stringResource(R.string.import_zip),
                                pickedName = zipUri?.let { fileName(resolver, it) },
                                onPick = { pickZip.launch(arrayOf("application/zip")) }
                            )
                        }
                    }
                }
            }
            Spacer(modifier = Modifier.height(16.dp))
            Button(
                onClick = { runImport() },
                enabled = canImport() && !importing && !busy,
                modifier = Modifier.fillMaxWidth().height(48.dp),
                shape = RoundedCornerShape(24.dp)
            ) {
                Text(stringResource(R.string.content_import))
            }
            if (importing) {
                Spacer(modifier = Modifier.height(16.dp))
                val fraction = progressFraction
                if (fraction != null) {
                    LinearProgressIndicator(progress = { fraction }, modifier = Modifier.fillMaxWidth())
                } else {
                    LinearProgressIndicator(modifier = Modifier.fillMaxWidth())
                }
                val stageText = when (progressStage) {
                    "copy" -> stringResource(R.string.import_stage_copy)
                    "decrypt" -> stringResource(R.string.import_stage_decrypt)
                    "unwrap" -> stringResource(R.string.import_stage_unwrap)
                    else -> stringResource(R.string.import_stage_reading)
                }
                Text(
                    if (fraction != null) {
                        stringResource(R.string.import_progress, stageText, (fraction * 100).toInt())
                    } else {
                        stageText
                    },
                    style = MaterialTheme.typography.bodyMedium,
                    modifier = Modifier.padding(top = 8.dp)
                )
                Spacer(modifier = Modifier.height(8.dp))
                TextButton(
                    onClick = {
                        NativeBridge.nativeCancelImport()
                        importJob?.cancel()
                    },
                    modifier = Modifier.height(48.dp)
                ) {
                    Text(stringResource(R.string.cancel))
                }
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
                enabled = !busy && !importing,
                modifier = Modifier.height(48.dp),
                shape = RoundedCornerShape(24.dp)
            ) {
                Text(stringResource(R.string.back))
            }
        }
    }

    val deleteItem = pendingDelete
    if (deleteItem != null) {
        GlassDialogPanel(onDismissRequest = { pendingDelete = null }) {
            Column(modifier = Modifier.padding(20.dp), horizontalAlignment = Alignment.CenterHorizontally) {
                Text(
                    stringResource(R.string.content_delete),
                    style = MaterialTheme.typography.titleLarge,
                    fontWeight = FontWeight.Bold,
                    textAlign = TextAlign.Center,
                    modifier = Modifier.fillMaxWidth().padding(bottom = 16.dp)
                )
                Text(
                    stringResource(R.string.content_delete_confirm),
                    style = MaterialTheme.typography.bodyMedium,
                    textAlign = TextAlign.Center
                )
                Spacer(modifier = Modifier.height(16.dp))
                Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    Button(
                        onClick = {
                            pendingDelete = null
                            runOperation(R.string.content_deleted) {
                                remove(library, deleteItem.key)
                            }
                        },
                        modifier = Modifier.height(48.dp).weight(1f),
                        shape = RoundedCornerShape(24.dp)
                    ) { Text(stringResource(R.string.content_delete)) }
                    TextButton(
                        onClick = { pendingDelete = null },
                        modifier = Modifier.height(48.dp).weight(1f),
                        shape = RoundedCornerShape(24.dp)
                    ) { Text(stringResource(R.string.cancel)) }
                }
            }
        }
    }
}
