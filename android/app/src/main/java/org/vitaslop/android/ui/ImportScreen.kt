package org.vitaslop.android.ui

import android.content.ContentResolver
import android.content.Intent
import android.net.Uri
import android.provider.DocumentsContract
import android.os.StatFs
import android.provider.OpenableColumns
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
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.LazyRow
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.filled.ArrowBack
import androidx.compose.material3.Button
import androidx.compose.material3.FilterChip
import androidx.compose.material3.FilterChipDefaults
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.TextField
import androidx.compose.material3.TextFieldDefaults
import androidx.compose.material3.TopAppBar
import androidx.compose.material3.TopAppBarDefaults
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.CoroutineScope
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
import org.vitaslop.android.ui.theme.GlassSurface
import org.vitaslop.android.ui.theme.LocalGlassColors
import java.io.File
import java.io.InputStream
import java.io.OutputStream

// Import: package / folder / zip / homebrew (.vpk). Picked files are copied
// to app-private staging first, then the Rust import decrypts them into
// the library. Importing runs off the main thread.
@Composable
fun ImportScreen(
    library: LibraryStore,
    onDone: () -> Unit,
    onPlay: (TitleInfo) -> Unit
) {
    val context = LocalContext.current
    val resolver = context.contentResolver
    var tab by remember { mutableStateOf(0) }
    var pkgUri by remember { mutableStateOf<Uri?>(null) }
    var pkgWorkUri by remember { mutableStateOf<Uri?>(null) }
    var pkgZrif by remember { mutableStateOf("") }
    var folderUri by remember { mutableStateOf<Uri?>(null) }
    var zipUri by remember { mutableStateOf<Uri?>(null) }
    var vpkUri by remember { mutableStateOf<Uri?>(null) }
    var importing by remember { mutableStateOf(false) }
    var result by remember { mutableStateOf<TitleInfo?>(null) }
    var error by remember { mutableStateOf("") }
    var importJob by remember { mutableStateOf<Job?>(null) }
    var progressFraction by remember { mutableStateOf<Float?>(null) }
    var progressStage by remember { mutableStateOf("") }
    val scheme = MaterialTheme.colorScheme

    DisposableEffect(Unit) {
        onDispose {
            if (importing) {
                NativeBridge.nativeCancelImport()
                importJob?.cancel()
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
    val pickVpk = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocument()) { uri ->
        if (uri != null) {
            takePersistable(uri)
            vpkUri = uri
        }
    }
    val pickFolder = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocumentTree()) { uri ->
        if (uri != null) {
            takePersistable(uri)
            folderUri = uri
        }
    }

    fun canImport(): Boolean = when (tab) {
        0 -> pkgUri != null && (pkgWorkUri != null || pkgZrif.isNotBlank())
        1 -> folderUri != null
        2 -> zipUri != null
        else -> vpkUri != null
    }

    fun runImport() {
        if (!NativeBridge.libraryLoaded) {
            error = context.getString(R.string.native_library_missing)
            return
        }
        val snapTab = tab
        val snapPkg = pkgUri
        val snapPkgWork = pkgWorkUri
        val snapPkgZrif = pkgZrif
        val snapFolder = folderUri
        val snapZip = zipUri
        val snapVpk = vpkUri
        NativeBridge.nativeClearImportCancel()
        importing = true
        error = ""
        result = null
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
                        var work = ""
                        when (snapTab) {
                            0 -> {
                                val pkgSource = snapPkg ?: throw IllegalStateException("No file picked")
                                val pkg = File(staging, "game.pkg")
                                ensureSpace(context.filesDir, documentSize(resolver, pkgSource))
                                copyUri(resolver, pkgSource, pkg)
                                val workFile = if (snapPkgZrif.isNotBlank()) {
                                    File(staging, "zrif.txt").apply { writeText(snapPkgZrif) }
                                } else {
                                    val workSource = snapPkgWork ?: throw IllegalStateException("No file picked")
                                    File(staging, "work.bin").apply { copyUri(resolver, workSource, this, 1024 * 1024) }
                                }
                                source = pkg.absolutePath
                                work = workFile.absolutePath
                            }
                            1 -> {
                                val folderSource = snapFolder ?: throw IllegalStateException("No file picked")
                                copyTree(resolver, folderSource, staging)
                                source = staging.absolutePath
                            }
                            2 -> {
                                val zipSource = snapZip ?: throw IllegalStateException("No file picked")
                                val file = File(staging, "game.zip")
                                ensureSpace(context.filesDir, documentSize(resolver, zipSource))
                                copyUri(resolver, zipSource, file)
                                source = file.absolutePath
                            }
                            else -> {
                                val vpkSource = snapVpk ?: throw IllegalStateException("No file picked")
                                val file = File(staging, "game.vpk")
                                ensureSpace(context.filesDir, documentSize(resolver, vpkSource))
                                copyUri(resolver, vpkSource, file)
                                source = file.absolutePath
                            }
                        }
                        currentCoroutineContext().ensureActive()
                        withContext(NonCancellable) {
                            val json = NativeBridge.nativeImport(source, work, library.libraryDir().absolutePath)
                            if (json.isEmpty()) {
                                Result.failure<TitleInfo>(Exception("native import failed"))
                            } else {
                                val obj = JSONObject(json)
                                Result.success(
                                    library.addTitle(
                                        obj.getString("titleId"),
                                        obj.optString("title", obj.getString("titleId")),
                                        obj.optString("appVersion", ""),
                                        obj.optLong("bytes", 0)
                                    )
                                )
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
                outcome.onSuccess { imported ->
                    result = imported
                }.onFailure { e ->
                    val nativeError = if (e.message == "native import failed") {
                        NativeBridge.nativeLastError()
                    } else {
                        ""
                    }
                    error = when {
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
                        else -> context.getString(R.string.import_failed)
                    }
                }
            } finally {
                poller.cancel()
                importing = false
            }
            } catch (e: CancellationException) {
                error = context.getString(R.string.import_cancelled)
            }
        }
    }

    val tabs = listOf(
        stringResource(R.string.import_package),
        stringResource(R.string.import_folder),
        stringResource(R.string.import_zip),
        stringResource(R.string.import_homebrew)
    )

    Scaffold(
        containerColor = Color.Transparent,
        topBar = {
            TopAppBar(
                title = { Text(stringResource(R.string.import_game)) },
                navigationIcon = {
                    IconButton(onClick = onDone) {
                        Icon(Icons.AutoMirrored.Filled.ArrowBack, contentDescription = null, modifier = Modifier.size(24.dp))
                    }
                },
                colors = TopAppBarDefaults.topAppBarColors(containerColor = Color.Transparent)
            )
        }
    ) { padding ->
        LazyColumn(modifier = Modifier.fillMaxSize().padding(padding).padding(16.dp)) {
            item {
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
            }
            item {
                GlassSurface(shape = RoundedCornerShape(24.dp), modifier = Modifier.fillMaxWidth().padding(top = 8.dp)) {
                    Column(modifier = Modifier.padding(16.dp)) {
                        when (tab) {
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
                                Text(stringResource(R.string.import_folder_note), style = MaterialTheme.typography.bodyMedium, color = scheme.onSurfaceVariant)
                            }
                            2 -> {
                                PickRow(
                                    label = stringResource(R.string.import_zip),
                                    pickedName = zipUri?.let { fileName(resolver, it) },
                                    onPick = { pickZip.launch(arrayOf("application/zip")) }
                                )
                                Text(stringResource(R.string.import_zip_note), style = MaterialTheme.typography.bodyMedium, color = scheme.onSurfaceVariant)
                            }
                            else -> {
                                PickRow(
                                    label = stringResource(R.string.import_homebrew),
                                    pickedName = vpkUri?.let { fileName(resolver, it) },
                                    onPick = { pickVpk.launch(arrayOf("application/zip")) }
                                )
                                Text(stringResource(R.string.import_vpk_note), style = MaterialTheme.typography.bodyMedium, color = scheme.onSurfaceVariant)
                            }
                        }
                    }
                }
            }
            item {
                Spacer(modifier = Modifier.height(16.dp))
                Button(
                    onClick = { runImport() },
                    enabled = canImport() && !importing,
                    modifier = Modifier.fillMaxWidth().height(48.dp),
                    shape = RoundedCornerShape(24.dp)
                ) {
                    Text(stringResource(R.string.import_game))
                }
            }
            if (importing) {
                item {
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
            }
            if (error.isNotEmpty()) {
                item {
                    Spacer(modifier = Modifier.height(16.dp))
                    Text(error, color = scheme.error)
                }
            }
            val imported = result
            if (imported != null) {
                item {
                    Spacer(modifier = Modifier.height(16.dp))
                    GlassSurface(shape = RoundedCornerShape(24.dp), modifier = Modifier.fillMaxWidth()) {
                        Column(modifier = Modifier.padding(16.dp)) {
                            Text(imported.title, style = MaterialTheme.typography.titleLarge, fontWeight = FontWeight.Bold)
                            Text(imported.titleId, style = MaterialTheme.typography.bodySmall, color = scheme.onSurfaceVariant)
                            Spacer(modifier = Modifier.height(16.dp))
                            Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                                Button(
                                    onClick = { onPlay(imported) },
                                    modifier = Modifier.height(48.dp).weight(1f),
                                    shape = RoundedCornerShape(24.dp)
                                ) { Text(stringResource(R.string.play)) }
                                Button(
                                    onClick = onDone,
                                    modifier = Modifier.height(48.dp).weight(1f),
                                    shape = RoundedCornerShape(24.dp)
                                ) { Text(stringResource(R.string.back)) }
                            }
                        }
                    }
                }
            }
        }
    }
}

// File picker row: label, picked name, pick button.
@Composable
internal fun PickRow(label: String, pickedName: String?, onPick: () -> Unit) {
    val scheme = MaterialTheme.colorScheme
    Row(
        modifier = Modifier.fillMaxWidth().padding(vertical = 8.dp),
        verticalAlignment = Alignment.CenterVertically
    ) {
        Column(modifier = Modifier.weight(1f).padding(end = 16.dp)) {
            Text(label, style = MaterialTheme.typography.bodyLarge, fontWeight = FontWeight.Medium)
            Text(
                pickedName ?: stringResource(R.string.not_picked),
                style = MaterialTheme.typography.bodyMedium,
                color = scheme.onSurfaceVariant,
                maxLines = 1,
                overflow = TextOverflow.Ellipsis
            )
        }
        Button(onClick = onPick, shape = RoundedCornerShape(24.dp)) {
            Text(stringResource(R.string.pick))
        }
    }
}

// Display name of a picked document.
internal fun fileName(resolver: ContentResolver, uri: Uri): String {
    resolver.query(uri, arrayOf(OpenableColumns.DISPLAY_NAME), null, null, null)?.use { cursor ->
        if (cursor.moveToFirst()) {
            val index = cursor.getColumnIndex(OpenableColumns.DISPLAY_NAME)
            if (index >= 0) {
                val name = cursor.getString(index)
                if (!name.isNullOrEmpty()) return name
            }
        }
    }
    return uri.lastPathSegment?.substringAfterLast('/')?.takeIf { it.isNotEmpty() } ?: "game"
}

// Copy one picked document into staging.
internal suspend fun copyUri(resolver: ContentResolver, uri: Uri, dest: File, maxBytes: Long = Long.MAX_VALUE) {
    val input = resolver.openInputStream(uri) ?: throw IllegalStateException("Cannot open picked file")
    input.use { src ->
        dest.outputStream().use { dst -> copyStream(src, dst, maxBytes, dest.parentFile) }
    }
}

// Chunked stream copy, cancellable between chunks.
private suspend fun copyStream(
    src: InputStream,
    dst: OutputStream,
    maxBytes: Long = Long.MAX_VALUE,
    spaceDir: File? = null
) {
    val buffer = ByteArray(8192)
    var copied = 0L
    var sinceSpaceCheck = 0L
    while (true) {
        currentCoroutineContext().ensureActive()
        val read = src.read(buffer)
        if (read < 0) break
        copied += read
        sinceSpaceCheck += read
        if (copied > maxBytes) throw IllegalStateException("Picked file is too large")
        if (spaceDir != null && sinceSpaceCheck >= 32L * 1024 * 1024) {
            sinceSpaceCheck = 0
            ensureSpace(spaceDir, 0)
        }
        dst.write(buffer, 0, read)
    }
}

// Copy a picked folder tree into staging.
internal suspend fun copyTree(resolver: ContentResolver, treeUri: Uri, dest: File, parentDocId: String? = null) {
    val parentId = parentDocId ?: DocumentsContract.getTreeDocumentId(treeUri)
    val childrenUri = DocumentsContract.buildChildDocumentsUriUsingTree(treeUri, parentId)
    val projection = arrayOf(
        DocumentsContract.Document.COLUMN_DOCUMENT_ID,
        DocumentsContract.Document.COLUMN_DISPLAY_NAME,
        DocumentsContract.Document.COLUMN_MIME_TYPE
    )
    val cursor = resolver.query(childrenUri, projection, null, null, null)
        ?: throw IllegalStateException("Cannot list picked folder")
    cursor.use {
        val idIndex = cursor.getColumnIndexOrThrow(DocumentsContract.Document.COLUMN_DOCUMENT_ID)
        val nameIndex = cursor.getColumnIndexOrThrow(DocumentsContract.Document.COLUMN_DISPLAY_NAME)
        val mimeIndex = cursor.getColumnIndexOrThrow(DocumentsContract.Document.COLUMN_MIME_TYPE)
        val seenNames = mutableSetOf<String>()
        while (cursor.moveToNext()) {
            currentCoroutineContext().ensureActive()
            val docId = cursor.getString(idIndex)
            val name = cursor.getString(nameIndex) ?: continue
            if (!isSafeName(name)) throw IllegalStateException("Unsafe file name in picked folder")
            if (!seenNames.add(name.lowercase())) throw IllegalStateException("Duplicate file name in picked folder")
            val mime = cursor.getString(mimeIndex)
            val docUri = DocumentsContract.buildDocumentUriUsingTree(treeUri, docId)
            if (mime == DocumentsContract.Document.MIME_TYPE_DIR) {
                val dir = File(dest, name)
                dir.mkdirs()
                copyTree(resolver, treeUri, dir, docId)
            } else {
                val input = resolver.openInputStream(docUri) ?: throw IllegalStateException("Cannot open picked file")
                input.use { src ->
                    File(dest, name).outputStream().use { dst -> copyStream(src, dst, spaceDir = dest) }
                }
            }
        }
    }
}

// A picked name must be one plain path component.
private fun isSafeName(name: String): Boolean =
    name.isNotEmpty() && name != "." && name != ".." &&
        !name.contains('/') && !name.contains('\\') && !name.contains('\u0000')

// Size of a picked document when the provider reports it.
internal fun documentSize(resolver: ContentResolver, uri: Uri): Long {
    resolver.query(uri, arrayOf(OpenableColumns.SIZE), null, null, null)?.use { cursor ->
        if (cursor.moveToFirst()) {
            val index = cursor.getColumnIndex(OpenableColumns.SIZE)
            if (index >= 0 && !cursor.isNull(index)) return cursor.getLong(index)
        }
    }
    return 0
}

// Require room for the staged copy plus a working reserve.
internal fun ensureSpace(dir: File, required: Long) {
    val available = StatFs(dir.absolutePath).availableBytes
    val needed = required + 16L * 1024 * 1024
    if (available < needed) {
        throw IllegalStateException("not enough free space for import")
    }
}
