package org.vitaslop.android.ui

import android.content.ContentResolver
import android.net.Uri
import android.provider.DocumentsContract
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
import androidx.compose.material3.TopAppBar
import androidx.compose.material3.TopAppBarDefaults
import androidx.compose.runtime.Composable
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
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import kotlinx.coroutines.Dispatchers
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
    var workUri by remember { mutableStateOf<Uri?>(null) }
    var fileUri by remember { mutableStateOf<Uri?>(null) }
    var folderUri by remember { mutableStateOf<Uri?>(null) }
    var importing by remember { mutableStateOf(false) }
    var result by remember { mutableStateOf<TitleInfo?>(null) }
    var error by remember { mutableStateOf("") }
    val scope = rememberCoroutineScope()
    val scheme = MaterialTheme.colorScheme

    val pickPkg = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocument()) { uri ->
        if (uri != null) pkgUri = uri
    }
    val pickWork = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocument()) { uri ->
        if (uri != null) workUri = uri
    }
    val pickFile = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocument()) { uri ->
        if (uri != null) fileUri = uri
    }
    val pickFolder = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocumentTree()) { uri ->
        if (uri != null) folderUri = uri
    }

    fun canImport(): Boolean = when (tab) {
        0 -> pkgUri != null && workUri != null
        1 -> folderUri != null
        else -> fileUri != null
    }

    fun runImport() {
        importing = true
        error = ""
        result = null
        scope.launch {
            val outcome = withContext(Dispatchers.IO) {
                try {
                    val staging = File(context.filesDir, "import-staging")
                    staging.deleteRecursively()
                    staging.mkdirs()
                    val source: String
                    var work = ""
                    when (tab) {
                        0 -> {
                            val pkg = File(staging, fileName(resolver, pkgUri!!))
                            copyUri(resolver, pkgUri!!, pkg)
                            val workFile = File(staging, "work.bin")
                            copyUri(resolver, workUri!!, workFile)
                            source = pkg.absolutePath
                            work = workFile.absolutePath
                        }
                        1 -> {
                            copyTree(resolver, folderUri!!, staging)
                            source = staging.absolutePath
                        }
                        2 -> {
                            val file = File(staging, fileName(resolver, fileUri!!))
                            copyUri(resolver, fileUri!!, file)
                            source = file.absolutePath
                            if (workUri != null) {
                                val workFile = File(staging, "work.bin")
                                copyUri(resolver, workUri!!, workFile)
                                work = workFile.absolutePath
                            }
                        }
                        else -> {
                            val file = File(staging, fileName(resolver, fileUri!!))
                            copyUri(resolver, fileUri!!, file)
                            source = file.absolutePath
                        }
                    }
                    val json = NativeBridge.nativeImport(source, work, library.libraryDir().absolutePath)
                    if (json.isEmpty()) {
                        Result.failure<String>(Exception(NativeBridge.nativeLastError().ifEmpty { context.getString(R.string.import_failed) }))
                    } else {
                        Result.success(json)
                    }
                } catch (e: Exception) {
                    Result.failure(e)
                } finally {
                    File(context.filesDir, "import-staging").deleteRecursively()
                }
            }
            outcome.onSuccess { json ->
                val obj = JSONObject(json)
                result = library.addTitle(
                    obj.getString("titleId"),
                    obj.optString("title", obj.getString("titleId")),
                    obj.optString("appVersion", ""),
                    obj.optLong("bytes", 0)
                )
            }.onFailure { e ->
                error = e.message ?: context.getString(R.string.import_failed)
            }
            importing = false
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
                                    onPick = { pickPkg.launch(arrayOf("*/*")) }
                                )
                                PickRow(
                                    label = stringResource(R.string.import_licence),
                                    pickedName = workUri?.let { fileName(resolver, it) },
                                    onPick = { pickWork.launch(arrayOf("*/*")) }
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
                                    pickedName = fileUri?.let { fileName(resolver, it) },
                                    onPick = { pickFile.launch(arrayOf("*/*")) }
                                )
                                PickRow(
                                    label = stringResource(R.string.import_licence),
                                    pickedName = workUri?.let { fileName(resolver, it) },
                                    onPick = { pickWork.launch(arrayOf("*/*")) }
                                )
                                Text(stringResource(R.string.import_zip_note), style = MaterialTheme.typography.bodyMedium, color = scheme.onSurfaceVariant)
                            }
                            else -> {
                                PickRow(
                                    label = stringResource(R.string.import_homebrew),
                                    pickedName = fileUri?.let { fileName(resolver, it) },
                                    onPick = { pickFile.launch(arrayOf("*/*")) }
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
                    LinearProgressIndicator(modifier = Modifier.fillMaxWidth())
                    Text(stringResource(R.string.importing), style = MaterialTheme.typography.bodyMedium, modifier = Modifier.padding(top = 8.dp))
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
                                ) { Text(stringResource(R.string.cancel)) }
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
private fun PickRow(label: String, pickedName: String?, onPick: () -> Unit) {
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
private fun fileName(resolver: ContentResolver, uri: Uri): String {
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
private fun copyUri(resolver: ContentResolver, uri: Uri, dest: File) {
    val input = resolver.openInputStream(uri) ?: throw IllegalStateException("Cannot open picked file")
    input.use { src ->
        dest.outputStream().use { dst -> src.copyTo(dst) }
    }
}

// Copy a picked folder tree into staging.
private fun copyTree(resolver: ContentResolver, treeUri: Uri, dest: File, parentDocId: String? = null) {
    val parentId = parentDocId ?: DocumentsContract.getTreeDocumentId(treeUri)
    val childrenUri = DocumentsContract.buildChildDocumentsUriUsingTree(treeUri, parentId)
    val projection = arrayOf(
        DocumentsContract.Document.COLUMN_DOCUMENT_ID,
        DocumentsContract.Document.COLUMN_DISPLAY_NAME,
        DocumentsContract.Document.COLUMN_MIME_TYPE
    )
    resolver.query(childrenUri, projection, null, null, null)?.use { cursor ->
        val idIndex = cursor.getColumnIndexOrThrow(DocumentsContract.Document.COLUMN_DOCUMENT_ID)
        val nameIndex = cursor.getColumnIndexOrThrow(DocumentsContract.Document.COLUMN_DISPLAY_NAME)
        val mimeIndex = cursor.getColumnIndexOrThrow(DocumentsContract.Document.COLUMN_MIME_TYPE)
        while (cursor.moveToNext()) {
            val docId = cursor.getString(idIndex)
            val name = cursor.getString(nameIndex) ?: continue
            val mime = cursor.getString(mimeIndex)
            val docUri = DocumentsContract.buildDocumentUriUsingTree(treeUri, docId)
            if (mime == DocumentsContract.Document.MIME_TYPE_DIR) {
                val dir = File(dest, name)
                dir.mkdirs()
                copyTree(resolver, treeUri, dir, docId)
            } else {
                val input = resolver.openInputStream(docUri) ?: throw IllegalStateException("Cannot open picked file")
                input.use { src ->
                    File(dest, name).outputStream().use { dst -> src.copyTo(dst) }
                }
            }
        }
    }
}
