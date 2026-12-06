package org.vitaslop.android.ui

import android.net.Uri
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.material.AlertDialog
import androidx.compose.material.Button
import androidx.compose.material.OutlinedTextField
import androidx.compose.material.Scaffold
import androidx.compose.material.Text
import androidx.compose.material.TextButton
import androidx.compose.material.TopAppBar
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.unit.dp
import org.vitaslop.android.R
import org.vitaslop.android.data.LibraryStore
import org.vitaslop.android.data.TitleInfo
import org.vitaslop.android.ui.theme.GlassPanel

// Library: grid of titles, search, long-press menu entry, import.
@Composable
fun LibraryScreen(
    store: LibraryStore,
    onPlay: (TitleInfo) -> Unit,
    onTitleSettings: (TitleInfo) -> Unit,
    onSaves: (TitleInfo) -> Unit,
    onAddons: (TitleInfo) -> Unit,
    onRepatch: (TitleInfo) -> Unit,
    onSettings: () -> Unit,
    onDiagnostics: () -> Unit
) {
    var titles by remember { mutableStateOf(store.listTitles()) }
    var query by remember { mutableStateOf("") }
    var toRemove by remember { mutableStateOf<TitleInfo?>(null) }
    val picker = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocumentTree()) { uri: Uri? ->
        if (uri != null) {
            val name = uri.lastPathSegment?.substringAfterLast('/')?.takeIf { it.isNotEmpty() } ?: "game"
            val titleId = name.filter { it.isLetterOrDigit() }.takeIf { it.isNotEmpty() } ?: "game"
            store.addTitle(titleId, name)
            titles = store.listTitles()
        }
    }
    val shown = titles.filter { query.isEmpty() || it.title.contains(query, ignoreCase = true) || it.titleId.contains(query, ignoreCase = true) }

    Scaffold(
        topBar = { TopAppBar(title = { Text(stringResource(R.string.library)) }) }
    ) { padding ->
        Column(modifier = Modifier.fillMaxSize().padding(padding).padding(16.dp)) {
            OutlinedTextField(
                value = query,
                onValueChange = { query = it },
                label = { Text(stringResource(R.string.search)) },
                modifier = Modifier.fillMaxWidth()
            )
            Row(modifier = Modifier.fillMaxWidth().padding(top = 12.dp), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                Button(onClick = { picker.launch(null) }) { Text(stringResource(R.string.import_game)) }
                Button(onClick = onSettings) { Text(stringResource(R.string.settings)) }
                Button(onClick = onDiagnostics) { Text(stringResource(R.string.diagnostics)) }
            }
            if (shown.isEmpty()) {
                GlassPanel(modifier = Modifier.fillMaxWidth().padding(top = 16.dp)) {
                    Column(modifier = Modifier.padding(16.dp)) {
                        Text(stringResource(R.string.library_empty))
                        Text(stringResource(R.string.library_empty_body))
                    }
                }
            } else {
                LazyColumn(modifier = Modifier.fillMaxSize().padding(top = 12.dp), verticalArrangement = Arrangement.spacedBy(12.dp)) {
                    items(shown) { title ->
                        GlassPanel(modifier = Modifier.fillMaxWidth().clickable { onPlay(title) }) {
                            Column(modifier = Modifier.padding(16.dp)) {
                                Text(title.title)
                                Text(title.titleId)
                                Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                                    Button(onClick = { onPlay(title) }) { Text(stringResource(R.string.play)) }
                                    Button(onClick = { onTitleSettings(title) }) { Text(stringResource(R.string.settings)) }
                                    Button(onClick = { onSaves(title) }) { Text(stringResource(R.string.saves)) }
                                    Button(onClick = { onAddons(title) }) { Text(stringResource(R.string.addons)) }
                                    Button(onClick = { onRepatch(title) }) { Text(stringResource(R.string.repatch)) }
                                    Button(onClick = { toRemove = title }) { Text(stringResource(R.string.remove)) }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    val removing = toRemove
    if (removing != null) {
        AlertDialog(
            onDismissRequest = { toRemove = null },
            text = { Text(stringResource(R.string.remove_confirm)) },
            confirmButton = {
                TextButton(onClick = {
                    store.removeTitle(removing.titleId)
                    titles = store.listTitles()
                    toRemove = null
                }) { Text(stringResource(R.string.remove)) }
            },
            dismissButton = {
                TextButton(onClick = { toRemove = null }) { Text(stringResource(R.string.cancel)) }
            }
        )
    }
}
