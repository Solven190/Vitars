package org.vitaslop.android.ui

import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.padding
import androidx.compose.material.Button
import androidx.compose.material.Scaffold
import androidx.compose.material.Text
import androidx.compose.material.TopAppBar
import androidx.compose.runtime.Composable
import androidx.compose.ui.Modifier
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.unit.dp
import org.vitaslop.android.NativeBridge
import org.vitaslop.android.R
import org.vitaslop.android.data.TitleInfo

// Saves: per-title save entries (gamedata.zip under saves/<titleId>).
@Composable
fun SavesScreen(title: TitleInfo, onBack: () -> Unit) {
    Scaffold(topBar = { TopAppBar(title = { Text(stringResource(R.string.saves) + " - " + title.title) }) }) { padding ->
        Column(modifier = Modifier.fillMaxSize().padding(padding).padding(16.dp)) {
            Text(stringResource(R.string.no_saves))
            Button(onClick = onBack) { Text(stringResource(R.string.cancel)) }
        }
    }
}

// Add-ons and rePatch: full pages, same pattern as Saves.
@Composable
fun AddonsScreen(title: TitleInfo, onBack: () -> Unit) {
    Scaffold(topBar = { TopAppBar(title = { Text(stringResource(R.string.addons) + " - " + title.title) }) }) { padding ->
        Column(modifier = Modifier.fillMaxSize().padding(padding).padding(16.dp)) {
            Text(stringResource(R.string.no_addons))
            Button(onClick = onBack) { Text(stringResource(R.string.cancel)) }
        }
    }
}

// rePatch: per-title patch files, same full-page pattern as Add-ons.
@Composable
fun RepatchScreen(title: TitleInfo, onBack: () -> Unit) {
    Scaffold(topBar = { TopAppBar(title = { Text(stringResource(R.string.repatch) + " - " + title.title) }) }) { padding ->
        Column(modifier = Modifier.fillMaxSize().padding(padding).padding(16.dp)) {
            Text(stringResource(R.string.no_addons))
            Button(onClick = onBack) { Text(stringResource(R.string.cancel)) }
        }
    }
}

// Diagnostics: engine version, info, last error.
@Composable
fun DiagnosticsScreen(onBack: () -> Unit) {
    Scaffold(topBar = { TopAppBar(title = { Text(stringResource(R.string.diagnostics)) }) }) { padding ->
        Column(modifier = Modifier.fillMaxSize().padding(padding).padding(16.dp)) {
            Text(stringResource(R.string.version) + ": " + NativeBridge.nativeVersion())
            Text(stringResource(R.string.engine_info) + ": " + NativeBridge.nativeEngineInfo())
            Text(stringResource(R.string.last_error) + ": " + NativeBridge.nativeLastError())
            Button(onClick = onBack) { Text(stringResource(R.string.cancel)) }
        }
    }
}

// About and Welcome.
@Composable
fun AboutScreen(onBack: () -> Unit) {
    Scaffold(topBar = { TopAppBar(title = { Text(stringResource(R.string.about)) }) }) { padding ->
        Column(modifier = Modifier.fillMaxSize().padding(padding).padding(16.dp)) {
            Text("vitaslop 0.1.0")
            Text(stringResource(R.string.welcome_body))
            Button(onClick = onBack) { Text(stringResource(R.string.cancel)) }
        }
    }
}

@Composable
fun WelcomeScreen(onDone: () -> Unit) {
    Scaffold(topBar = { TopAppBar(title = { Text(stringResource(R.string.welcome_title)) }) }) { padding ->
        Column(modifier = Modifier.fillMaxSize().padding(padding).padding(16.dp)) {
            Text(stringResource(R.string.welcome_body))
            Button(onClick = onDone) { Text(stringResource(R.string.get_started)) }
        }
    }
}
