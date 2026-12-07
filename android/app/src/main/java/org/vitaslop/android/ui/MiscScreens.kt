package org.vitaslop.android.ui

import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.displayCutoutPadding
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.offset
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.statusBarsPadding
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.filled.ArrowBack
import androidx.compose.material3.Button
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.TopAppBar
import androidx.compose.material3.TopAppBarDefaults
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import org.vitaslop.android.NativeBridge
import org.vitaslop.android.R
import org.vitaslop.android.data.TitleInfo
import org.vitaslop.android.ui.theme.GlassSurface

// Transparent top bar with a back arrow.
@Composable
private fun BackTopBar(title: String, onBack: () -> Unit) {
    TopAppBar(
        title = { Text(title) },
        navigationIcon = {
            IconButton(onClick = onBack) {
                Icon(Icons.AutoMirrored.Filled.ArrowBack, contentDescription = null, modifier = Modifier.size(24.dp))
            }
        },
        colors = TopAppBarDefaults.topAppBarColors(containerColor = Color.Transparent)
    )
}

// Saves: per-title save entries (gamedata.zip under saves/<titleId>).
@Composable
fun SavesScreen(title: TitleInfo, onBack: () -> Unit) {
    Scaffold(
        containerColor = Color.Transparent,
        topBar = { BackTopBar(stringResource(R.string.saves) + " - " + title.title, onBack) }
    ) { padding ->
        Column(modifier = Modifier.fillMaxSize().padding(padding).padding(16.dp)) {
            GlassSurface(shape = RoundedCornerShape(24.dp), modifier = Modifier.fillMaxWidth()) {
                Text(stringResource(R.string.no_saves), modifier = Modifier.padding(16.dp))
            }
            Spacer(modifier = Modifier.height(16.dp))
            Button(onClick = onBack, modifier = Modifier.height(48.dp), shape = RoundedCornerShape(24.dp)) {
                Text(stringResource(R.string.cancel))
            }
        }
    }
}

// Add-ons and rePatch: full pages, same pattern as Saves.
@Composable
fun AddonsScreen(title: TitleInfo, onBack: () -> Unit) {
    Scaffold(
        containerColor = Color.Transparent,
        topBar = { BackTopBar(stringResource(R.string.addons) + " - " + title.title, onBack) }
    ) { padding ->
        Column(modifier = Modifier.fillMaxSize().padding(padding).padding(16.dp)) {
            GlassSurface(shape = RoundedCornerShape(24.dp), modifier = Modifier.fillMaxWidth()) {
                Text(stringResource(R.string.no_addons), modifier = Modifier.padding(16.dp))
            }
            Spacer(modifier = Modifier.height(16.dp))
            Button(onClick = onBack, modifier = Modifier.height(48.dp), shape = RoundedCornerShape(24.dp)) {
                Text(stringResource(R.string.cancel))
            }
        }
    }
}

// rePatch: per-title patch files, same full-page pattern as Add-ons.
@Composable
fun RepatchScreen(title: TitleInfo, onBack: () -> Unit) {
    Scaffold(
        containerColor = Color.Transparent,
        topBar = { BackTopBar(stringResource(R.string.repatch) + " - " + title.title, onBack) }
    ) { padding ->
        Column(modifier = Modifier.fillMaxSize().padding(padding).padding(16.dp)) {
            GlassSurface(shape = RoundedCornerShape(24.dp), modifier = Modifier.fillMaxWidth()) {
                Text(stringResource(R.string.no_addons), modifier = Modifier.padding(16.dp))
            }
            Spacer(modifier = Modifier.height(16.dp))
            Button(onClick = onBack, modifier = Modifier.height(48.dp), shape = RoundedCornerShape(24.dp)) {
                Text(stringResource(R.string.cancel))
            }
        }
    }
}

// Diagnostics: engine version, info, last error.
@Composable
fun DiagnosticsScreen(onBack: () -> Unit) {
    var version by remember { mutableStateOf("") }
    var engineInfo by remember { mutableStateOf("") }
    var lastError by remember { mutableStateOf("") }
    LaunchedEffect(Unit) {
        version = NativeBridge.nativeVersion()
        engineInfo = NativeBridge.nativeEngineInfo()
        lastError = NativeBridge.nativeLastError()
    }
    Scaffold(
        containerColor = Color.Transparent,
        topBar = { BackTopBar(stringResource(R.string.diagnostics), onBack) }
    ) { padding ->
        Column(modifier = Modifier.fillMaxSize().padding(padding).padding(16.dp)) {
            GlassSurface(shape = RoundedCornerShape(24.dp), modifier = Modifier.fillMaxWidth()) {
                Column(modifier = Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                    Text(stringResource(R.string.version) + ": " + version)
                    Text(stringResource(R.string.engine_info) + ": " + engineInfo)
                    Text(stringResource(R.string.last_error) + ": " + lastError)
                }
            }
            Spacer(modifier = Modifier.height(16.dp))
            Button(onClick = onBack, modifier = Modifier.height(48.dp), shape = RoundedCornerShape(24.dp)) {
                Text(stringResource(R.string.cancel))
            }
        }
    }
}

// About.
@Composable
fun AboutScreen(onBack: () -> Unit) {
    Scaffold(
        containerColor = Color.Transparent,
        topBar = { BackTopBar(stringResource(R.string.about), onBack) }
    ) { padding ->
        Column(modifier = Modifier.fillMaxSize().padding(padding).padding(16.dp)) {
            GlassSurface(shape = RoundedCornerShape(24.dp), modifier = Modifier.fillMaxWidth()) {
                Column(modifier = Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                    Text("vitaslop 0.1.0", style = MaterialTheme.typography.titleLarge, fontWeight = FontWeight.Bold)
                    Text(stringResource(R.string.welcome_body))
                }
            }
            Spacer(modifier = Modifier.height(16.dp))
            Button(onClick = onBack, modifier = Modifier.height(48.dp), shape = RoundedCornerShape(24.dp)) {
                Text(stringResource(R.string.cancel))
            }
        }
    }
}

// Welcome: first-run panel, two pages: welcome, then about the emulator.
@Composable
fun WelcomeScreen(onDone: () -> Unit) {
    val scheme = MaterialTheme.colorScheme
    var page by remember { mutableStateOf(0) }
    Box(
        modifier = Modifier
            .fillMaxSize()
            .background(
                Brush.verticalGradient(
                    0.0f to scheme.primary.copy(alpha = 0.16f),
                    0.5f to scheme.background,
                    1.0f to scheme.surfaceVariant.copy(alpha = 0.38f)
                )
            )
    ) {
        Box(
            modifier = Modifier
                .align(Alignment.TopStart)
                .offset((-40).dp, (-40).dp)
                .size(180.dp)
                .background(scheme.primary.copy(alpha = 0.09f), CircleShape)
        )
        Box(
            modifier = Modifier
                .align(Alignment.BottomEnd)
                .offset(40.dp, 40.dp)
                .size(220.dp)
                .background(scheme.tertiary.copy(alpha = 0.08f), CircleShape)
        )
        Column(
            modifier = Modifier
                .fillMaxSize()
                .statusBarsPadding()
                .navigationBarsPadding()
                .displayCutoutPadding()
                .padding(horizontal = 24.dp)
        ) {
            Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.End) {
                TextButton(onClick = onDone, modifier = Modifier.height(48.dp)) {
                    Text(stringResource(R.string.skip))
                }
            }
            GlassSurface(
                shape = RoundedCornerShape(32.dp),
                modifier = Modifier.weight(1f).fillMaxWidth()
            ) {
                Column(modifier = Modifier.padding(24.dp)) {
                    if (page == 0) {
                        Text(
                            stringResource(R.string.welcome_title),
                            style = MaterialTheme.typography.headlineMedium,
                            fontWeight = FontWeight.SemiBold
                        )
                        Spacer(modifier = Modifier.height(8.dp))
                        Text(stringResource(R.string.welcome_body), style = MaterialTheme.typography.bodyLarge)
                    } else {
                        Text(
                            stringResource(R.string.about),
                            style = MaterialTheme.typography.headlineMedium,
                            fontWeight = FontWeight.SemiBold
                        )
                        Spacer(modifier = Modifier.height(8.dp))
                        Text(stringResource(R.string.welcome_intro), style = MaterialTheme.typography.bodyLarge)
                    }
                }
            }
            Spacer(modifier = Modifier.height(16.dp))
            Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.Center) {
                for (i in 0..1) {
                    Box(
                        modifier = Modifier
                            .padding(horizontal = 4.dp)
                            .size(if (i == page) 10.dp else 8.dp)
                            .background(
                                if (i == page) scheme.primary else scheme.onSurface.copy(alpha = 0.25f),
                                CircleShape
                            )
                    )
                }
            }
            Spacer(modifier = Modifier.height(16.dp))
            if (page == 0) {
                Button(
                    onClick = { page = 1 },
                    modifier = Modifier.fillMaxWidth().height(48.dp),
                    shape = RoundedCornerShape(24.dp)
                ) {
                    Text(stringResource(R.string.next))
                }
            } else {
                Button(
                    onClick = onDone,
                    modifier = Modifier.fillMaxWidth().height(48.dp),
                    shape = RoundedCornerShape(24.dp)
                ) {
                    Text(stringResource(R.string.get_started))
                }
            }
            TextButton(
                onClick = { if (page == 0) onDone() else page = 0 },
                modifier = Modifier.fillMaxWidth().height(48.dp),
                shape = RoundedCornerShape(24.dp)
            ) {
                Text(stringResource(if (page == 0) R.string.get_started else R.string.back))
            }
            Spacer(modifier = Modifier.height(8.dp))
        }
    }
}
