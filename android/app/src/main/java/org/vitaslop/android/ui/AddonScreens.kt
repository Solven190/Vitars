package org.vitaslop.android.ui

import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Button
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.unit.dp
import org.vitaslop.android.R
import org.vitaslop.android.data.TitleInfo
import org.vitaslop.android.ui.theme.GlassSurface

// Add-ons: no-add-ons message for a title.
@Composable
fun AddonsScreen(title: TitleInfo, onBack: () -> Unit) {
    Scaffold(
        containerColor = Color.Transparent,
        topBar = { ManageTopBar(stringResource(R.string.addons) + " - " + title.title, onBack) }
    ) { padding ->
        Column(modifier = Modifier.fillMaxSize().padding(padding).padding(16.dp)) {
            GlassSurface(shape = RoundedCornerShape(24.dp), modifier = Modifier.fillMaxWidth()) {
                Text(stringResource(R.string.no_addons), modifier = Modifier.padding(16.dp))
            }
            Spacer(modifier = Modifier.height(16.dp))
            Button(onClick = onBack, modifier = Modifier.height(48.dp), shape = RoundedCornerShape(24.dp)) {
                Text(stringResource(R.string.back))
            }
        }
    }
}

// rePatch: no-rePatch-data message for a title.
@Composable
fun RepatchScreen(title: TitleInfo, onBack: () -> Unit) {
    Scaffold(
        containerColor = Color.Transparent,
        topBar = { ManageTopBar(stringResource(R.string.repatch) + " - " + title.title, onBack) }
    ) { padding ->
        Column(modifier = Modifier.fillMaxSize().padding(padding).padding(16.dp)) {
            GlassSurface(shape = RoundedCornerShape(24.dp), modifier = Modifier.fillMaxWidth()) {
                Text(stringResource(R.string.no_repatch), modifier = Modifier.padding(16.dp))
            }
            Spacer(modifier = Modifier.height(16.dp))
            Button(onClick = onBack, modifier = Modifier.height(48.dp), shape = RoundedCornerShape(24.dp)) {
                Text(stringResource(R.string.back))
            }
        }
    }
}
