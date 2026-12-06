package org.vitaslop.android.ui

import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.material.Button
import androidx.compose.material.Scaffold
import androidx.compose.material.Slider
import androidx.compose.material.Switch
import androidx.compose.material.Text
import androidx.compose.material.TopAppBar
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.unit.dp
import org.vitaslop.android.R
import org.vitaslop.android.data.Settings
import org.vitaslop.android.data.SettingsPatch
import org.vitaslop.android.data.SettingsStore
import org.vitaslop.android.data.effective

// Settings: General / Controls / Advanced tabs as rows; per-title patch when titleId is set.
@Composable
fun SettingsScreen(
    store: SettingsStore,
    titleId: String?,
    onBack: () -> Unit
) {
    val global = remember { store.loadGlobal() }
    val patch = remember(titleId) { titleId?.let { store.loadPatch(it) } }
    var current by remember { mutableStateOf(global.effective(patch)) }
    var tab by remember { mutableStateOf(0) }
    val isPerTitle = titleId != null

    fun save() {
        if (isPerTitle) {
            val base = global
            val newPatch = SettingsPatch(
                pauseOnBlur = current.pauseOnBlur.takeIf { it != base.pauseOnBlur },
                showFps = current.showFps.takeIf { it != base.showFps },
                scaling = current.scaling.takeIf { it != base.scaling },
                stickDeadzone = current.stickDeadzone.takeIf { it != base.stickDeadzone },
                rearTouch = current.rearTouch.takeIf { it != base.rearTouch },
                profile = current.profile.takeIf { it != base.profile },
                pad = current.pad.takeIf { it != base.pad },
                fastForward = current.fastForward.takeIf { it != base.fastForward },
                debugCapture = current.debugCapture.takeIf { it != base.debugCapture },
                consoleNotes = current.consoleNotes.takeIf { it != base.consoleNotes }
            )
            store.savePatch(titleId!!, newPatch)
        } else {
            store.saveGlobal(current)
        }
        onBack()
    }

    Scaffold(
        topBar = { TopAppBar(title = { Text(if (isPerTitle) stringResource(R.string.settings_title) else stringResource(R.string.settings)) }) }
    ) { padding ->
        LazyColumn(modifier = Modifier.fillMaxSize().padding(padding).padding(16.dp)) {
            item {
                Row {
                    Button(onClick = { tab = 0 }) { Text(stringResource(R.string.general)) }
                    Button(onClick = { tab = 1 }) { Text(stringResource(R.string.controls)) }
                    Button(onClick = { tab = 2 }) { Text(stringResource(R.string.advanced)) }
                }
            }
            if (tab == 0) {
                item { SwitchRow(stringResource(R.string.pause_on_blur), current.pauseOnBlur) { current = current.copy(pauseOnBlur = it) } }
                item { SwitchRow(stringResource(R.string.show_fps), current.showFps) { current = current.copy(showFps = it) } }
                item {
                    Text(stringResource(R.string.scaling) + ": " + current.scaling)
                    Row {
                        Button(onClick = { current = current.copy(scaling = "fit") }) { Text(stringResource(R.string.scaling_fit)) }
                        Button(onClick = { current = current.copy(scaling = "integer") }) { Text(stringResource(R.string.scaling_integer)) }
                        Button(onClick = { current = current.copy(scaling = "stretch") }) { Text(stringResource(R.string.scaling_stretch)) }
                    }
                }
            }
            if (tab == 1) {
                item {
                    Text(stringResource(R.string.stick_deadzone) + ": " + current.stickDeadzone)
                    Slider(value = current.stickDeadzone, onValueChange = { current = current.copy(stickDeadzone = it) }, valueRange = 0f..0.5f, modifier = Modifier.fillMaxWidth())
                }
                item { SwitchRow(stringResource(R.string.rear_touch), current.rearTouch) { current = current.copy(rearTouch = it) } }
                item {
                    Text(stringResource(R.string.pad_opacity) + ": " + current.pad.opacity)
                    Slider(value = current.pad.opacity, onValueChange = { current = current.copy(pad = current.pad.copy(opacity = it)) }, valueRange = 0.05f..1f, modifier = Modifier.fillMaxWidth())
                }
                item {
                    Text(stringResource(R.string.pad_scale) + ": " + current.pad.scale)
                    Slider(value = current.pad.scale, onValueChange = { current = current.copy(pad = current.pad.copy(scale = it)) }, valueRange = 0.5f..2f, modifier = Modifier.fillMaxWidth())
                }
                item { SwitchRow(stringResource(R.string.pad_vibrate), current.pad.vibrate) { current = current.copy(pad = current.pad.copy(vibrate = it)) } }
            }
            if (tab == 2) {
                item { SwitchRow(stringResource(R.string.debug_capture), current.debugCapture) { current = current.copy(debugCapture = it) } }
                item { SwitchRow(stringResource(R.string.console_notes), current.consoleNotes) { current = current.copy(consoleNotes = it) } }
                item { Text(stringResource(R.string.profile) + ": " + current.profile) }
            }
            item {
                Row {
                    Button(onClick = { save() }) { Text(stringResource(R.string.save)) }
                    if (isPerTitle) {
                        Button(onClick = { store.savePatch(titleId!!, null); onBack() }) { Text(stringResource(R.string.use_global)) }
                    }
                    Button(onClick = { current = Settings(); if (isPerTitle) store.savePatch(titleId!!, null) }) { Text(stringResource(R.string.reset_defaults)) }
                }
            }
        }
    }
}

@Composable
fun SwitchRow(label: String, checked: Boolean, onChange: (Boolean) -> Unit) {
    Row(modifier = Modifier.fillMaxWidth().padding(vertical = 8.dp), verticalAlignment = Alignment.CenterVertically) {
        Text(label, modifier = Modifier.weight(1f))
        Switch(checked = checked, onCheckedChange = onChange)
    }
}
