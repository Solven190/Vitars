package org.vitaslop.android.ui

import androidx.compose.animation.AnimatedVisibility
import androidx.compose.animation.core.FastOutSlowInEasing
import androidx.compose.animation.core.tween
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.animation.slideInHorizontally
import androidx.compose.animation.slideOutHorizontally
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.ArrowDropDown
import androidx.compose.material.icons.filled.BarChart
import androidx.compose.material.icons.filled.Close
import androidx.compose.material.icons.filled.ExitToApp
import androidx.compose.material.icons.filled.Pause
import androidx.compose.material.icons.filled.PlayArrow
import androidx.compose.material.icons.filled.SportsEsports
import androidx.compose.material.icons.filled.Tune
import androidx.compose.material.icons.filled.VideogameAsset
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.RadioButton
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import org.vitaslop.android.R
import org.vitaslop.android.data.Settings
import org.vitaslop.android.data.UiPrefs
import org.vitaslop.android.ui.theme.GlassDialogPanel
import org.vitaslop.android.ui.theme.GlassSurface

// Menu sections, in rail order.
private enum class MenuSection { GAME, DISPLAY, CONTROLS, OVERLAY }

// Game menu: right-side two-pane panel (content + icon rail) over a scrim.
@Composable
fun GameMenu(
    title: String,
    settings: Settings,
    uiPrefs: UiPrefs,
    paused: Boolean,
    onPauseResume: () -> Unit,
    onSettingsChange: (Settings) -> Unit,
    onUiPrefsChange: (UiPrefs) -> Unit,
    onQuit: () -> Unit,
    onDismiss: () -> Unit
) {
    var section by remember { mutableStateOf(MenuSection.GAME) }
    val scheme = MaterialTheme.colorScheme
    AnimatedVisibility(
        visible = true,
        enter = slideInHorizontally(
            initialOffsetX = { it },
            animationSpec = tween(durationMillis = 170, easing = FastOutSlowInEasing)
        ) + fadeIn(animationSpec = tween(durationMillis = 120)),
        exit = slideOutHorizontally(
            targetOffsetX = { it },
            animationSpec = tween(durationMillis = 170, easing = FastOutSlowInEasing)
        ) + fadeOut(animationSpec = tween(durationMillis = 120))
    ) {
        Box(modifier = Modifier.fillMaxSize()) {
            Box(
                modifier = Modifier
                    .fillMaxSize()
                    .background(Color.Black.copy(alpha = 0.5f))
                    .clickable(onClick = onDismiss)
            )
            Row(
                modifier = Modifier
                    .fillMaxSize()
                    .padding(end = 16.dp, top = 16.dp, bottom = 16.dp),
                horizontalArrangement = Arrangement.End,
                verticalAlignment = Alignment.Top
            ) {
                GlassSurface(
                    shape = RoundedCornerShape(28.dp),
                    isPopup = true,
                    modifier = Modifier.fillMaxHeight().widthIn(min = 300.dp, max = 420.dp)
                ) {
                    Column(
                        modifier = Modifier
                            .fillMaxSize()
                            .verticalScroll(rememberScrollState())
                            .padding(horizontal = 16.dp, vertical = 12.dp)
                    ) {
                        GlassSurface(
                            shape = RoundedCornerShape(22.dp),
                            raised = true,
                            modifier = Modifier.fillMaxWidth()
                        ) {
                            Text(
                                title,
                                fontSize = 18.sp,
                                fontWeight = FontWeight.Bold,
                                color = scheme.onSurface,
                                maxLines = 2,
                                modifier = Modifier.padding(horizontal = 16.dp, vertical = 14.dp)
                            )
                        }
                        Spacer(modifier = Modifier.height(12.dp))
                        Text(
                            sectionTitle(section),
                            fontSize = 15.sp,
                            fontWeight = FontWeight.Bold,
                            color = scheme.primary
                        )
                        Spacer(modifier = Modifier.height(8.dp))
                        when (section) {
                            MenuSection.GAME -> {
                                MenuSectionCard {
                                    MenuToggleRow(
                                        icon = if (paused) Icons.Filled.PlayArrow else Icons.Filled.Pause,
                                        label = stringResource(if (paused) R.string.resume else R.string.pause),
                                        checked = paused,
                                        onChange = { onPauseResume() }
                                    )
                                }
                                Spacer(modifier = Modifier.height(12.dp))
                                Box(
                                    modifier = Modifier
                                        .fillMaxWidth()
                                        .clip(RoundedCornerShape(16.dp))
                                        .background(scheme.errorContainer.copy(alpha = 0.28f))
                                        .clickable(onClick = onQuit)
                                        .padding(horizontal = 16.dp, vertical = 14.dp)
                                ) {
                                    Row(verticalAlignment = Alignment.CenterVertically) {
                                        Icon(Icons.Filled.ExitToApp, contentDescription = null, modifier = Modifier.size(22.dp), tint = scheme.error)
                                        Text(
                                            stringResource(R.string.quit),
                                            fontSize = 15.sp,
                                            color = scheme.error,
                                            modifier = Modifier.padding(start = 12.dp)
                                        )
                                    }
                                }
                            }
                            MenuSection.DISPLAY -> {
                                MenuSectionCard {
                                    MenuSelectionRow(
                                        icon = Icons.Filled.Tune,
                                        label = stringResource(R.string.scaling),
                                        valueLabel = when (settings.scaling) {
                                            "integer" -> stringResource(R.string.scaling_integer)
                                            "stretch" -> stringResource(R.string.scaling_stretch)
                                            else -> stringResource(R.string.scaling_fit)
                                        },
                                        options = listOf(
                                            "fit" to stringResource(R.string.scaling_fit),
                                            "integer" to stringResource(R.string.scaling_integer),
                                            "stretch" to stringResource(R.string.scaling_stretch)
                                        ),
                                        selected = settings.scaling,
                                        onSelect = { onSettingsChange(settings.copy(scaling = it)) }
                                    )
                                    Text(
                                        stringResource(R.string.scaling_restart_note),
                                        style = MaterialTheme.typography.bodySmall,
                                        color = scheme.onSurfaceVariant,
                                        modifier = Modifier.padding(top = 8.dp)
                                    )
                                }
                            }
                            MenuSection.CONTROLS -> {
                                MenuSectionCard {
                                    MenuToggleRow(
                                        icon = Icons.Filled.VideogameAsset,
                                        label = stringResource(R.string.rear_touch),
                                        checked = settings.rearTouch,
                                        onChange = { onSettingsChange(settings.copy(rearTouch = it)) }
                                    )
                                    MenuToggleRow(
                                        icon = Icons.Filled.VideogameAsset,
                                        label = stringResource(R.string.motion_sensors),
                                        checked = settings.motion,
                                        onChange = { onSettingsChange(settings.copy(motion = it)) }
                                    )
                                }
                            }
                            MenuSection.OVERLAY -> {
                                MenuSectionCard {
                                    MenuToggleRow(
                                        icon = Icons.Filled.BarChart,
                                        label = stringResource(R.string.show_fps),
                                        checked = settings.showFps,
                                        onChange = { onSettingsChange(settings.copy(showFps = it)) }
                                    )
                                    MenuSelectionRow(
                                        icon = Icons.Filled.BarChart,
                                        label = stringResource(R.string.hud_position),
                                        valueLabel = hudPositionLabel(uiPrefs.hudPosition),
                                        options = listOf(
                                            "topStart" to stringResource(R.string.hud_top_start),
                                            "topCenter" to stringResource(R.string.hud_top_center),
                                            "topEnd" to stringResource(R.string.hud_top_end),
                                            "bottomStart" to stringResource(R.string.hud_bottom_start),
                                            "bottomCenter" to stringResource(R.string.hud_bottom_center),
                                            "bottomEnd" to stringResource(R.string.hud_bottom_end)
                                        ),
                                        selected = uiPrefs.hudPosition,
                                        onSelect = { onUiPrefsChange(uiPrefs.copy(hudPosition = it)) }
                                    )
                                    MenuSelectionRow(
                                        icon = Icons.Filled.BarChart,
                                        label = stringResource(R.string.hud_layout),
                                        valueLabel = if (uiPrefs.hudLayout == "vertical") stringResource(R.string.hud_vertical) else stringResource(R.string.hud_horizontal),
                                        options = listOf(
                                            "horizontal" to stringResource(R.string.hud_horizontal),
                                            "vertical" to stringResource(R.string.hud_vertical)
                                        ),
                                        selected = uiPrefs.hudLayout,
                                        onSelect = { onUiPrefsChange(uiPrefs.copy(hudLayout = it)) }
                                    )
                                }
                            }
                        }
                    }
                }
                Spacer(modifier = Modifier.size(10.dp))
                GlassSurface(
                    shape = RoundedCornerShape(24.dp),
                    isPopup = true,
                    modifier = Modifier.fillMaxHeight().width(74.dp)
                ) {
                    Column(
                        modifier = Modifier.fillMaxSize().padding(vertical = 16.dp, horizontal = 10.dp),
                        horizontalAlignment = Alignment.CenterHorizontally,
                        verticalArrangement = Arrangement.spacedBy(10.dp)
                    ) {
                        RailButton(icon = Icons.Filled.SportsEsports, selected = section == MenuSection.GAME, onClick = { section = MenuSection.GAME })
                        RailButton(icon = Icons.Filled.Tune, selected = section == MenuSection.DISPLAY, onClick = { section = MenuSection.DISPLAY })
                        RailButton(icon = Icons.Filled.VideogameAsset, selected = section == MenuSection.CONTROLS, onClick = { section = MenuSection.CONTROLS })
                        RailButton(icon = Icons.Filled.BarChart, selected = section == MenuSection.OVERLAY, onClick = { section = MenuSection.OVERLAY })
                        Spacer(modifier = Modifier.weight(1f))
                        RailButton(icon = Icons.Filled.Close, selected = false, close = true, onClick = onDismiss)
                    }
                }
            }
        }
    }
}

@Composable
private fun sectionTitle(section: MenuSection): String = when (section) {
    MenuSection.GAME -> stringResource(R.string.game_menu)
    MenuSection.DISPLAY -> stringResource(R.string.display)
    MenuSection.CONTROLS -> stringResource(R.string.controls)
    MenuSection.OVERLAY -> stringResource(R.string.overlay)
}

@Composable
private fun hudPositionLabel(position: String): String = when (position) {
    "topStart" -> stringResource(R.string.hud_top_start)
    "topEnd" -> stringResource(R.string.hud_top_end)
    "bottomStart" -> stringResource(R.string.hud_bottom_start)
    "bottomCenter" -> stringResource(R.string.hud_bottom_center)
    "bottomEnd" -> stringResource(R.string.hud_bottom_end)
    else -> stringResource(R.string.hud_top_center)
}

// Menu section card
@Composable
private fun MenuSectionCard(content: @Composable () -> Unit) {
    GlassSurface(
        shape = RoundedCornerShape(16.dp),
        raised = true,
        modifier = Modifier.fillMaxWidth()
    ) {
        Column(modifier = Modifier.padding(horizontal = 16.dp, vertical = 12.dp), verticalArrangement = Arrangement.spacedBy(10.dp)) {
            content()
        }
    }
}

// Menu toggle row
@Composable
private fun MenuToggleRow(icon: ImageVector, label: String, checked: Boolean, onChange: (Boolean) -> Unit) {
    val scheme = MaterialTheme.colorScheme
    Row(
        modifier = Modifier.fillMaxWidth().padding(vertical = 2.dp),
        verticalAlignment = Alignment.CenterVertically
    ) {
        Icon(icon, contentDescription = null, modifier = Modifier.size(18.dp), tint = scheme.onSurface)
        Text(label, fontSize = 15.sp, color = scheme.onSurface, modifier = Modifier.weight(1f).padding(start = 12.dp))
        Switch(checked = checked, onCheckedChange = onChange)
    }
}

// Menu selection row: whole row opens a glass dialog.
@Composable
private fun MenuSelectionRow(icon: ImageVector, label: String, valueLabel: String, options: List<Pair<String, String>>, selected: String, onSelect: (String) -> Unit) {
    val scheme = MaterialTheme.colorScheme
    var open by remember { mutableStateOf(false) }
    Row(
        modifier = Modifier.fillMaxWidth().clickable { open = true }.padding(vertical = 2.dp),
        verticalAlignment = Alignment.CenterVertically
    ) {
        Icon(icon, contentDescription = null, modifier = Modifier.size(18.dp), tint = scheme.onSurface)
        Text(label, fontSize = 15.sp, color = scheme.onSurface, modifier = Modifier.weight(1f).padding(start = 12.dp))
        Text(valueLabel, fontSize = 13.sp, color = scheme.onSurface.copy(alpha = 0.7f))
        Icon(Icons.Filled.ArrowDropDown, contentDescription = null, modifier = Modifier.size(20.dp), tint = scheme.onSurface.copy(alpha = 0.7f))
    }
    if (open) {
        GlassDialogPanel(onDismissRequest = { open = false }) {
            Column(modifier = Modifier.padding(horizontal = 20.dp, vertical = 16.dp)) {
                Text(label, fontSize = 16.sp, fontWeight = FontWeight.Bold, modifier = Modifier.padding(bottom = 8.dp))
                Column(modifier = Modifier.heightIn(max = 400.dp).verticalScroll(rememberScrollState())) {
                    for ((value, optionLabel) in options) {
                        Row(
                            modifier = Modifier.fillMaxWidth().clickable {
                                onSelect(value)
                                open = false
                            }.padding(vertical = 10.dp),
                            verticalAlignment = Alignment.CenterVertically
                        ) {
                            RadioButton(selected = value == selected, onClick = {
                                onSelect(value)
                                open = false
                            })
                            Text(optionLabel, fontSize = 15.sp, modifier = Modifier.padding(start = 12.dp))
                        }
                    }
                }
            }
        }
    }
}

// Rail button
@Composable
private fun RailButton(icon: ImageVector, selected: Boolean, close: Boolean = false, onClick: () -> Unit) {
    val scheme = MaterialTheme.colorScheme
    val (fill, border, tint) = when {
        close -> Triple(scheme.error.copy(alpha = 0.12f), scheme.error.copy(alpha = 0.22f), scheme.error)
        selected -> Triple(scheme.primaryContainer, scheme.primary.copy(alpha = 0.30f), scheme.onPrimaryContainer)
        else -> Triple(scheme.surfaceVariant.copy(alpha = 0.32f), scheme.outlineVariant.copy(alpha = 0.52f), scheme.onSurfaceVariant)
    }
    Box(
        modifier = Modifier
            .size(52.dp)
            .clip(RoundedCornerShape(18.dp))
            .background(fill)
            .border(1.dp, border, RoundedCornerShape(18.dp))
            .clickable(onClick = onClick),
        contentAlignment = Alignment.Center
    ) {
        Icon(icon, contentDescription = null, modifier = Modifier.size(22.dp), tint = tint)
    }
}
