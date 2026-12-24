package org.vitars.android.ui

import android.app.Activity
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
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
import androidx.compose.material.icons.automirrored.filled.ArrowForward
import androidx.compose.material.icons.filled.Check
import androidx.compose.material.icons.filled.Close
import androidx.compose.material.icons.filled.Dashboard
import androidx.compose.material.icons.filled.Folder
import androidx.compose.material.icons.filled.Memory
import androidx.compose.material.icons.filled.Monitor
import androidx.compose.material.icons.filled.Search
import androidx.compose.material.icons.filled.Settings
import androidx.compose.material.icons.filled.Tune
import androidx.compose.material.icons.filled.VideogameAsset
import androidx.compose.material3.FilterChip
import androidx.compose.material3.FilterChipDefaults
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.RadioButton
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Slider
import androidx.compose.material3.rememberSliderState
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.TextField
import androidx.compose.material3.TextFieldDefaults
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
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import org.vitars.android.R
import org.vitars.android.data.Settings
import org.vitars.android.data.SettingsStore
import org.vitars.android.data.UiPrefsStore
import org.vitars.android.ui.theme.AppThemeEnum
import org.vitars.android.ui.theme.GlassDialogPanel
import org.vitars.android.ui.theme.GlassSurface
import org.vitars.android.ui.theme.LocalGlassColors
import java.util.Locale
import kotlin.math.roundToInt

// Settings row: searchable label + content.
private data class SettingRowDef(val search: String, val content: @Composable () -> Unit)

// Settings: category chips, glass cards, whole-row dialogs.
@Composable
fun SettingsScreen(
    store: SettingsStore,
    uiPrefsStore: UiPrefsStore,
    themeName: String,
    onThemeChange: (String) -> Unit,
    onBack: () -> Unit,
    onImport: (() -> Unit)? = null,
    onAbout: (() -> Unit)? = null
) {
    var current by remember { mutableStateOf(store.loadGlobal()) }
    var tab by remember { mutableStateOf(0) }
    var searching by remember { mutableStateOf(false) }
    var query by remember { mutableStateOf("") }
    var uiPrefs by remember { mutableStateOf(uiPrefsStore.load()) }
    val scheme = MaterialTheme.colorScheme

    // Immediate save: every change is persisted at once, no Save button.
    fun update(next: Settings) {
        current = next
        store.saveGlobal(next)
    }

    val antiAliasingOptions = listOf(
        "native" to stringResource(R.string.graphics_native),
        "off" to stringResource(R.string.anti_aliasing_off),
        "msaa2x" to stringResource(R.string.anti_aliasing_msaa_2x),
        "msaa4x" to stringResource(R.string.anti_aliasing_msaa_4x)
    )
    val anisotropyOptions = listOf(
        "1" to stringResource(R.string.graphics_native),
        "2" to stringResource(R.string.texture_filtering_aniso_2),
        "4" to stringResource(R.string.texture_filtering_aniso_4),
        "8" to stringResource(R.string.texture_filtering_aniso_8),
        "16" to stringResource(R.string.texture_filtering_aniso_16)
    )
    val internalResolutionOptions = listOf(
        "native" to stringResource(R.string.graphics_native),
        "double" to stringResource(R.string.internal_resolution_double)
    )
    val presentFilterOptions = listOf(
        "sharp-bilinear" to stringResource(R.string.present_filter_sharp_bilinear),
        "bilinear" to stringResource(R.string.present_filter_bilinear),
        "nearest" to stringResource(R.string.present_filter_nearest),
        "fxaa" to stringResource(R.string.present_filter_fxaa),
        "fsr" to stringResource(R.string.present_filter_fsr)
    )
    val scalingOptions = listOf(
        "fit" to stringResource(R.string.scaling_fit),
        "integer" to stringResource(R.string.scaling_integer),
        "stretch" to stringResource(R.string.scaling_stretch)
    )
    val languageOptions = listOf(
        "system" to stringResource(R.string.language_system),
        "en" to stringResource(R.string.language_english),
        "ar" to stringResource(R.string.language_arabic)
    )
    val viewOptions = listOf(
        "grid" to stringResource(R.string.library_view_grid),
        "list" to stringResource(R.string.library_view_list)
    )
    val hudPositionOptions = listOf(
        "topStart" to stringResource(R.string.hud_top_start),
        "topCenter" to stringResource(R.string.hud_top_center),
        "topEnd" to stringResource(R.string.hud_top_end),
        "bottomStart" to stringResource(R.string.hud_bottom_start),
        "bottomCenter" to stringResource(R.string.hud_bottom_center),
        "bottomEnd" to stringResource(R.string.hud_bottom_end)
    )
    val hudLayoutOptions = listOf(
        "horizontal" to stringResource(R.string.hud_horizontal),
        "vertical" to stringResource(R.string.hud_vertical)
    )

    val installCategory: List<Triple<String, ImageVector, List<SettingRowDef>>> =
        if (onImport != null) {
            val openImport = onImport
            listOf(
                Triple(stringResource(R.string.install_games), Icons.Filled.Folder, listOf(
                    SettingRowDef(stringResource(R.string.install_games)) {
                        ActionRow(
                            label = stringResource(R.string.install_games),
                            onClick = openImport
                        )
                    }
                ))
            )
        } else {
            emptyList()
        }

    val categories = listOf(
        Triple(stringResource(R.string.general), Icons.Filled.Settings, listOf(
            SettingRowDef(stringResource(R.string.pause_on_blur)) {
                SwitchRow(
                    label = stringResource(R.string.pause_on_blur),
                    checked = current.pauseOnBlur,
                    onChange = { update(current.copy(pauseOnBlur = it)) }
                )
            },
            SettingRowDef(stringResource(R.string.show_fps)) {
                SwitchRow(
                    label = stringResource(R.string.show_fps),
                    description = stringResource(R.string.show_fps_desc),
                    checked = current.showFps,
                    onChange = { update(current.copy(showFps = it)) }
                )
            },
            SettingRowDef(stringResource(R.string.lock_landscape)) {
                SwitchRow(
                    label = stringResource(R.string.lock_landscape),
                    checked = current.lockLandscape,
                    onChange = { update(current.copy(lockLandscape = it)) }
                )
            }
        )),
        Triple(stringResource(R.string.graphics), Icons.Filled.Monitor, listOf(
            SettingRowDef(stringResource(R.string.scaling)) {
                SelectionRow(
                    label = stringResource(R.string.scaling),
                    description = stringResource(R.string.scaling_desc),
                    valueLabel = scalingOptions.firstOrNull { it.first == current.scaling }?.second ?: current.scaling,
                    options = scalingOptions,
                    selected = current.scaling,
                    onSelect = { update(current.copy(scaling = it)) }
                )
            },
            SettingRowDef(stringResource(R.string.present_filter)) {
                SelectionRow(
                    label = stringResource(R.string.present_filter),
                    description = stringResource(R.string.present_filter_desc),
                    valueLabel = presentFilterOptions.firstOrNull { it.first == current.presentFilter }?.second ?: current.presentFilter,
                    options = presentFilterOptions,
                    selected = current.presentFilter,
                    onSelect = { update(current.copy(presentFilter = it)) }
                )
            },
            SettingRowDef(stringResource(R.string.internal_resolution)) {
                SelectionRow(
                    label = stringResource(R.string.internal_resolution),
                    description = stringResource(R.string.internal_resolution_desc),
                    valueLabel = internalResolutionOptions.firstOrNull { it.first == current.internalResolution }?.second ?: current.internalResolution,
                    options = internalResolutionOptions,
                    selected = current.internalResolution,
                    onSelect = { update(current.copy(internalResolution = it)) }
                )
            },
            SettingRowDef(stringResource(R.string.anti_aliasing)) {
                SelectionRow(
                    label = stringResource(R.string.anti_aliasing),
                    description = stringResource(R.string.anti_aliasing_desc),
                    valueLabel = antiAliasingOptions.firstOrNull { it.first == current.antiAliasing }?.second ?: current.antiAliasing,
                    options = antiAliasingOptions,
                    selected = current.antiAliasing,
                    onSelect = { update(current.copy(antiAliasing = it)) }
                )
            },
            SettingRowDef(stringResource(R.string.texture_filtering)) {
                SelectionRow(
                    label = stringResource(R.string.texture_filtering),
                    description = stringResource(R.string.texture_filtering_desc),
                    valueLabel = anisotropyOptions.firstOrNull { it.first == current.textureAnisotropy.toString() }?.second ?: current.textureAnisotropy.toString(),
                    options = anisotropyOptions,
                    selected = current.textureAnisotropy.toString(),
                    onSelect = { update(current.copy(textureAnisotropy = it.toInt())) }
                )
            },
            SettingRowDef(stringResource(R.string.vsync)) {
                SwitchRow(
                    label = stringResource(R.string.vsync),
                    description = stringResource(R.string.vsync_desc),
                    checked = current.vsync,
                    onChange = { update(current.copy(vsync = it)) }
                )
            },
            SettingRowDef(stringResource(R.string.frame_rate_limit)) {
                // Slider 9 is Auto, stored as 0; 10..60 is the cap.
                SliderRow(
                    label = stringResource(R.string.frame_rate_limit),
                    description = stringResource(R.string.frame_rate_limit_desc),
                    value = if (current.frameRateLimit == 0) 9f else current.frameRateLimit.toFloat(),
                    valueRange = 9f..60f,
                    steps = 50,
                    valueText = if (current.frameRateLimit == 0) {
                        stringResource(R.string.frame_rate_limit_auto)
                    } else {
                        stringResource(R.string.frame_rate_limit_value, current.frameRateLimit)
                    },
                    onChange = {
                        val slider = it.roundToInt()
                        current = current.copy(frameRateLimit = if (slider <= 9) 0 else slider.coerceIn(10, 60))
                    },
                    onFinish = {
                        val slider = it.roundToInt()
                        update(current.copy(frameRateLimit = if (slider <= 9) 0 else slider.coerceIn(10, 60)))
                    }
                )
            },
            SettingRowDef(stringResource(R.string.vulkan_present)) {
                SwitchRow(
                    label = stringResource(R.string.vulkan_present),
                    description = stringResource(R.string.vulkan_present_desc),
                    checked = current.vulkanPresent,
                    onChange = { update(current.copy(vulkanPresent = it)) }
                )
            }
        )),
        Triple(stringResource(R.string.system), Icons.Filled.Memory, listOf(
            SettingRowDef(stringResource(R.string.smp)) {
                SwitchRow(
                    label = stringResource(R.string.smp),
                    description = stringResource(R.string.smp_desc),
                    checked = current.smp,
                    onChange = { update(current.copy(smp = it)) }
                )
            }
        )),
        Triple(stringResource(R.string.controls), Icons.Filled.VideogameAsset, listOf(
            SettingRowDef(stringResource(R.string.stick_deadzone)) {
                SliderRow(
                    label = stringResource(R.string.stick_deadzone),
                    value = current.stickDeadzone,
                    valueRange = 0f..0.5f,
                    valueText = "%.2f".format(Locale.US, current.stickDeadzone),
                    onChange = { current = current.copy(stickDeadzone = it) },
                    onFinish = { update(current.copy(stickDeadzone = it)) }
                )
            },
            SettingRowDef(stringResource(R.string.rear_touch)) {
                SwitchRow(
                    label = stringResource(R.string.rear_touch),
                    checked = current.rearTouch,
                    onChange = { update(current.copy(rearTouch = it)) }
                )
            },
            SettingRowDef(stringResource(R.string.motion_sensors)) {
                SwitchRow(
                    label = stringResource(R.string.motion_sensors),
                    checked = current.motion,
                    onChange = { update(current.copy(motion = it)) }
                )
            },
            SettingRowDef(stringResource(R.string.pad_enabled)) {
                SwitchRow(
                    label = stringResource(R.string.pad_enabled),
                    checked = current.pad.enabled,
                    onChange = { update(current.copy(pad = current.pad.copy(enabled = it))) }
                )
            },
            SettingRowDef(stringResource(R.string.pad_opacity)) {
                SliderRow(
                    label = stringResource(R.string.pad_opacity),
                    value = current.pad.opacity,
                    valueRange = 0.05f..1f,
                    valueText = "%.2f".format(Locale.US, current.pad.opacity),
                    onChange = { current = current.copy(pad = current.pad.copy(opacity = it)) },
                    onFinish = { update(current.copy(pad = current.pad.copy(opacity = it))) }
                )
            },
            SettingRowDef(stringResource(R.string.pad_scale)) {
                SliderRow(
                    label = stringResource(R.string.pad_scale),
                    value = current.pad.scale,
                    valueRange = 0.5f..2f,
                    valueText = "%.2f".format(Locale.US, current.pad.scale),
                    onChange = { current = current.copy(pad = current.pad.copy(scale = it)) },
                    onFinish = { update(current.copy(pad = current.pad.copy(scale = it))) }
                )
            },
            SettingRowDef(stringResource(R.string.pad_vibrate)) {
                SwitchRow(
                    label = stringResource(R.string.pad_vibrate),
                    checked = current.pad.vibrate,
                    onChange = { update(current.copy(pad = current.pad.copy(vibrate = it))) }
                )
            }
        )),
        Triple(stringResource(R.string.advanced), Icons.Filled.Tune, listOf(
            SettingRowDef(stringResource(R.string.debug_capture)) {
                SwitchRow(
                    label = stringResource(R.string.debug_capture),
                    checked = current.debugCapture,
                    onChange = { update(current.copy(debugCapture = it)) }
                )
            },
            SettingRowDef(stringResource(R.string.console_notes)) {
                SwitchRow(
                    label = stringResource(R.string.console_notes),
                    checked = current.consoleNotes,
                    onChange = { update(current.copy(consoleNotes = it)) }
                )
            },
            SettingRowDef(stringResource(R.string.fast_forward)) {
                SliderRow(
                    label = stringResource(R.string.fast_forward),
                    value = current.fastForward.toFloat(),
                    valueRange = 0f..10000f,
                    valueText = "%d".format(Locale.US, current.fastForward),
                    onChange = { current = current.copy(fastForward = it.toInt()) },
                    onFinish = { update(current.copy(fastForward = it.toInt())) }
                )
            },
            SettingRowDef(stringResource(R.string.profile)) {
                Row(
                    modifier = Modifier.fillMaxWidth().padding(vertical = 12.dp),
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    Text(stringResource(R.string.profile), style = MaterialTheme.typography.bodyLarge, fontWeight = FontWeight.Medium, modifier = Modifier.weight(1f))
                    Text(current.profile, style = MaterialTheme.typography.bodyMedium, color = scheme.primary)
                }
            }
        )),
        Triple(stringResource(R.string.interface_title), Icons.Filled.Dashboard, listOf(
            SettingRowDef(stringResource(R.string.language)) {
                val context = LocalContext.current
                SelectionRow(
                    label = stringResource(R.string.language),
                    valueLabel = languageOptions.firstOrNull { it.first == uiPrefs.language }?.second ?: uiPrefs.language,
                    options = languageOptions,
                    selected = uiPrefs.language,
                    onSelect = {
                        if (it != uiPrefs.language) {
                            uiPrefs = uiPrefs.copy(language = it)
                            uiPrefsStore.save(uiPrefs)
                            (context as? Activity)?.recreate()
                        }
                    }
                )
            },
            SettingRowDef(stringResource(R.string.theme) + " " + AppThemeEnum.entries.joinToString(" ") { it.displayName() }) {
                ThemeSwatchGrid(themeName = themeName, onThemeChange = onThemeChange)
            },
            SettingRowDef(stringResource(R.string.library_view)) {
                SelectionRow(
                    label = stringResource(R.string.library_view),
                    valueLabel = viewOptions.firstOrNull { it.first == uiPrefs.libraryView }?.second ?: uiPrefs.libraryView,
                    options = viewOptions,
                    selected = uiPrefs.libraryView,
                    onSelect = {
                        uiPrefs = uiPrefs.copy(libraryView = it)
                        uiPrefsStore.save(uiPrefs)
                    }
                )
            },
            SettingRowDef(stringResource(R.string.hud_position)) {
                SelectionRow(
                    label = stringResource(R.string.hud_position),
                    valueLabel = hudPositionOptions.firstOrNull { it.first == uiPrefs.hudPosition }?.second ?: uiPrefs.hudPosition,
                    options = hudPositionOptions,
                    selected = uiPrefs.hudPosition,
                    onSelect = {
                        uiPrefs = uiPrefs.copy(hudPosition = it)
                        uiPrefsStore.save(uiPrefs)
                    }
                )
            },
            SettingRowDef(stringResource(R.string.hud_layout)) {
                SelectionRow(
                    label = stringResource(R.string.hud_layout),
                    valueLabel = hudLayoutOptions.firstOrNull { it.first == uiPrefs.hudLayout }?.second ?: uiPrefs.hudLayout,
                    options = hudLayoutOptions,
                    selected = uiPrefs.hudLayout,
                    onSelect = {
                        uiPrefs = uiPrefs.copy(hudLayout = it)
                        uiPrefsStore.save(uiPrefs)
                    }
                )
            }
        ) + if (onAbout != null) {
            listOf(
                SettingRowDef(stringResource(R.string.about)) {
                    ActionRow(
                        label = stringResource(R.string.about),
                        onClick = { onAbout?.invoke() }
                    )
                }
            )
        } else {
            emptyList()
        })
    ) + installCategory

    Scaffold(
        containerColor = Color.Transparent,
        topBar = {
            TopAppBar(
                title = {
                    if (searching) {
                        TextField(
                            value = query,
                            onValueChange = { query = it },
                            placeholder = { Text(stringResource(R.string.search)) },
                            singleLine = true,
                            colors = TextFieldDefaults.colors(
                                focusedContainerColor = Color.Transparent,
                                unfocusedContainerColor = Color.Transparent,
                                disabledContainerColor = Color.Transparent,
                                focusedIndicatorColor = Color.Transparent,
                                unfocusedIndicatorColor = Color.Transparent
                            ),
                            modifier = Modifier.fillMaxWidth()
                        )
                    } else {
                        Text(stringResource(R.string.settings))
                    }
                },
                navigationIcon = {
                    IconButton(onClick = onBack) {
                        Icon(Icons.AutoMirrored.Filled.ArrowBack, contentDescription = null, modifier = Modifier.size(24.dp))
                    }
                },
                actions = {
                    IconButton(onClick = {
                        searching = !searching
                        if (!searching) query = ""
                    }) {
                        Icon(if (searching) Icons.Filled.Close else Icons.Filled.Search, contentDescription = null, modifier = Modifier.size(24.dp))
                    }
                },
                colors = TopAppBarDefaults.topAppBarColors(containerColor = Color.Transparent)
            )
        }
    ) { padding ->
        LazyColumn(modifier = Modifier.fillMaxSize().padding(padding)) {
            item {
                LazyRow(
                    modifier = Modifier.fillMaxWidth().padding(horizontal = 16.dp, vertical = 8.dp),
                    horizontalArrangement = Arrangement.spacedBy(8.dp)
                ) {
                    items(categories.size) { i ->
                        val (label, icon, _) = categories[i]
                        FilterChip(
                            selected = tab == i,
                            onClick = { tab = i },
                            label = { Text(label) },
                            leadingIcon = { Icon(icon, contentDescription = null, modifier = Modifier.size(18.dp)) },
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
            val shownCategories = if (query.isNotEmpty()) categories.indices.toList() else listOf(tab)
            for (index in shownCategories) {
                val (label, _, rows) = categories[index]
                val shown = rows.filter { query.isEmpty() || it.search.contains(query, ignoreCase = true) }
                if (shown.isEmpty()) continue
                item {
                    SettingsCard(title = label) {
                        for (row in shown) {
                            row.content()
                        }
                    }
                }
            }
        }
    }
}

// Settings card
@Composable
private fun SettingsCard(title: String, content: @Composable () -> Unit) {
    val scheme = MaterialTheme.colorScheme
    GlassSurface(
        shape = RoundedCornerShape(24.dp),
        modifier = Modifier.fillMaxWidth().padding(horizontal = 16.dp, vertical = 8.dp)
    ) {
        Column(modifier = Modifier.padding(16.dp)) {
            Text(
                title,
                style = MaterialTheme.typography.titleMedium,
                fontWeight = FontWeight.Bold,
                color = scheme.primary,
                modifier = Modifier.padding(bottom = 12.dp)
            )
            content()
        }
    }
}

// Switch row
@Composable
private fun SwitchRow(label: String, description: String? = null, checked: Boolean, onChange: (Boolean) -> Unit) {
    val scheme = MaterialTheme.colorScheme
    Row(
        modifier = Modifier.fillMaxWidth().clickable { onChange(!checked) }.padding(vertical = 12.dp),
        verticalAlignment = Alignment.CenterVertically
    ) {
        Column(modifier = Modifier.weight(1f).padding(end = 16.dp)) {
            Text(
                text = label,
                style = MaterialTheme.typography.bodyLarge,
                fontWeight = FontWeight.Medium,
                color = scheme.onSurface
            )
            if (description != null) {
                Text(description, style = MaterialTheme.typography.bodyMedium, color = scheme.onSurfaceVariant, modifier = Modifier.padding(top = 4.dp))
            }
        }
        Switch(checked = checked, onCheckedChange = onChange)
    }
}

// Action row: whole row runs an action.
@Composable
private fun ActionRow(label: String, onClick: () -> Unit) {
    val scheme = MaterialTheme.colorScheme
    Row(
        modifier = Modifier.fillMaxWidth().clickable(onClick = onClick).padding(vertical = 12.dp),
        verticalAlignment = Alignment.CenterVertically
    ) {
        Text(
            text = label,
            style = MaterialTheme.typography.bodyLarge,
            fontWeight = FontWeight.Medium,
            color = scheme.onSurface,
            modifier = Modifier.weight(1f).padding(end = 16.dp)
        )
        Icon(Icons.AutoMirrored.Filled.ArrowForward, contentDescription = null, modifier = Modifier.size(20.dp), tint = scheme.onSurfaceVariant)
    }
}

// Selection row: whole row opens a glass dialog.
@Composable
private fun SelectionRow(label: String, description: String? = null, valueLabel: String, options: List<Pair<String, String>>, selected: String, onSelect: (String) -> Unit) {
    val scheme = MaterialTheme.colorScheme
    var open by remember { mutableStateOf(false) }
    Row(
        modifier = Modifier.fillMaxWidth().clickable { open = true }.padding(vertical = 12.dp),
        verticalAlignment = Alignment.CenterVertically
    ) {
        Column(modifier = Modifier.weight(1f).padding(end = 16.dp)) {
            Text(
                text = label,
                style = MaterialTheme.typography.bodyLarge,
                fontWeight = FontWeight.Medium,
                color = scheme.onSurface
            )
            if (description != null) {
                Text(description, style = MaterialTheme.typography.bodyMedium, color = scheme.onSurfaceVariant, modifier = Modifier.padding(top = 4.dp))
            }
            Text(valueLabel, style = MaterialTheme.typography.bodyMedium, color = scheme.primary, modifier = Modifier.padding(top = 8.dp))
        }
    }
    if (open) {
        GlassDialogPanel(onDismissRequest = { open = false }) {
            Column(modifier = Modifier.padding(24.dp)) {
                Text(label, style = MaterialTheme.typography.headlineSmall, modifier = Modifier.padding(bottom = 24.dp))
                for ((value, optionLabel) in options) {
                    Row(
                        modifier = Modifier.fillMaxWidth().clickable {
                            onSelect(value)
                            open = false
                        }.padding(vertical = 12.dp),
                        verticalAlignment = Alignment.CenterVertically
                    ) {
                        RadioButton(selected = value == selected, onClick = {
                            onSelect(value)
                            open = false
                        })
                        Text(optionLabel, style = MaterialTheme.typography.bodyLarge, modifier = Modifier.padding(start = 16.dp))
                    }
                }
            }
        }
    }
}

// Slider row with a custom thumb
@Composable
private fun SliderRow(label: String, description: String? = null, value: Float, valueRange: ClosedFloatingPointRange<Float>, steps: Int = 0, valueText: String, onChange: (Float) -> Unit, onFinish: (Float) -> Unit = {}) {
    val scheme = MaterialTheme.colorScheme
    Column(modifier = Modifier.fillMaxWidth().padding(vertical = 12.dp)) {
        Row(verticalAlignment = Alignment.CenterVertically) {
            Text(
                text = label,
                style = MaterialTheme.typography.bodyLarge,
                fontWeight = FontWeight.Medium,
                color = scheme.onSurface,
                modifier = Modifier.weight(1f).padding(end = 16.dp)
            )
            Text(valueText, style = MaterialTheme.typography.bodyMedium, color = scheme.primary)
        }
        if (description != null) {
            Text(description, style = MaterialTheme.typography.bodyMedium, color = scheme.onSurfaceVariant, modifier = Modifier.padding(top = 4.dp))
        }
        val sliderState = rememberSliderState(value, steps = steps, trackRange = valueRange)
        LaunchedEffect(value) { sliderState.value = value }
        Slider(
            state = sliderState,
            onValueChange = { sliderState.value = it; onChange(it) },
            onValueChangeFinished = { onFinish(sliderState.value) },
            modifier = Modifier.fillMaxWidth(),
            thumb = {
                Box(
                    modifier = Modifier
                        .size(width = 4.dp, height = 44.dp)
                        .clip(RoundedCornerShape(50))
                        .background(scheme.primary)
                )
            }
        )
    }
}

// Theme picker: swatches in rows of 3.
@Composable
private fun ThemeSwatchGrid(themeName: String, onThemeChange: (String) -> Unit) {
    val scheme = MaterialTheme.colorScheme
    Column {
        for (row in AppThemeEnum.entries.chunked(3)) {
            Row(
                modifier = Modifier.fillMaxWidth().padding(bottom = 12.dp),
                horizontalArrangement = Arrangement.spacedBy(12.dp)
            ) {
                for (theme in row) {
                    val selected = theme.name == themeName
                    Column(
                        modifier = Modifier
                            .weight(1f)
                            .clip(RoundedCornerShape(16.dp))
                            .clickable { onThemeChange(theme.name) }
                            .padding(4.dp),
                        horizontalAlignment = Alignment.CenterHorizontally
                    ) {
                        Box(
                            modifier = Modifier
                                .fillMaxWidth()
                                .height(64.dp)
                                .clip(RoundedCornerShape(12.dp))
                                .background(theme.preset.background)
                                .border(
                                    width = if (selected) 2.dp else 1.dp,
                                    color = if (selected) scheme.primary else scheme.outlineVariant.copy(alpha = 0.5f),
                                    shape = RoundedCornerShape(12.dp)
                                )
                        ) {
                            Box(
                                modifier = Modifier
                                    .align(Alignment.BottomCenter)
                                    .fillMaxWidth()
                                    .height(10.dp)
                                    .background(theme.preset.primary)
                            )
                            if (selected) {
                                Box(
                                    modifier = Modifier
                                        .align(Alignment.Center)
                                        .size(28.dp)
                                        .clip(RoundedCornerShape(50))
                                        .background(scheme.primary),
                                    contentAlignment = Alignment.Center
                                ) {
                                    Icon(Icons.Filled.Check, contentDescription = null, modifier = Modifier.size(18.dp), tint = scheme.onPrimary)
                                }
                            }
                        }
                        Spacer(modifier = Modifier.height(6.dp))
                        Text(
                            theme.displayName(),
                            style = MaterialTheme.typography.labelLarge,
                            color = if (selected) scheme.primary else scheme.onSurface
                        )
                    }
                }
                repeat(3 - row.size) {
                    Spacer(modifier = Modifier.weight(1f))
                }
            }
        }
    }
}
