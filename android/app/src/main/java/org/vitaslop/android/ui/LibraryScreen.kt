package org.vitaslop.android.ui

import androidx.compose.foundation.ExperimentalFoundationApi
import androidx.compose.foundation.background
import androidx.compose.foundation.basicMarquee
import androidx.compose.foundation.clickable
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.statusBarsPadding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.grid.GridCells
import androidx.compose.foundation.lazy.grid.LazyVerticalGrid
import androidx.compose.foundation.lazy.grid.items
import androidx.compose.foundation.lazy.grid.rememberLazyGridState
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.lazy.rememberLazyListState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.Build
import androidx.compose.material.icons.filled.Close
import androidx.compose.material.icons.filled.Delete
import androidx.compose.material.icons.filled.Extension
import androidx.compose.material.icons.filled.GridView
import androidx.compose.material.icons.filled.PlayArrow
import androidx.compose.material.icons.filled.Save
import androidx.compose.material.icons.filled.Search
import androidx.compose.material.icons.filled.SearchOff
import androidx.compose.material.icons.filled.Settings
import androidx.compose.material.icons.filled.VideogameAsset
import androidx.compose.material.icons.filled.ViewList
import androidx.compose.material.icons.outlined.BugReport
import androidx.compose.material.icons.outlined.Settings
import androidx.compose.material3.Button
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.TextField
import androidx.compose.material3.TextFieldDefaults
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateMapOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.Rect
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.layout.boundsInWindow
import androidx.compose.ui.layout.onGloballyPositioned
import androidx.compose.ui.platform.LocalConfiguration
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.IntOffset
import androidx.compose.ui.unit.IntRect
import androidx.compose.ui.unit.IntSize
import androidx.compose.ui.unit.LayoutDirection
import androidx.compose.ui.unit.dp
import androidx.compose.ui.window.Popup
import androidx.compose.ui.window.PopupPositionProvider
import coil.compose.AsyncImage
import java.io.File
import java.util.Locale
import kotlinx.coroutines.launch
import org.vitaslop.android.R
import org.vitaslop.android.data.LibraryStore
import org.vitaslop.android.data.TitleInfo
import org.vitaslop.android.data.UiPrefsStore
import org.vitaslop.android.ui.theme.GlassDialogPanel
import org.vitaslop.android.ui.theme.GlassSurface
import org.vitaslop.android.ui.theme.glassPanel
import kotlin.math.roundToInt

// Library: game grid/list, search, long-press menu, floating bottom bar.
@OptIn(ExperimentalFoundationApi::class)
@Composable
fun LibraryScreen(
    store: LibraryStore,
    uiPrefsStore: UiPrefsStore,
    onPlay: (TitleInfo) -> Unit,
    onTitleSettings: (TitleInfo) -> Unit,
    onSaves: (TitleInfo) -> Unit,
    onAddons: (TitleInfo) -> Unit,
    onUpdates: (TitleInfo) -> Unit,
    onRepatch: (TitleInfo) -> Unit,
    onImport: () -> Unit,
    onSettings: () -> Unit,
    onDiagnostics: () -> Unit
) {
    var titles by remember { mutableStateOf(store.listTitles()) }
    LaunchedEffect(Unit) {
        titles = store.listTitles()
    }
    var query by remember { mutableStateOf("") }
    var toRemove by remember { mutableStateOf<TitleInfo?>(null) }
    var removeFailed by remember { mutableStateOf(false) }
    var menuTitle by remember { mutableStateOf<TitleInfo?>(null) }
    val anchorBounds = remember { mutableStateMapOf<String, Rect>() }
    val uiPrefs = remember { uiPrefsStore.load() }
    var view by remember { mutableStateOf(uiPrefs.libraryView) }
    val listState = rememberLazyListState()
    val gridState = rememberLazyGridState()
    val scope = rememberCoroutineScope()
    val scheme = MaterialTheme.colorScheme
    val shown = titles.filter { query.isEmpty() || it.title.contains(query, ignoreCase = true) || it.titleId.contains(query, ignoreCase = true) }

    Scaffold(containerColor = Color.Transparent) { padding ->
        Box(modifier = Modifier.fillMaxSize().padding(padding)) {
            Column(modifier = Modifier.fillMaxSize()) {
                Row(
                    modifier = Modifier
                        .fillMaxWidth()
                        .statusBarsPadding()
                        .padding(start = 20.dp, end = 20.dp, top = 12.dp, bottom = 8.dp),
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    Text(
                        stringResource(R.string.library),
                        style = MaterialTheme.typography.headlineLarge,
                        fontWeight = FontWeight.Bold,
                        modifier = Modifier.weight(1f)
                    )
                    IconButton(onClick = {
                        view = if (view == "grid") "list" else "grid"
                        uiPrefsStore.save(uiPrefs.copy(libraryView = view))
                    }) {
                        Icon(
                            imageVector = if (view == "grid") Icons.Filled.ViewList else Icons.Filled.GridView,
                            contentDescription = stringResource(R.string.library_view),
                            modifier = Modifier.size(24.dp)
                        )
                    }
                }
                TextField(
                    value = query,
                    onValueChange = { query = it },
                    placeholder = { Text(stringResource(R.string.search), style = MaterialTheme.typography.bodyLarge, color = scheme.onSurface.copy(alpha = 0.5f)) },
                    leadingIcon = { Icon(Icons.Filled.Search, contentDescription = null, modifier = Modifier.size(22.dp), tint = scheme.onSurface.copy(alpha = 0.6f)) },
                    trailingIcon = {
                        if (query.isNotEmpty()) {
                            IconButton(onClick = { query = "" }) {
                                Icon(Icons.Filled.Close, contentDescription = null, modifier = Modifier.size(22.dp))
                            }
                        }
                    },
                    singleLine = true,
                    colors = TextFieldDefaults.colors(
                        focusedContainerColor = Color.Transparent,
                        unfocusedContainerColor = Color.Transparent,
                        disabledContainerColor = Color.Transparent,
                        focusedIndicatorColor = Color.Transparent,
                        unfocusedIndicatorColor = Color.Transparent,
                        cursorColor = scheme.primary
                    ),
                    modifier = Modifier
                        .fillMaxWidth()
                        .padding(start = 20.dp, end = 20.dp)
                        .height(48.dp)
                        .glassPanel(shape = RoundedCornerShape(24.dp))
                )
                if (shown.isEmpty()) {
                    Column(
                        modifier = Modifier.fillMaxSize().padding(32.dp),
                        horizontalAlignment = Alignment.CenterHorizontally,
                        verticalArrangement = Arrangement.Center
                    ) {
                        Icon(
                            imageVector = if (query.isNotEmpty()) Icons.Filled.SearchOff else Icons.Filled.VideogameAsset,
                            contentDescription = null,
                            modifier = Modifier.size(72.dp),
                            tint = scheme.onSurface.copy(alpha = 0.55f)
                        )
                        Spacer(modifier = Modifier.height(8.dp))
                        Text(stringResource(R.string.library_empty), style = MaterialTheme.typography.titleLarge, fontWeight = FontWeight.Bold)
                        Spacer(modifier = Modifier.height(8.dp))
                        Text(stringResource(R.string.library_empty_body), style = MaterialTheme.typography.bodyMedium, color = scheme.onSurfaceVariant, textAlign = TextAlign.Center)
                        Spacer(modifier = Modifier.height(24.dp))
                        if (query.isNotEmpty()) {
                            TextButton(onClick = { query = "" }, modifier = Modifier.height(48.dp)) {
                                Text(stringResource(R.string.clear_search))
                            }
                        } else {
                            Button(onClick = onImport, modifier = Modifier.height(48.dp)) {
                                Text(stringResource(R.string.import_game))
                            }
                        }
                    }
                } else if (view == "grid") {
                    LazyVerticalGrid(
                        columns = GridCells.Adaptive(minSize = 104.dp),
                        state = gridState,
                        contentPadding = PaddingValues(start = 4.dp, end = 4.dp, top = 8.dp, bottom = 84.dp),
                        horizontalArrangement = Arrangement.SpaceEvenly,
                        modifier = Modifier.fillMaxSize()
                    ) {
                        items(shown, key = { it.titleId }) { title ->
                            GridGameItem(
                                title = title,
                                cover = store.coverFile(title.titleId),
                                onPlay = { onPlay(title) },
                                onLongPress = { menuTitle = title },
                                onBounds = { anchorBounds[title.titleId] = it }
                            )
                        }
                    }
                } else {
                    LazyColumn(
                        state = listState,
                        contentPadding = PaddingValues(top = 8.dp, bottom = 84.dp),
                        modifier = Modifier.fillMaxSize()
                    ) {
                        items(shown, key = { it.titleId }) { title ->
                            ListGameItem(
                                title = title,
                                cover = store.coverFile(title.titleId),
                                onPlay = { onPlay(title) },
                                onLongPress = { menuTitle = title },
                                onBounds = { anchorBounds[title.titleId] = it }
                            )
                        }
                    }
                }
            }
            // Floating bottom bar
            Box(
                modifier = Modifier
                    .fillMaxWidth()
                    .align(Alignment.BottomCenter)
                    .navigationBarsPadding()
                    .padding(bottom = 8.dp),
                contentAlignment = Alignment.Center
            ) {
                GlassSurface(shape = RoundedCornerShape(28.dp)) {
                    Row(
                        modifier = Modifier.padding(horizontal = 6.dp, vertical = 4.dp),
                        horizontalArrangement = Arrangement.spacedBy(4.dp)
                    ) {
                        BottomBarItem(
                            icon = Icons.Filled.GridView,
                            label = stringResource(R.string.library),
                            selected = true,
                            onClick = {
                                query = ""
                                scope.launch {
                                    listState.scrollToItem(0)
                                    gridState.scrollToItem(0)
                                }
                            }
                        )
                        BottomBarItem(
                            icon = Icons.Outlined.Settings,
                            label = stringResource(R.string.settings),
                            selected = false,
                            onClick = onSettings
                        )
                        BottomBarItem(
                            icon = Icons.Outlined.BugReport,
                            label = stringResource(R.string.diagnostics),
                            selected = false,
                            onClick = onDiagnostics
                        )
                    }
                }
            }
        }
    }
    val menu = menuTitle
    if (menu != null) {
        val anchor = anchorBounds[menu.titleId]
        val density = LocalDensity.current
        val screenWidth = LocalConfiguration.current.screenWidthDp.dp
        val screenHeight = LocalConfiguration.current.screenHeightDp.dp
        val marginPx = with(density) { 8.dp.toPx().roundToInt() }
        val anchorRect = anchor?.let {
            IntRect(it.left.roundToInt(), it.top.roundToInt(), it.right.roundToInt(), it.bottom.roundToInt())
        } ?: with(density) {
            val centerX = (screenWidth / 2).toPx().roundToInt()
            val centerY = (screenHeight / 2).toPx().roundToInt()
            IntRect(centerX, centerY, centerX, centerY)
        }
        Popup(
            onDismissRequest = { menuTitle = null },
            popupPositionProvider = object : PopupPositionProvider {
                override fun calculatePosition(
                    anchorBounds: IntRect,
                    windowSize: IntSize,
                    layoutDirection: LayoutDirection,
                    popupContentSize: IntSize
                ): IntOffset {
                    val x = (anchorRect.center.x - popupContentSize.width / 2)
                        .coerceIn(marginPx, (windowSize.width - popupContentSize.width - marginPx).coerceAtLeast(marginPx))
                    val below = anchorRect.center.y < windowSize.height / 2
                    val y = if (below) anchorRect.bottom + marginPx else anchorRect.top - popupContentSize.height - marginPx
                    return IntOffset(x, y.coerceIn(marginPx, (windowSize.height - popupContentSize.height - marginPx).coerceAtLeast(marginPx)))
                }
            }
        ) {
            GlassSurface(
                shape = RoundedCornerShape(20.dp),
                isPopup = true,
                modifier = Modifier
                    .width(250.dp)
                    .heightIn(max = screenHeight * 0.8f)
            ) {
                Column {
                    TitleMenuRow(
                        label = stringResource(R.string.play),
                        icon = Icons.Filled.PlayArrow,
                        highlighted = true,
                        onClick = { menuTitle = null; onPlay(menu) }
                    )
                    MenuSeparator()
                    TitleMenuRow(label = stringResource(R.string.settings), icon = Icons.Filled.Settings, onClick = { menuTitle = null; onTitleSettings(menu) })
                    TitleMenuRow(label = stringResource(R.string.saves), icon = Icons.Filled.Save, onClick = { menuTitle = null; onSaves(menu) })
                    TitleMenuRow(label = stringResource(R.string.addons), icon = Icons.Filled.Extension, onClick = { menuTitle = null; onAddons(menu) })
                    TitleMenuRow(label = stringResource(R.string.updates), icon = Icons.Filled.Extension, onClick = { menuTitle = null; onUpdates(menu) })
                    TitleMenuRow(label = stringResource(R.string.repatch), icon = Icons.Filled.Build, onClick = { menuTitle = null; onRepatch(menu) })
                    MenuSeparator()
                    TitleMenuRow(
                        label = stringResource(R.string.remove),
                        icon = Icons.Filled.Delete,
                        destructive = true,
                        onClick = { menuTitle = null; removeFailed = false; toRemove = menu }
                    )
                }
            }
        }
    }
    val removing = toRemove
    if (removing != null) {
        GlassDialogPanel(onDismissRequest = { toRemove = null; removeFailed = false }) {
            Column(modifier = Modifier.padding(20.dp), horizontalAlignment = Alignment.CenterHorizontally) {
                Text(
                    stringResource(R.string.remove),
                    style = MaterialTheme.typography.titleLarge,
                    fontWeight = FontWeight.Bold,
                    textAlign = TextAlign.Center,
                    modifier = Modifier.fillMaxWidth().padding(bottom = 16.dp)
                )
                Text(stringResource(R.string.remove_confirm), style = MaterialTheme.typography.bodyMedium, textAlign = TextAlign.Center)
                if (removeFailed) {
                    Spacer(modifier = Modifier.height(16.dp))
                    Text(
                        stringResource(R.string.remove_failed),
                        style = MaterialTheme.typography.bodyMedium,
                        color = scheme.error,
                        textAlign = TextAlign.Center
                    )
                }
                Spacer(modifier = Modifier.height(16.dp))
                Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    Button(
                        onClick = {
                            try {
                                store.removeTitle(removing.titleId)
                                titles = store.listTitles()
                                toRemove = null
                                removeFailed = false
                            } catch (e: Exception) {
                                removeFailed = true
                            }
                        },
                        modifier = Modifier.height(48.dp).weight(1f),
                        shape = RoundedCornerShape(24.dp)
                    ) { Text(stringResource(R.string.remove)) }
                    TextButton(
                        onClick = { toRemove = null; removeFailed = false },
                        modifier = Modifier.height(48.dp).weight(1f),
                        shape = RoundedCornerShape(24.dp)
                    ) { Text(stringResource(R.string.cancel)) }
                }
            }
        }
    }
}

// Bottom bar item
@Composable
private fun BottomBarItem(icon: androidx.compose.ui.graphics.vector.ImageVector, label: String, selected: Boolean, onClick: () -> Unit) {
    val scheme = MaterialTheme.colorScheme
    Column(
        modifier = Modifier
            .clip(RoundedCornerShape(24.dp))
            .background(if (selected) scheme.onSurface.copy(alpha = 0.10f) else Color.Transparent)
            .clickable(onClick = onClick)
            .padding(horizontal = 18.dp, vertical = 6.dp),
        horizontalAlignment = Alignment.CenterHorizontally
    ) {
        Icon(
            imageVector = icon,
            contentDescription = null,
            modifier = Modifier.size(24.dp),
            tint = if (selected) scheme.primary else scheme.onSurface.copy(alpha = 0.55f)
        )
        Text(
            label,
            style = MaterialTheme.typography.labelSmall,
            fontWeight = FontWeight.Medium,
            color = if (selected) scheme.primary else scheme.onSurface.copy(alpha = 0.55f),
            modifier = Modifier.padding(top = 2.dp)
        )
    }
}

// Long-press menu row
@Composable
private fun TitleMenuRow(label: String, icon: androidx.compose.ui.graphics.vector.ImageVector, highlighted: Boolean = false, destructive: Boolean = false, onClick: () -> Unit) {
    val scheme = MaterialTheme.colorScheme
    val color = when {
        destructive -> scheme.error
        highlighted -> scheme.primary
        else -> scheme.onSurface
    }
    Row(
        modifier = Modifier
            .fillMaxWidth()
            .clickable(onClick = onClick)
            .padding(horizontal = 16.dp, vertical = 14.dp),
        verticalAlignment = Alignment.CenterVertically
    ) {
        Text(
            label,
            style = MaterialTheme.typography.bodyLarge,
            color = color,
            maxLines = 1,
            overflow = TextOverflow.Ellipsis,
            modifier = Modifier.weight(1f)
        )
        Icon(imageVector = icon, contentDescription = null, modifier = Modifier.size(20.dp), tint = color)
    }
}

// Long-press menu group separator
@Composable
private fun MenuSeparator() {
    val scheme = MaterialTheme.colorScheme
    Box(
        modifier = Modifier
            .fillMaxWidth()
            .height(8.dp)
            .background(scheme.onSurface.copy(alpha = 0.08f))
    )
}

// List game card
@Composable
private fun ListGameItem(title: TitleInfo, cover: File?, onPlay: () -> Unit, onLongPress: () -> Unit, onBounds: (Rect) -> Unit) {
    val scheme = MaterialTheme.colorScheme
    GlassSurface(
        shape = MaterialTheme.shapes.medium,
        modifier = Modifier
            .fillMaxWidth()
            .padding(8.dp)
            .onGloballyPositioned { onBounds(it.boundsInWindow()) }
            .pointerInput(title.titleId) {
                detectTapGestures(onTap = { onPlay() }, onLongPress = { onLongPress() })
            }
    ) {
        Row(modifier = Modifier.padding(8.dp), verticalAlignment = Alignment.CenterVertically) {
            GameCover(cover = cover, modifier = Modifier.size(60.dp).clip(RoundedCornerShape(14.dp)))
            Column(modifier = Modifier.weight(1f).padding(start = 8.dp), verticalArrangement = Arrangement.spacedBy(2.dp)) {
                Text(title.title, style = MaterialTheme.typography.titleSmall, fontWeight = FontWeight.Bold, maxLines = 1, overflow = TextOverflow.Ellipsis)
                Text(title.titleId, style = MaterialTheme.typography.bodySmall, fontFamily = FontFamily.Monospace, color = scheme.onSurfaceVariant)
            }
            Column(
                modifier = Modifier.padding(start = 12.dp),
                horizontalAlignment = Alignment.End,
                verticalArrangement = Arrangement.spacedBy(2.dp)
            ) {
                if (title.appVersion.isNotEmpty()) {
                    Text(title.appVersion, style = MaterialTheme.typography.bodyMedium, fontWeight = FontWeight.Medium)
                }
                if (title.bytes > 0) {
                    Text(formatSize(title.bytes), style = MaterialTheme.typography.bodySmall, color = scheme.onSurfaceVariant)
                }
            }
        }
    }
}

// Grid game card
@OptIn(ExperimentalFoundationApi::class)
@Composable
private fun GridGameItem(title: TitleInfo, cover: File?, onPlay: () -> Unit, onLongPress: () -> Unit, onBounds: (Rect) -> Unit) {
    GlassSurface(
        shape = MaterialTheme.shapes.medium,
        modifier = Modifier
            .padding(8.dp)
            .onGloballyPositioned { onBounds(it.boundsInWindow()) }
            .pointerInput(title.titleId) {
                detectTapGestures(onTap = { onPlay() }, onLongPress = { onLongPress() })
            }
    ) {
        Column(modifier = Modifier.padding(4.dp)) {
            GameCover(
                cover = cover,
                modifier = Modifier
                    .fillMaxWidth()
                    .height(104.dp)
                    .clip(RoundedCornerShape(16.dp))
            )
            Text(
                title.title,
                modifier = Modifier.fillMaxWidth().padding(vertical = 4.dp).basicMarquee(),
                maxLines = 1,
                overflow = TextOverflow.Ellipsis
            )
        }
    }
}

// Game cover: icon art when present, placeholder otherwise.
@Composable
private fun GameCover(cover: File?, modifier: Modifier) {
    val scheme = MaterialTheme.colorScheme
    if (cover != null) {
        AsyncImage(
            model = cover,
            contentDescription = null,
            modifier = modifier.background(scheme.surfaceVariant),
            contentScale = androidx.compose.ui.layout.ContentScale.Crop
        )
    } else {
        Box(
            modifier = modifier.background(scheme.surfaceVariant),
            contentAlignment = Alignment.Center
        ) {
            Icon(
                imageVector = Icons.Filled.VideogameAsset,
                contentDescription = null,
                modifier = Modifier.size(24.dp),
                tint = scheme.onSurface.copy(alpha = 0.55f)
            )
        }
    }
}

private fun formatSize(bytes: Long): String = "%.2f GB".format(Locale.US, bytes / 1_000_000_000.0)
