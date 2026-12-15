package org.vitaslop.android

import android.content.Context
import android.content.pm.ActivityInfo
import android.content.res.Configuration
import android.os.Bundle
import android.view.KeyEvent
import android.view.MotionEvent
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Button
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.unit.dp
import androidx.core.view.WindowCompat
import androidx.core.view.WindowInsetsCompat
import androidx.core.view.WindowInsetsControllerCompat
import androidx.navigation.NavType
import androidx.navigation.compose.NavHost
import androidx.navigation.compose.composable
import androidx.navigation.compose.currentBackStackEntryAsState
import androidx.navigation.compose.rememberNavController
import androidx.navigation.navArgument
import org.vitaslop.android.data.LibraryStore
import org.vitaslop.android.data.SettingsStore
import org.vitaslop.android.data.ThemeStore
import org.vitaslop.android.data.UiPrefsStore
import org.vitaslop.android.ui.AboutScreen
import org.vitaslop.android.ui.AddonsScreen
import org.vitaslop.android.ui.DiagnosticsScreen
import org.vitaslop.android.ui.ImportScreen
import org.vitaslop.android.ui.LibraryScreen
import org.vitaslop.android.ui.PlayerScreen
import org.vitaslop.android.ui.RepatchScreen
import org.vitaslop.android.ui.UpdatesScreen
import org.vitaslop.android.ui.SavesScreen
import org.vitaslop.android.ui.SettingsScreen
import org.vitaslop.android.ui.theme.VitaslopTheme
import org.vitaslop.android.ui.theme.themeByName
import java.util.Locale

// Physical input handlers registered only while the player is active.
object PhysicalInput {
    @Volatile var keyHandler: ((KeyEvent) -> Boolean)? = null
    @Volatile var motionHandler: ((MotionEvent) -> Boolean)? = null
}

// Main activity: navigation host. Managers stay Library-only, never from the game menu.
class MainActivity : ComponentActivity() {
    // Language: apply the saved choice before any UI is created.
    override fun attachBaseContext(newBase: Context) {
        val language = UiPrefsStore(newBase.filesDir).load().language
        if (language == "system") {
            super.attachBaseContext(newBase)
            return
        }
        val locale = Locale.forLanguageTag(language)
        Locale.setDefault(locale)
        val config = Configuration(newBase.resources.configuration)
        config.setLocale(locale)
        config.setLayoutDirection(locale)
        super.attachBaseContext(newBase.createConfigurationContext(config))
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        // Native init.
        if (NativeBridge.libraryLoaded) {
            val version = BuildConfig.VERSION_NAME + "-" + BuildConfig.VERSION_CODE + "-" + BuildConfig.BUILD_ID
            NativeBridge.nativeInit(filesDir.absolutePath, cacheDir.absolutePath, version)
        }
        applyOrientation()
        setContent {
            val context = LocalContext.current
            val themeStore = remember { ThemeStore(context.filesDir) }
            var themeName by remember { mutableStateOf(themeByName(themeStore.load()).name) }
            VitaslopTheme(presetName = themeName) {
                VitaslopApp(
                    themeName = themeName,
                    onThemeChange = { name ->
                        themeName = name
                        themeStore.save(name)
                    }
                )
            }
        }
    }

    override fun dispatchKeyEvent(event: KeyEvent): Boolean {
        if (isPlayer && PhysicalInput.keyHandler?.invoke(event) == true) return true
        return super.dispatchKeyEvent(event)
    }

    override fun dispatchGenericMotionEvent(event: MotionEvent): Boolean {
        if (isPlayer && PhysicalInput.motionHandler?.invoke(event) == true) return true
        return super.dispatchGenericMotionEvent(event)
    }

    override fun onResume() {
        super.onResume()
        applyOrientation()
        applySystemBars()
    }

    // Focus return: re-hide bars after dialogs or transient swipe reveal.
    override fun onWindowFocusChanged(hasFocus: Boolean) {
        super.onWindowFocusChanged(hasFocus)
        if (hasFocus) applySystemBars()
    }

    // True while the player is the current destination.
    private var isPlayer = false
    private var playerTitleId: String? = null

    fun onPlayerActiveChanged(active: Boolean, titleId: String?) {
        if (isPlayer == active && playerTitleId == titleId) return
        isPlayer = active
        playerTitleId = titleId
        applyOrientation()
        applySystemBars()
    }

    // Immersive player: hide status and navigation bars, swipe reveals
    // them transiently; restored outside the player.
    private fun applySystemBars() {
        val controller = WindowCompat.getInsetsController(window, window.decorView)
        if (isPlayer) {
            controller.systemBarsBehavior =
                WindowInsetsControllerCompat.BEHAVIOR_SHOW_TRANSIENT_BARS_BY_SWIPE
            controller.hide(WindowInsetsCompat.Type.systemBars())
        } else {
            controller.show(WindowInsetsCompat.Type.systemBars())
        }
    }

    // Orientation: portrait everywhere except the player, which locks to
    // landscape while the lockLandscape setting is on.
    private fun applyOrientation() {
        requestedOrientation = if (isPlayer) {
            val store = SettingsStore(filesDir)
            if (store.loadGlobal().lockLandscape) {
                ActivityInfo.SCREEN_ORIENTATION_SENSOR_LANDSCAPE
            } else {
                ActivityInfo.SCREEN_ORIENTATION_UNSPECIFIED
            }
        } else {
            ActivityInfo.SCREEN_ORIENTATION_SENSOR_PORTRAIT
        }
    }
}

@Composable
fun VitaslopApp(themeName: String, onThemeChange: (String) -> Unit) {
    val nav = rememberNavController()
    val context = LocalContext.current
    val currentEntry by nav.currentBackStackEntryAsState()
    val isPlayer = currentEntry?.destination?.route?.startsWith("player/") == true
    val playerTitleId = if (isPlayer) currentEntry?.arguments?.getString("titleId") else null
    LaunchedEffect(isPlayer, playerTitleId) {
        (context as? MainActivity)?.onPlayerActiveChanged(isPlayer, playerTitleId)
    }
    val library = remember { LibraryStore(context.filesDir) }
    val settings = remember { SettingsStore(context.filesDir) }
    val uiPrefsStore = remember { UiPrefsStore(context.filesDir) }
    NavHost(navController = nav, startDestination = "library") {
        composable("library") {
            LibraryScreen(
                store = library,
                uiPrefsStore = uiPrefsStore,
                onPlay = { title -> nav.navigate("player/${title.titleId}") },
                onSaves = { title -> nav.navigate("saves/${title.titleId}") },
                onAddons = { title -> nav.navigate("addons/${title.titleId}") },
                onUpdates = { title -> nav.navigate("updates/${title.titleId}") },
                onRepatch = { title -> nav.navigate("repatch/${title.titleId}") },
                onImport = { nav.navigate("import") },
                onSettings = { nav.navigate("settings") },
                onDiagnostics = { nav.navigate("diagnostics") }
            )
        }
        composable("import") {
            ImportScreen(
                library = library,
                onDone = { nav.popBackStack() },
                onPlay = { title -> nav.navigate("player/${title.titleId}") }
            )
        }
        composable("settings") {
            SettingsScreen(
                store = settings,
                uiPrefsStore = uiPrefsStore,
                themeName = themeName,
                onThemeChange = onThemeChange,
                onBack = { nav.popBackStack() },
                onImport = { nav.navigate("import") },
                onAbout = { nav.navigate("about") }
            )
        }
        composable(
            "player/{titleId}",
            arguments = listOf(navArgument("titleId") { type = NavType.StringType })
        ) { backStack ->
            val titleId = backStack.arguments?.getString("titleId") ?: return@composable
            val title = library.listTitles().firstOrNull { it.titleId == titleId }
            if (title == null) {
                MissingTitle(onBack = { nav.popBackStack() })
                return@composable
            }
            PlayerScreen(title = title, library = library, settingsStore = settings, uiPrefsStore = uiPrefsStore, onQuit = { nav.popBackStack() })
        }
        composable(
            "saves/{titleId}",
            arguments = listOf(navArgument("titleId") { type = NavType.StringType })
        ) { backStack ->
            val titleId = backStack.arguments?.getString("titleId") ?: return@composable
            val title = library.listTitles().firstOrNull { it.titleId == titleId }
            if (title == null) {
                MissingTitle(onBack = { nav.popBackStack() })
                return@composable
            }
            SavesScreen(title = title, onBack = { nav.popBackStack() })
        }
        composable(
            "addons/{titleId}",
            arguments = listOf(navArgument("titleId") { type = NavType.StringType })
        ) { backStack ->
            val titleId = backStack.arguments?.getString("titleId") ?: return@composable
            val title = library.listTitles().firstOrNull { it.titleId == titleId }
            if (title == null) {
                MissingTitle(onBack = { nav.popBackStack() })
                return@composable
            }
            AddonsScreen(title = title, onBack = { nav.popBackStack() })
        }
        composable(
            "updates/{titleId}",
            arguments = listOf(navArgument("titleId") { type = NavType.StringType })
        ) { backStack ->
            val titleId = backStack.arguments?.getString("titleId") ?: return@composable
            val title = library.listTitles().firstOrNull { it.titleId == titleId }
            if (title == null) {
                MissingTitle(onBack = { nav.popBackStack() })
                return@composable
            }
            UpdatesScreen(title = title, onBack = { nav.popBackStack() })
        }
        composable(
            "repatch/{titleId}",
            arguments = listOf(navArgument("titleId") { type = NavType.StringType })
        ) { backStack ->
            val titleId = backStack.arguments?.getString("titleId") ?: return@composable
            val title = library.listTitles().firstOrNull { it.titleId == titleId }
            if (title == null) {
                MissingTitle(onBack = { nav.popBackStack() })
                return@composable
            }
            RepatchScreen(title = title, onBack = { nav.popBackStack() })
        }
        composable("diagnostics") {
            DiagnosticsScreen(onBack = { nav.popBackStack() })
        }
        composable("about") {
            AboutScreen(onBack = { nav.popBackStack() })
        }
    }
}

// Missing title: error card with a Back button.
@Composable
private fun MissingTitle(onBack: () -> Unit) {
    Box(modifier = Modifier.fillMaxSize(), contentAlignment = Alignment.Center) {
        Surface(shape = RoundedCornerShape(16.dp), modifier = Modifier.padding(16.dp)) {
            Column(
                modifier = Modifier.padding(16.dp),
                horizontalAlignment = Alignment.CenterHorizontally,
                verticalArrangement = Arrangement.spacedBy(12.dp)
            ) {
                Text(stringResource(R.string.title_not_found))
                Button(onClick = onBack) {
                    Text(stringResource(R.string.back))
                }
            }
        }
    }
}
