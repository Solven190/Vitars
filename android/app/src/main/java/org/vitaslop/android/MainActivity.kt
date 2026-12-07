package org.vitaslop.android

import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.platform.LocalContext
import androidx.navigation.NavType
import androidx.navigation.compose.NavHost
import androidx.navigation.compose.composable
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
import org.vitaslop.android.ui.SavesScreen
import org.vitaslop.android.ui.SettingsScreen
import org.vitaslop.android.ui.WelcomeScreen
import org.vitaslop.android.ui.theme.VitaslopTheme

// Main activity: navigation host. Managers stay Library-only, never from the game menu.
class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContent {
            val context = LocalContext.current
            val themeStore = remember { ThemeStore(context.filesDir) }
            var themeName by remember { mutableStateOf(themeStore.load()) }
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
}

@Composable
fun VitaslopApp(themeName: String, onThemeChange: (String) -> Unit) {
    val nav = rememberNavController()
    val context = LocalContext.current
    val library = remember { LibraryStore(context.filesDir) }
    val settings = remember { SettingsStore(context.filesDir) }
    val uiPrefsStore = remember { UiPrefsStore(context.filesDir) }
    val start = if (library.listTitles().isEmpty()) "welcome" else "library"
    NavHost(navController = nav, startDestination = start) {
        composable("library") {
            LibraryScreen(
                store = library,
                uiPrefsStore = uiPrefsStore,
                onPlay = { title -> nav.navigate("player/${title.titleId}") },
                onTitleSettings = { title -> nav.navigate("settings/${title.titleId}") },
                onSaves = { title -> nav.navigate("saves/${title.titleId}") },
                onAddons = { title -> nav.navigate("addons/${title.titleId}") },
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
                titleId = null,
                themeName = themeName,
                onThemeChange = onThemeChange,
                onBack = { nav.popBackStack() }
            )
        }
        composable(
            "settings/{titleId}",
            arguments = listOf(navArgument("titleId") { type = NavType.StringType })
        ) { backStack ->
            SettingsScreen(
                store = settings,
                uiPrefsStore = uiPrefsStore,
                titleId = backStack.arguments?.getString("titleId"),
                themeName = themeName,
                onThemeChange = onThemeChange,
                onBack = { nav.popBackStack() }
            )
        }
        composable(
            "player/{titleId}",
            arguments = listOf(navArgument("titleId") { type = NavType.StringType })
        ) { backStack ->
            val titleId = backStack.arguments?.getString("titleId") ?: return@composable
            val title = library.listTitles().firstOrNull { it.titleId == titleId } ?: return@composable
            PlayerScreen(title = title, library = library, settingsStore = settings, uiPrefsStore = uiPrefsStore, onQuit = { nav.popBackStack() })
        }
        composable(
            "saves/{titleId}",
            arguments = listOf(navArgument("titleId") { type = NavType.StringType })
        ) { backStack ->
            val titleId = backStack.arguments?.getString("titleId") ?: return@composable
            val title = library.listTitles().firstOrNull { it.titleId == titleId } ?: return@composable
            SavesScreen(title = title, onBack = { nav.popBackStack() })
        }
        composable(
            "addons/{titleId}",
            arguments = listOf(navArgument("titleId") { type = NavType.StringType })
        ) { backStack ->
            val titleId = backStack.arguments?.getString("titleId") ?: return@composable
            val title = library.listTitles().firstOrNull { it.titleId == titleId } ?: return@composable
            AddonsScreen(title = title, onBack = { nav.popBackStack() })
        }
        composable(
            "repatch/{titleId}",
            arguments = listOf(navArgument("titleId") { type = NavType.StringType })
        ) { backStack ->
            val titleId = backStack.arguments?.getString("titleId") ?: return@composable
            val title = library.listTitles().firstOrNull { it.titleId == titleId } ?: return@composable
            RepatchScreen(title = title, onBack = { nav.popBackStack() })
        }
        composable("diagnostics") {
            DiagnosticsScreen(onBack = { nav.popBackStack() })
        }
        composable("about") {
            AboutScreen(onBack = { nav.popBackStack() })
        }
        composable("welcome") {
            WelcomeScreen(
                onDone = { nav.navigate("library") },
                onImport = { nav.navigate("import") }
            )
        }
    }
}
