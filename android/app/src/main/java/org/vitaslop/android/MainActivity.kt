package org.vitaslop.android

import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.compose.runtime.Composable
import androidx.compose.runtime.remember
import androidx.navigation.NavType
import androidx.navigation.compose.NavHost
import androidx.navigation.compose.composable
import androidx.navigation.compose.rememberNavController
import androidx.navigation.navArgument
import org.vitaslop.android.data.LibraryStore
import org.vitaslop.android.data.SettingsStore
import org.vitaslop.android.ui.AboutScreen
import org.vitaslop.android.ui.AddonsScreen
import org.vitaslop.android.ui.DiagnosticsScreen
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
            VitaslopTheme {
                VitaslopApp()
            }
        }
    }
}

@Composable
fun VitaslopApp() {
    val nav = rememberNavController()
    val context = androidx.compose.ui.platform.LocalContext.current
    val library = remember { LibraryStore(context.filesDir) }
    val settings = remember { SettingsStore(context.filesDir) }
    val start = if (library.listTitles().isEmpty()) "welcome" else "library"
    NavHost(navController = nav, startDestination = start) {
        composable("library") {
            LibraryScreen(
                store = library,
                onPlay = { title -> nav.navigate("player/${title.titleId}") },
                onTitleSettings = { title -> nav.navigate("settings/${title.titleId}") },
                onSaves = { title -> nav.navigate("saves/${title.titleId}") },
                onAddons = { title -> nav.navigate("addons/${title.titleId}") },
                onRepatch = { title -> nav.navigate("repatch/${title.titleId}") },
                onSettings = { nav.navigate("settings") },
                onDiagnostics = { nav.navigate("diagnostics") }
            )
        }
        composable("settings") {
            SettingsScreen(store = settings, titleId = null, onBack = { nav.popBackStack() })
        }
        composable(
            "settings/{titleId}",
            arguments = listOf(navArgument("titleId") { type = NavType.StringType })
        ) { backStack ->
            SettingsScreen(store = settings, titleId = backStack.arguments?.getString("titleId"), onBack = { nav.popBackStack() })
        }
        composable(
            "player/{titleId}",
            arguments = listOf(navArgument("titleId") { type = NavType.StringType })
        ) { backStack ->
            val titleId = backStack.arguments?.getString("titleId") ?: return@composable
            val title = library.listTitles().firstOrNull { it.titleId == titleId } ?: return@composable
            PlayerScreen(title = title, library = library, settingsStore = settings, onQuit = { nav.popBackStack() })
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
            WelcomeScreen(onDone = { nav.navigate("library") })
        }
    }
}
