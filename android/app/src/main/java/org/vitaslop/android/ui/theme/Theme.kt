package org.vitaslop.android.ui.theme

import android.app.Activity
import androidx.compose.foundation.background
import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.LocalContentColor
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Shapes
import androidx.compose.material3.Typography
import androidx.compose.runtime.Composable
import androidx.compose.runtime.CompositionLocalProvider
import androidx.compose.runtime.SideEffect
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.toArgb
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.core.view.WindowCompat

// Shapes
private val VitaslopShapes = Shapes(
    extraSmall = RoundedCornerShape(4.dp),
    small = RoundedCornerShape(8.dp),
    medium = RoundedCornerShape(12.dp),
    large = RoundedCornerShape(16.dp),
    extraLarge = RoundedCornerShape(24.dp)
)

// Typography: only bodyLarge is customised.
private val VitaslopTypography = Typography(
    bodyLarge = TextStyle(
        fontFamily = FontFamily.Default,
        fontWeight = FontWeight.Normal,
        fontSize = 16.sp,
        lineHeight = 24.sp,
        letterSpacing = 0.5.sp
    )
)

// App theme: preset-driven Material 3, dark-first.
@Composable
fun VitaslopTheme(
    presetName: String = DEFAULT_THEME.name,
    content: @Composable () -> Unit
) {
    val preset = themeByName(presetName).preset
    val darkTheme = isSystemInDarkTheme()
    val scheme = if (darkTheme) preset.toDarkColorScheme() else preset.toLightColorScheme()
    val glass = glassColorsOf(scheme, darkTheme)
    val window = (LocalContext.current as? Activity)?.window
    SideEffect {
        if (window != null) {
            WindowCompat.setDecorFitsSystemWindows(window, false)
            window.statusBarColor = Color.Transparent.toArgb()
            window.navigationBarColor = Color.Transparent.toArgb()
            val controller = WindowCompat.getInsetsController(window, window.decorView)
            controller.isAppearanceLightStatusBars = !darkTheme
            controller.isAppearanceLightNavigationBars = !darkTheme
        }
    }
    CompositionLocalProvider(LocalGlassColors provides glass, LocalContentColor provides scheme.onBackground) {
        MaterialTheme(
            colorScheme = scheme,
            shapes = VitaslopShapes,
            typography = VitaslopTypography,
            content = {
                Box(
                    modifier = Modifier
                        .fillMaxSize()
                        .background(glassBackdropBrush(scheme, darkTheme))
                ) {
                    content()
                }
            }
        )
    }
}
