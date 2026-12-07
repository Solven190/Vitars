package org.vitaslop.android.ui.theme

import androidx.compose.material3.ColorScheme
import androidx.compose.material3.darkColorScheme
import androidx.compose.material3.lightColorScheme
import androidx.compose.runtime.Immutable
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.lerp
import androidx.compose.ui.graphics.luminance
import kotlin.math.max
import kotlin.math.min

// Theme preset: one palette the light and dark schemes derive from.
@Immutable
data class ThemePreset(
    val background: Color,
    val surface: Color,
    val surfaceVariant: Color,
    val primary: Color,
    val onPrimary: Color = Color.White,
    val onSurface: Color = Color(0xFFE0E0E0),
    val onBackground: Color = Color.White,
    val onSurfaceVariant: Color = Color(0xFFAAAAAA),
    val secondary: Color = primary,
    val onSecondary: Color = onPrimary,
    val line: Color = lerp(surface, onSurface, 0.10f),
    val line2: Color = lerp(surface, onSurface, 0.18f)
) {
    fun withAccent(accent: Color): ThemePreset {
        val onAccent = readableOn(accent)
        return copy(primary = accent, onPrimary = onAccent, secondary = accent, onSecondary = onAccent)
    }

    fun toDarkColorScheme(): ColorScheme {
        val primaryContainer = lerp(primary, background, 0.72f)
        val secondaryContainer = lerp(secondary, background, 0.72f)
        val onSecondaryContainer = lerp(secondary, Color.White, 0.80f)
        return darkColorScheme(
            primary = primary,
            onPrimary = readableOn(primary),
            primaryContainer = primaryContainer,
            onPrimaryContainer = lerp(primary, Color.White, 0.80f),
            secondary = secondary,
            onSecondary = readableOn(secondary),
            secondaryContainer = secondaryContainer,
            onSecondaryContainer = onSecondaryContainer,
            tertiary = secondary,
            onTertiary = readableOn(secondary),
            tertiaryContainer = secondaryContainer,
            onTertiaryContainer = onSecondaryContainer,
            background = background,
            onBackground = onBackground,
            surface = surface,
            onSurface = onSurface,
            surfaceVariant = surfaceVariant,
            onSurfaceVariant = onSurfaceVariant,
            surfaceTint = primary,
            inverseSurface = onSurface,
            inverseOnSurface = surface,
            inversePrimary = lerp(primary, Color.Black, 0.35f),
            outline = line2,
            outlineVariant = line,
            error = Color(0xFFFFB4AB),
            onError = Color(0xFF690005),
            errorContainer = Color(0xFF93000A),
            onErrorContainer = Color(0xFFFFDAD6),
            surfaceContainerLowest = background,
            surfaceContainerLow = lerp(surface, onSurface, 0.03f),
            surfaceContainer = lerp(surface, onSurface, 0.05f),
            surfaceContainerHigh = lerp(surface, onSurface, 0.09f),
            surfaceContainerHighest = lerp(surface, onSurface, 0.14f)
        )
    }

    fun toLightColorScheme(): ColorScheme {
        val lightBackground = lerp(Color(0xFFF4F4F4), primary, 0.05f)
        val lightSurface = lerp(Color.White, primary, 0.02f)
        val lightSurfaceVariant = lerp(Color(0xFFEAEAEA), primary, 0.10f)
        val lightPrimary = darkenForContrast(primary, lightSurface, LIGHT_ACCENT_MIN_CONTRAST)
        val lightSecondary = darkenForContrast(secondary, lightSurface, LIGHT_ACCENT_MIN_CONTRAST)
        val lightOnSurface = lerp(Color(0xFF1A1A1A), lightPrimary, 0.06f)
        val lightOnSurfaceVariant = lerp(Color(0xFF555555), lightPrimary, 0.10f)
        val primaryContainer = lerp(lightPrimary, Color.White, 0.80f)
        val onPrimaryContainer = lerp(lightPrimary, Color.Black, 0.70f)
        val secondaryContainer = lerp(lightSecondary, Color.White, 0.80f)
        val onSecondaryContainer = lerp(lightSecondary, Color.Black, 0.70f)
        return lightColorScheme(
            primary = lightPrimary,
            onPrimary = readableOn(lightPrimary),
            primaryContainer = primaryContainer,
            onPrimaryContainer = onPrimaryContainer,
            secondary = lightSecondary,
            onSecondary = readableOn(lightSecondary),
            secondaryContainer = secondaryContainer,
            onSecondaryContainer = onSecondaryContainer,
            tertiary = lightSecondary,
            onTertiary = readableOn(lightSecondary),
            tertiaryContainer = secondaryContainer,
            onTertiaryContainer = onSecondaryContainer,
            background = lightBackground,
            onBackground = lightOnSurface,
            surface = lightSurface,
            onSurface = lightOnSurface,
            surfaceVariant = lightSurfaceVariant,
            onSurfaceVariant = lightOnSurfaceVariant,
            surfaceTint = lightPrimary,
            inverseSurface = surface,
            inverseOnSurface = onSurface,
            inversePrimary = primary,
            outline = lerp(lightSurface, lightOnSurface, 0.45f),
            outlineVariant = lerp(lightSurface, lightOnSurface, 0.18f),
            error = Color(0xFFBA1A1A),
            onError = Color(0xFFFFFFFF),
            errorContainer = Color(0xFFFFDAD6),
            onErrorContainer = Color(0xFF410002),
            surfaceContainerLowest = lightSurface,
            surfaceContainerLow = lerp(lightSurface, lightOnSurface, 0.03f),
            surfaceContainer = lerp(lightSurface, lightOnSurface, 0.05f),
            surfaceContainerHigh = lerp(lightSurface, lightOnSurface, 0.08f),
            surfaceContainerHighest = lerp(lightSurface, lightOnSurface, 0.11f)
        )
    }
}

private const val LIGHT_ACCENT_MIN_CONTRAST = 5f

private fun contrastRatio(a: Color, b: Color): Float {
    val hi = max(a.luminance(), b.luminance())
    val lo = min(a.luminance(), b.luminance())
    return (hi + 0.05f) / (lo + 0.05f)
}

private fun readableOn(color: Color): Color =
    if (contrastRatio(Color.White, color) >= contrastRatio(Color.Black, color)) Color.White else Color.Black

private fun darkenForContrast(color: Color, against: Color, minRatio: Float): Color {
    var result = color
    var step = 0
    while (contrastRatio(result, against) < minRatio && step < 20) {
        step++
        result = lerp(color, Color.Black, step * 0.05f)
    }
    return result
}

// All presets.
object ThemePresets {
    val Purple = ThemePreset(
        background = Color(0xFF0F0A14), surface = Color(0xFF171020), surfaceVariant = Color(0xFF20162C), primary = Color(0xFFA855F7), onPrimary = Color(0xFFFFFFFF), onBackground = Color(0xFFF4F0FA), onSurfaceVariant = Color(0xFFA99CB8), line = Color(0xFF2A2236), line2 = Color(0xFF382D47)
    )
    val Marcescence = ThemePreset(
        background = Color(0xFF0E1014), surface = Color(0xFF16181D), surfaceVariant = Color(0xFF1E2127), primary = Color(0xFF1A9FFF), onPrimary = Color(0xFF03111F), onBackground = Color(0xFFF2F4F7), onSurfaceVariant = Color(0xFF9AA3AF), line = Color(0xFF2A2F38), line2 = Color(0xFF383F4A)
    )
    val Green = ThemePreset(
        background = Color(0xFF0A140D), surface = Color(0xFF101D14), surfaceVariant = Color(0xFF16281C), primary = Color(0xFF22C55E), onPrimary = Color(0xFF04140A), onBackground = Color(0xFFEEF7F1), onSurfaceVariant = Color(0xFF94AD9C), line = Color(0xFF1F3326), line2 = Color(0xFF2C4636)
    )
    val Red = ThemePreset(
        background = Color(0xFF140A0A), surface = Color(0xFF1D1111), surfaceVariant = Color(0xFF281717), primary = Color(0xFFEF4444), onPrimary = Color(0xFFFFFFFF), onBackground = Color(0xFFF7EFEF), onSurfaceVariant = Color(0xFFB49A9A), line = Color(0xFF33201F), line2 = Color(0xFF442B2A)
    )
    val Pink = ThemePreset(
        background = Color(0xFF140A10), surface = Color(0xFF1D1017), surfaceVariant = Color(0xFF281520), primary = Color(0xFFEC4899), onPrimary = Color(0xFFFFFFFF), onBackground = Color(0xFFF9EEF4), onSurfaceVariant = Color(0xFFB89AAB), line = Color(0xFF331F2B), line2 = Color(0xFF442B3A)
    )
    val Monochrome = ThemePreset(
        background = Color(0xFF0A0A0A), surface = Color(0xFF141414), surfaceVariant = Color(0xFF1E1E1E), primary = Color(0xFFFFFFFF), onPrimary = Color(0xFF000000), onSurface = Color(0xFFEDEDED), onBackground = Color(0xFFFFFFFF), onSurfaceVariant = Color(0xFF9A9A9A), line = Color(0xFF2C2C2C), line2 = Color(0xFF3D3D3D)
    )
    val Ocean = ThemePreset(
        background = Color(0xFF0A1416), surface = Color(0xFF0F1D20), surfaceVariant = Color(0xFF15292D), primary = Color(0xFF14B8A6), onPrimary = Color(0xFF031412), onBackground = Color(0xFFEEF7F6), onSurfaceVariant = Color(0xFF92AEAC), line = Color(0xFF1E3337), line2 = Color(0xFF2A474C)
    )
    val Halloween = ThemePreset(
        background = Color(0xFF100B0D), surface = Color(0xFF1C1517), surfaceVariant = Color(0xFF261C1F), primary = Color(0xFFFF7518), onPrimary = Color(0xFF1A0B02), secondary = Color(0xFF9D4EDD), onSecondary = Color(0xFFFFFFFF), onSurface = Color(0xFFEADFD6), onBackground = Color(0xFFF4EDE7), onSurfaceVariant = Color(0xFFB5A498), line = Color(0xFF36272C), line2 = Color(0xFF473238)
    )
    val Sunset = ThemePreset(
        background = Color(0xFF130A12), surface = Color(0xFF1D111C), surfaceVariant = Color(0xFF281825), primary = Color(0xFFFB7185), onPrimary = Color(0xFF1F060C), secondary = Color(0xFF8B5CF6), onSecondary = Color(0xFFFFFFFF), onBackground = Color(0xFFF9EEF2), onSurfaceVariant = Color(0xFFB89AA6), line = Color(0xFF33202F), line2 = Color(0xFF452B41)
    )
    val Amber = ThemePreset(
        background = Color(0xFF1C1308), surface = Color(0xFF261A0C), surfaceVariant = Color(0xFF332310), primary = Color(0xFFF59E0B), onPrimary = Color(0xFF1A1000), onBackground = Color(0xFFF8F1E6), onSurfaceVariant = Color(0xFFC2B096), line = Color(0xFF4A3820), line2 = Color(0xFF664D2A)
    )
    val Midnight = ThemePreset(
        background = Color(0xFF050508), surface = Color(0xFF0C0C14), surfaceVariant = Color(0xFF141422), primary = Color(0xFF6366F1), onPrimary = Color(0xFFFFFFFF), onBackground = Color(0xFFF2F2FA), onSurfaceVariant = Color(0xFF9A9AB0), line = Color(0xFF1E1E32), line2 = Color(0xFF2C2C4A)
    )
    val Nord = ThemePreset(
        background = Color(0xFF242933), surface = Color(0xFF2E3440), surfaceVariant = Color(0xFF363D4C), primary = Color(0xFF88C0D0), onPrimary = Color(0xFF1B2530), onSurface = Color(0xFFD8DEE9), onBackground = Color(0xFFECEFF4), onSurfaceVariant = Color(0xFF9AA5B8), line = Color(0xFF424A5C), line2 = Color(0xFF4C566A)
    )
    val Dracula = ThemePreset(
        background = Color(0xFF191A21), surface = Color(0xFF21222C), surfaceVariant = Color(0xFF282A36), primary = Color(0xFFBD93F9), onPrimary = Color(0xFF1E1033), secondary = Color(0xFFFF79C6), onSecondary = Color(0xFF2A0A1D), onSurface = Color(0xFFF8F8F2), onBackground = Color(0xFFF8F8F2), onSurfaceVariant = Color(0xFF9DA3C4), line = Color(0xFF343746), line2 = Color(0xFF44475A)
    )
    val Christmas = ThemePreset(
        background = Color(0xFF0F1410), surface = Color(0xFF181F1A), surfaceVariant = Color(0xFF212B24), primary = Color(0xFFE11D48), onPrimary = Color(0xFFFFFFFF), secondary = Color(0xFF16A34A), onSecondary = Color(0xFFFFFFFF), onBackground = Color(0xFFF6F3EE), onSurfaceVariant = Color(0xFFA3B2A6), line = Color(0xFF293D2F), line2 = Color(0xFF385240)
    )
    val Solarized = ThemePreset(
        background = Color(0xFF00212B), surface = Color(0xFF002B36), surfaceVariant = Color(0xFF073642), primary = Color(0xFF2AA198), onPrimary = Color(0xFF001A1F), secondary = Color(0xFFB58900), onSecondary = Color(0xFF1F1600), onSurface = Color(0xFFEEE8D5), onBackground = Color(0xFFFDF6E3), onSurfaceVariant = Color(0xFF93A1A1), line = Color(0xFF0F4452), line2 = Color(0xFF1A5666)
    )
    val Gruvbox = ThemePreset(
        background = Color(0xFF1D2021), surface = Color(0xFF282828), surfaceVariant = Color(0xFF32302F), primary = Color(0xFFFE8019), onPrimary = Color(0xFF1D1100), onSurface = Color(0xFFEBDBB2), onBackground = Color(0xFFEBDBB2), onSurfaceVariant = Color(0xFFA89984), line = Color(0xFF3C3836), line2 = Color(0xFF504945)
    )
    val Catppuccin = ThemePreset(
        background = Color(0xFF11111B), surface = Color(0xFF1E1E2E), surfaceVariant = Color(0xFF2A2B3C), primary = Color(0xFFCBA6F7), onPrimary = Color(0xFF1E1033), onSurface = Color(0xFFCDD6F4), onBackground = Color(0xFFCDD6F4), onSurfaceVariant = Color(0xFFA6ADC8), line = Color(0xFF313244), line2 = Color(0xFF45475A)
    )
    val TokyoNight = ThemePreset(
        background = Color(0xFF16161E), surface = Color(0xFF1A1B26), surfaceVariant = Color(0xFF24283B), primary = Color(0xFF7AA2F7), onPrimary = Color(0xFF0B1226), onSurface = Color(0xFFC0CAF5), onBackground = Color(0xFFC0CAF5), onSurfaceVariant = Color(0xFF8A93BC), line = Color(0xFF2F3549), line2 = Color(0xFF3B4261)
    )
    val Cyberpunk = ThemePreset(
        background = Color(0xFF0D0D11), surface = Color(0xFF16161C), surfaceVariant = Color(0xFF21212A), primary = Color(0xFFFCEE0A), onPrimary = Color(0xFF141200), secondary = Color(0xFF00F0FF), onSecondary = Color(0xFF00181A), onBackground = Color(0xFFFAFAF0), onSurfaceVariant = Color(0xFFA8A89A), line = Color(0xFF2A2A2E), line2 = Color(0xFF3A3A42)
    )
    val RosePine = ThemePreset(
        background = Color(0xFF191724), surface = Color(0xFF1F1D2E), surfaceVariant = Color(0xFF26233A), primary = Color(0xFFEBBCBA), onPrimary = Color(0xFF2A1A1A), secondary = Color(0xFFC4A7E7), onSecondary = Color(0xFF1F1330), onSurface = Color(0xFFE0DEF4), onBackground = Color(0xFFE0DEF4), onSurfaceVariant = Color(0xFF908CAA), line = Color(0xFF2A273F), line2 = Color(0xFF393552)
    )
    val Forest = ThemePreset(
        background = Color(0xFF10140B), surface = Color(0xFF181E10), surfaceVariant = Color(0xFF222A17), primary = Color(0xFF84CC16), onPrimary = Color(0xFF0F1A02), onBackground = Color(0xFFF1F5E6), onSurfaceVariant = Color(0xFFA3AD8E), line = Color(0xFF2E3822), line2 = Color(0xFF3E4A2F)
    )
    val Synthwave = ThemePreset(
        background = Color(0xFF120B22), surface = Color(0xFF1B1230), surfaceVariant = Color(0xFF261A42), primary = Color(0xFFFF2E97), onPrimary = Color(0xFFFFFFFF), secondary = Color(0xFF00E5FF), onSecondary = Color(0xFF00181A), onBackground = Color(0xFFF6EEFF), onSurfaceVariant = Color(0xFFAE9DCB), line = Color(0xFF33244F), line2 = Color(0xFF45306A)
    )
    val Custom = ThemePreset(
        background = Color(0xFF121212), surface = Color(0xFF1E1E1E), surfaceVariant = Color(0xFF2A2A2A), primary = Color(0xFF0055FF), line = Color(0xFF313131), line2 = Color(0xFF414141)
    )
}

enum class AppThemeEnum(val preset: ThemePreset) {
    PURPLE(ThemePresets.Purple),
    MARCESCENCE(ThemePresets.Marcescence),
    GREEN(ThemePresets.Green),
    RED(ThemePresets.Red),
    PINK(ThemePresets.Pink),
    MONOCHROME(ThemePresets.Monochrome),
    OCEAN(ThemePresets.Ocean),
    HALLOWEEN(ThemePresets.Halloween),
    SUNSET(ThemePresets.Sunset),
    AMBER(ThemePresets.Amber),
    MIDNIGHT(ThemePresets.Midnight),
    NORD(ThemePresets.Nord),
    DRACULA(ThemePresets.Dracula),
    CHRISTMAS(ThemePresets.Christmas),
    SOLARIZED(ThemePresets.Solarized),
    GRUVBOX(ThemePresets.Gruvbox),
    CATPPUCCIN(ThemePresets.Catppuccin),
    TOKYO_NIGHT(ThemePresets.TokyoNight),
    CYBERPUNK(ThemePresets.Cyberpunk),
    ROSE_PINE(ThemePresets.RosePine),
    FOREST(ThemePresets.Forest),
    SYNTHWAVE(ThemePresets.Synthwave),
    CUSTOM(ThemePresets.Custom);

    fun displayName(): String =
        name.lowercase().split('_').joinToString(" ") { it.replaceFirstChar { c -> c.uppercase() } }
}

val DEFAULT_THEME = AppThemeEnum.CHRISTMAS

fun themeByName(name: String): AppThemeEnum =
    AppThemeEnum.entries.firstOrNull { it.name.equals(name, ignoreCase = true) } ?: DEFAULT_THEME
