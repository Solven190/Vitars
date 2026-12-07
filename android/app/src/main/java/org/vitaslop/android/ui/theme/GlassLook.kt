package org.vitaslop.android.ui.theme

import android.content.res.Configuration
import android.content.res.Resources
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxScope
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.ColorScheme
import androidx.compose.material3.LocalContentColor
import androidx.compose.material3.MaterialTheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.CompositionLocalProvider
import androidx.compose.runtime.Immutable
import androidx.compose.runtime.staticCompositionLocalOf
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.drawWithCache
import androidx.compose.ui.draw.shadow
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Shape
import androidx.compose.ui.graphics.lerp
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.dp
import androidx.compose.ui.window.Dialog
import androidx.compose.ui.window.DialogProperties

// Glass panel colors
@Immutable
data class GlassColors(
    val fillTop: Color,
    val fillBottom: Color,
    val raisedTop: Color,
    val raisedBottom: Color,
    val borderTop: Color,
    val borderBottom: Color,
    val hairlineTop: Color,
    val hairlineBottom: Color,
    val sheenTop: Color,
    val popupTop: Color,
    val popupBottom: Color,
    val shadow: Color
)

object GlassDefaults {
    val Shape: Shape = RoundedCornerShape(16.dp)
    val BorderWidth: Dp = 1.dp

    // Sheen fades out by this fraction of the panel height
    const val SheenReach: Float = 0.6f

    // Top edge light thickness
    val HairlineWidth: Dp = 1.dp
}

fun glassColorsOf(scheme: ColorScheme, isDark: Boolean): GlassColors =
    if (isDark) {
        GlassColors(
            fillTop = Color.White.copy(alpha = 0.085f),
            fillBottom = Color.White.copy(alpha = 0.06f),
            raisedTop = Color.White.copy(alpha = 0.12f),
            raisedBottom = Color.White.copy(alpha = 0.10f),
            borderTop = Color.White.copy(alpha = 0.13f),
            borderBottom = Color.White.copy(alpha = 0.08f),
            hairlineTop = Color.White.copy(alpha = 0.26f),
            hairlineBottom = Color.White.copy(alpha = 0.08f),
            sheenTop = Color.White.copy(alpha = 0.05f),
            popupTop = lerp(scheme.surface, Color.White, 0.10f),
            popupBottom = scheme.surface,
            shadow = Color.Black.copy(alpha = 0.60f)
        )
    } else {
        GlassColors(
            fillTop = Color.White.copy(alpha = 0.45f),
            fillBottom = Color.White.copy(alpha = 0.38f),
            raisedTop = Color.White.copy(alpha = 0.60f),
            raisedBottom = Color.White.copy(alpha = 0.50f),
            borderTop = Color.Black.copy(alpha = 0.12f),
            borderBottom = Color.Black.copy(alpha = 0.08f),
            hairlineTop = Color.White.copy(alpha = 0.90f),
            hairlineBottom = Color.White.copy(alpha = 0.60f),
            sheenTop = Color.White.copy(alpha = 0.20f),
            popupTop = Color.White,
            popupBottom = scheme.surface,
            shadow = Color.Black.copy(alpha = 0.15f)
        )
    }

val LocalGlassColors = staticCompositionLocalOf {
    val isDark = (Resources.getSystem().configuration.uiMode and Configuration.UI_MODE_NIGHT_MASK) == Configuration.UI_MODE_NIGHT_YES
    val scheme = if (isDark) ThemePresets.Christmas.toDarkColorScheme() else ThemePresets.Christmas.toLightColorScheme()
    glassColorsOf(scheme, isDark = isDark)
}

// Page backdrop: diagonal glass gradient
fun glassBackdropBrush(scheme: ColorScheme, isDark: Boolean): Brush =
    if (isDark) {
        Brush.linearGradient(
            colors = listOf(
                lerp(scheme.background, scheme.primary, 0.32f),
                lerp(scheme.background, scheme.surfaceVariant, 0.16f),
                scheme.background
            ),
            start = Offset.Zero,
            end = Offset.Infinite
        )
    } else {
        Brush.linearGradient(
            colors = listOf(scheme.background, scheme.surface)
        )
    }

// Glass panel
@Composable
fun Modifier.glassPanel(
    shape: Shape = GlassDefaults.Shape,
    elevation: Dp = 0.dp,
    isPopup: Boolean = false,
    raised: Boolean = false
): Modifier {
    val glass = LocalGlassColors.current
    // Panel fill
    val fillColors = when {
        isPopup -> listOf(glass.popupTop, glass.popupBottom)
        raised -> listOf(glass.raisedTop, glass.raisedBottom)
        else -> listOf(glass.fillTop, glass.fillBottom)
    }
    return this
        .then(
            if (elevation > 0.dp || isPopup) {
                Modifier.shadow(
                    elevation = if (elevation > 0.dp) elevation else 16.dp,
                    shape = shape,
                    clip = false,
                    ambientColor = glass.shadow,
                    spotColor = glass.shadow
                )
            } else {
                Modifier
            }
        )
        .clip(shape)
        .background(Brush.verticalGradient(fillColors))
        .drawWithCache {
            // Sheen, fading out by 60% of the panel height
            val sheenBrush = Brush.verticalGradient(
                colors = listOf(glass.sheenTop, Color.Transparent),
                startY = 0f,
                endY = size.height * GlassDefaults.SheenReach
            )
            // Top edge light
            val hairlineBrush = Brush.verticalGradient(
                colors = listOf(glass.hairlineTop, glass.hairlineBottom),
                startY = 0f,
                endY = GlassDefaults.HairlineWidth.toPx()
            )
            onDrawBehind {
                drawRect(
                    brush = sheenBrush,
                    size = Size(size.width, size.height * GlassDefaults.SheenReach)
                )
                drawRect(
                    brush = hairlineBrush,
                    size = Size(size.width, GlassDefaults.HairlineWidth.toPx())
                )
            }
        }
        .border(
            GlassDefaults.BorderWidth,
            Brush.verticalGradient(listOf(glass.borderTop, glass.borderBottom)),
            shape
        )
}

// Glass surface
@Composable
fun GlassSurface(
    modifier: Modifier = Modifier,
    shape: Shape = GlassDefaults.Shape,
    elevation: Dp = 0.dp,
    isPopup: Boolean = false,
    raised: Boolean = false,
    content: @Composable BoxScope.() -> Unit
) {
    CompositionLocalProvider(LocalContentColor provides MaterialTheme.colorScheme.onSurface) {
        Box(modifier = modifier.glassPanel(shape, elevation, isPopup, raised), content = content)
    }
}

// Glass dialog panel
@Composable
fun GlassDialogPanel(
    onDismissRequest: () -> Unit,
    widthFraction: Float = 0.88f,
    content: @Composable BoxScope.() -> Unit
) {
    Dialog(onDismissRequest = onDismissRequest, properties = DialogProperties(usePlatformDefaultWidth = false)) {
        Box(
            modifier = Modifier
                .fillMaxWidth(widthFraction)
                .glassPanel(shape = RoundedCornerShape(24.dp), isPopup = true)
        ) {
            content()
        }
    }
}
