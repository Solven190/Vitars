package org.vitaslop.android.ui.theme

import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.MaterialTheme
import androidx.compose.material.darkColors
import androidx.compose.runtime.Composable
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.unit.dp

// Palette
val Background = Color(0xFF0B0B12)
val Surface = Color(0xFF17171F)
val Accent = Color(0xFF8FE0A0)
val OnBackground = Color(0xFFF2F2F2)

// Glass panel
@Composable
fun VitaslopTheme(content: @Composable () -> Unit) {
    MaterialTheme(
        colors = darkColors(
            primary = Accent,
            background = Background,
            surface = Surface,
            onBackground = OnBackground,
            onSurface = OnBackground
        ),
        content = content
    )
}

// Glass panel
@Composable
fun GlassPanel(modifier: Modifier = Modifier, content: @Composable () -> Unit) {
    Box(
        modifier = modifier
            .clip(RoundedCornerShape(16.dp))
            .background(
                Brush.verticalGradient(
                    listOf(Color.White.copy(alpha = 0.085f), Color.White.copy(alpha = 0.06f))
                )
            )
            .border(1.dp, Color.White.copy(alpha = 0.13f), RoundedCornerShape(16.dp))
    ) {
        content()
    }
}
