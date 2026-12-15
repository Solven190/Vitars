package org.vitaslop.android.ui

import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.gestures.detectDragGestures
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.offset
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.CompositionLocalProvider
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberUpdatedState
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.shadow
import androidx.compose.ui.geometry.CornerRadius
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.StrokeJoin
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.hapticfeedback.HapticFeedbackType
import androidx.compose.ui.input.pointer.changedToUp
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.platform.LocalConfiguration
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.platform.LocalLayoutDirection
import androidx.compose.ui.platform.LocalHapticFeedback
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.IntOffset
import androidx.compose.ui.unit.LayoutDirection
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import org.vitaslop.android.R
import kotlin.math.roundToInt
import kotlin.math.sqrt

// Vita buttons: SceCtrl bits, verified against vitaslop-frontend input.rs.
object VitaButtons {
    const val SELECT = 0x00000001
    const val START = 0x00000008
    const val UP = 0x00000010
    const val RIGHT = 0x00000020
    const val DOWN = 0x00000040
    const val LEFT = 0x00000080
    const val L = 0x00000100
    const val R = 0x00000200
    const val TRIANGLE = 0x00001000
    const val CIRCLE = 0x00002000
    const val CROSS = 0x00004000
    const val SQUARE = 0x00008000
    const val L3 = 0x00000002
    const val R3 = 0x00000004
}

// Layout at scale 1.0, landscape, distances from the nearest screen edge:
// L/R pills 100x40 at top 8, side 14. D-pad and face clusters 144x144 at
// bottom 148, side 14, buttons 48, in the lower thumb arc. Sticks 124 at
// bottom 16, side 162, inward and below the clusters. PS 42 at top centre.
// Select/Start pills 68x32 at bottom 14, centred between the sticks.
@Composable
fun TouchPad(
    settingsScale: Float,
    deadzone: Float,
    vibrate: Boolean = true,
    rearTouch: Boolean = false,
    onRearHold: (Boolean) -> Unit = {},
    onMenu: () -> Unit = {},
    onCtrl: (buttons: Int, lx: Int, ly: Int, rx: Int, ry: Int) -> Unit,
    modifier: Modifier = Modifier
) {
    // Effective scale capped so clusters and sticks never collide.
    val config = LocalConfiguration.current
    val s = minOf(
        settingsScale,
        (config.screenHeightDp - 8f) / 348f,
        config.screenWidthDp / 712f
    ).coerceAtLeast(0.3f)
    val accent = MaterialTheme.colorScheme.primary
    val haptics = LocalHapticFeedback.current
    val vibrateState = rememberUpdatedState(vibrate)
    val rearHoldState = rememberUpdatedState(onRearHold)
    val menuState = rememberUpdatedState(onMenu)
    fun tick() { if (vibrateState.value) haptics.performHapticFeedback(HapticFeedbackType.KeyboardTap) }
    DisposableEffect(Unit) { onDispose { rearHoldState.value(false) } }
    var pressed by remember { mutableStateOf(0) }
    var lx by remember { mutableStateOf(128) }
    var ly by remember { mutableStateOf(128) }
    var rx by remember { mutableStateOf(128) }
    var ry by remember { mutableStateOf(128) }

    fun push() {
        onCtrl(pressed, lx, ly, rx, ry)
    }

    fun setBits(mask: Int, bits: Int) {
        val next = (pressed and mask.inv()) or bits
        if (next != pressed) {
            if (next and pressed.inv() != 0) tick()
            pressed = next
            push()
        }
    }

    // Single pressable pill or circle.
    @Composable
    fun pressable(
        label: String,
        bit: Int,
        width: Float,
        height: Float,
        round: Float,
        fontSize: Float,
        mod: Modifier = Modifier
    ) {
        val down = pressed and bit != 0
        val shape = RoundedCornerShape((round * s).dp)
        Box(
            modifier = mod
                .size((width * s).dp, (height * s).dp)
                .shadow((4 * s).dp, shape, clip = false)
                .clip(shape)
                .background(glassBrush(accent, down))
                .border((1.2f * s).dp, glassBorder(accent, down), shape)
                .pointerInput(bit) {
                    detectTapGestures(
                        onPress = {
                            if (pressed and bit == 0) tick()
                            pressed = pressed or bit
                            push()
                            tryAwaitRelease()
                            pressed = pressed and bit.inv()
                            push()
                        }
                    )
                },
            contentAlignment = Alignment.Center
        ) {
            Text(label, color = Color.White, fontSize = (fontSize * s).sp, fontWeight = FontWeight.Bold)
        }
    }

    // Four-button diamond with slide between buttons.
    @Composable
    fun diamond(
        topLabel: String, topBit: Int,
        leftLabel: String, leftBit: Int,
        rightLabel: String, rightBit: Int,
        bottomLabel: String, bottomBit: Int,
        crossShape: Boolean,
        glyphs: Array<FaceGlyph?> = arrayOf(null, null, null, null),
        mod: Modifier = Modifier
    ) {
        val clusterPx = with(LocalDensity.current) { (144 * s).dp.toPx() }
        val active = remember { mutableMapOf<Int, Int>() }
        val mask = topBit or leftBit or rightBit or bottomBit
        Box(
            modifier = mod
                .size((144 * s).dp)
                .pointerInput(clusterPx, mask) {
                    awaitPointerEventScope {
                        while (true) {
                            val event = awaitPointerEvent()
                            var changed = false
                            for (change in event.changes) {
                                val id = change.id.value.toInt()
                                if (change.changedToUp() || !change.pressed) {
                                    if (active.remove(id) != null) changed = true
                                } else {
                                    val bits = diamondBitsAt(
                                        change.position.x, change.position.y, clusterPx,
                                        topBit, leftBit, rightBit, bottomBit
                                    )
                                    if (bits == 0) {
                                        if (active.remove(id) != null) changed = true
                                    } else if (active[id] != bits) {
                                        active[id] = bits
                                        changed = true
                                    }
                                    change.consume()
                                }
                            }
                            if (changed) {
                                setBits(mask, active.values.fold(0) { acc, bits -> acc or bits })
                            }
                        }
                    }
                }
        ) {
            if (crossShape) {
                // Cross body behind the four arms.
                Box(
                    modifier = Modifier
                        .align(Alignment.Center)
                        .size((48 * s).dp, (144 * s).dp)
                        .shadow((4 * s).dp, RoundedCornerShape((12 * s).dp), clip = false)
                        .clip(RoundedCornerShape((12 * s).dp))
                        .background(glassBrush(accent, false))
                        .border((1.2f * s).dp, glassBorder(accent, false), RoundedCornerShape((12 * s).dp))
                )
                Box(
                    modifier = Modifier
                        .align(Alignment.Center)
                        .size((144 * s).dp, (48 * s).dp)
                        .shadow((4 * s).dp, RoundedCornerShape((12 * s).dp), clip = false)
                        .clip(RoundedCornerShape((12 * s).dp))
                        .background(glassBrush(accent, false))
                        .border((1.2f * s).dp, glassBorder(accent, false), RoundedCornerShape((12 * s).dp))
                )
            }
            diamondArm(topLabel, topBit, crossShape, s, pressed, accent, Modifier.align(Alignment.TopCenter), glyphs[0])
            diamondArm(leftLabel, leftBit, crossShape, s, pressed, accent, Modifier.align(Alignment.CenterStart), glyphs[1])
            diamondArm(rightLabel, rightBit, crossShape, s, pressed, accent, Modifier.align(Alignment.CenterEnd), glyphs[2])
            diamondArm(bottomLabel, bottomBit, crossShape, s, pressed, accent, Modifier.align(Alignment.BottomCenter), glyphs[3])
            if (crossShape) {
                Box(
                    modifier = Modifier
                        .align(Alignment.Center)
                        .size((18 * s).dp)
                        .clip(CircleShape)
                        .background(accent.copy(alpha = 0.35f))
                )
            }
        }
    }

    // Pad layout is physical, never mirrored in RTL locales.
    CompositionLocalProvider(LocalLayoutDirection provides LayoutDirection.Ltr) {
    Box(modifier = modifier.fillMaxSize()) {
        // Shoulders.
        pressable("L", VitaButtons.L, 100f, 40f, 20f, 17f,
            Modifier.align(Alignment.TopStart).padding(start = (14 * s).dp, top = (8 * s).dp))
        pressable("R", VitaButtons.R, 100f, 40f, 20f, 17f,
            Modifier.align(Alignment.TopEnd).padding(end = (14 * s).dp, top = (8 * s).dp))

        // D-pad left, face buttons right, low in the thumb arc.
        diamond("▲", VitaButtons.UP, "◀", VitaButtons.LEFT, "▶", VitaButtons.RIGHT, "▼", VitaButtons.DOWN,
            crossShape = true,
            mod = Modifier.align(Alignment.BottomStart).padding(start = (14 * s).dp, bottom = (148 * s).dp))
        diamond("", VitaButtons.TRIANGLE, "", VitaButtons.SQUARE, "", VitaButtons.CIRCLE, "", VitaButtons.CROSS,
            crossShape = false,
            glyphs = arrayOf(FaceGlyph.Triangle, FaceGlyph.Square, FaceGlyph.Circle, FaceGlyph.Cross),
            mod = Modifier.align(Alignment.BottomEnd).padding(end = (14 * s).dp, bottom = (148 * s).dp))

        // Sticks, inward and below the clusters.
        StickView(label = "L", deadzone = deadzone, scale = s, accent = accent,
            onMove = { x, y -> lx = x; ly = y; push() },
            modifier = Modifier.align(Alignment.BottomStart).padding(start = (162 * s).dp, bottom = (16 * s).dp))
        StickView(label = "R", deadzone = deadzone, scale = s, accent = accent,
            onMove = { x, y -> rx = x; ry = y; push() },
            modifier = Modifier.align(Alignment.BottomEnd).padding(end = (162 * s).dp, bottom = (16 * s).dp))

        // PS button opens the game menu.
        Box(
            modifier = Modifier
                .align(Alignment.TopCenter)
                .padding(top = (8 * s).dp)
                .size((42 * s).dp)
                .shadow((4 * s).dp, CircleShape, clip = false)
                .clip(CircleShape)
                .background(glassBrush(accent, false))
                .border((1.2f * s).dp, accent.copy(alpha = 0.65f), CircleShape)
                .pointerInput(Unit) {
                    detectTapGestures(onPress = {
                        tick()
                        menuState.value()
                        tryAwaitRelease()
                    })
                },
            contentAlignment = Alignment.Center
        ) {
            Text("PS", color = accent, fontSize = (13 * s).sp, fontWeight = FontWeight.Bold)
        }

        // Select and Start, centred at the bottom.
        Row(
            modifier = Modifier.align(Alignment.BottomCenter).padding(bottom = (14 * s).dp)
        ) {
            pressable("Select", VitaButtons.SELECT, 68f, 32f, 16f, 11f)
            Box(modifier = Modifier.size((12 * s).dp))
            pressable("Start", VitaButtons.START, 68f, 32f, 16f, 11f)
        }
        if (rearTouch) {
            Box(
                modifier = Modifier
                    .align(Alignment.TopCenter)
                    .padding(top = (58 * s).dp)
                    .size((76 * s).dp, (32 * s).dp)
                    .shadow((4 * s).dp, RoundedCornerShape((16 * s).dp), clip = false)
                    .clip(RoundedCornerShape((16 * s).dp))
                    .background(glassBrush(accent, false))
                    .border((1.2f * s).dp, glassBorder(accent, false), RoundedCornerShape((16 * s).dp))
                    .pointerInput(Unit) {
                        detectTapGestures(onPress = {
                            tick(); rearHoldState.value(true)
                            tryAwaitRelease(); rearHoldState.value(false)
                        })
                    },
                contentAlignment = Alignment.Center
            ) {
                Text(stringResource(R.string.rear_hold), color = Color.White,
                    fontSize = (12 * s).sp, fontWeight = FontWeight.Bold)
            }
        }
    }
    }
}

// One arm of a diamond cluster, visual only; the cluster owns the touch.
@Composable
private fun diamondArm(
    label: String, bit: Int, crossShape: Boolean, s: Float, pressed: Int, accent: Color, mod: Modifier,
    glyph: FaceGlyph? = null
) {
    val down = pressed and bit != 0
    Box(
        modifier = mod
            .size((48 * s).dp)
            .then(if (crossShape) Modifier else Modifier.shadow((4 * s).dp, CircleShape, clip = false))
            .clip(if (crossShape) RoundedCornerShape((12 * s).dp) else CircleShape)
            .then(
                if (crossShape) {
                    Modifier.background(accent.copy(alpha = if (down) 0.45f else 0f))
                } else {
                    Modifier.background(glassBrush(accent, down))
                        .border((1.2f * s).dp, glassBorder(accent, down), CircleShape)
                }
            ),
        contentAlignment = Alignment.Center
    ) {
        if (glyph != null) {
            FaceGlyphView(glyph, s, down, accent)
        } else {
            Text(label, color = if (down) accent else Color.White, fontSize = (19 * s).sp, fontWeight = FontWeight.Bold)
        }
    }
}

// Glass fill: light sheen over dark tint, accent tint while pressed.
private fun glassBrush(accent: Color, down: Boolean): Brush =
    if (down) {
        Brush.verticalGradient(listOf(accent.copy(alpha = 0.75f), accent.copy(alpha = 0.45f)))
    } else {
        Brush.verticalGradient(
            listOf(Color.White.copy(alpha = 0.20f), Color.Black.copy(alpha = 0.30f))
        )
    }

// Glass edge: bright top fading down, accent while pressed.
private fun glassBorder(accent: Color, down: Boolean): Brush =
    if (down) {
        Brush.verticalGradient(listOf(Color.White.copy(alpha = 0.9f), accent.copy(alpha = 0.9f)))
    } else {
        Brush.verticalGradient(
            listOf(Color.White.copy(alpha = 0.55f), Color.White.copy(alpha = 0.16f))
        )
    }

// Face button symbols, drawn as vector outlines on one shared grid:
// shared optical size centred in the 48dp button, 2.4dp stroke,
// round caps and joins, all scaled by the pad scale.
private enum class FaceGlyph { Triangle, Circle, Cross, Square }

@Composable
private fun FaceGlyphView(glyph: FaceGlyph, s: Float, down: Boolean, accent: Color) {
    val color = if (down) Color.White else accent.copy(alpha = 0.95f)
    Canvas(modifier = Modifier.size((48 * s).dp)) {
        val u = size.minDimension / 48f
        val stroke = Stroke(width = 2.4f * u, cap = StrokeCap.Round, join = StrokeJoin.Round)
        val cx = size.width / 2f
        val cy = size.height / 2f
        when (glyph) {
            FaceGlyph.Triangle -> {
                // Equilateral: 24 wide, 20.8 high, apex up.
                val path = Path().apply {
                    moveTo(cx, cy - 10.4f * u)
                    lineTo(cx + 12f * u, cy + 10.4f * u)
                    lineTo(cx - 12f * u, cy + 10.4f * u)
                    close()
                }
                drawPath(path, color, style = stroke)
            }
            FaceGlyph.Circle -> {
                drawCircle(color, radius = 11f * u, center = Offset(cx, cy), style = stroke)
            }
            FaceGlyph.Cross -> {
                // Two equal diagonal strokes, endpoints 9.75 from centre.
                drawLine(color, Offset(cx - 9.75f * u, cy - 9.75f * u), Offset(cx + 9.75f * u, cy + 9.75f * u),
                    strokeWidth = stroke.width, cap = StrokeCap.Round)
                drawLine(color, Offset(cx + 9.75f * u, cy - 9.75f * u), Offset(cx - 9.75f * u, cy + 9.75f * u),
                    strokeWidth = stroke.width, cap = StrokeCap.Round)
            }
            FaceGlyph.Square -> {
                drawRoundRect(
                    color,
                    topLeft = Offset(cx - 10f * u, cy - 10f * u),
                    size = Size(20f * u, 20f * u),
                    cornerRadius = CornerRadius(2f * u, 2f * u),
                    style = stroke
                )
            }
        }
    }
}

// Diamond hit area: bits under the finger, diagonals included.
private fun diamondBitsAt(
    x: Float, y: Float, clusterPx: Float,
    topBit: Int, leftBit: Int, rightBit: Int, bottomBit: Int
): Int {
    if (x < 0f || y < 0f || x >= clusterPx || y >= clusterPx) return 0
    val dx = x - clusterPx / 2f
    val dy = y - clusterPx / 2f
    val dead = clusterPx * 0.13f
    var bits = 0
    if (dx < -dead) bits = bits or leftBit
    if (dx > dead) bits = bits or rightBit
    if (dy < -dead) bits = bits or topBit
    if (dy > dead) bits = bits or bottomBit
    return bits
}

// Stick: drag inside the frame, spring back to centre on release.
@Composable
fun StickView(label: String, deadzone: Float, scale: Float, accent: Color, onMove: (x: Int, y: Int) -> Unit, modifier: Modifier = Modifier) {
    var offsetX by remember { mutableStateOf(0f) }
    var offsetY by remember { mutableStateOf(0f) }
    val radiusPx by rememberUpdatedState(with(LocalDensity.current) { (46 * scale).dp.toPx() })
    val deflection = if (radiusPx > 0f) {
        (sqrt(offsetX * offsetX + offsetY * offsetY) / radiusPx).coerceIn(0f, 1f)
    } else {
        0f
    }
    Box(
        modifier = modifier
            .size((124 * scale).dp)
            .shadow((4 * scale).dp, CircleShape, clip = false)
            .clip(CircleShape)
            .background(
                Brush.verticalGradient(
                    listOf(Color.White.copy(alpha = 0.12f), Color.Black.copy(alpha = 0.26f))
                )
            )
            .border((1.2f * scale).dp, glassBorder(accent, false), CircleShape)
            .pointerInput(deadzone) {
                detectDragGestures(
                    onDragEnd = {
                        offsetX = 0f
                        offsetY = 0f
                        onMove(128, 128)
                    },
                    onDragCancel = {
                        offsetX = 0f
                        offsetY = 0f
                        onMove(128, 128)
                    }
                ) { change, dragAmount ->
                    change.consume()
                    offsetX += dragAmount.x
                    offsetY += dragAmount.y
                    val mag = sqrt((offsetX / radiusPx) * (offsetX / radiusPx) + (offsetY / radiusPx) * (offsetY / radiusPx))
                    if (mag > 1f) {
                        offsetX /= mag
                        offsetY /= mag
                    }
                    val nx = offsetX / radiusPx
                    val ny = offsetY / radiusPx
                    val len = sqrt(nx * nx + ny * ny)
                    val ramp = if (len < deadzone) 0f else (len - deadzone) / (1f - deadzone).coerceAtLeast(0.001f)
                    val ux = if (len > 0f) nx / len * ramp else 0f
                    val uy = if (len > 0f) ny / len * ramp else 0f
                    val x = (128f + ux * 127f).roundToInt().coerceIn(0, 255)
                    val y = (128f + uy * 127f).roundToInt().coerceIn(0, 255)
                    onMove(x, y)
                }
            },
        contentAlignment = Alignment.Center
    ) {
        Box(
            modifier = Modifier
                .size((56 * scale).dp)
                .offset { IntOffset(offsetX.roundToInt(), offsetY.roundToInt()) }
                .shadow((6 * scale).dp, CircleShape, clip = false)
                .clip(CircleShape)
                .background(
                    Brush.verticalGradient(
                        listOf(Color.White.copy(alpha = 0.28f), Color.Black.copy(alpha = 0.42f))
                    )
                )
                .border(
                    (1.5f * scale).dp,
                    accent.copy(alpha = 0.35f + 0.6f * deflection),
                    CircleShape
                ),
            contentAlignment = Alignment.Center
        ) {
            Text(label, color = Color.White, fontSize = (13 * scale).sp, fontWeight = FontWeight.Bold)
        }
    }
}
