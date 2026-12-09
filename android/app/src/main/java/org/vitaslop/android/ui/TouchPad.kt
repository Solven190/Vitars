package org.vitaslop.android.ui

import androidx.compose.foundation.background
import androidx.compose.foundation.gestures.detectDragGestures
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.offset
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberUpdatedState
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.input.pointer.changedToUp
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.hapticfeedback.HapticFeedbackType
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.platform.LocalHapticFeedback
import androidx.compose.ui.res.stringResource
import org.vitaslop.android.R
import androidx.compose.ui.unit.IntOffset
import androidx.compose.ui.unit.dp
import kotlin.math.roundToInt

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

// Touch pad: 12 Vita buttons + 2 sticks (45dp buttons, 120dp sticks).
@Composable
fun TouchPad(
    settingsScale: Float,
    deadzone: Float,
    vibrate: Boolean = true,
    rearTouch: Boolean = false,
    onRearHold: (Boolean) -> Unit = {},
    onCtrl: (buttons: Int, lx: Int, ly: Int, rx: Int, ry: Int) -> Unit,
    modifier: Modifier = Modifier
) {
    val haptics = LocalHapticFeedback.current
    val vibrateState = rememberUpdatedState(vibrate)
    val rearHoldState = rememberUpdatedState(onRearHold)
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

    @Composable
    fun padButton(label: String, bit: Int, mod: Modifier = Modifier, interactive: Boolean = true) {
        Box(
            modifier = mod
                .size((45 * settingsScale).dp)
                .clip(CircleShape)
                .background(Color.White.copy(alpha = if (pressed and bit != 0) 0.35f else 0.12f))
                .then(
                    if (interactive) {
                        Modifier.pointerInput(bit) {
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
                        }
                    } else Modifier
                ),
            contentAlignment = Alignment.Center
        ) {
            Text(label, color = Color.White)
        }
    }

    @Composable
    fun holdButton(label: String, bit: Int, mod: Modifier = Modifier) {
        Box(
            modifier = mod
                .clip(RoundedCornerShape((22 * settingsScale).dp))
                .background(Color.White.copy(alpha = 0.12f))
                .padding(horizontal = (16 * settingsScale).dp, vertical = (10 * settingsScale).dp)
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
            Text(label, color = Color.White)
        }
    }

    // D-pad button size in pixels, for roll hit-testing.
    val dpadButtonPx = with(LocalDensity.current) { (45 * settingsScale).dp.toPx() }
    val dpadGapPx = with(LocalDensity.current) { (8 * settingsScale).dp.toPx() }
    val dpadActive = remember { mutableMapOf<Int, Int>() }
    val padGap = (8 * settingsScale).dp

    Column(modifier = modifier.fillMaxWidth().padding(8.dp)) {
        // Shoulders at the top corners, Start/Select between them.
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.SpaceBetween,
            verticalAlignment = Alignment.CenterVertically
        ) {
            padButton("L", VitaButtons.L)
            Row(horizontalArrangement = Arrangement.spacedBy(padGap)) {
                holdButton("Select", VitaButtons.SELECT)
                if (rearTouch) {
                    Box(
                        modifier = Modifier
                            .clip(RoundedCornerShape((22 * settingsScale).dp))
                            .background(Color.White.copy(alpha = 0.12f))
                            .padding(horizontal = (16 * settingsScale).dp, vertical = (10 * settingsScale).dp)
                            .pointerInput(Unit) {
                                detectTapGestures(onPress = {
                                    tick(); rearHoldState.value(true)
                                    tryAwaitRelease(); rearHoldState.value(false)
                                })
                            },
                        contentAlignment = Alignment.Center
                    ) { Text(stringResource(R.string.rear_hold), color = Color.White) }
                }
                holdButton("Start", VitaButtons.START)
            }
            padButton("R", VitaButtons.R)
        }
        Row(
            modifier = Modifier.fillMaxWidth().padding(top = 12.dp),
            horizontalArrangement = Arrangement.SpaceBetween,
            verticalAlignment = Alignment.Top
        ) {
            // Left cluster: D-pad over the left stick.
            Column(horizontalAlignment = Alignment.CenterHorizontally) {
                // D-pad roll: one scope maps the finger position to directions.
                Box(
                    modifier = Modifier.pointerInput(dpadButtonPx, dpadGapPx) {
                        val active = dpadActive
                        awaitPointerEventScope {
                            while (true) {
                                val event = awaitPointerEvent()
                                var changed = false
                                for (change in event.changes) {
                                    val id = change.id.value.toInt()
                                    if (change.changedToUp() || !change.pressed) {
                                        if (active.remove(id) != null) changed = true
                                    } else {
                                        val bit = dpadDirectionAt(change.position.x, change.position.y, dpadButtonPx, dpadGapPx)
                                        if (bit == 0) {
                                            if (active.remove(id) != null) changed = true
                                        } else if (active[id] != bit) {
                                            active[id] = bit
                                            changed = true
                                        }
                                        change.consume()
                                    }
                                }
                                if (changed) {
                                    val dpadBits = VitaButtons.UP or VitaButtons.RIGHT or VitaButtons.DOWN or VitaButtons.LEFT
                                    val next = (pressed and dpadBits.inv()) or active.values.fold(0) { acc, bit -> acc or bit }
                                    if (next != pressed) {
                                        if (next and pressed.inv() != 0) tick()
                                        pressed = next
                                        push()
                                    }
                                }
                            }
                        }
                    }
                ) {
                    Column(
                        horizontalAlignment = Alignment.CenterHorizontally,
                        verticalArrangement = Arrangement.spacedBy(padGap)
                    ) {
                        padButton("▲", VitaButtons.UP, interactive = false)
                        Row(horizontalArrangement = Arrangement.spacedBy(padGap)) {
                            padButton("◀", VitaButtons.LEFT, interactive = false)
                            padButton("▶", VitaButtons.RIGHT, interactive = false)
                        }
                        padButton("▼", VitaButtons.DOWN, interactive = false)
                    }
                }
                StickView(label = "L", deadzone = deadzone, scale = settingsScale, onMove = { x, y -> lx = x; ly = y; push() }, modifier = Modifier.padding(top = 12.dp))
            }
            // Right cluster: face buttons over the right stick.
            Column(horizontalAlignment = Alignment.CenterHorizontally) {
                Column(
                    horizontalAlignment = Alignment.CenterHorizontally,
                    verticalArrangement = Arrangement.spacedBy(padGap)
                ) {
                    padButton("△", VitaButtons.TRIANGLE)
                    Row(horizontalArrangement = Arrangement.spacedBy(padGap)) {
                        padButton("□", VitaButtons.SQUARE)
                        padButton("○", VitaButtons.CIRCLE)
                    }
                    padButton("✕", VitaButtons.CROSS)
                }
                StickView(label = "R", deadzone = deadzone, scale = settingsScale, onMove = { x, y -> rx = x; ry = y; push() }, modifier = Modifier.padding(top = 12.dp))
            }
        }
    }
}

// D-pad hit area: direction bits under the finger, diagonals included.
private fun dpadDirectionAt(x: Float, y: Float, buttonPx: Float, gapPx: Float): Int {
    val w = buttonPx * 2f + gapPx
    val h = buttonPx * 3f + gapPx * 2f
    if (x < 0f || y < 0f || x >= w || y >= h) return 0
    val dx = x - w / 2f
    val dy = y - h / 2f
    val dead = buttonPx * 0.38f
    var bit = 0
    if (dx < -dead) bit = bit or VitaButtons.LEFT
    if (dx > dead) bit = bit or VitaButtons.RIGHT
    if (dy < -dead) bit = bit or VitaButtons.UP
    if (dy > dead) bit = bit or VitaButtons.DOWN
    return bit
}

// Stick: drag inside the frame, spring back to centre on release.
@Composable
fun StickView(label: String, deadzone: Float, scale: Float, onMove: (x: Int, y: Int) -> Unit, modifier: Modifier = Modifier) {
    var offsetX by remember { mutableStateOf(0f) }
    var offsetY by remember { mutableStateOf(0f) }
    // Stick radius, read live during the drag.
    val radiusPx by rememberUpdatedState(with(LocalDensity.current) { (60 * scale).dp.toPx() })
    Box(
        modifier = modifier
            .size((120 * scale).dp)
            .clip(CircleShape)
            .background(Color.White.copy(alpha = 0.08f))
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
                    val mag = kotlin.math.sqrt((offsetX / radiusPx) * (offsetX / radiusPx) + (offsetY / radiusPx) * (offsetY / radiusPx))
                    if (mag > 1f) {
                        offsetX /= mag
                        offsetY /= mag
                    }
                    val nx = offsetX / radiusPx
                    val ny = offsetY / radiusPx
                    val len = kotlin.math.sqrt(nx * nx + ny * ny)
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
                .size((48 * scale).dp)
                .offset { IntOffset(offsetX.roundToInt(), offsetY.roundToInt()) }
                .clip(CircleShape)
                .background(Color.White.copy(alpha = 0.25f))
        )
        Text(label, color = Color.White)
    }
}

