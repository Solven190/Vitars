package org.vitaslop.android.ui

import androidx.compose.foundation.background
import androidx.compose.foundation.gestures.detectDragGestures
import androidx.compose.foundation.gestures.detectTapGestures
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
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.unit.IntOffset
import androidx.compose.ui.unit.dp
import kotlin.math.roundToInt
import org.vitaslop.android.NativeBridge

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
}

// Touch pad: 12 Vita buttons + 2 sticks (45dp buttons, 160dp sticks).
@Composable
fun TouchPad(
    settingsScale: Float,
    deadzone: Float,
    onCtrl: (buttons: Int, lx: Int, ly: Int, rx: Int, ry: Int) -> Unit,
    modifier: Modifier = Modifier
) {
    var pressed by remember { mutableStateOf(0) }
    var lx by remember { mutableStateOf(128) }
    var ly by remember { mutableStateOf(128) }
    var rx by remember { mutableStateOf(128) }
    var ry by remember { mutableStateOf(128) }

    fun push() {
        onCtrl(pressed, lx, ly, rx, ry)
    }

    @Composable
    fun padButton(label: String, bit: Int, mod: Modifier = Modifier) {
        Box(
            modifier = mod
                .size((45 * settingsScale).dp)
                .clip(CircleShape)
                .background(Color.White.copy(alpha = 0.12f))
                .pointerInput(bit) {
                    detectTapGestures(
                        onPress = {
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

    @Composable
    fun holdButton(label: String, bit: Int, mod: Modifier = Modifier) {
        Box(
            modifier = mod
                .clip(RoundedCornerShape(22.dp))
                .background(Color.White.copy(alpha = 0.12f))
                .padding(horizontal = 16.dp, vertical = 10.dp)
                .pointerInput(bit) {
                    detectTapGestures(
                        onPress = {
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

    Column(modifier = modifier.fillMaxWidth().padding(8.dp)) {
        Row {
            Column {
                padButton("▲", VitaButtons.UP)
                Row {
                    padButton("◀", VitaButtons.LEFT)
                    padButton("▶", VitaButtons.RIGHT)
                }
                padButton("▼", VitaButtons.DOWN)
            }
            Column(modifier = Modifier.padding(start = 16.dp)) {
                padButton("L", VitaButtons.L)
                padButton("R", VitaButtons.R)
            }
            Column(modifier = Modifier.padding(start = 16.dp)) {
                padButton("△", VitaButtons.TRIANGLE)
                Row {
                    padButton("□", VitaButtons.SQUARE)
                    padButton("○", VitaButtons.CIRCLE)
                }
                padButton("✕", VitaButtons.CROSS)
            }
        }
        Row(modifier = Modifier.padding(top = 8.dp)) {
            StickView(label = "L", deadzone = deadzone) { x, y -> lx = x; ly = y; push() }
            StickView(label = "R", deadzone = deadzone) { x, y -> rx = x; ry = y; push() }
            Column(modifier = Modifier.padding(start = 16.dp)) {
                holdButton("Start", VitaButtons.START)
                holdButton("Select", VitaButtons.SELECT)
            }
        }
    }
}

// Stick: drag inside the frame, spring back to centre on release.
@Composable
fun StickView(label: String, deadzone: Float, onMove: (x: Int, y: Int) -> Unit) {
    var offsetX by remember { mutableStateOf(0f) }
    var offsetY by remember { mutableStateOf(0f) }
    Box(
        modifier = Modifier
            .size(120.dp)
            .clip(CircleShape)
            .background(Color.White.copy(alpha = 0.08f))
            .pointerInput(Unit) {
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
                    val mag = kotlin.math.sqrt((offsetX / 60f) * (offsetX / 60f) + (offsetY / 60f) * (offsetY / 60f))
                    if (mag > 1f) {
                        offsetX /= mag
                        offsetY /= mag
                    }
                    val nx = offsetX / 60f
                    val ny = offsetY / 60f
                    val len = kotlin.math.sqrt(nx * nx + ny * ny)
                    val ramp = if (len < deadzone) 0f else (len - deadzone) / (1f - deadzone).coerceAtLeast(0.001f)
                    val ux = if (len > 0f) nx / len * ramp else 0f
                    val uy = if (len > 0f) ny / len * ramp else 0f
                    val x = (128f + ux * 128f).roundToInt().coerceIn(0, 255)
                    val y = (128f + uy * 128f).roundToInt().coerceIn(0, 255)
                    onMove(x, y)
                }
            },
        contentAlignment = Alignment.Center
    ) {
        Box(
            modifier = Modifier
                .size(48.dp)
                .offset { IntOffset(offsetX.roundToInt(), offsetY.roundToInt()) }
                .clip(CircleShape)
                .background(Color.White.copy(alpha = 0.25f))
        )
        Text(label, color = Color.White)
    }
}

// Send the current pad frame to the engine.
fun sendCtrl(buttons: Int, lx: Int, ly: Int, rx: Int, ry: Int) {
    NativeBridge.nativeSetCtrl(buttons, lx, ly, rx, ry)
}
