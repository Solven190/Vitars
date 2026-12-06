package org.vitaslop.android.ui

import androidx.compose.material.AlertDialog
import androidx.compose.material.Button
import androidx.compose.material.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.res.stringResource
import org.vitaslop.android.R

// Game menu: pause/resume, restart, quit. Floating panel, Library-only navigation rule applies.
@Composable
fun GameMenu(
    paused: Boolean,
    onPauseResume: () -> Unit,
    onQuit: () -> Unit,
    onDismiss: () -> Unit
) {
    AlertDialog(
        onDismissRequest = onDismiss,
        title = { Text(stringResource(R.string.game_menu)) },
        text = {
            androidx.compose.foundation.layout.Column {
                Button(onClick = onPauseResume) { Text(stringResource(if (paused) R.string.resume else R.string.pause)) }
                Button(onClick = onQuit) { Text(stringResource(R.string.quit)) }
            }
        },
        confirmButton = {},
        dismissButton = {
            Button(onClick = onDismiss) { Text(stringResource(R.string.cancel)) }
        }
    )
}
