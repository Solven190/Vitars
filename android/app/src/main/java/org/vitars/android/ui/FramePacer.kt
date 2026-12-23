package org.vitars.android.ui

// Frame rate limit pacing. One guest frame can span several
// player-loop iterations: a heavy frame returns the round limit
// after each run slice and completes only in a later iteration.
// The interval therefore anchors at the start of the frame's
// work, which is the previous completed frame's end plus its
// wait, and accumulates across those slices. Anchoring at the
// completing iteration's start would wait again after a frame
// that already took longer than the interval.
internal class FramePacer(limitFps: Int) {
    private val intervalNs: Long = if (limitFps in 10..60) {
        1_000_000_000L / limitFps
    } else {
        0L
    }

    // Start of the current frame's work; null between frames.
    private var frameStartNs: Long? = null

    // Call at the top of every player-loop iteration. Only the
    // first slice of a frame sets the anchor.
    fun iterationStarted(nowNs: Long) {
        if (frameStartNs == null) frameStartNs = nowNs
    }

    // Call after a completed frame; returns the wait in
    // nanoseconds. Auto and a frame that already took the whole
    // interval wait nothing, so there is no catch-up burst.
    fun frameCompleted(nowNs: Long): Long {
        val startNs = frameStartNs
        frameStartNs = null
        if (intervalNs <= 0L || startNs == null) return 0L
        val remainingNs = intervalNs - (nowNs - startNs)
        return if (remainingNs > 0L) remainingNs else 0L
    }

    // Drop the anchor, for example while paused, so the pause
    // itself is never counted as frame work or owed as a wait.
    fun reset() {
        frameStartNs = null
    }
}
