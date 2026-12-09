package org.vitaslop.android

import android.Manifest
import android.content.ContentValues
import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Canvas
import android.graphics.ImageFormat
import android.hardware.camera2.CameraCaptureSession
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraDevice
import android.hardware.camera2.CameraManager
import android.media.AudioFormat
import android.media.AudioRecord
import android.media.ImageReader
import android.media.MediaRecorder
import android.net.ConnectivityManager
import android.net.NetworkCapabilities
import android.os.BatteryManager
import android.os.Handler
import android.os.HandlerThread
import android.os.Looper
import android.os.SystemClock
import android.provider.MediaStore
import android.util.Log
import android.view.PixelCopy
import android.view.Surface
import android.view.SurfaceView
import android.widget.Toast
import java.io.ByteArrayOutputStream
import java.util.zip.CRC32
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicLong
import kotlin.math.abs
import kotlin.math.ln

// Camera, microphone, gallery export, power and network state for the guest.
class CaptureController(private val context: Context) {
    private val lock = Any()
    private var cameraThread: HandlerThread? = null
    private var cameraDevice: CameraDevice? = null
    private var cameraSession: CameraCaptureSession? = null
    private var imageReader: ImageReader? = null
    @Volatile private var cameraKey = ""
    private var cameraGen = 0L
    @Volatile private var cameraToken = 0L
    private var cameraFailedKey = ""
    private var cameraFailures = 0
    private var cameraRetryAt = 0L
    @Volatile private var cameraLastFrameAt = 0L
    @Volatile private var micRunning = false
    private var micRecord: AudioRecord? = null
    private var micThread: Thread? = null
    @Volatile private var micKey = ""
    private var micGen = 0L
    @Volatile private var micToken = 0L
    private var micFailedKey = ""
    private var micFailures = 0
    private var micRetryAt = 0L
    @Volatile private var micLastSampleAt = 0L
    private val pendingGallery = ArrayDeque<GalleryItem>()
    private val pendingScreenshots = ArrayDeque<ScreenshotItem>()
    private var screenshotInFlight: ScreenshotItem? = null
    private var closed = false
    private var gallerySaving: GalleryItem? = null
    private val watchdog = Handler(Looper.getMainLooper())
    private var galleryWorkerActive = false
    private val galleryExecutor = Executors.newSingleThreadExecutor { runnable ->
        Thread(runnable, "vitaslop-gallery").apply { isDaemon = true }
    }
    private var cameraReportedGen = Long.MIN_VALUE
    private var cameraReportedState = -1
    private var micReportedGen = Long.MIN_VALUE
    private var micReportedState = -1

    private class AckState(val token: Long) {
        var acked = false
    }

    private class GalleryItem(
        val name: String,
        val mime: String,
        val bytes: ByteArray,
        val ackState: AckState,
        val notify: Boolean,
        val fromScreenshot: Boolean
    ) {
        val token: Long get() = ackState.token
        var attempts = 0
        var cancelled = false
        var publishing = false
        var uri: android.net.Uri? = null
        var deadlineAt = 0L
    }

    private class ScreenshotItem(
        val ackState: AckState,
        val notification: Boolean,
        val overlay: ByteArray,
        val overlayX: Int,
        val overlayY: Int,
        val photoTitle: String,
        val gameTitle: String,
        val comment: String
    ) {
        val token: Long get() = ackState.token
        var attempts = 0
        var deadlineAt = 0L
    }

    private fun ack(token: Long, success: Boolean) {
        if (token != 0L && NativeBridge.libraryLoaded) {
            NativeBridge.nativeReportCaptureOutcome(token, success)
        }
    }

    private fun ackOnce(state: AckState, success: Boolean): Boolean {
        synchronized(lock) {
            if (state.acked) return false
            state.acked = true
        }
        ack(state.token, success)
        return true
    }

    private fun isAcked(state: AckState): Boolean = synchronized(lock) { state.acked }

    private fun claim(token: Long): Boolean {
        if (token == 0L) return true
        if (!NativeBridge.libraryLoaded) return false
        return try {
            NativeBridge.nativeClaimCapture(token)
        } catch (e: Exception) {
            Log.w("vitaslop", "capture claim failed", e)
            false
        }
    }

    private fun releaseClaim(token: Long) {
        if (token == 0L || !NativeBridge.libraryLoaded) return
        try {
            NativeBridge.nativeReleaseCaptureClaim(token)
        } catch (e: Exception) {
            Log.w("vitaslop", "capture claim release failed", e)
        }
    }

    private fun hasPermission(permission: String): Boolean =
        context.checkSelfPermission(permission) == PackageManager.PERMISSION_GRANTED

    private fun cameraManager() = context.getSystemService(Context.CAMERA_SERVICE) as? CameraManager

    private fun cameraId(front: Boolean): String? {
        val manager = cameraManager() ?: return null
        val want = if (front) CameraCharacteristics.LENS_FACING_FRONT else CameraCharacteristics.LENS_FACING_BACK
        return try {
            manager.cameraIdList.firstOrNull { id ->
                manager.getCameraCharacteristics(id).get(CameraCharacteristics.LENS_FACING) == want
            }
        } catch (e: Exception) {
            null
        }
    }

    private fun report(kind: Int, gen: Long, state: Int) {
        synchronized(lock) {
            if (kind == 0) {
                cameraReportedGen = gen
                cameraReportedState = state
            } else {
                micReportedGen = gen
                micReportedState = state
            }
        }
        if (NativeBridge.libraryLoaded) {
            NativeBridge.nativeReportCaptureState(kind, gen, state)
        }
    }

    fun reportCameraDenied(gen: Long) = report(0, gen, 1)

    fun reportMicDenied(gen: Long) = report(1, gen, 1)

    fun reportCameraStopped(gen: Long) {
        val skip = synchronized(lock) {
            cameraReportedGen == gen && (cameraReportedState == 1 || cameraReportedState == 2)
        }
        if (!skip) report(0, gen, 3)
    }

    fun reportMicStopped(gen: Long) {
        val skip = synchronized(lock) {
            micReportedGen == gen && (micReportedState == 1 || micReportedState == 2)
        }
        if (!skip) report(1, gen, 3)
    }

    fun publishAvailability() {
        if (!NativeBridge.libraryLoaded) return
        val mic = context.packageManager.hasSystemFeature(PackageManager.FEATURE_MICROPHONE)
        NativeBridge.nativeSetCaptureAvailability(cameraId(true) != null, cameraId(false) != null, mic)
    }

    fun publishPower() {
        if (!NativeBridge.libraryLoaded) return
        val intent = context.registerReceiver(null, IntentFilter(Intent.ACTION_BATTERY_CHANGED))
        if (intent == null) {
            NativeBridge.nativeSetPower(-1, false, false, false, Int.MIN_VALUE, 0)
            return
        }
        val level = intent.getIntExtra(BatteryManager.EXTRA_LEVEL, -1)
        val scale = intent.getIntExtra(BatteryManager.EXTRA_SCALE, -1)
        val percent = if (level >= 0 && scale > 0) level * 100 / scale else -1
        val status = intent.getIntExtra(BatteryManager.EXTRA_STATUS, -1)
        val plugged = intent.getIntExtra(BatteryManager.EXTRA_PLUGGED, 0)
        val present = intent.getBooleanExtra(BatteryManager.EXTRA_PRESENT, true)
        val temp = intent.getIntExtra(BatteryManager.EXTRA_TEMPERATURE, Int.MIN_VALUE)
        val voltage = intent.getIntExtra(BatteryManager.EXTRA_VOLTAGE, 0)
        NativeBridge.nativeSetPower(
            percent,
            status == BatteryManager.BATTERY_STATUS_CHARGING,
            plugged != 0,
            present,
            temp,
            voltage
        )
    }

    fun publishNetwork() {
        if (!NativeBridge.libraryLoaded) return
        val manager = context.getSystemService(Context.CONNECTIVITY_SERVICE) as? ConnectivityManager
        val caps = manager?.activeNetwork?.let { manager.getNetworkCapabilities(it) }
        val connected = caps?.hasCapability(NetworkCapabilities.NET_CAPABILITY_INTERNET) == true &&
            caps.hasCapability(NetworkCapabilities.NET_CAPABILITY_VALIDATED)
        val wifi = caps?.hasTransport(NetworkCapabilities.TRANSPORT_WIFI) == true
        var ip = 0
        val link = manager?.activeNetwork?.let { manager.getLinkProperties(it) }
        val addr = link?.linkAddresses?.firstOrNull { it.address is java.net.Inet4Address }?.address?.address
        if (addr != null && addr.size == 4) {
            ip = (addr[0].toInt() and 0xFF) or ((addr[1].toInt() and 0xFF) shl 8) or
                ((addr[2].toInt() and 0xFF) shl 16) or ((addr[3].toInt() and 0xFF) shl 24)
        }
        NativeBridge.nativeSetNetwork(connected, wifi, ip)
    }

    @Suppress("DEPRECATION")
    private fun displayRotationDegrees(): Int {
        val rotation = (context as? android.app.Activity)?.windowManager?.defaultDisplay?.rotation
            ?: Surface.ROTATION_0
        return when (rotation) {
            Surface.ROTATION_90 -> 90
            Surface.ROTATION_180 -> 180
            Surface.ROTATION_270 -> 270
            else -> 0
        }
    }

    fun startCamera(device: Int, gen: Long, width: Int, height: Int, framerate: Int) {
        if (width <= 0 || height <= 0) return
        synchronized(lock) {
            if (!hasPermission(Manifest.permission.CAMERA)) {
                stopCameraLocked(false)
                report(0, gen, 1)
                return
            }
            val displayDegrees = displayRotationDegrees()
            val key = "$device/$gen/${width}x$height/$framerate/$displayDegrees"
            if (key == cameraKey) {
                val stallMs = maxOf(3000L, 4000L / maxOf(1, framerate))
                if (SystemClock.elapsedRealtime() - cameraLastFrameAt > stallMs) {
                    Log.w("vitaslop", "camera stalled, restarting")
                    failCameraLocked(cameraToken, key, gen, false)
                }
                return
            }
            if (key == cameraFailedKey && SystemClock.elapsedRealtime() < cameraRetryAt) return
            stopCameraLocked(true)
            val front = device == 0
            val id = cameraId(front)
            val manager = cameraManager()
            if (id == null || manager == null) {
                failCameraLocked(null, key, gen, true)
                return
            }
            try {
                val characteristics = manager.getCameraCharacteristics(id)
                val sensorOrientation = characteristics.get(CameraCharacteristics.SENSOR_ORIENTATION) ?: 0
                val rotation = if (front) {
                    (sensorOrientation + displayDegrees) % 360
                } else {
                    (sensorOrientation - displayDegrees + 360) % 360
                }
                val map = characteristics.get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP)
                val sizes = map?.getOutputSizes(ImageFormat.YUV_420_888)?.toList().orEmpty()
                if (sizes.isEmpty()) {
                    failCameraLocked(null, key, gen, true)
                    return
                }
                val targetAspect = if (rotation % 180 == 90) {
                    height.toDouble() / width
                } else {
                    width.toDouble() / height
                }
                val enough = sizes.filter { it.width.toLong() * it.height >= width.toLong() * height }
                val size = (enough.ifEmpty { sizes }).minByOrNull {
                    abs(ln((it.width.toDouble() / it.height) / targetAspect))
                } ?: return
                val token = ++cameraToken
                cameraKey = key
                cameraGen = gen
                cameraLastFrameAt = SystemClock.elapsedRealtime()
                val thread = HandlerThread("vitaslop-camera").apply { start() }
                cameraThread = thread
                val handler = Handler(thread.looper)
                val reader = ImageReader.newInstance(size.width, size.height, ImageFormat.YUV_420_888, 2)
                imageReader = reader
                val lastFrameNs = AtomicLong(0)
                reader.setOnImageAvailableListener({ r ->
                    val image = try {
                        r.acquireLatestImage()
                    } catch (e: Exception) {
                        Log.w("vitaslop", "camera frame failed", e)
                        return@setOnImageAvailableListener
                    } ?: return@setOnImageAvailableListener
                    try {
                        if (token != cameraToken) return@setOnImageAvailableListener
                        if (!hasPermission(Manifest.permission.CAMERA)) {
                            stopCamera()
                            reportCameraDenied(gen)
                            return@setOnImageAvailableListener
                        }
                        cameraLastFrameAt = SystemClock.elapsedRealtime()
                        if (framerate in 1..120) {
                            val minIntervalNs = 1_000_000_000L / framerate
                            val last = lastFrameNs.get()
                            if (last != 0L && image.timestamp - last < minIntervalNs) {
                                return@setOnImageAvailableListener
                            }
                            lastFrameNs.set(image.timestamp)
                        }
                        val rgba = convert(image, width, height, rotation)
                        if (rgba != null && token == cameraToken && cameraKey == key) {
                            NativeBridge.nativePushCameraFrame(device, gen, width, height, rgba)
                        }
                    } catch (e: Exception) {
                        Log.w("vitaslop", "camera frame failed", e)
                    } finally {
                        try { image.close() } catch (e: Exception) { }
                    }
                }, handler)
                manager.openCamera(id, object : CameraDevice.StateCallback() {
                    override fun onOpened(camera: CameraDevice) {
                        synchronized(lock) {
                            if (token != cameraToken) {
                                camera.close()
                                return
                            }
                            cameraDevice = camera
                        }
                        try {
                            camera.createCaptureSession(
                                listOf(reader.surface),
                                object : CameraCaptureSession.StateCallback() {
                                    override fun onConfigured(session: CameraCaptureSession) {
                                        synchronized(lock) {
                                            if (token != cameraToken) {
                                                session.close()
                                                return
                                            }
                                            cameraSession = session
                                        }
                                        try {
                                            val request = camera.createCaptureRequest(CameraDevice.TEMPLATE_PREVIEW)
                                            request.addTarget(reader.surface)
                                            session.setRepeatingRequest(request.build(), null, handler)
                                            synchronized(lock) {
                                                if (token == cameraToken) {
                                                    cameraFailures = 0
                                                    cameraFailedKey = ""
                                                    report(0, gen, 0)
                                                }
                                            }
                                        } catch (e: Exception) {
                                            Log.w("vitaslop", "camera request failed", e)
                                            failCamera(token, key, gen, false)
                                        }
                                    }

                                    override fun onConfigureFailed(session: CameraCaptureSession) {
                                        Log.w("vitaslop", "camera session configure failed")
                                        session.close()
                                        failCamera(token, key, gen, false)
                                    }
                                },
                                handler
                            )
                        } catch (e: Exception) {
                            Log.w("vitaslop", "camera session failed", e)
                            failCamera(token, key, gen, false)
                        }
                    }

                    override fun onDisconnected(camera: CameraDevice) {
                        camera.close()
                        failCamera(token, key, gen, false)
                    }

                    override fun onError(camera: CameraDevice, error: Int) {
                        Log.w("vitaslop", "camera error $error")
                        camera.close()
                        failCamera(token, key, gen, false)
                    }
                }, handler)
            } catch (e: Exception) {
                Log.w("vitaslop", "camera start failed", e)
                failCameraLocked(null, key, gen, false)
            }
        }
    }

    private fun failCamera(token: Long?, key: String, gen: Long, immediate: Boolean) {
        synchronized(lock) { failCameraLocked(token, key, gen, immediate) }
    }

    private fun failCameraLocked(token: Long?, key: String, gen: Long, immediate: Boolean) {
        if (token != null && token != cameraToken) return
        if (cameraFailedKey != key) {
            cameraFailedKey = key
            cameraFailures = 0
        }
        cameraFailures++
        val backoffMs = minOf(8000L, 1000L shl minOf(cameraFailures - 1, 3))
        cameraRetryAt = SystemClock.elapsedRealtime() + backoffMs
        stopCameraLocked(false)
        report(0, gen, if (immediate || cameraFailures >= 3) 2 else 3)
    }

    private fun convert(image: android.media.Image, outW: Int, outH: Int, rotation: Int): ByteArray? {
        val planes = image.planes
        if (planes.size < 3) return null
        val yPlane = planes[0]
        val uPlane = planes[1]
        val vPlane = planes[2]
        val uprightW = if (rotation % 180 == 90) image.height else image.width
        val uprightH = if (rotation % 180 == 90) image.width else image.height
        val sourceAspect = uprightW.toDouble() / uprightH
        val outAspect = outW.toDouble() / outH
        val cropW = if (sourceAspect > outAspect) outAspect / sourceAspect else 1.0
        val cropH = if (sourceAspect > outAspect) 1.0 else sourceAspect / outAspect
        val out = ByteArray(outW * outH * 4)
        var o = 0
        for (y in 0 until outH) {
            val v = 0.5 + ((y + 0.5) / outH - 0.5) * cropH
            for (x in 0 until outW) {
                val u = 0.5 + ((x + 0.5) / outW - 0.5) * cropW
                val (su, sv) = when (rotation) {
                    90 -> v to (1.0 - u)
                    180 -> (1.0 - u) to (1.0 - v)
                    270 -> (1.0 - v) to u
                    else -> u to v
                }
                val sx = (su * image.width).toInt().coerceIn(0, image.width - 1)
                val sy = (sv * image.height).toInt().coerceIn(0, image.height - 1)
                val yv = sample(yPlane, sx, sy)
                val uv = sample(uPlane, sx / 2, sy / 2)
                val vv = sample(vPlane, sx / 2, sy / 2)
                val r = (yv + 1.402f * (vv - 128)).toInt().coerceIn(0, 255)
                val g = (yv - 0.344f * (uv - 128) - 0.714f * (vv - 128)).toInt().coerceIn(0, 255)
                val b = (yv + 1.772f * (uv - 128)).toInt().coerceIn(0, 255)
                out[o++] = r.toByte()
                out[o++] = g.toByte()
                out[o++] = b.toByte()
                out[o++] = 0xFF.toByte()
            }
        }
        return out
    }

    private fun sample(plane: android.media.Image.Plane, x: Int, y: Int): Int {
        val index = y * plane.rowStride + x * plane.pixelStride
        return plane.buffer.get(index.coerceIn(0, plane.buffer.capacity() - 1)).toInt() and 0xFF
    }

    fun stopCamera() {
        synchronized(lock) {
            stopCameraLocked(true)
            cameraFailedKey = ""
            cameraFailures = 0
        }
    }

    private fun stopCameraLocked(reportStopped: Boolean) {
        val had = cameraKey.isNotEmpty()
        val gen = cameraGen
        cameraKey = ""
        cameraGen = 0
        cameraToken++
        try { cameraSession?.close() } catch (e: Exception) { }
        try { cameraDevice?.close() } catch (e: Exception) { }
        try { imageReader?.close() } catch (e: Exception) { }
        cameraSession = null
        cameraDevice = null
        imageReader = null
        cameraLastFrameAt = 0L
        cameraThread?.quitSafely()
        cameraThread = null
        if (reportStopped && had) report(0, gen, 3)
    }

    fun startMic(gen: Long, freq: Int) {
        synchronized(lock) {
            if (!hasPermission(Manifest.permission.RECORD_AUDIO)) {
                stopMicLocked(false)
                report(1, gen, 1)
                return
            }
            if (freq != 48000 && freq != 16000 && freq != 8000) {
                report(1, gen, 2)
                return
            }
            val key = "$gen/$freq"
            if (key == micKey && micRunning) {
                if (SystemClock.elapsedRealtime() - micLastSampleAt > 3000L) {
                    Log.w("vitaslop", "mic stalled, restarting")
                    failMicLocked(micToken, key, gen)
                }
                return
            }
            if (key == micFailedKey && SystemClock.elapsedRealtime() < micRetryAt) return
            stopMicLocked(true)
            val minBuffer = AudioRecord.getMinBufferSize(
                freq,
                AudioFormat.CHANNEL_IN_MONO,
                AudioFormat.ENCODING_PCM_16BIT
            )
            if (minBuffer <= 0) {
                failMicLocked(null, key, gen)
                return
            }
            val record = try {
                AudioRecord.Builder()
                    .setAudioSource(MediaRecorder.AudioSource.VOICE_RECOGNITION)
                    .setAudioFormat(
                        AudioFormat.Builder()
                            .setEncoding(AudioFormat.ENCODING_PCM_16BIT)
                            .setSampleRate(freq)
                            .setChannelMask(AudioFormat.CHANNEL_IN_MONO)
                            .build()
                    )
                    .setBufferSizeInBytes(maxOf(minBuffer * 2, 8192))
                    .build()
            } catch (e: Exception) {
                Log.w("vitaslop", "mic create failed", e)
                failMicLocked(null, key, gen)
                return
            }
            if (record.state != AudioRecord.STATE_INITIALIZED) {
                record.release()
                failMicLocked(null, key, gen)
                return
            }
            val token = ++micToken
            micRecord = record
            micKey = key
            micGen = gen
            micRunning = true
            micLastSampleAt = SystemClock.elapsedRealtime()
            micThread = Thread {
                var failed = false
                try {
                    record.startRecording()
                    if (record.recordingState != AudioRecord.RECORDSTATE_RECORDING) {
                        failed = true
                    } else {
                        synchronized(lock) {
                            if (token == micToken) {
                                micFailures = 0
                                micFailedKey = ""
                                report(1, gen, 0)
                            }
                        }
                        val buf = ShortArray(1024)
                        while (micRunning && token == micToken) {
                            val n = record.read(buf, 0, buf.size)
                            if (!hasPermission(Manifest.permission.RECORD_AUDIO)) {
                                stopMic()
                                reportMicDenied(gen)
                                return@Thread
                            }
                            if (n > 0) {
                                micLastSampleAt = SystemClock.elapsedRealtime()
                                if (token == micToken) {
                                    NativeBridge.nativePushMic(gen, buf, n)
                                }
                            } else if (n < 0) {
                                failed = true
                                break
                            } else {
                                Thread.sleep(5)
                            }
                        }
                    }
                } catch (e: Exception) {
                    if (token == micToken) {
                        Log.w("vitaslop", "mic read failed", e)
                        failed = true
                    }
                }
                if (failed) failMic(token, key, gen)
            }.apply { name = "vitaslop-mic"; start() }
        }
    }

    private fun failMic(token: Long?, key: String, gen: Long) {
        synchronized(lock) { failMicLocked(token, key, gen) }
    }

    private fun failMicLocked(token: Long?, key: String, gen: Long) {
        if (token != null && token != micToken) return
        if (micFailedKey != key) {
            micFailedKey = key
            micFailures = 0
        }
        micFailures++
        val backoffMs = minOf(8000L, 1000L shl minOf(micFailures - 1, 3))
        micRetryAt = SystemClock.elapsedRealtime() + backoffMs
        stopMicLocked(false)
        report(1, gen, 2)
    }

    fun stopMic() {
        synchronized(lock) {
            stopMicLocked(true)
            micFailedKey = ""
            micFailures = 0
        }
    }

    private fun stopMicLocked(reportStopped: Boolean) {
        val had = micKey.isNotEmpty()
        val gen = micGen
        micRunning = false
        micKey = ""
        micGen = 0
        micToken++
        try { micRecord?.stop() } catch (e: Exception) { }
        try { micRecord?.release() } catch (e: Exception) { }
        micRecord = null
        micThread = null
        micLastSampleAt = 0L
        if (reportStopped && had) report(1, gen, 3)
    }

    fun saveToGallery(name: String, mime: String, bytes: ByteArray, token: Long = 0, notify: Boolean = false) {
        enqueueGallery(name, mime, bytes, AckState(token), notify, false)
    }

    private fun enqueueGallery(
        name: String,
        mime: String,
        bytes: ByteArray,
        ackState: AckState,
        notify: Boolean,
        fromScreenshot: Boolean
    ) {
        val rejected = synchronized(lock) {
            if (fromScreenshot && closed) {
                true
            } else if (pendingGallery.size >= 16) {
                Log.w("vitaslop", "gallery queue full, dropping $name")
                true
            } else {
                pendingGallery.addLast(GalleryItem(name, mime, bytes, ackState, notify, fromScreenshot))
                false
            }
        }
        if (rejected) {
            ackOnce(ackState, false)
            return
        }
        drainGallery()
    }

    fun drainGallery() {
        synchronized(lock) {
            if (galleryWorkerActive || pendingGallery.isEmpty()) return
            galleryWorkerActive = true
        }
        try {
            galleryExecutor.execute { runGalleryWorker() }
        } catch (e: Exception) {
            synchronized(lock) { galleryWorkerActive = false }
            Log.w("vitaslop", "gallery worker failed to start", e)
            val stranded = synchronized(lock) {
                val items = pendingGallery.toList()
                pendingGallery.clear()
                items
            }
            for (item in stranded) ackOnce(item.ackState, false)
        }
    }

    private fun runGalleryWorker() {
        while (true) {
            val item = synchronized(lock) {
                val next = if (pendingGallery.isEmpty()) null else pendingGallery.removeFirst()
                if (next == null) {
                    galleryWorkerActive = false
                } else {
                    gallerySaving = next
                }
                next
            } ?: return
            var retry = false
            try {
                val dropped = synchronized(lock) {
                    item.cancelled || item.ackState.acked || (closed && item.fromScreenshot)
                }
                if (dropped) {
                    ackOnce(item.ackState, false)
                } else if (!claim(item.token)) {
                    synchronized(lock) { item.ackState.acked = true }
                } else if (saveGalleryWatched(item)) {
                    if (!ackOnce(item.ackState, true)) {
                        item.uri?.let { uri ->
                            try { context.contentResolver.delete(uri, null, null) } catch (ignored: Exception) { }
                        }
                    } else if (item.notify) {
                        Handler(android.os.Looper.getMainLooper()).post {
                            Toast.makeText(context, "Screenshot saved", Toast.LENGTH_SHORT).show()
                        }
                    }
                } else if (isAcked(item.ackState)) {
                    Unit
                } else {
                    item.attempts++
                    synchronized(lock) { item.publishing = false }
                    if (item.attempts >= 3) {
                        Log.w("vitaslop", "gallery save gave up for ${item.name}")
                        ackOnce(item.ackState, false)
                    } else {
                        retry = true
                    }
                }
            } catch (e: Exception) {
                Log.w("vitaslop", "gallery worker failed for ${item.name}", e)
                ackOnce(item.ackState, false)
            }
            synchronized(lock) {
                if (gallerySaving == item) gallerySaving = null
                if (retry && !item.ackState.acked && !(closed && item.fromScreenshot)) {
                    pendingGallery.addFirst(item)
                } else if (retry) {
                    ackOnce(item.ackState, false)
                }
            }
            if (retry) {
                try {
                    Thread.sleep(150)
                } catch (e: InterruptedException) {
                    Thread.currentThread().interrupt()
                }
            }
        }
    }

    private fun saveGalleryWatched(item: GalleryItem): Boolean {
        val now = SystemClock.elapsedRealtime()
        synchronized(lock) {
            if (item.deadlineAt == 0L) item.deadlineAt = now + 4000L
        }
        val delay = synchronized(lock) { item.deadlineAt } - now
        if (delay <= 0L) {
            synchronized(lock) { item.cancelled = true }
            ackOnce(item.ackState, false)
            return false
        }
        val timeout = Runnable {
            val fire = synchronized(lock) {
                if (gallerySaving == item && !item.ackState.acked) {
                    item.cancelled = true
                    true
                } else {
                    false
                }
            }
            if (fire) {
                Log.w("vitaslop", "gallery save timed out for ${item.name}")
                ackOnce(item.ackState, false)
            }
        }
        watchdog.postDelayed(timeout, item, delay)
        try {
            return saveOne(item)
        } finally {
            watchdog.removeCallbacks(timeout, item)
        }
    }

    private fun saveOne(item: GalleryItem): Boolean {
        var uri: android.net.Uri? = null
        try {
            if (synchronized(lock) { item.cancelled || item.ackState.acked }) return false
            val name = item.name.substringAfterLast('/').substringAfterLast('\\')
                .ifBlank { "photo_${System.currentTimeMillis()}.jpg" }
            val values = ContentValues().apply {
                put(MediaStore.Images.Media.DISPLAY_NAME, name)
                put(MediaStore.Images.Media.MIME_TYPE, item.mime)
                put(MediaStore.Images.Media.RELATIVE_PATH, "Pictures/Vitars")
                put(MediaStore.Images.Media.IS_PENDING, 1)
            }
            uri = context.contentResolver.insert(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, values)
            synchronized(lock) { item.uri = uri }
            if (uri == null) {
                Log.w("vitaslop", "gallery insert failed for $name")
                return false
            }
            val stream = context.contentResolver.openOutputStream(uri)
            if (stream == null) {
                context.contentResolver.delete(uri, null, null)
                Log.w("vitaslop", "gallery stream failed for $name")
                return false
            }
            stream.use { it.write(item.bytes) }
            val cancelled = synchronized(lock) {
                if (item.cancelled || item.ackState.acked) {
                    true
                } else {
                    item.publishing = true
                    false
                }
            }
            if (cancelled) {
                context.contentResolver.delete(uri, null, null)
                return false
            }
            values.clear()
            values.put(MediaStore.Images.Media.IS_PENDING, 0)
            if (context.contentResolver.update(uri, values, null, null) <= 0) {
                context.contentResolver.delete(uri, null, null)
                Log.w("vitaslop", "gallery publish failed for $name")
                return false
            }
            if (synchronized(lock) { item.cancelled || item.ackState.acked }) {
                context.contentResolver.delete(uri, null, null)
                return false
            }
            return true
        } catch (e: Exception) {
            Log.w("vitaslop", "gallery save failed for ${item.name}", e)
            if (uri != null) {
                try { context.contentResolver.delete(uri, null, null) } catch (ignored: Exception) { }
            }
            return false
        }
    }

    fun screenshot(
        view: SurfaceView?,
        token: Long,
        notification: Boolean,
        overlay: ByteArray,
        overlayX: Int,
        overlayY: Int,
        photoTitle: String,
        gameTitle: String,
        comment: String
    ) {
        val item = ScreenshotItem(
            AckState(token), notification, overlay, overlayX, overlayY, photoTitle, gameTitle, comment
        )
        val rejected = synchronized(lock) {
            if (closed || pendingScreenshots.size >= 16) {
                true
            } else {
                pendingScreenshots.addLast(item)
                false
            }
        }
        if (rejected) {
            ackOnce(item.ackState, false)
            return
        }
        drainScreenshots(view)
    }

    fun drainScreenshots(view: SurfaceView?) {
        while (true) {
            val item: ScreenshotItem
            synchronized(lock) {
                if (closed || pendingScreenshots.isEmpty() || screenshotInFlight != null) return
                if (view == null || view.width <= 0 || view.height <= 0) {
                    Log.w("vitaslop", "screenshot waiting: no surface")
                    return
                }
                item = pendingScreenshots.removeFirst()
                screenshotInFlight = item
            }
            if (!claim(item.token)) {
                synchronized(lock) {
                    if (screenshotInFlight == item) screenshotInFlight = null
                    item.ackState.acked = true
                }
                continue
            }
            if (isAcked(item.ackState) || synchronized(lock) { closed }) {
                synchronized(lock) {
                    if (screenshotInFlight == item) screenshotInFlight = null
                }
                ackOnce(item.ackState, false)
                return
            }
            val surface = view ?: return
            val bitmap = try {
                Bitmap.createBitmap(surface.width, surface.height, Bitmap.Config.ARGB_8888)
            } catch (e: Exception) {
                screenshotFailed(item)
                return
            }
            var thread: HandlerThread? = null
            try {
                val shotThread = HandlerThread("vitaslop-shot").apply { start() }
                thread = shotThread
                val now = SystemClock.elapsedRealtime()
                synchronized(lock) {
                    if (item.deadlineAt == 0L) item.deadlineAt = now + 5000L
                }
                val delay = minOf(3000L, synchronized(lock) { item.deadlineAt } - now)
                if (delay <= 0L) {
                    synchronized(lock) {
                        if (screenshotInFlight == item) screenshotInFlight = null
                    }
                    ackOnce(item.ackState, false)
                    shotThread.quitSafely()
                    continue
                }
                val timeout = Runnable {
                    val fire = synchronized(lock) {
                        if (screenshotInFlight == item && !item.ackState.acked) {
                            screenshotInFlight = null
                            true
                        } else {
                            false
                        }
                    }
                    if (fire) {
                        Log.w("vitaslop", "screenshot copy timed out")
                        ackOnce(item.ackState, false)
                        shotThread.quitSafely()
                        drainScreenshots(surface)
                    }
                }
                watchdog.postDelayed(timeout, item, delay)
                PixelCopy.request(surface, bitmap, { result ->
                    watchdog.removeCallbacks(timeout, item)
                    synchronized(lock) {
                        if (screenshotInFlight == item) screenshotInFlight = null
                    }
                    if (isAcked(item.ackState) || synchronized(lock) { closed }) {
                        ackOnce(item.ackState, false)
                    } else if (result == PixelCopy.SUCCESS) {
                        finishScreenshot(item, bitmap)
                    } else {
                        Log.w("vitaslop", "screenshot copy failed: $result")
                        screenshotFailed(item)
                    }
                    shotThread.quitSafely()
                }, Handler(shotThread.looper))
            } catch (e: Exception) {
                Log.w("vitaslop", "screenshot request failed", e)
                watchdog.removeCallbacksAndMessages(item)
                synchronized(lock) {
                    if (screenshotInFlight == item) screenshotInFlight = null
                }
                screenshotFailed(item)
                thread?.quitSafely()
            }
            return
        }
    }

    private fun finishScreenshot(item: ScreenshotItem, bitmap: Bitmap) {
        try {
            if (isAcked(item.ackState) || synchronized(lock) { closed }) {
                ackOnce(item.ackState, false)
                return
            }
            if (item.overlay.isNotEmpty()) {
                val overlayBitmap = BitmapFactory.decodeByteArray(item.overlay, 0, item.overlay.size)
                if (overlayBitmap == null) {
                    Log.w("vitaslop", "screenshot overlay undecodable")
                    ackOnce(item.ackState, false)
                    return
                }
                val scaleX = bitmap.width / 960f
                val scaleY = bitmap.height / 544f
                val scaled = Bitmap.createScaledBitmap(
                    overlayBitmap,
                    maxOf(1, (overlayBitmap.width * scaleX).toInt()),
                    maxOf(1, (overlayBitmap.height * scaleY).toInt()),
                    true
                )
                Canvas(bitmap).drawBitmap(scaled, item.overlayX * scaleX, item.overlayY * scaleY, null)
            }
            val out = ByteArrayOutputStream()
            if (!bitmap.compress(Bitmap.CompressFormat.PNG, 100, out)) {
                ackOnce(item.ackState, false)
                return
            }
            val bytes = pngWithText(
                out.toByteArray(),
                listOf(
                    "Title" to item.photoTitle,
                    "Game" to item.gameTitle,
                    "Description" to item.comment
                )
            )
            val base = item.photoTitle.replace(Regex("[^A-Za-z0-9._-]"), "_").take(64)
            val name = if (base.isNotBlank()) "$base.png" else "screenshot_${System.currentTimeMillis()}.png"
            enqueueGallery(name, "image/png", bytes, item.ackState, item.notification, true)
        } catch (e: Exception) {
            Log.w("vitaslop", "screenshot finish failed", e)
            ackOnce(item.ackState, false)
        }
    }

    private fun pngWithText(png: ByteArray, entries: List<Pair<String, String>>): ByteArray {
        val texts = entries.filter { it.second.isNotBlank() }
        if (texts.isEmpty() || png.size < 12) return png
        val iend = png.size - 12
        if (String(png, iend + 4, 4, Charsets.US_ASCII) != "IEND") return png
        val out = ByteArrayOutputStream()
        out.write(png, 0, iend)
        for ((keyword, value) in texts) {
            val data = ByteArrayOutputStream()
            data.write(keyword.toByteArray(Charsets.US_ASCII))
            data.write(0)
            data.write(value.map { if (it.code in 32..255) it else '?' }.joinToString("")
                .toByteArray(Charsets.ISO_8859_1))
            val chunk = data.toByteArray()
            val type = "tEXt".toByteArray(Charsets.US_ASCII)
            val crc = CRC32()
            crc.update(type)
            crc.update(chunk)
            out.write(byteArrayOf(
                (chunk.size ushr 24).toByte(), (chunk.size ushr 16).toByte(),
                (chunk.size ushr 8).toByte(), chunk.size.toByte()
            ))
            out.write(type)
            out.write(chunk)
            val crcValue = crc.value
            out.write(byteArrayOf(
                (crcValue ushr 24).toByte(), (crcValue ushr 16).toByte(),
                (crcValue ushr 8).toByte(), crcValue.toByte()
            ))
        }
        out.write(png, iend, 12)
        return out.toByteArray()
    }

    private fun screenshotFailed(item: ScreenshotItem) {
        if (isAcked(item.ackState)) return
        item.attempts++
        val candidate = synchronized(lock) {
            if (screenshotInFlight == item) screenshotInFlight = null
            !closed && item.attempts < 3
        }
        if (candidate) {
            releaseClaim(item.token)
            val requeued = synchronized(lock) {
                if (!closed && !item.ackState.acked) {
                    pendingScreenshots.addFirst(item)
                    true
                } else {
                    false
                }
            }
            if (requeued) return
        }
        Log.w("vitaslop", "screenshot gave up after ${item.attempts} attempts")
        ackOnce(item.ackState, false)
    }

    fun drainPending(view: SurfaceView?) {
        drainGallery()
        drainScreenshots(view)
    }

    fun stopAll() {
        stopCamera()
        stopMic()
        val toAck = ArrayList<AckState>()
        synchronized(lock) {
            closed = true
            for (item in pendingScreenshots) toAck.add(item.ackState)
            pendingScreenshots.clear()
            screenshotInFlight?.let { toAck.add(it.ackState) }
            for (item in pendingGallery) {
                if (item.fromScreenshot) toAck.add(item.ackState)
            }
            pendingGallery.removeAll { it.fromScreenshot }
            gallerySaving?.let { item ->
                if (item.fromScreenshot && !item.publishing) {
                    item.cancelled = true
                    toAck.add(item.ackState)
                }
            }
        }
        for (state in toAck) ackOnce(state, false)
        drainGallery()
    }
}
