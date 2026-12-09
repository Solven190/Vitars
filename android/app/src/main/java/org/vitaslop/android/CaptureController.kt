package org.vitaslop.android

import android.content.ContentValues
import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.content.pm.PackageManager
import android.graphics.Bitmap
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
import android.provider.MediaStore
import android.util.Log
import android.view.PixelCopy
import android.view.SurfaceView
import java.io.ByteArrayOutputStream

// Camera, microphone, gallery export, power and network state for the guest.
class CaptureController(private val context: Context) {
    private var cameraThread: HandlerThread? = null
    private var cameraDevice: CameraDevice? = null
    private var cameraSession: CameraCaptureSession? = null
    private var imageReader: ImageReader? = null
    @Volatile private var cameraKey = ""
    @Volatile private var micRunning = false
    private var micRecord: AudioRecord? = null
    private var micThread: Thread? = null
    @Volatile private var micKey = ""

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

    fun startCamera(device: Int, gen: Int, width: Int, height: Int) {
        val key = "$device/$gen/${width}x$height"
        if (key == cameraKey) return
        stopCamera()
        val id = cameraId(device == 0) ?: return
        val manager = cameraManager() ?: return
        try {
            val map = manager.getCameraCharacteristics(id)
                .get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP)
            val sizes = map?.getOutputSizes(ImageFormat.YUV_420_888)?.toList().orEmpty()
            if (sizes.isEmpty()) return
            val size = sizes.filter { it.width >= width && it.height >= height }
                .minByOrNull { it.width * it.height }
                ?: sizes.maxByOrNull { it.width * it.height } ?: return
            val thread = HandlerThread("vitaslop-camera").apply { start() }
            cameraThread = thread
            val handler = Handler(thread.looper)
            val reader = ImageReader.newInstance(size.width, size.height, ImageFormat.YUV_420_888, 2)
            imageReader = reader
            reader.setOnImageAvailableListener({ r ->
                val image = r.acquireLatestImage() ?: return@setOnImageAvailableListener
                try {
                    val rgba = convert(image, width, height)
                    if (rgba != null && cameraKey == key) {
                        NativeBridge.nativePushCameraFrame(device, gen, width, height, rgba)
                    }
                } finally {
                    image.close()
                }
            }, handler)
            cameraKey = key
            manager.openCamera(id, object : CameraDevice.StateCallback() {
                override fun onOpened(camera: CameraDevice) {
                    cameraDevice = camera
                    try {
                        camera.createCaptureSession(
                            listOf(reader.surface),
                            object : CameraCaptureSession.StateCallback() {
                                override fun onConfigured(session: CameraCaptureSession) {
                                    cameraSession = session
                                    try {
                                        val request = camera.createCaptureRequest(CameraDevice.TEMPLATE_PREVIEW)
                                        request.addTarget(reader.surface)
                                        session.setRepeatingRequest(request.build(), null, handler)
                                    } catch (e: Exception) {
                                        Log.w("vitaslop", "camera request failed", e)
                                    }
                                }

                                override fun onConfigureFailed(session: CameraCaptureSession) {
                                    Log.w("vitaslop", "camera session configure failed")
                                }
                            },
                            handler
                        )
                    } catch (e: Exception) {
                        Log.w("vitaslop", "camera session failed", e)
                    }
                }

                override fun onDisconnected(camera: CameraDevice) {
                    camera.close()
                }

                override fun onError(camera: CameraDevice, error: Int) {
                    Log.w("vitaslop", "camera error $error")
                    camera.close()
                }
            }, handler)
        } catch (e: Exception) {
            Log.w("vitaslop", "camera start failed", e)
            stopCamera()
        }
    }

    private fun convert(image: android.media.Image, outW: Int, outH: Int): ByteArray? {
        val planes = image.planes
        if (planes.size < 3) return null
        val yPlane = planes[0]
        val uPlane = planes[1]
        val vPlane = planes[2]
        val out = ByteArray(outW * outH * 4)
        var o = 0
        for (y in 0 until outH) {
            val sy = y * image.height / outH
            for (x in 0 until outW) {
                val sx = x * image.width / outW
                val yv = yPlane.buffer.get(sy * yPlane.rowStride + sx * yPlane.pixelStride).toInt() and 0xFF
                val cx = sx / 2
                val cy = sy / 2
                val uv = uPlane.buffer.get(cy * uPlane.rowStride + cx * uPlane.pixelStride).toInt() and 0xFF
                val vv = vPlane.buffer.get(cy * vPlane.rowStride + cx * vPlane.pixelStride).toInt() and 0xFF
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

    fun stopCamera() {
        cameraKey = ""
        try { cameraSession?.close() } catch (e: Exception) { }
        try { cameraDevice?.close() } catch (e: Exception) { }
        try { imageReader?.close() } catch (e: Exception) { }
        cameraSession = null
        cameraDevice = null
        imageReader = null
        cameraThread?.quitSafely()
        cameraThread = null
    }

    fun startMic(gen: Int, freq: Int) {
        val key = "$gen/$freq"
        if (key == micKey && micRunning) return
        stopMic()
        val captureRate = if (freq == 48000 || freq == 16000 || freq == 8000) freq else 48000
        val minBuffer = AudioRecord.getMinBufferSize(
            captureRate,
            AudioFormat.CHANNEL_IN_MONO,
            AudioFormat.ENCODING_PCM_16BIT
        )
        if (minBuffer <= 0) return
        val record = try {
            AudioRecord.Builder()
                .setAudioSource(MediaRecorder.AudioSource.VOICE_RECOGNITION)
                .setAudioFormat(
                    AudioFormat.Builder()
                        .setEncoding(AudioFormat.ENCODING_PCM_16BIT)
                        .setSampleRate(captureRate)
                        .setChannelMask(AudioFormat.CHANNEL_IN_MONO)
                        .build()
                )
                .setBufferSizeInBytes(maxOf(minBuffer * 2, 8192))
                .build()
        } catch (e: Exception) {
            Log.w("vitaslop", "mic create failed", e)
            return
        }
        if (record.state != AudioRecord.STATE_INITIALIZED) {
            record.release()
            return
        }
        micRecord = record
        micKey = key
        micRunning = true
        micThread = Thread {
            try {
                record.startRecording()
                val buf = ShortArray(1024)
                while (micRunning && micKey == key) {
                    val n = record.read(buf, 0, buf.size)
                    if (n > 0) {
                        NativeBridge.nativePushMic(gen, buf, n)
                    } else if (n < 0) {
                        break
                    }
                }
            } catch (e: Exception) {
                Log.w("vitaslop", "mic read failed", e)
            }
        }.apply { name = "vitaslop-mic"; start() }
    }

    fun stopMic() {
        micRunning = false
        micKey = ""
        try { micRecord?.stop() } catch (e: Exception) { }
        try { micRecord?.release() } catch (e: Exception) { }
        micRecord = null
        micThread = null
    }

    fun saveToGallery(name: String, mime: String, bytes: ByteArray) {
        try {
            val values = ContentValues().apply {
                put(MediaStore.Images.Media.DISPLAY_NAME, name)
                put(MediaStore.Images.Media.MIME_TYPE, mime)
                put(MediaStore.Images.Media.RELATIVE_PATH, "Pictures/Vitars")
                put(MediaStore.Images.Media.IS_PENDING, 1)
            }
            val uri = context.contentResolver.insert(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, values)
            if (uri == null) {
                Log.w("vitaslop", "gallery insert failed for $name")
                return
            }
            val stream = context.contentResolver.openOutputStream(uri)
            if (stream == null) {
                context.contentResolver.delete(uri, null, null)
                Log.w("vitaslop", "gallery stream failed for $name")
                return
            }
            stream.use { it.write(bytes) }
            values.clear()
            values.put(MediaStore.Images.Media.IS_PENDING, 0)
            context.contentResolver.update(uri, values, null, null)
        } catch (e: Exception) {
            Log.w("vitaslop", "gallery save failed for $name", e)
        }
    }

    fun screenshot(view: SurfaceView?) {
        if (view == null || view.width <= 0 || view.height <= 0) {
            Log.w("vitaslop", "screenshot skipped: no surface")
            return
        }
        val bitmap = Bitmap.createBitmap(view.width, view.height, Bitmap.Config.ARGB_8888)
        val thread = HandlerThread("vitaslop-shot").apply { start() }
        PixelCopy.request(view, bitmap, { result ->
            if (result == PixelCopy.SUCCESS) {
                val out = ByteArrayOutputStream()
                bitmap.compress(Bitmap.CompressFormat.PNG, 100, out)
                saveToGallery("screenshot_${System.currentTimeMillis()}.png", "image/png", out.toByteArray())
            } else {
                Log.w("vitaslop", "screenshot copy failed: $result")
            }
            thread.quitSafely()
        }, Handler(thread.looper))
    }

    fun stopAll() {
        stopCamera()
        stopMic()
    }
}
