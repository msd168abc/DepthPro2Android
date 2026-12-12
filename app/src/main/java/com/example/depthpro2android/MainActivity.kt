package com.example.depthpro2android

import android.Manifest
import android.annotation.SuppressLint
import android.content.Context
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.ImageFormat
import android.graphics.SurfaceTexture
import android.hardware.camera2.*
import android.media.ImageReader
import android.os.Bundle
import android.os.Handler
import android.os.HandlerThread
import android.view.Surface
import android.view.TextureView
import android.view.WindowManager
import androidx.appcompat.app.AppCompatActivity
import androidx.core.app.ActivityCompat
import androidx.core.content.ContextCompat
import com.example.depthpro2android.databinding.ActivityMainBinding
import java.io.File
import java.nio.ByteBuffer
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.concurrent.thread

class MainActivity : AppCompatActivity() {

    private lateinit var binding: ActivityMainBinding
    private var cameraDevice: CameraDevice? = null
    private var captureSession: CameraCaptureSession? = null
    private var imageReader: ImageReader? = null

    private var cameraThread: HandlerThread? = null
    private var cameraHandler: Handler? = null

    private val isModelReady = AtomicBoolean(false)
    private val isProcessing = AtomicBoolean(false)
    private val isSwitching = AtomicBoolean(false)

    @Volatile private var useQnn = true // true = QNN NPU, false = MNN OpenCL (统一 480x640)
    private val modelW = 640
    private val modelH = 480
    private val depthBitmap: Bitmap = Bitmap.createBitmap(modelW, modelH, Bitmap.Config.ARGB_8888)

    private var normFocalLength: Float = 0.72f
    private var focalSource: String = "Default"

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        supportActionBar?.hide()
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        binding = ActivityMainBinding.inflate(layoutInflater)
        setContentView(binding.root)

        // 点击左上角状态栏热切换 QNN / MNN
        binding.infoText.setOnClickListener {
            switchEngine()
        }

        loadCurrentModel()

        if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA)
            != PackageManager.PERMISSION_GRANTED
        ) {
            ActivityCompat.requestPermissions(this, arrayOf(Manifest.permission.CAMERA), 100)
        } else {
            setupTextureView()
        }
    }

    private fun loadCurrentModel(onLoaded: (() -> Unit)? = null) {
        val currentUseQnn = useQnn
        val modelName = if (currentUseQnn) "depthpro2_480x640_w8a16_v73.bin" else "depthpro2-s_480x640_w1.mnn"
        val modelFile = File(getExternalFilesDir(null), modelName)
        val extraPath = if (currentUseQnn) {
            applicationInfo.nativeLibraryDir
        } else {
            File(cacheDir, "mnn_opencl_buf_480x640_fp32.bin").absolutePath
        }

        runOnUiThread {
            binding.infoText.text = if (currentUseQnn) "Loading QNN HTP (480x640)..." else "Loading MNN OpenCL (480x640)..."
        }

        thread {
            val ok = modelFile.exists() && initModel(modelFile.absolutePath, extraPath, currentUseQnn)
            isModelReady.set(ok)
            runOnUiThread {
                binding.infoText.text = if (ok) {
                    if (currentUseQnn) "QNN ready, waiting camera..." else "MNN ready, waiting camera..."
                } else {
                    "Model load failed! ($modelName)"
                }
            }
            onLoaded?.invoke()
        }
    }

    private fun switchEngine() {
        if (!isSwitching.compareAndSet(false, true)) return

        isModelReady.set(false)
        val nextUseQnn = !useQnn
        binding.infoText.text = if (nextUseQnn) "Switching to QNN HTP..." else "Switching to MNN OpenCL..."

        thread {
            try {
                // 等待当前推理帧结束，期间相机保持预览、新帧自动跳过
                while (isProcessing.get()) {
                    Thread.sleep(10)
                }

                releaseModel()
                useQnn = nextUseQnn

                loadCurrentModel {
                    isSwitching.set(false)
                }
            } catch (e: Exception) {
                isSwitching.set(false)
                runOnUiThread {
                    binding.infoText.text = "Switch failed: ${e.message}"
                }
            }
        }
    }

    override fun onRequestPermissionsResult(
        requestCode: Int, permissions: Array<out String>, grantResults: IntArray
    ) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults)
        if (requestCode == 100 && grantResults.isNotEmpty() && grantResults[0] == PackageManager.PERMISSION_GRANTED) {
            setupTextureView()
        } else {
            binding.infoText.text = "Camera permission denied"
        }
    }

    private fun configureTransform(viewWidth: Int, viewHeight: Int) {
        val rotation = display?.rotation ?: return
        val matrix = android.graphics.Matrix()
        val viewRect = android.graphics.RectF(0f, 0f, viewWidth.toFloat(), viewHeight.toFloat())
        val bufferRect = android.graphics.RectF(0f, 0f, modelH.toFloat(), modelW.toFloat())
        val centerX = viewRect.centerX()
        val centerY = viewRect.centerY()

        if (Surface.ROTATION_90 == rotation || Surface.ROTATION_270 == rotation) {
            bufferRect.offset(centerX - bufferRect.centerX(), centerY - bufferRect.centerY())
            matrix.setRectToRect(viewRect, bufferRect, android.graphics.Matrix.ScaleToFit.FILL)
            val scale = maxOf(
                viewHeight.toFloat() / modelH.toFloat(),
                viewWidth.toFloat() / modelW.toFloat()
            )
            matrix.postScale(scale, scale, centerX, centerY)
            matrix.postRotate((90 * (rotation - 2)).toFloat(), centerX, centerY)
        } else if (Surface.ROTATION_180 == rotation) {
            matrix.postRotate(180f, centerX, centerY)
        }
        binding.textureView.setTransform(matrix)
    }

    private fun setupTextureView() {
        startCameraThread()
        if (binding.textureView.isAvailable) {
            configureTransform(binding.textureView.width, binding.textureView.height)
            openCamera()
        } else {
            binding.textureView.surfaceTextureListener = object : TextureView.SurfaceTextureListener {
                override fun onSurfaceTextureAvailable(st: SurfaceTexture, w: Int, h: Int) {
                    configureTransform(w, h)
                    openCamera()
                }
                override fun onSurfaceTextureSizeChanged(st: SurfaceTexture, w: Int, h: Int) {
                    configureTransform(w, h)
                }
                override fun onSurfaceTextureDestroyed(st: SurfaceTexture): Boolean = true
                override fun onSurfaceTextureUpdated(st: SurfaceTexture) {}
            }
        }
    }

    private fun startCameraThread() {
        if (cameraThread == null) {
            cameraThread = HandlerThread("CameraBackground").also { it.start() }
            cameraHandler = Handler(cameraThread!!.looper)
        }
    }

    private fun setupImageReader() {
        imageReader?.close()
        imageReader = ImageReader.newInstance(modelW, modelH, ImageFormat.YUV_420_888, 2).apply {
            setOnImageAvailableListener({ reader ->
                val image = reader.acquireLatestImage() ?: return@setOnImageAvailableListener
                if (!isModelReady.get() || isSwitching.get()
                    || !isProcessing.compareAndSet(false, true)
                ) {
                    image.close()
                    return@setOnImageAvailableListener
                }
                try {
                    val planes = image.planes
                    val status = processFrame(
                        planes[0].buffer, planes[1].buffer, planes[2].buffer,
                        image.width, image.height,
                        planes[0].rowStride, planes[1].rowStride, planes[1].pixelStride,
                        normFocalLength, focalSource,
                        depthBitmap
                    )
                    runOnUiThread {
                        if (!isSwitching.get()) {
                            binding.depthImageView.setImageBitmap(depthBitmap)
                            binding.depthImageView.invalidate()
                            binding.infoText.text = status
                        }
                    }
                } finally {
                    image.close()
                    isProcessing.set(false)
                }
            }, cameraHandler)
        }
    }

    @SuppressLint("MissingPermission")
    private fun openCamera() {
        val manager = getSystemService(Context.CAMERA_SERVICE) as CameraManager
        val backCameraId = manager.cameraIdList.firstOrNull { id ->
            manager.getCameraCharacteristics(id)
                .get(CameraCharacteristics.LENS_FACING) == CameraCharacteristics.LENS_FACING_BACK
        } ?: return

        val chars = manager.getCameraCharacteristics(backCameraId)
        val intrinsics = chars.get(CameraCharacteristics.LENS_INTRINSIC_CALIBRATION)
        val activeArray = chars.get(CameraCharacteristics.SENSOR_INFO_PRE_CORRECTION_ACTIVE_ARRAY_SIZE)
            ?: chars.get(CameraCharacteristics.SENSOR_INFO_ACTIVE_ARRAY_SIZE)

        if (intrinsics != null && intrinsics.size >= 4 && intrinsics[0] > 0f
            && activeArray != null && activeArray.width() > 0
        ) {
            normFocalLength = intrinsics[0] / activeArray.width().toFloat()
            focalSource = "Intrinsic"
        } else {
            val focalLengths = chars.get(CameraCharacteristics.LENS_INFO_AVAILABLE_FOCAL_LENGTHS)
            val sensorSize = chars.get(CameraCharacteristics.SENSOR_INFO_PHYSICAL_SIZE)
            if (focalLengths != null && focalLengths.isNotEmpty()
                && sensorSize != null && sensorSize.width > 0f
            ) {
                normFocalLength = focalLengths[0] / sensorSize.width
                focalSource = "Physical"
            }
        }

        setupImageReader()

        manager.openCamera(backCameraId, object : CameraDevice.StateCallback() {
            override fun onOpened(camera: CameraDevice) {
                cameraDevice = camera
                createPreviewSession()
            }
            override fun onDisconnected(camera: CameraDevice) { camera.close() }
            override fun onError(camera: CameraDevice, error: Int) { camera.close() }
        }, cameraHandler)
    }

    private fun createPreviewSession() {
        val device = cameraDevice ?: return
        val texture = binding.textureView.surfaceTexture ?: return
        val reader = imageReader ?: return
        texture.setDefaultBufferSize(modelW, modelH)
        val previewSurface = Surface(texture)
        val readerSurface = reader.surface

        val requestBuilder = device.createCaptureRequest(CameraDevice.TEMPLATE_PREVIEW).apply {
            addTarget(previewSurface)
            addTarget(readerSurface)
            set(CaptureRequest.CONTROL_AF_MODE, CaptureRequest.CONTROL_AF_MODE_CONTINUOUS_PICTURE)
        }

        device.createCaptureSession(
            listOf(previewSurface, readerSurface),
            object : CameraCaptureSession.StateCallback() {
                override fun onConfigured(session: CameraCaptureSession) {
                    captureSession = session
                    session.setRepeatingRequest(requestBuilder.build(), null, cameraHandler)
                }
                override fun onConfigureFailed(session: CameraCaptureSession) {}
            },
            cameraHandler
        )
    }

    override fun onDestroy() {
        super.onDestroy()
        isModelReady.set(false)
        captureSession?.close()
        cameraDevice?.close()
        imageReader?.close()
        cameraThread?.quitSafely()
        releaseModel()
    }

    external fun initModel(modelPath: String, extraPath: String, useQnn: Boolean): Boolean
    external fun processFrame(
        yBuf: ByteBuffer, uBuf: ByteBuffer, vBuf: ByteBuffer,
        width: Int, height: Int,
        yRowStride: Int, uvRowStride: Int, uvPixelStride: Int,
        normFocal: Float, focalSource: String,
        outBitmap: Bitmap
    ): String
    external fun releaseModel()

    companion object {
        init {
            System.loadLibrary("depthpro2android")
        }
    }
}