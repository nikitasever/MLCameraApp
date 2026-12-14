package com.mlcameraapptemp

import android.app.Activity
import android.content.Context
import android.content.Intent
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.Typeface
import android.graphics.drawable.GradientDrawable
import android.media.Image
import android.opengl.GLES11Ext
import android.opengl.GLES20
import android.opengl.GLSurfaceView
import android.opengl.Matrix
import android.os.Build
import android.os.Bundle
import android.os.VibrationEffect
import android.os.Vibrator
import android.os.VibratorManager
import android.util.TypedValue
import android.view.Gravity
import android.view.Surface
import android.view.View
import android.view.WindowManager
import android.widget.FrameLayout
import android.widget.LinearLayout
import android.widget.ProgressBar
import android.widget.TextView
import androidx.appcompat.app.AppCompatActivity
import com.google.ar.core.Anchor
import com.google.ar.core.ArCoreApk
import com.google.ar.core.Config
import com.google.ar.core.Coordinates2d
import com.google.ar.core.Frame
import com.google.ar.core.Plane
import com.google.ar.core.Pose
import com.google.ar.core.Session
import com.google.ar.core.TrackingState
import com.google.ar.core.exceptions.NotYetAvailableException
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean
import javax.microedition.khronos.egl.EGLConfig
import javax.microedition.khronos.opengles.GL10
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.min
import kotlin.math.roundToInt
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * Full-screen native ARCore 360-degree 3D Object Scanner Activity:
 * - Owns the camera cleanly via ARCore Session (zero conflict with VisionCamera)
 * - Uses ARCore 6DoF pose + hardware metric 16-bit Depth API (`acquireDepthImage16Bits`)
 * - Draws live 3D wireframe scan cube + floor target ring in AR over the real object
 * - Displays a 60-tick circular KYC/Polycam progress ring (24 x 15° azimuth sectors)
 * - Integrates keyframes into a 112³ Volumetric TSDF grid on a background thread
 * - Extracts a smooth, colored 360° 3D mesh via Surface Nets -> DenseHead3DStore
 */
class ArObjectScanActivity : AppCompatActivity(), GLSurfaceView.Renderer {

    companion object {
        const val EXTRA_MESH_ID = "meshId"
        const val EXTRA_VERTEX_COUNT = "vertexCount"
        const val EXTRA_TRIANGLE_COUNT = "triangleCount"
        const val EXTRA_FRAMES_FUSED = "framesFused"
        const val EXTRA_COVERAGE_PCT = "coveragePct"
        const val EXTRA_ENGINE = "engine"
        const val EXTRA_INFERENCE_MS = "inferenceMs"
        const val EXTRA_ERROR = "error"

        private const val SECTOR_COUNT = 24 // 15° per sector around 360°
    }

    private enum class Phase { AIM, SCANNING, BUILDING }

    private lateinit var glView: GLSurfaceView
    private lateinit var ringOverlay: ScanProgressRingView
    private lateinit var badgeText: TextView
    private lateinit var pctText: TextView
    private lateinit var titleText: TextView
    private lateinit var subText: TextView
    private lateinit var progressBar: ProgressBar
    private lateinit var sizeRow: LinearLayout
    private lateinit var primaryBtn: TextView
    private lateinit var cancelBtn: TextView
    private val sizeButtons = mutableListOf<Pair<Float, TextView>>()

    private var session: Session? = null
    private var installRequested = false
    private var depthSupported = false
    private var viewportWidth = 0
    private var viewportHeight = 0
    private var viewportChanged = false

    // OpenGL resources
    private var cameraTexId = -1
    private var bgProgram = 0
    private var lineProgram = 0
    private lateinit var quadCoords: FloatBuffer
    private lateinit var quadTexCoords: FloatBuffer
    private lateinit var transformedTexCoords: FloatBuffer
    private var cubeLineVerts: FloatBuffer? = null
    private var cubeVertCount = 0
    private var texCoordsReady = false

    // Scan state
    @Volatile private var phase: Phase = Phase.AIM
    @Volatile private var selectedSizeMeters = 0.48f
    @Volatile private var previewHitPose: Pose? = null
    @Volatile private var depthReady = false
    @Volatile private var trackingOk = false
    private var anchor: Anchor? = null
    private var tsdfBuilder: TsdfObjectBuilder? = null

    private val sectorsScanned = BooleanArray(SECTOR_COUNT)
    @Volatile private var currentAzimuthRad = 0f
    @Volatile private var scannedSectorCount = 0
    @Volatile private var lastFusedAzimuth = Float.NaN
    @Volatile private var lastFusedX = 0f
    @Volatile private var lastFusedY = 0f
    @Volatile private var lastFusedZ = 0f

    private val worker = Executors.newSingleThreadExecutor()
    private val integrating = AtomicBoolean(false)
    private val building = AtomicBoolean(false)
    @Volatile private var startScanRequested = false
    private var lastUiUpdateMs = 0L

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)

        val root = FrameLayout(this).apply {
            setBackgroundColor(Color.BLACK)
        }

        glView = GLSurfaceView(this).apply {
            preserveEGLContextOnPause = true
            setEGLContextClientVersion(2)
            setEGLConfigChooser(8, 8, 8, 8, 16, 0)
            setRenderer(this@ArObjectScanActivity)
            renderMode = GLSurfaceView.RENDERMODE_CONTINUOUSLY
        }
        root.addView(glView, FrameLayout.LayoutParams(
            FrameLayout.LayoutParams.MATCH_PARENT,
            FrameLayout.LayoutParams.MATCH_PARENT,
        ))

        ringOverlay = ScanProgressRingView(this)
        root.addView(ringOverlay, FrameLayout.LayoutParams(
            FrameLayout.LayoutParams.MATCH_PARENT,
            FrameLayout.LayoutParams.MATCH_PARENT,
        ))

        buildHudOverlay(root)
        setContentView(root)
    }

    private fun dp(v: Float): Int =
        TypedValue.applyDimension(TypedValue.COMPLEX_UNIT_DIP, v, resources.displayMetrics).roundToInt()

    private fun pillBg(fillColor: Int, strokeColor: Int, radiusDp: Float = 16f): GradientDrawable =
        GradientDrawable().apply {
            setColor(fillColor)
            cornerRadius = dp(radiusDp).toFloat()
            if (strokeColor != 0) setStroke(dp(1.2f), strokeColor)
        }

    private fun buildHudOverlay(root: FrameLayout) {
        // Top KYC-style status & progress card
        val topCard = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            background = pillBg(Color.argb(215, 12, 16, 34), Color.argb(95, 0, 240, 255), 18f)
            setPadding(dp(16f), dp(12f), dp(16f), dp(12f))
        }
        val topRow = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
        }
        badgeText = TextView(this).apply {
            text = "360° 3D ОБЪЕКТ · ARCORE DEPTH"
            setTextColor(Color.parseColor("#00F0FF"))
            textSize = 11f
            typeface = Typeface.DEFAULT_BOLD
            layoutParams = LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f)
        }
        pctText = TextView(this).apply {
            text = "0%"
            setTextColor(Color.WHITE)
            textSize = 17f
            typeface = Typeface.DEFAULT_BOLD
        }
        topRow.addView(badgeText)
        topRow.addView(pctText)
        topCard.addView(topRow)

        titleText = TextView(this).apply {
            text = "Наведите на предмет на столе"
            setTextColor(Color.WHITE)
            textSize = 17f
            typeface = Typeface.DEFAULT_BOLD
            gravity = Gravity.CENTER
            setPadding(0, dp(4f), 0, dp(2f))
        }
        topCard.addView(titleText)

        subText = TextView(this).apply {
            text = "Плавно сдвиньте телефон, чтобы ARCore нашёл поверхность"
            setTextColor(Color.argb(200, 255, 255, 255))
            textSize = 12f
            gravity = Gravity.CENTER
            setPadding(0, 0, 0, dp(8f))
        }
        topCard.addView(subText)

        progressBar = ProgressBar(this, null, android.R.attr.progressBarStyleHorizontal).apply {
            max = 100
            progress = 0
            layoutParams = LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, dp(6f))
        }
        topCard.addView(progressBar)

        val topLp = FrameLayout.LayoutParams(
            FrameLayout.LayoutParams.MATCH_PARENT,
            FrameLayout.LayoutParams.WRAP_CONTENT,
            Gravity.TOP,
        ).apply {
            setMargins(dp(16f), dp(42f), dp(16f), 0)
        }
        root.addView(topCard, topLp)

        // Bottom controls container (Size selector + Action buttons)
        val bottomCol = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            gravity = Gravity.CENTER_HORIZONTAL
        }

        // Object size selector (S=26cm, M=48cm, L=82cm)
        sizeRow = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER
            setPadding(0, 0, 0, dp(12f))
        }
        val sizes = listOf(
            0.28f to "S · 28см",
            0.48f to "M · 48см",
            0.82f to "L · 82см",
        )
        for ((meters, label) in sizes) {
            val chip = TextView(this).apply {
                text = label
                textSize = 12f
                typeface = Typeface.DEFAULT_BOLD
                setPadding(dp(14f), dp(8f), dp(14f), dp(8f))
                setOnClickListener {
                    selectedSizeMeters = meters
                    refreshSizeChips()
                }
            }
            val lp = LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.WRAP_CONTENT,
                LinearLayout.LayoutParams.WRAP_CONTENT,
            ).apply { setMargins(dp(5f), 0, dp(5f), 0) }
            sizeRow.addView(chip, lp)
            sizeButtons.add(meters to chip)
        }
        refreshSizeChips()
        bottomCol.addView(sizeRow)

        val btnRow = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER
        }
        cancelBtn = TextView(this).apply {
            text = "Отмена"
            setTextColor(Color.WHITE)
            textSize = 14f
            typeface = Typeface.DEFAULT_BOLD
            background = pillBg(Color.argb(180, 28, 34, 58), Color.argb(90, 255, 255, 255), 22f)
            setPadding(dp(22f), dp(13f), dp(22f), dp(13f))
            setOnClickListener {
                setResult(Activity.RESULT_CANCELED)
                finish()
            }
        }
        primaryBtn = TextView(this).apply {
            text = "НАЧАТЬ 360° СКАН"
            setTextColor(Color.BLACK)
            textSize = 14f
            typeface = Typeface.DEFAULT_BOLD
            background = pillBg(Color.parseColor("#00FF88"), 0, 22f)
            setPadding(dp(24f), dp(13f), dp(24f), dp(13f))
            setOnClickListener { onPrimaryPressed() }
        }
        val btnLp1 = LinearLayout.LayoutParams(
            LinearLayout.LayoutParams.WRAP_CONTENT,
            LinearLayout.LayoutParams.WRAP_CONTENT,
        ).apply { setMargins(0, 0, dp(10f), 0) }
        val btnLp2 = LinearLayout.LayoutParams(
            LinearLayout.LayoutParams.WRAP_CONTENT,
            LinearLayout.LayoutParams.WRAP_CONTENT,
        )
        btnRow.addView(cancelBtn, btnLp1)
        btnRow.addView(primaryBtn, btnLp2)
        bottomCol.addView(btnRow)

        val botLp = FrameLayout.LayoutParams(
            FrameLayout.LayoutParams.MATCH_PARENT,
            FrameLayout.LayoutParams.WRAP_CONTENT,
            Gravity.BOTTOM,
        ).apply {
            setMargins(dp(16f), 0, dp(16f), dp(34f))
        }
        root.addView(bottomCol, botLp)
    }

    private fun refreshSizeChips() {
        for ((meters, tv) in sizeButtons) {
            val active = abs(meters - selectedSizeMeters) < 0.02f
            tv.background = if (active) {
                pillBg(Color.parseColor("#00F0FF"), Color.parseColor("#00F0FF"), 14f)
            } else {
                pillBg(Color.argb(185, 16, 20, 42), Color.argb(70, 255, 255, 255), 14f)
            }
            tv.setTextColor(if (active) Color.BLACK else Color.WHITE)
        }
    }

    private fun onPrimaryPressed() {
        when (phase) {
            Phase.AIM -> {
                startScanRequested = true
            }
            Phase.SCANNING -> {
                val fused = tsdfBuilder?.fusedFrames ?: 0
                if (fused < 4) {
                    subText.text = "Нужно минимум 4 кадра (сейчас $fused) — обойдите предмет чуть дальше"
                    return
                }
                finishAndExtractMesh()
            }
            Phase.BUILDING -> Unit
        }
    }

    private fun hapticPulse(ms: Long = 22L) {
        try {
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
                val vm = getSystemService(Context.VIBRATOR_MANAGER_SERVICE) as VibratorManager
                vm.defaultVibrator.vibrate(VibrationEffect.createOneShot(ms, VibrationEffect.DEFAULT_AMPLITUDE))
            } else {
                @Suppress("DEPRECATION")
                val v = getSystemService(Context.VIBRATOR_SERVICE) as Vibrator
                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
                    v.vibrate(VibrationEffect.createOneShot(ms, VibrationEffect.DEFAULT_AMPLITUDE))
                } else {
                    @Suppress("DEPRECATION")
                    v.vibrate(ms)
                }
            }
        } catch (_: Throwable) {
            // ignore
        }
    }

    override fun onResume() {
        super.onResume()
        if (session == null) {
            try {
                when (ArCoreApk.getInstance().requestInstall(this, !installRequested)) {
                    ArCoreApk.InstallStatus.INSTALL_REQUESTED -> {
                        installRequested = true
                        return
                    }
                    ArCoreApk.InstallStatus.INSTALLED -> Unit
                }
                val s = Session(this)
                depthSupported = s.isDepthModeSupported(Config.DepthMode.AUTOMATIC)
                if (!depthSupported) {
                    s.close()
                    failAndExit("ARCore Depth API не поддерживается на этом устройстве")
                    return
                }
                val cfg = Config(s).apply {
                    updateMode = Config.UpdateMode.LATEST_CAMERA_IMAGE
                    focusMode = Config.FocusMode.AUTO
                    planeFindingMode = Config.PlaneFindingMode.HORIZONTAL
                    depthMode = Config.DepthMode.AUTOMATIC
                }
                s.configure(cfg)
                session = s
            } catch (e: Throwable) {
                failAndExit("Ошибка запуска ARCore: ${e.message}")
                return
            }
        }
        try {
            session?.resume()
        } catch (e: Throwable) {
            failAndExit("Не удалось открыть ARCore-камеру: ${e.message}")
            return
        }
        glView.onResume()
    }

    override fun onPause() {
        super.onPause()
        glView.onPause()
        try {
            session?.pause()
        } catch (_: Throwable) {
        }
    }

    override fun onDestroy() {
        super.onDestroy()
        try {
            anchor?.detach()
            session?.close()
        } catch (_: Throwable) {
        }
        session = null
        worker.shutdownNow()
    }

    private fun failAndExit(message: String) {
        val intent = Intent().putExtra(EXTRA_ERROR, message)
        setResult(Activity.RESULT_CANCELED, intent)
        finish()
    }

    // ===================== OpenGL ES 2.0 Renderer =====================

    override fun onSurfaceCreated(gl: GL10?, config: EGLConfig?) {
        GLES20.glClearColor(0.05f, 0.06f, 0.12f, 1f)

        val tex = IntArray(1)
        GLES20.glGenTextures(1, tex, 0)
        cameraTexId = tex[0]
        GLES20.glBindTexture(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, cameraTexId)
        GLES20.glTexParameteri(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, GLES20.GL_TEXTURE_WRAP_S, GLES20.GL_CLAMP_TO_EDGE)
        GLES20.glTexParameteri(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, GLES20.GL_TEXTURE_WRAP_T, GLES20.GL_CLAMP_TO_EDGE)
        GLES20.glTexParameteri(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, GLES20.GL_TEXTURE_MIN_FILTER, GLES20.GL_LINEAR)
        GLES20.glTexParameteri(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, GLES20.GL_TEXTURE_MAG_FILTER, GLES20.GL_LINEAR)

        quadCoords = floatBuf(floatArrayOf(-1f, -1f, -1f, 1f, 1f, -1f, 1f, 1f))
        quadTexCoords = floatBuf(floatArrayOf(0f, 1f, 0f, 0f, 1f, 1f, 1f, 0f))
        transformedTexCoords = ByteBuffer.allocateDirect(8 * 4).order(ByteOrder.nativeOrder()).asFloatBuffer()

        bgProgram = createProgram(
            """
            attribute vec4 a_Position;
            attribute vec2 a_TexCoord;
            varying vec2 v_TexCoord;
            void main() {
                gl_Position = a_Position;
                v_TexCoord = a_TexCoord;
            }
            """.trimIndent(),
            """
            #extension GL_OES_EGL_image_external : require
            precision mediump float;
            varying vec2 v_TexCoord;
            uniform samplerExternalOES sTexture;
            void main() {
                gl_FragColor = texture2D(sTexture, v_TexCoord);
            }
            """.trimIndent(),
        )

        lineProgram = createProgram(
            """
            uniform mat4 u_Mvp;
            attribute vec3 a_Pos;
            void main() {
                gl_Position = u_Mvp * vec4(a_Pos, 1.0);
            }
            """.trimIndent(),
            """
            precision mediump float;
            uniform vec4 u_Color;
            void main() {
                gl_FragColor = u_Color;
            }
            """.trimIndent(),
        )
    }

    override fun onSurfaceChanged(gl: GL10?, width: Int, height: Int) {
        GLES20.glViewport(0, 0, width, height)
        viewportWidth = width
        viewportHeight = height
        viewportChanged = true
    }

    override fun onDrawFrame(gl: GL10?) {
        GLES20.glClear(GLES20.GL_COLOR_BUFFER_BIT or GLES20.GL_DEPTH_BUFFER_BIT)
        val s = session ?: return

        if (viewportChanged && viewportWidth > 0 && viewportHeight > 0) {
            val rot = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
                display?.rotation ?: Surface.ROTATION_0
            } else {
                @Suppress("DEPRECATION")
                windowManager.defaultDisplay.rotation
            }
            s.setDisplayGeometry(rot, viewportWidth, viewportHeight)
            viewportChanged = false
        }

        try {
            s.setCameraTextureName(cameraTexId)
            val frame = s.update()
            val camera = frame.camera

            // 1. Render live ARCore camera feed
            drawCameraBackground(frame)

            trackingOk = camera.trackingState == TrackingState.TRACKING
            if (!trackingOk) {
                pushUiUpdate(0)
                return
            }

            val viewMat = FloatArray(16)
            val projMat = FloatArray(16)
            val vpMat = FloatArray(16)
            camera.getViewMatrix(viewMat, 0)
            camera.getProjectionMatrix(projMat, 0, 0.05f, 10f)
            Matrix.multiplyMM(vpMat, 0, projMat, 0, viewMat, 0)

            // 2. Check depth availability & hit-test in AIM phase
            if (phase == Phase.AIM) {
                val hits = frame.hitTest(viewportWidth * 0.5f, viewportHeight * 0.52f)
                val planeHit = hits.firstOrNull {
                    val tr = it.trackable
                    tr is Plane && tr.type == Plane.Type.HORIZONTAL_UPWARD_FACING && tr.isPoseInPolygon(it.hitPose)
                }
                if (planeHit != null) {
                    previewHitPose = planeHit.hitPose
                }

                // Probe whether Depth API has warmed up
                if (!depthReady) {
                    try {
                        frame.acquireDepthImage16Bits().use { img ->
                            if (img.width > 0 && img.height > 0) depthReady = true
                        }
                    } catch (_: NotYetAvailableException) {
                    } catch (_: Throwable) {
                    }
                }

                // Draw preview placement ring/box on detected surface
                previewHitPose?.let { hp ->
                    drawScanBox3D(vpMat, hp.tx(), hp.ty(), hp.tz(), selectedSizeMeters, isLocked = false)
                }

                if (startScanRequested) {
                    startScanRequested = false
                    lockAnchorAndBeginScan(s, camera.pose)
                }
                pushUiUpdate(0)
                return
            }

            // 3. Active 360° SCANNING phase
            if (phase == Phase.SCANNING) {
                val anc = anchor ?: return
                val builder = tsdfBuilder ?: return
                val aPose = anc.pose

                // Draw locked 3D AR scan volume right around the physical object!
                drawScanBox3D(vpMat, aPose.tx(), aPose.ty(), aPose.tz(), builder.volumeSizeMeters, isLocked = true)

                val camPose = camera.pose
                val dx = camPose.tx() - aPose.tx()
                val dy = camPose.ty() - aPose.ty()
                val dz = camPose.tz() - aPose.tz()
                var az = atan2(dx, dz) // [-PI..PI]
                if (az < 0f) az += (2.0 * PI).toFloat()
                currentAzimuthRad = az

                val sector = ((az / (2.0 * PI).toFloat()) * SECTOR_COUNT).toInt().coerceIn(0, SECTOR_COUNT - 1)
                val sectorNew = !sectorsScanned[sector]

                val angDelta = if (lastFusedAzimuth.isNaN()) 1f else {
                    var d = abs(az - lastFusedAzimuth)
                    if (d > PI.toFloat()) d = (2.0 * PI).toFloat() - d
                    d
                }
                val distDelta = if (lastFusedAzimuth.isNaN()) 1f else {
                    val ddx = camPose.tx() - lastFusedX
                    val ddy = camPose.ty() - lastFusedY
                    val ddz = camPose.tz() - lastFusedZ
                    sqrt(ddx * ddx + ddy * ddy + ddz * ddz)
                }

                val shouldFuse = (sectorNew || angDelta >= 0.19f || distDelta >= 0.085f) &&
                    !integrating.get() && !building.get()

                if (shouldFuse) {
                    tryCaptureAndIntegrate(frame, builder, sector, az, camPose)
                }

                val pct = ((scannedSectorCount * 100f) / SECTOR_COUNT).roundToInt().coerceIn(0, 100)
                pushUiUpdate(pct)

                // Auto-complete when full 360° ring reaches 100% (all 24 sectors!)
                if (scannedSectorCount >= SECTOR_COUNT && builder.fusedFrames >= 12 && !building.get()) {
                    runOnUiThread { finishAndExtractMesh() }
                }
            }
        } catch (_: Throwable) {
            // Keep GL loop resilient across transient ARCore exceptions
        }
    }

    private fun lockAnchorAndBeginScan(session: Session, camPose: Pose) {
        val hit = previewHitPose
        val targetPose = if (hit != null) {
            hit
        } else {
            // Fallback: place anchor 0.55m forward and slightly down along camera view ray
            val zAxis = camPose.zAxis // backward in OpenGL
            val px = camPose.tx() - zAxis[0] * 0.55f
            val py = camPose.ty() - zAxis[1] * 0.55f - selectedSizeMeters * 0.35f
            val pz = camPose.tz() - zAxis[2] * 0.55f
            Pose.makeTranslation(px, py, pz)
        }

        anchor?.detach()
        anchor = session.createAnchor(targetPose)
        val ap = anchor!!.pose
        tsdfBuilder = TsdfObjectBuilder(
            gridRes = 112,
            volumeSizeMeters = selectedSizeMeters,
            anchorX = ap.tx(),
            anchorY = ap.ty(),
            anchorZ = ap.tz(),
        )
        sectorsScanned.fill(false)
        scannedSectorCount = 0
        lastFusedAzimuth = Float.NaN
        phase = Phase.SCANNING
        hapticPulse(30L)

        runOnUiThread {
            sizeRow.visibility = View.GONE
            primaryBtn.text = "ГОТОВО (3D)"
            ringOverlay.setScanningState(true, sectorsScanned, currentAzimuthRad)
        }
    }

    private fun tryCaptureAndIntegrate(
        frame: Frame,
        builder: TsdfObjectBuilder,
        sector: Int,
        azimuth: Float,
        camPose: Pose,
    ) {
        var depthImg: Image? = null
        var camImg: Image? = null
        try {
            depthImg = frame.acquireDepthImage16Bits()
            camImg = frame.acquireCameraImage()

            val dW = depthImg.width
            val dH = depthImg.height
            if (dW <= 0 || dH <= 0) return

            // Extract 16-bit millimeter depth immediately so Image can be closed on GL thread
            val depthMm = IntArray(dW * dH)
            val dPlane = depthImg.planes[0]
            val dBuf = dPlane.buffer.duplicate().order(ByteOrder.LITTLE_ENDIAN)
            val dRowStride = dPlane.rowStride
            val dPixStride = dPlane.pixelStride
            var validDepthPx = 0
            for (y in 0 until dH) {
                val rOff = y * dRowStride
                val outRow = y * dW
                for (x in 0 until dW) {
                    val mm = dBuf.getShort(rOff + x * dPixStride).toInt() and 0xFFFF
                    depthMm[outRow + x] = mm
                    if (mm in 150..2400) validDepthPx++
                }
            }
            if (validDepthPx < (dW * dH) / 20) return

            // Extract RGB sampled cleanly at the exact depth image coordinates from YUV_420_888
            val rgbPixels = extractRgbAtDepthGrid(camImg, dW, dH)

            val intr = frame.camera.imageIntrinsics
            val focal = intr.focalLength
            val principal = intr.principalPoint
            val imgDims = intr.imageDimensions
            val invPoseMat = FloatArray(16)
            camPose.inverse().toMatrix(invPoseMat, 0)

            // Mark sector immediately and vibrate when a new 15° wedge turns emerald green
            val newlyCompleted = !sectorsScanned[sector]
            if (newlyCompleted) {
                sectorsScanned[sector] = true
                scannedSectorCount++
                hapticPulse(18L)
            }
            lastFusedAzimuth = azimuth
            lastFusedX = camPose.tx()
            lastFusedY = camPose.ty()
            lastFusedZ = camPose.tz()

            integrating.set(true)
            worker.execute {
                try {
                    builder.integrateFrame(
                        invPoseMat = invPoseMat,
                        fx = focal[0],
                        fy = focal[1],
                        cx = principal[0],
                        cy = principal[1],
                        cpuW = imgDims[0],
                        cpuH = imgDims[1],
                        depthMm = depthMm,
                        depthW = dW,
                        depthH = dH,
                        rgbPixels = rgbPixels,
                    )
                } finally {
                    integrating.set(false)
                }
            }
        } catch (_: NotYetAvailableException) {
            // Depth API still warming up — skip silently
        } catch (_: Throwable) {
            // Transient frame acquisition skip
        } finally {
            try { depthImg?.close() } catch (_: Throwable) {}
            try { camImg?.close() } catch (_: Throwable) {}
        }
    }

    /** Sample ARCore YUV_420_888 CPU camera image cleanly onto depthW x depthH RGB grid. */
    private fun extractRgbAtDepthGrid(camImg: Image, dW: Int, dH: Int): IntArray {
        val cW = camImg.width
        val cH = camImg.height
        val yPlane = camImg.planes[0]
        val uPlane = camImg.planes[1]
        val vPlane = camImg.planes[2]
        val yBuf = yPlane.buffer
        val uBuf = uPlane.buffer
        val vBuf = vPlane.buffer
        val yRow = yPlane.rowStride; val yPix = yPlane.pixelStride
        val uRow = uPlane.rowStride; val uPix = uPlane.pixelStride
        val vRow = vPlane.rowStride; val vPix = vPlane.pixelStride

        val out = IntArray(dW * dH)
        val scaleX = cW.toFloat() / dW.toFloat()
        val scaleY = cH.toFloat() / dH.toFloat()

        for (dy in 0 until dH) {
            val cy = ((dy + 0.5f) * scaleY).toInt().coerceIn(0, cH - 1)
            val cy2 = cy shr 1
            val yOffRow = cy * yRow
            val uOffRow = cy2 * uRow
            val vOffRow = cy2 * vRow
            val dstRow = dy * dW

            for (dx in 0 until dW) {
                val cx = ((dx + 0.5f) * scaleX).toInt().coerceIn(0, cW - 1)
                val cx2 = cx shr 1
                val yVal = (yBuf.get(yOffRow + cx * yPix).toInt() and 0xFF)
                val uVal = (uBuf.get(uOffRow + cx2 * uPix).toInt() and 0xFF) - 128
                val vVal = (vBuf.get(vOffRow + cx2 * vPix).toInt() and 0xFF) - 128

                val r = (yVal + (1.370705f * vVal)).roundToInt().coerceIn(0, 255)
                val g = (yVal - (0.337633f * uVal) - (0.698001f * vVal)).roundToInt().coerceIn(0, 255)
                val b = (yVal + (1.732446f * uVal)).roundToInt().coerceIn(0, 255)
                out[dstRow + dx] = (0xFF shl 24) or (r shl 16) or (g shl 8) or b
            }
        }
        return out
    }

    private fun finishAndExtractMesh() {
        if (!building.compareAndSet(false, true)) return
        phase = Phase.BUILDING
        hapticPulse(45L)

        runOnUiThread {
            primaryBtn.isEnabled = false
            primaryBtn.alpha = 0.5f
            primaryBtn.text = "СБОРКА 3D..."
            titleText.text = "Построение 3D-модели..."
            subText.text = "Surface Nets + сглаживание Таубина (112³)"
        }

        val builder = tsdfBuilder
        if (builder == null) {
            failAndExit("Скан не был запущен")
            return
        }

        worker.execute {
            try {
                val mesh = builder.extractMesh("ARCore Depth TSDF 112³")
                val pct = ((scannedSectorCount * 100f) / SECTOR_COUNT).roundToInt().coerceIn(0, 100)
                val data = Intent().apply {
                    putExtra(EXTRA_MESH_ID, mesh.id)
                    putExtra(EXTRA_VERTEX_COUNT, mesh.vertexCount)
                    putExtra(EXTRA_TRIANGLE_COUNT, mesh.triangleCount)
                    putExtra(EXTRA_FRAMES_FUSED, builder.fusedFrames)
                    putExtra(EXTRA_COVERAGE_PCT, pct)
                    putExtra(EXTRA_ENGINE, mesh.engineName)
                    putExtra(EXTRA_INFERENCE_MS, mesh.inferenceMs)
                }
                runOnUiThread {
                    setResult(Activity.RESULT_OK, data)
                    finish()
                }
            } catch (e: Throwable) {
                runOnUiThread {
                    failAndExit(e.message ?: "Не удалось построить 3D-модель объекта")
                }
            }
        }
    }

    private fun pushUiUpdate(pct: Int) {
        val now = System.currentTimeMillis()
        if (now - lastUiUpdateMs < 90L) return
        lastUiUpdateMs = now

        val curPhase = phase
        val fused = tsdfBuilder?.fusedFrames ?: 0
        val hasHit = previewHitPose != null
        val dReady = depthReady
        val track = trackingOk
        val sectorsCopy = sectorsScanned.copyOf()
        val az = currentAzimuthRad
        val secCount = scannedSectorCount

        runOnUiThread {
            if (curPhase == Phase.BUILDING) return@runOnUiThread
            ringOverlay.setScanningState(curPhase == Phase.SCANNING, sectorsCopy, az)

            if (curPhase == Phase.AIM) {
                pctText.text = "0%"
                progressBar.progress = 0
                when {
                    !track -> {
                        titleText.text = "Инициализация ARCore..."
                        subText.text = "Наведите на хорошо освещённый предмет и чуть сдвиньте телефон"
                    }
                    !hasHit -> {
                        titleText.text = "Ищем поверхность стола..."
                        subText.text = "Медленно поведите камерой вокруг основания предмета"
                    }
                    !dReady -> {
                        titleText.text = "Поверхность найдена · Калибруем глубину"
                        subText.text = "Можно уже нажать «НАЧАТЬ 360° СКАН» и обходить объект"
                    }
                    else -> {
                        titleText.text = "Готово к 360° сканированию!"
                        subText.text = "Разместите предмет в кубе и нажмите «НАЧАТЬ 360° СКАН»"
                    }
                }
            } else if (curPhase == Phase.SCANNING) {
                pctText.text = "$pct%"
                pctText.setTextColor(if (pct >= 100) Color.parseColor("#00FF88") else Color.WHITE)
                progressBar.progress = pct
                titleText.text = if (pct < 100) "Обходите предмет по кругу" else "360° скан завершён!"
                subText.text = "Секторов: $secCount/$SECTOR_COUNT · Кадров глубины: $fused" +
                    if (fused >= 4) " · Можно нажать ГОТОВО" else ""
            }
        }
    }

    // ===================== OpenGL Helpers =====================

    private fun drawCameraBackground(frame: Frame) {
        if (frame.hasDisplayGeometryChanged() || !texCoordsReady) {
            frame.transformCoordinates2d(
                Coordinates2d.OPENGL_NORMALIZED_DEVICE_COORDINATES,
                quadCoords,
                Coordinates2d.TEXTURE_NORMALIZED,
                transformedTexCoords,
            )
            texCoordsReady = true
        }
        if (transformedTexCoords.limit() < 8) return

        GLES20.glDisable(GLES20.GL_DEPTH_TEST)
        GLES20.glDepthMask(false)
        GLES20.glUseProgram(bgProgram)
        GLES20.glActiveTexture(GLES20.GL_TEXTURE0)
        GLES20.glBindTexture(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, cameraTexId)

        val posAttr = GLES20.glGetAttribLocation(bgProgram, "a_Position")
        val texAttr = GLES20.glGetAttribLocation(bgProgram, "a_TexCoord")
        quadCoords.position(0)
        transformedTexCoords.position(0)
        GLES20.glEnableVertexAttribArray(posAttr)
        GLES20.glEnableVertexAttribArray(texAttr)
        GLES20.glVertexAttribPointer(posAttr, 2, GLES20.GL_FLOAT, false, 0, quadCoords)
        GLES20.glVertexAttribPointer(texAttr, 2, GLES20.GL_FLOAT, false, 0, transformedTexCoords)
        GLES20.glDrawArrays(GLES20.GL_TRIANGLE_STRIP, 0, 4)
        GLES20.glDisableVertexAttribArray(posAttr)
        GLES20.glDisableVertexAttribArray(texAttr)
        GLES20.glDepthMask(true)
        GLES20.glEnable(GLES20.GL_DEPTH_TEST)
    }

    /** Draw a crisp 3D wireframe bounding cube + circular floor pedestal around the object in AR world space. */
    private fun drawScanBox3D(
        vpMat: FloatArray,
        ax: Float,
        ay: Float,
        az: Float,
        size: Float,
        isLocked: Boolean,
    ) {
        val h = size * 0.5f
        val y0 = ay + 0.004f
        val y1 = y0 + size

        val ringSegs = 32
        val verts = FloatArray((12 * 2 + ringSegs * 2) * 3)
        var p = 0
        fun seg(x1: Float, yy1: Float, z1: Float, x2: Float, yy2: Float, z2: Float) {
            verts[p++] = x1; verts[p++] = yy1; verts[p++] = z1
            verts[p++] = x2; verts[p++] = yy2; verts[p++] = z2
        }

        // 12 edges of 3D bounding cube
        val xL = ax - h; val xR = ax + h
        val zF = az - h; val zB = az + h
        seg(xL, y0, zF, xR, y0, zF); seg(xR, y0, zF, xR, y0, zB)
        seg(xR, y0, zB, xL, y0, zB); seg(xL, y0, zB, xL, y0, zF)
        seg(xL, y1, zF, xR, y1, zF); seg(xR, y1, zF, xR, y1, zB)
        seg(xR, y1, zB, xL, y1, zB); seg(xL, y1, zB, xL, y1, zF)
        seg(xL, y0, zF, xL, y1, zF); seg(xR, y0, zF, xR, y1, zF)
        seg(xR, y0, zB, xR, y1, zB); seg(xL, y0, zB, xL, y1, zB)

        // Floor circular pedestal ring
        val r = h * 0.94f
        for (i in 0 until ringSegs) {
            val a1 = (i.toFloat() / ringSegs) * (2.0 * PI).toFloat()
            val a2 = ((i + 1).toFloat() / ringSegs) * (2.0 * PI).toFloat()
            seg(ax + cos(a1) * r, y0, az + sin(a1) * r, ax + cos(a2) * r, y0, az + sin(a2) * r)
        }

        val buf = cubeLineVerts?.takeIf { it.capacity() >= verts.size }
            ?: ByteBuffer.allocateDirect(verts.size * 4).order(ByteOrder.nativeOrder()).asFloatBuffer().also {
                cubeLineVerts = it
            }
        buf.position(0)
        buf.put(verts)
        buf.position(0)
        cubeVertCount = verts.size / 3

        GLES20.glUseProgram(lineProgram)
        GLES20.glLineWidth(4.0f)
        val mvpLoc = GLES20.glGetUniformLocation(lineProgram, "u_Mvp")
        val colLoc = GLES20.glGetUniformLocation(lineProgram, "u_Color")
        val posLoc = GLES20.glGetAttribLocation(lineProgram, "a_Pos")
        GLES20.glUniformMatrix4fv(mvpLoc, 1, false, vpMat, 0)
        if (isLocked) {
            GLES20.glUniform4f(colLoc, 0f, 1f, 0.53f, 0.88f) // Emerald green locked scan cube
        } else {
            GLES20.glUniform4f(colLoc, 0f, 0.94f, 1f, 0.85f) // Cyan aim preview cube
        }
        GLES20.glEnableVertexAttribArray(posLoc)
        GLES20.glVertexAttribPointer(posLoc, 3, GLES20.GL_FLOAT, false, 0, buf)
        GLES20.glDrawArrays(GLES20.GL_LINES, 0, cubeVertCount)
        GLES20.glDisableVertexAttribArray(posLoc)
    }

    private fun floatBuf(arr: FloatArray): FloatBuffer =
        ByteBuffer.allocateDirect(arr.size * 4).order(ByteOrder.nativeOrder()).asFloatBuffer().apply {
            put(arr)
            position(0)
        }

    private fun createProgram(vs: String, fs: String): Int {
        val vShader = GLES20.glCreateShader(GLES20.GL_VERTEX_SHADER).also {
            GLES20.glShaderSource(it, vs)
            GLES20.glCompileShader(it)
        }
        val fShader = GLES20.glCreateShader(GLES20.GL_FRAGMENT_SHADER).also {
            GLES20.glShaderSource(it, fs)
            GLES20.glCompileShader(it)
        }
        return GLES20.glCreateProgram().also {
            GLES20.glAttachShader(it, vShader)
            GLES20.glAttachShader(it, fShader)
            GLES20.glLinkProgram(it)
        }
    }

    /**
     * Bank / Polycam style 60-tick circular 360° progress ring HUD drawn natively over the AR view.
     */
    private class ScanProgressRingView(context: Context) : View(context) {
        private var scanning = false
        private var sectors = BooleanArray(SECTOR_COUNT)
        private var currentAzimuth = 0f

        private val pendingPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = Color.argb(75, 255, 255, 255)
            strokeWidth = 5f
            strokeCap = Paint.Cap.ROUND
        }
        private val donePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = Color.parseColor("#00FF88")
            strokeWidth = 7f
            strokeCap = Paint.Cap.ROUND
        }
        private val activePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = Color.parseColor("#00F0FF")
            strokeWidth = 8f
            strokeCap = Paint.Cap.ROUND
        }
        private val reticlePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = Color.argb(170, 0, 240, 255)
            strokeWidth = 3.5f
            style = Paint.Style.STROKE
        }

        fun setScanningState(isScanning: Boolean, sectorFlags: BooleanArray, azimuthRad: Float) {
            scanning = isScanning
            sectors = sectorFlags
            currentAzimuth = azimuthRad
            invalidate()
        }

        override fun onDraw(canvas: Canvas) {
            super.onDraw(canvas)
            if (width <= 0 || height <= 0) return

            val cx = width * 0.5f
            val cy = height * 0.50f
            val radius = min(width, height) * 0.38f

            if (!scanning) {
                // Clean aiming crosshair circle in center
                canvas.drawCircle(cx, cy, radius * 0.20f, reticlePaint)
                val cross = radius * 0.07f
                canvas.drawLine(cx - cross, cy, cx + cross, cy, reticlePaint)
                canvas.drawLine(cx, cy - cross, cx, cy + cross, reticlePaint)
                return
            }

            // 60 radial progress ticks around the 360° ring
            val ticks = 60
            val activeSector = ((currentAzimuth / (2.0 * PI).toFloat()) * SECTOR_COUNT)
                .toInt().coerceIn(0, SECTOR_COUNT - 1)

            for (i in 0 until ticks) {
                val frac = i.toFloat() / ticks.toFloat()
                val angle = frac * (2.0 * PI).toFloat() - (PI * 0.5).toFloat()
                val sectorIdx = (frac * SECTOR_COUNT).toInt().coerceIn(0, SECTOR_COUNT - 1)
                val isDone = sectors[sectorIdx]
                val isCur = sectorIdx == activeSector

                val len = when {
                    isCur -> 32f
                    isDone -> 26f
                    else -> 16f
                }
                val paint = when {
                    isCur -> activePaint
                    isDone -> donePaint
                    else -> pendingPaint
                }
                val cosA = cos(angle)
                val sinA = sin(angle)
                canvas.drawLine(
                    cx + cosA * radius,
                    cy + sinA * radius,
                    cx + cosA * (radius + len),
                    cy + sinA * (radius + len),
                    paint,
                )
            }
        }
    }
}
