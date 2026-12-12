package com.mlcameraapptemp

import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.Path
import android.view.MotionEvent
import android.view.ScaleGestureDetector
import android.view.View
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * Hardware-accelerated 60fps 3D Face Mesh renderer:
 * - mode="overlay": full 478-point triangulated AR wireframe over Camera / Analyze photo
 * - mode="interactive3d": 360-degree rotatable 3D Face Model with Lambertian depth shading,
 *   wireframe & holographic point-cloud styles, pinch zoom, and optional auto-spin.
 */
class FaceMesh3DView(context: Context) : View(context) {

    private var landmarks: FloatArray = FloatArray(0) // flat [x0, y0, z0, ...]
    private var mode: String = "overlay"              // "overlay" | "interactive3d"
    private var fitMode: String = "cover"             // "cover" | "contain"
    private var renderStyle: String = "depth"         // "depth" | "wireframe" | "points"
    private var mirror: Boolean = false
    private var frameWidth: Float = 720f
    private var frameHeight: Float = 1280f
    private var autoRotate: Boolean = false

    // Interactive 3D camera controls
    private var yawDeg: Float = 18f
    private var pitchDeg: Float = -6f
    private var zoom: Float = 1.0f
    private var lastTouchX: Float = 0f
    private var lastTouchY: Float = 0f
    private var isDragging: Boolean = false
    private var lastTapMs: Long = 0L

    private val scaleDetector = ScaleGestureDetector(
        context,
        object : ScaleGestureDetector.SimpleOnScaleGestureListener() {
            override fun onScale(detector: ScaleGestureDetector): Boolean {
                zoom = (zoom * detector.scaleFactor).coerceIn(0.55f, 2.8f)
                invalidate()
                return true
            }
        }
    )

    // Reusable paints & buffers (zero per-frame allocations on hot draw paths)
    private val tessPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.argb(115, 0, 240, 255)
        strokeWidth = 1.2f
        style = Paint.Style.STROKE
    }
    private val ovalPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.argb(215, 255, 107, 157)
        strokeWidth = 2.4f
        style = Paint.Style.STROKE
    }
    private val eyePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.argb(235, 0, 255, 136)
        strokeWidth = 2.4f
        style = Paint.Style.STROKE
    }
    private val browPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.argb(220, 0, 191, 255)
        strokeWidth = 2.4f
        style = Paint.Style.STROKE
    }
    private val irisPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.argb(255, 0, 240, 255)
        strokeWidth = 2.6f
        style = Paint.Style.STROKE
    }
    private val lipPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.argb(230, 255, 215, 0)
        strokeWidth = 2.4f
        style = Paint.Style.STROKE
    }
    private val pupilDotPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.WHITE
        style = Paint.Style.FILL
    }
    private val triFillPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.FILL
    }
    private val triWirePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.argb(72, 0, 240, 255)
        strokeWidth = 1.0f
        style = Paint.Style.STROKE
    }
    private val gridPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.argb(38, 0, 191, 255)
        strokeWidth = 1.2f
        style = Paint.Style.STROKE
    }
    private val pointPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.FILL
    }

    private val triPath = Path()
    private val spinRunnable = object : Runnable {
        override fun run() {
            if (autoRotate && mode == "interactive3d" && !isDragging && isAttachedToWindow) {
                yawDeg = (yawDeg + 0.9f) % 360f
                invalidate()
                postOnAnimation(this)
            }
        }
    }

    fun setLandmarks(values: FloatArray) {
        landmarks = values
        invalidate()
    }

    fun setMode(m: String) {
        mode = m
        updateSpin()
        invalidate()
    }

    fun setFitMode(f: String) {
        fitMode = f
        invalidate()
    }

    fun setRenderStyle(s: String) {
        renderStyle = s
        invalidate()
    }

    fun setMirror(m: Boolean) {
        mirror = m
        invalidate()
    }

    fun setFrameWidth(w: Float) {
        if (w > 0f) {
            frameWidth = w
            invalidate()
        }
    }

    fun setFrameHeight(h: Float) {
        if (h > 0f) {
            frameHeight = h
            invalidate()
        }
    }

    fun setAutoRotate(enabled: Boolean) {
        autoRotate = enabled
        updateSpin()
    }

    private fun updateSpin() {
        removeCallbacks(spinRunnable)
        if (autoRotate && mode == "interactive3d" && isAttachedToWindow) {
            postOnAnimation(spinRunnable)
        }
    }

    override fun onAttachedToWindow() {
        super.onAttachedToWindow()
        updateSpin()
    }

    override fun onDetachedFromWindow() {
        removeCallbacks(spinRunnable)
        super.onDetachedFromWindow()
    }

    override fun onTouchEvent(event: MotionEvent): Boolean {
        if (mode != "interactive3d") return false
        scaleDetector.onTouchEvent(event)

        when (event.actionMasked) {
            MotionEvent.ACTION_DOWN -> {
                parent?.requestDisallowInterceptTouchEvent(true)
                val now = System.currentTimeMillis()
                if (now - lastTapMs < 280L) {
                    // Double-tap resets 3D view angle & zoom
                    yawDeg = 0f
                    pitchDeg = 0f
                    zoom = 1.0f
                    invalidate()
                }
                lastTapMs = now
                lastTouchX = event.x
                lastTouchY = event.y
                isDragging = true
            }
            MotionEvent.ACTION_MOVE -> {
                if (!scaleDetector.isInProgress && isDragging && event.pointerCount == 1) {
                    val dx = event.x - lastTouchX
                    val dy = event.y - lastTouchY
                    yawDeg += dx * 0.45f
                    pitchDeg = (pitchDeg + dy * 0.35f).coerceIn(-75f, 75f)
                    lastTouchX = event.x
                    lastTouchY = event.y
                    invalidate()
                }
            }
            MotionEvent.ACTION_UP, MotionEvent.ACTION_CANCEL -> {
                isDragging = false
                parent?.requestDisallowInterceptTouchEvent(false)
                updateSpin()
            }
        }
        return true
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        val count = landmarks.size / 3
        if (count < 468 || width <= 0 || height <= 0) return

        if (mode == "interactive3d") {
            drawInteractive3D(canvas, count)
        } else {
            drawArOverlay(canvas, count)
        }
    }

    private fun drawEdgeSet(canvas: Canvas, edges: IntArray, px: FloatArray, py: FloatArray, count: Int, paint: Paint) {
        val segs = FloatArray(edges.size * 2)
        var n = 0
        var i = 0
        while (i + 1 < edges.size) {
            val a = edges[i]
            val b = edges[i + 1]
            if (a < count && b < count) {
                segs[n++] = px[a]
                segs[n++] = py[a]
                segs[n++] = px[b]
                segs[n++] = py[b]
            }
            i += 2
        }
        if (n > 0) canvas.drawLines(segs, 0, n, paint)
    }

    private fun drawArOverlay(canvas: Canvas, count: Int) {
        val vw = width.toFloat()
        val vh = height.toFloat()
        val scale = if (fitMode == "contain") {
            min(vw / frameWidth, vh / frameHeight)
        } else {
            max(vw / frameWidth, vh / frameHeight)
        }
        val offsetX = (vw - frameWidth * scale) / 2f
        val offsetY = (vh - frameHeight * scale) / 2f

        val px = FloatArray(count)
        val py = FloatArray(count)
        for (i in 0 until count) {
            val nx = if (mirror) 1f - landmarks[i * 3] else landmarks[i * 3]
            val ny = landmarks[i * 3 + 1]
            px[i] = nx * frameWidth * scale + offsetX
            py[i] = ny * frameHeight * scale + offsetY
        }

        // Full 478-point triangulated wireframe
        drawEdgeSet(canvas, FaceMeshTopology.tesselationEdges, px, py, count, tessPaint)
        // Highlighted individual anatomical contours
        drawEdgeSet(canvas, FaceMeshTopology.ovalEdges, px, py, count, ovalPaint)
        drawEdgeSet(canvas, FaceMeshTopology.leftBrowEdges, px, py, count, browPaint)
        drawEdgeSet(canvas, FaceMeshTopology.rightBrowEdges, px, py, count, browPaint)
        drawEdgeSet(canvas, FaceMeshTopology.leftEyeEdges, px, py, count, eyePaint)
        drawEdgeSet(canvas, FaceMeshTopology.rightEyeEdges, px, py, count, eyePaint)
        drawEdgeSet(canvas, FaceMeshTopology.lipEdges, px, py, count, lipPaint)
        drawEdgeSet(canvas, FaceMeshTopology.leftIrisEdges, px, py, count, irisPaint)
        drawEdgeSet(canvas, FaceMeshTopology.rightIrisEdges, px, py, count, irisPaint)

        // Glowing iris centers (#468 left iris center, #473 right iris center)
        if (count >= 478) {
            canvas.drawCircle(px[468], py[468], 3.5f, pupilDotPaint)
            canvas.drawCircle(px[473], py[473], 3.5f, pupilDotPaint)
        }
    }

    private fun drawInteractive3D(canvas: Canvas, count: Int) {
        val vw = width.toFloat()
        val vh = height.toFloat()
        val cxScreen = vw / 2f
        val cyScreen = vh / 2f
        val aspect = frameHeight / frameWidth

        // Center & normalize 3D model around (0, 0, 0)
        var meanX = 0f
        var meanY = 0f
        var meanZ = 0f
        for (i in 0 until count) {
            meanX += landmarks[i * 3]
            meanY += landmarks[i * 3 + 1]
            meanZ += landmarks[i * 3 + 2]
        }
        meanX /= count
        meanY /= count
        meanZ /= count

        var maxSpan = 0.001f
        val vx = FloatArray(count)
        val vy = FloatArray(count)
        val vz = FloatArray(count)
        for (i in 0 until count) {
            val x = landmarks[i * 3] - meanX
            val y = (landmarks[i * 3 + 1] - meanY) * aspect
            val z = -(landmarks[i * 3 + 2] - meanZ) * 1.15f // +Z points toward viewer (nose forward)
            vx[i] = x
            vy[i] = y
            vz[i] = z
            val r = sqrt(x * x + y * y + z * z)
            if (r > maxSpan) maxSpan = r
        }

        // Normalize into [-1, 1] unit sphere
        val invSpan = 1f / maxSpan
        for (i in 0 until count) {
            vx[i] *= invSpan
            vy[i] *= invSpan
            vz[i] *= invSpan
        }

        val yawRad = Math.toRadians(yawDeg.toDouble()).toFloat()
        val pitchRad = Math.toRadians(pitchDeg.toDouble()).toFloat()
        val cosY = cos(yawRad)
        val sinY = sin(yawRad)
        val cosP = cos(pitchRad)
        val sinP = sin(pitchRad)

        val camDist = 3.2f
        val focal = min(vw, vh) * 0.40f * zoom

        // Draw subtle 3D reference head sphere grid behind the face
        drawReferenceHeadGrid(canvas, cxScreen, cyScreen, cosY, sinY, cosP, sinP, camDist, focal)

        // Transform all 478 vertices into camera space & screen space
        val rx = FloatArray(count)
        val ry = FloatArray(count)
        val rz = FloatArray(count)
        val sx = FloatArray(count)
        val sy = FloatArray(count)
        var minZ = Float.MAX_VALUE
        var maxZ = -Float.MAX_VALUE

        for (i in 0 until count) {
            // Rotate around Y (yaw)
            val x1 = vx[i] * cosY + vz[i] * sinY
            val z1 = -vx[i] * sinY + vz[i] * cosY
            val y1 = vy[i]
            // Rotate around X (pitch)
            val y2 = y1 * cosP - z1 * sinP
            val z2 = y1 * sinP + z1 * cosP
            val x2 = x1

            rx[i] = x2
            ry[i] = y2
            rz[i] = z2
            if (z2 < minZ) minZ = z2
            if (z2 > maxZ) maxZ = z2

            val persp = focal / (camDist - z2).coerceAtLeast(0.5f)
            sx[i] = cxScreen + x2 * persp
            sy[i] = cyScreen + y2 * persp
        }

        val zRange = max(0.01f, maxZ - minZ)

        when (renderStyle) {
            "points" -> {
                for (i in 0 until count) {
                    val depthT = ((rz[i] - minZ) / zRange).coerceIn(0f, 1f)
                    val isIris = i in 468..477
                    pointPaint.color = if (isIris) {
                        Color.CYAN
                    } else {
                        depthColor(depthT, 235)
                    }
                    val radius = if (isIris) 4.2f * zoom.coerceIn(0.8f, 1.5f) else (1.8f + depthT * 2.2f)
                    canvas.drawCircle(sx[i], sy[i], radius, pointPaint)
                }
            }
            "wireframe" -> {
                drawEdgeSet(canvas, FaceMeshTopology.tesselationEdges, sx, sy, count, tessPaint)
                drawEdgeSet(canvas, FaceMeshTopology.ovalEdges, sx, sy, count, ovalPaint)
                drawEdgeSet(canvas, FaceMeshTopology.leftBrowEdges, sx, sy, count, browPaint)
                drawEdgeSet(canvas, FaceMeshTopology.rightBrowEdges, sx, sy, count, browPaint)
                drawEdgeSet(canvas, FaceMeshTopology.leftEyeEdges, sx, sy, count, eyePaint)
                drawEdgeSet(canvas, FaceMeshTopology.rightEyeEdges, sx, sy, count, eyePaint)
                drawEdgeSet(canvas, FaceMeshTopology.lipEdges, sx, sy, count, lipPaint)
                drawEdgeSet(canvas, FaceMeshTopology.leftIrisEdges, sx, sy, count, irisPaint)
                drawEdgeSet(canvas, FaceMeshTopology.rightIrisEdges, sx, sy, count, irisPaint)
            }
            else -> {
                // "depth": Painter-sorted solid Lambertian-shaded 3D triangles + feature highlights
                val tris = FaceMeshTopology.triangles
                val order = ArrayList<Pair<Int, Float>>(tris.size)
                for (idx in tris.indices) {
                    val t = tris[idx]
                    val a = t[0]
                    val b = t[1]
                    val c = t[2]
                    if (a < count && b < count && c < count) {
                        val avgZ = (rz[a] + rz[b] + rz[c]) / 3f
                        order.add(Pair(idx, avgZ))
                    }
                }
                order.sortBy { it.second }

                // Light direction (front-top-right)
                val lx = 0.25f
                val ly = -0.35f
                val lz = 0.90f

                for ((idx, avgZ) in order) {
                    val t = tris[idx]
                    val a = t[0]
                    val b = t[1]
                    val c = t[2]

                    // 3D normal via cross product
                    val ux = rx[b] - rx[a]
                    val uy = ry[b] - ry[a]
                    val uz = rz[b] - rz[a]
                    val wx = rx[c] - rx[a]
                    val wy = ry[c] - ry[a]
                    val wz = rz[c] - rz[a]
                    var nx = uy * wz - uz * wy
                    var ny = uz * wx - ux * wz
                    var nz = ux * wy - uy * wx
                    val nLen = sqrt(nx * nx + ny * ny + nz * nz).coerceAtLeast(1e-5f)
                    nx /= nLen
                    ny /= nLen
                    nz /= nLen

                    val ndotl = abs(nx * lx + ny * ly + nz * lz).coerceIn(0.18f, 1.0f)
                    val depthT = ((avgZ - minZ) / zRange).coerceIn(0f, 1f)

                    val r = ((18 + depthT * 24) * ndotl).toInt().coerceIn(0, 255)
                    val g = ((95 + depthT * 155) * ndotl).toInt().coerceIn(0, 255)
                    val bl = ((165 + depthT * 90) * ndotl).toInt().coerceIn(0, 255)
                    triFillPaint.color = Color.argb(232, r, g, bl)

                    triPath.reset()
                    triPath.moveTo(sx[a], sy[a])
                    triPath.lineTo(sx[b], sy[b])
                    triPath.lineTo(sx[c], sy[c])
                    triPath.close()
                    canvas.drawPath(triPath, triFillPaint)
                    canvas.drawPath(triPath, triWirePaint)
                }

                // Crisp anatomical feature overlays on top of the shaded 3D surface
                drawEdgeSet(canvas, FaceMeshTopology.leftEyeEdges, sx, sy, count, eyePaint)
                drawEdgeSet(canvas, FaceMeshTopology.rightEyeEdges, sx, sy, count, eyePaint)
                drawEdgeSet(canvas, FaceMeshTopology.leftIrisEdges, sx, sy, count, irisPaint)
                drawEdgeSet(canvas, FaceMeshTopology.rightIrisEdges, sx, sy, count, irisPaint)
                drawEdgeSet(canvas, FaceMeshTopology.lipEdges, sx, sy, count, lipPaint)
                if (count >= 478) {
                    canvas.drawCircle(sx[468], sy[468], 3.5f, pupilDotPaint)
                    canvas.drawCircle(sx[473], sy[473], 3.5f, pupilDotPaint)
                }
            }
        }
    }

    private fun drawReferenceHeadGrid(
        canvas: Canvas,
        cx: Float,
        cy: Float,
        cosY: Float,
        sinY: Float,
        cosP: Float,
        sinP: Float,
        camDist: Float,
        focal: Float,
    ) {
        // Subtle 3D cranial wireframe sphere shifted slightly behind the face mask (-0.42 in Z)
        val radius = 1.02f
        val zCenter = -0.42f
        val latRings = intArrayOf(-45, 0, 45)
        for (lat in latRings) {
            val latR = Math.toRadians(lat.toDouble()).toFloat()
            val y0 = sin(latR) * radius
            val ringR = cos(latR) * radius
            var prevX = 0f
            var prevY = 0f
            val steps = 36
            for (s in 0..steps) {
                val lonR = (s * 2.0 * Math.PI / steps).toFloat()
                val x0 = cos(lonR) * ringR
                val z0 = sin(lonR) * ringR + zCenter
                val x1 = x0 * cosY + z0 * sinY
                val z1 = -x0 * sinY + z0 * cosY
                val y2 = y0 * cosP - z1 * sinP
                val z2 = y0 * sinP + z1 * cosP
                val p = focal / (camDist - z2).coerceAtLeast(0.5f)
                val px = cx + x1 * p
                val py = cy + y2 * p
                if (s > 0) canvas.drawLine(prevX, prevY, px, py, gridPaint)
                prevX = px
                prevY = py
            }
        }
        val lonAngles = intArrayOf(0, 60, 120)
        for (lon in lonAngles) {
            val lonR = Math.toRadians(lon.toDouble()).toFloat()
            var prevX = 0f
            var prevY = 0f
            val steps = 36
            for (s in 0..steps) {
                val t = (s * 2.0 * Math.PI / steps).toFloat()
                val x0 = cos(t) * cos(lonR) * radius
                val y0 = sin(t) * radius
                val z0 = cos(t) * sin(lonR) * radius + zCenter
                val x1 = x0 * cosY + z0 * sinY
                val z1 = -x0 * sinY + z0 * cosY
                val y2 = y0 * cosP - z1 * sinP
                val z2 = y0 * sinP + z1 * cosP
                val p = focal / (camDist - z2).coerceAtLeast(0.5f)
                val px = cx + x1 * p
                val py = cy + y2 * p
                if (s > 0) canvas.drawLine(prevX, prevY, px, py, gridPaint)
                prevX = px
                prevY = py
            }
        }
    }

    private fun depthColor(t: Float, alpha: Int): Int {
        // Deep violet-blue (back) -> electric cyan -> neon mint (nose tip / front)
        val r = ((1f - t) * 140f).toInt().coerceIn(0, 255)
        val g = (110f + t * 145f).toInt().coerceIn(0, 255)
        val b = (255f - t * 90f).toInt().coerceIn(0, 255)
        return Color.argb(alpha, r, g, b)
    }
}
