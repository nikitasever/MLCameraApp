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
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.max
import kotlin.math.min
import kotlin.math.pow
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * Hardware-accelerated 60fps 3D Face & Full Head Mesh renderer:
 * - mode="overlay": full 478-point triangulated AR wireframe + upper forehead/hairline extension
 * - mode="interactive3d": 360-degree rotatable 3D Head/Face Model with Lambertian depth shading,
 *   wireframe & point-cloud styles, Full Head vs Face Only toggle, pinch zoom, and auto-spin.
 */
class FaceMesh3DView(context: Context) : View(context) {

    private var landmarks: FloatArray = FloatArray(0)
    private var mode: String = "overlay"       // "overlay" | "interactive3d"
    private var fitMode: String = "cover"      // "cover" | "contain"
    private var renderStyle: String = "depth"  // "depth" | "wireframe" | "points"
    private var mirror: Boolean = false
    private var fullHead: Boolean = true
    private var frameWidth: Float = 720f
    private var frameHeight: Float = 1280f
    private var autoRotate: Boolean = false

    // Interactive 3D camera controls
    private var yawDeg: Float = 22f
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

    private val tessPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.argb(115, 0, 240, 255)
        strokeWidth = 1.2f
        style = Paint.Style.STROKE
    }
    private val shellWirePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.argb(95, 110, 140, 255)
        strokeWidth = 1.3f
        style = Paint.Style.STROKE
    }
    private val foreheadCrownPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.argb(185, 0, 240, 255)
        strokeWidth = 2.0f
        style = Paint.Style.STROKE
    }
    private val ovalPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.argb(215, 255, 107, 157)
        strokeWidth = 2.2f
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
        color = Color.argb(65, 0, 240, 255)
        strokeWidth = 0.9f
        style = Paint.Style.STROKE
    }
    private val shellTriWirePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.argb(45, 120, 155, 255)
        strokeWidth = 0.8f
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

    fun setFullHead(enabled: Boolean) {
        fullHead = enabled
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
            drawInteractive3D(canvas)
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

        // 1. Extrapolated Upper Forehead / Hairline & Crown mesh above FACE_OVAL so the forehead is never cut off
        drawForeheadExtensionOverlay(canvas, px, py)

        // 2. Full 478-point triangulated wireframe
        drawEdgeSet(canvas, FaceMeshTopology.tesselationEdges, px, py, count, tessPaint)
        drawEdgeSet(canvas, FaceMeshTopology.ovalEdges, px, py, count, ovalPaint)
        drawEdgeSet(canvas, FaceMeshTopology.leftBrowEdges, px, py, count, browPaint)
        drawEdgeSet(canvas, FaceMeshTopology.rightBrowEdges, px, py, count, browPaint)
        drawEdgeSet(canvas, FaceMeshTopology.leftEyeEdges, px, py, count, eyePaint)
        drawEdgeSet(canvas, FaceMeshTopology.rightEyeEdges, px, py, count, eyePaint)
        drawEdgeSet(canvas, FaceMeshTopology.lipEdges, px, py, count, lipPaint)
        drawEdgeSet(canvas, FaceMeshTopology.leftIrisEdges, px, py, count, irisPaint)
        drawEdgeSet(canvas, FaceMeshTopology.rightIrisEdges, px, py, count, irisPaint)

        if (count >= 478) {
            canvas.drawCircle(px[468], py[468], 3.5f, pupilDotPaint)
            canvas.drawCircle(px[473], py[473], 3.5f, pupilDotPaint)
        }
    }

    /** Draw 2 smooth concentric upper-forehead & hairline wireframe rings stitched onto the upper FACE_OVAL. */
    private fun drawForeheadExtensionOverlay(canvas: Canvas, px: FloatArray, py: FloatArray) {
        val oval = FullHead3DBuilder.orderedOval
        val n = oval.size
        if (n < 16) return

        val midX = (px[234] + px[454]) * 0.5f
        val midY = (py[10] + py[152]) * 0.5f
        // Up vector from chin (#152) -> mid-forehead (#10)
        var upX = px[10] - px[152]
        var upY = py[10] - py[152]
        val faceH = sqrt(upX * upX + upY * upY).coerceAtLeast(10f)
        upX /= faceH; upY /= faceH
        // Right vector perpendicular to up
        val rightX = -upY
        val rightY = upX

        val ring1X = FloatArray(n)
        val ring1Y = FloatArray(n)
        val ring2X = FloatArray(n)
        val ring2Y = FloatArray(n)
        val isUpper = BooleanArray(n)

        for (k in 0 until n) {
            val idx = oval[k]
            val dx = px[idx] - midX
            val dy = py[idx] - midY
            val localR = dx * rightX + dy * rightY
            val localU = dx * upX + dy * upY
            val theta = atan2(localR, localU)
            val topW = max(0f, cos(theta)).pow(1.25f)
            isUpper[k] = cos(theta) > -0.15f

            val lift1 = topW * 0.17f * faceH
            val lift2 = topW * 0.34f * faceH
            val widen1 = 1.04f
            val widen2 = 1.06f

            ring1X[k] = midX + rightX * (localR * widen1) + upX * (localU + lift1)
            ring1Y[k] = midY + rightY * (localR * widen1) + upY * (localU + lift1)
            ring2X[k] = midX + rightX * (localR * widen2) + upX * (localU + lift2)
            ring2Y[k] = midY + rightY * (localR * widen2) + upY * (localU + lift2)
        }

        for (k in 0 until n) {
            val kn = (k + 1) % n
            if (!isUpper[k] || !isUpper[kn]) continue
            val a = oval[k]
            val b = oval[kn]
            // Radial ribs & ring 1 (upper forehead)
            canvas.drawLine(px[a], py[a], ring1X[k], ring1Y[k], shellWirePaint)
            canvas.drawLine(ring1X[k], ring1Y[k], ring1X[kn], ring1Y[kn], shellWirePaint)
            canvas.drawLine(px[a], py[a], ring1X[kn], ring1Y[kn], shellWirePaint)
            // Ring 2 (hairline / crown outline)
            canvas.drawLine(ring1X[k], ring1Y[k], ring2X[k], ring2Y[k], shellWirePaint)
            canvas.drawLine(ring2X[k], ring2Y[k], ring2X[kn], ring2Y[kn], foreheadCrownPaint)
        }
    }

    private fun drawInteractive3D(canvas: Canvas) {
        val vw = width.toFloat()
        val vh = height.toFloat()
        val cxScreen = vw / 2f
        val cyScreen = vh / 2f
        val aspect = frameHeight / frameWidth

        val mesh = FullHead3DBuilder.buildCenteredMesh(landmarks, aspect, fullHead)
        val count = mesh.vx.size
        val faceCount = mesh.faceVertexCount

        val yawRad = Math.toRadians(yawDeg.toDouble()).toFloat()
        val pitchRad = Math.toRadians(pitchDeg.toDouble()).toFloat()
        val cosY = cos(yawRad)
        val sinY = sin(yawRad)
        val cosP = cos(pitchRad)
        val sinP = sin(pitchRad)

        val camDist = 3.3f
        val focal = min(vw, vh) * 0.42f * zoom

        val rx = FloatArray(count)
        val ry = FloatArray(count)
        val rz = FloatArray(count)
        val sx = FloatArray(count)
        val sy = FloatArray(count)
        var minZ = Float.MAX_VALUE
        var maxZ = -Float.MAX_VALUE

        for (i in 0 until count) {
            val x1 = mesh.vx[i] * cosY + mesh.vz[i] * sinY
            val z1 = -mesh.vx[i] * sinY + mesh.vz[i] * cosY
            val y1 = mesh.vy[i]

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
                    val isIris = i in 468..477 && i < faceCount
                    val isShell = i >= faceCount
                    pointPaint.color = when {
                        isIris -> Color.CYAN
                        isShell -> Color.argb(180, 95, 130, 240)
                        else -> depthColor(depthT, 240)
                    }
                    val radius = when {
                        isIris -> 4.2f * zoom.coerceIn(0.8f, 1.5f)
                        isShell -> 1.6f + depthT * 1.4f
                        else -> 1.8f + depthT * 2.2f
                    }
                    canvas.drawCircle(sx[i], sy[i], radius, pointPaint)
                }
            }
            "wireframe" -> {
                if (mesh.shellEdges.isNotEmpty()) {
                    drawEdgeSet(canvas, mesh.shellEdges, sx, sy, count, shellWirePaint)
                }
                drawEdgeSet(canvas, FaceMeshTopology.tesselationEdges, sx, sy, faceCount, tessPaint)
                drawEdgeSet(canvas, FaceMeshTopology.ovalEdges, sx, sy, faceCount, ovalPaint)
                drawEdgeSet(canvas, FaceMeshTopology.leftBrowEdges, sx, sy, faceCount, browPaint)
                drawEdgeSet(canvas, FaceMeshTopology.rightBrowEdges, sx, sy, faceCount, browPaint)
                drawEdgeSet(canvas, FaceMeshTopology.leftEyeEdges, sx, sy, faceCount, eyePaint)
                drawEdgeSet(canvas, FaceMeshTopology.rightEyeEdges, sx, sy, faceCount, eyePaint)
                drawEdgeSet(canvas, FaceMeshTopology.lipEdges, sx, sy, faceCount, lipPaint)
                drawEdgeSet(canvas, FaceMeshTopology.leftIrisEdges, sx, sy, faceCount, irisPaint)
                drawEdgeSet(canvas, FaceMeshTopology.rightIrisEdges, sx, sy, faceCount, irisPaint)
            }
            else -> {
                // "depth": Painter-sorted solid Lambertian-shaded 3D triangles for full head + face
                val tris = mesh.triangles
                val order = ArrayList<Pair<Int, Float>>(tris.size)
                for (idx in tris.indices) {
                    val t = tris[idx]
                    val a = t[0]; val b = t[1]; val c = t[2]
                    if (a < count && b < count && c < count) {
                        order.add(Pair(idx, (rz[a] + rz[b] + rz[c]) / 3f))
                    }
                }
                order.sortBy { it.second }

                val lx = 0.28f
                val ly = -0.35f
                val lz = 0.89f

                for ((idx, avgZ) in order) {
                    val t = tris[idx]
                    val a = t[0]; val b = t[1]; val c = t[2]
                    val isFaceTri = a < faceCount && b < faceCount && c < faceCount

                    val ux = rx[b] - rx[a]; val uy = ry[b] - ry[a]; val uz = rz[b] - rz[a]
                    val wx = rx[c] - rx[a]; val wy = ry[c] - ry[a]; val wz = rz[c] - rz[a]
                    var nx = uy * wz - uz * wy
                    var ny = uz * wx - ux * wz
                    var nz = ux * wy - uy * wx
                    val nLen = sqrt(nx * nx + ny * ny + nz * nz).coerceAtLeast(1e-5f)
                    nx /= nLen; ny /= nLen; nz /= nLen

                    val ndotl = abs(nx * lx + ny * ly + nz * lz).coerceIn(0.20f, 1.0f)
                    val depthT = ((avgZ - minZ) / zRange).coerceIn(0f, 1f)

                    if (isFaceTri) {
                        val r = ((20 + depthT * 26) * ndotl).toInt().coerceIn(0, 255)
                        val g = ((105 + depthT * 145) * ndotl).toInt().coerceIn(0, 255)
                        val bl = ((175 + depthT * 80) * ndotl).toInt().coerceIn(0, 255)
                        triFillPaint.color = Color.argb(242, r, g, bl)
                    } else {
                        // Sleek darker indigo-blue shading for upper forehead, cranium, ears & neck
                        val r = ((32 + depthT * 38) * ndotl).toInt().coerceIn(0, 255)
                        val g = ((52 + depthT * 78) * ndotl).toInt().coerceIn(0, 255)
                        val bl = ((125 + depthT * 95) * ndotl).toInt().coerceIn(0, 255)
                        triFillPaint.color = Color.argb(238, r, g, bl)
                    }

                    triPath.reset()
                    triPath.moveTo(sx[a], sy[a])
                    triPath.lineTo(sx[b], sy[b])
                    triPath.lineTo(sx[c], sy[c])
                    triPath.close()
                    canvas.drawPath(triPath, triFillPaint)
                    canvas.drawPath(triPath, if (isFaceTri) triWirePaint else shellTriWirePaint)
                }

                // Only draw front facial feature lines when facing generally forward (rz of nose > head center)
                if (rz[1] > -0.15f) {
                    drawEdgeSet(canvas, FaceMeshTopology.leftEyeEdges, sx, sy, faceCount, eyePaint)
                    drawEdgeSet(canvas, FaceMeshTopology.rightEyeEdges, sx, sy, faceCount, eyePaint)
                    drawEdgeSet(canvas, FaceMeshTopology.leftIrisEdges, sx, sy, faceCount, irisPaint)
                    drawEdgeSet(canvas, FaceMeshTopology.rightIrisEdges, sx, sy, faceCount, irisPaint)
                    drawEdgeSet(canvas, FaceMeshTopology.lipEdges, sx, sy, faceCount, lipPaint)
                    if (faceCount >= 478) {
                        canvas.drawCircle(sx[468], sy[468], 3.5f, pupilDotPaint)
                        canvas.drawCircle(sx[473], sy[473], 3.5f, pupilDotPaint)
                    }
                }
            }
        }
    }

    private fun depthColor(t: Float, alpha: Int): Int {
        val r = ((1f - t) * 140f).toInt().coerceIn(0, 255)
        val g = (110f + t * 145f).toInt().coerceIn(0, 255)
        val b = (255f - t * 90f).toInt().coerceIn(0, 255)
        return Color.argb(alpha, r, g, b)
    }
}
